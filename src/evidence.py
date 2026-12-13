"""Sparse pair interactions and bounded evidence features for short/long contexts.

This is a learned traditional classifier, not an entailment or answer extraction system.
Legacy vectorizers are deliberately unchanged so old joblib artifacts still load.
"""

from itertools import chain
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.features import validate_model_inputs
from src.preprocessing import PreprocessingConfig, preprocess_text


TOKEN = re.compile(r"(?u)\b\w+\b")
STOP = set("ai gì nào đâu bao nhiêu mấy khi vì sao tại thế như bằng cách là có của được các những một và hay hoặc cho về với đã đang sẽ trong từ tới đến ở mà thì để vào do theo này đó không chưa tên tổng cộng số lượng".split())
TYPES = (
    ("quantity", r"\b(bao nhiêu|mấy|số lượng)\b"),
    ("time", r"\b(khi nào|bao giờ|năm nào|ngày nào|tháng nào|thời gian nào)\b"),
    ("person", r"\b(ai|người nào)\b"),
    ("location", r"\b(ở đâu|nơi nào|địa điểm nào|nằm đâu|tại đâu)\b"),
    ("reason", r"\b(vì sao|tại sao|nguyên nhân)\b"),
    ("manner", r"\b(như thế nào|bằng cách nào)\b"),
    ("yes_no", r"\b(có phải|đúng không|hay không|phải không)\b"),
    ("what", r"\b(gì|nào)\b"),
)
NEGATION = re.compile(r"\b(không|chưa|chẳng|chả)\b")
UNKNOWN = re.compile(r"\b(chưa rõ|không rõ|chưa có thông tin|không có thông tin|chưa xác định|chưa biết|không biết|không được đề cập)\b")


def normalize(text):
    return preprocess_text(text, PreprocessingConfig(lowercase=True))


def content_tokens(text):
    return {t for t in TOKEN.findall(text) if t not in STOP}


def qtype(text, types=TYPES):
    for i, (_, pattern) in enumerate(types):
        if re.search(pattern, text):
            return i
    return len(types)


class EvidenceVectorizer(TransformerMixin, BaseEstimator):
    """[Q,C,Q weighted match,Q missing,Q*C] plus bounded pair/type features.

    No raw lengths or unbounded question/context length ratio. A bounded
    context-size proxy conditions evidence signals across domains. Numeric
    values stay in [0,1], including inputs outside training lengths.
    """

    STAT_NAMES = (
        "token_coverage", "content_coverage", "jaccard", "idf_coverage",
        "pair_cosine", "best_sentence_cosine", "best_sentence_content_coverage",
        "bigram_coverage", "no_content_match", "content_missing_fraction",
        "context_negation", "question_negation", "negation_mismatch", "unknown_information",
        "has_number", "has_year_evidence", "has_count_evidence", "has_location_cue", "has_person_role",
        "bounded_context_size",
    )

    def __init__(self, max_features=35000, min_df=2, interactions=True):
        self.max_features = max_features
        self.min_df = min_df
        self.interactions = interactions

    def _texts(self, frame):
        validate_model_inputs(frame)
        return [normalize(t) for t in frame.question], [normalize(t) for t in frame.context]

    def fit(self, X, y=None):
        questions, contexts = self._texts(X)
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features, min_df=self.min_df, ngram_range=(1, 2),
            sublinear_tf=True, lowercase=False, token_pattern=r"(?u)\b\w+\b", dtype=np.float64)
        self.vectorizer_.fit(chain(questions, contexts))
        self.n_training_pairs_ = len(X)
        self.schema_version_ = 2
        self.question_types_ = TYPES
        return self

    def transform(self, X):
        check_is_fitted(self, "vectorizer_")
        questions, contexts = self._texts(X)
        version = getattr(self, "schema_version_", 1)
        types = getattr(self, "question_types_", tuple(t for t in TYPES if t[0] != "what"))
        q = sparse.csr_matrix(self.vectorizer_.transform(questions))
        c = sparse.csr_matrix(self.vectorizer_.transform(contexts))
        presence = c.copy()
        presence.data[:] = 1
        match = q.multiply(presence).tocsr()
        missing = q - match
        blocks = [q, c]
        if self.interactions:
            blocks.extend([match, missing, q.multiply(c)])
        pair_cosines = np.asarray(q.multiply(c).sum(axis=1)).ravel()
        q_sums = np.asarray(q.sum(axis=1)).ravel()
        matched_sums = np.asarray(match.sum(axis=1)).ravel()
        sentence_ranges, all_sentences, cached_tokens = {}, [], {}
        for context in dict.fromkeys(contexts):
            sentences = [s.strip() for s in re.split(r"[.!?\n]+", context) if s.strip()] or [context]
            start = len(all_sentences)
            all_sentences.extend(sentences)
            sentence_ranges[context] = (start, len(all_sentences))
            cached_tokens[context] = (set(TOKEN.findall(context)), content_tokens(context),
                                      [content_tokens(s) for s in sentences])
        sentence_matrix = self.vectorizer_.transform(all_sentences)
        stats = []
        for i, (question, context) in enumerate(zip(questions, contexts)):
            qt = TOKEN.findall(question)
            qs, content = set(qt), content_tokens(question)
            cs, cc, sentence_tokens = cached_tokens[context]
            coverage = len(content & cc) / max(1, len(content))
            start, end = sentence_ranges[context]
            similarities = sentence_matrix[start:end] @ q[i].T
            best_cosine = float(similarities.data.max()) if similarities.nnz else 0.
            best_content = max(len(content & s) / max(1, len(content)) for s in sentence_tokens)
            qb = set(zip(qt, qt[1:]))
            ct = TOKEN.findall(context)
            cb = set(zip(ct, ct[1:]))
            neg_q, neg_c = bool(NEGATION.search(question)), bool(NEGATION.search(context))
            has_number = bool(re.search(r"\b\d+\b", context))
            has_year = bool(re.search(r"\b(năm|ngày|tháng)\s+\d+", context))
            has_count = bool(re.search(r"\b\d+\s+(nhân viên|thành viên|học sinh|dân tộc|người|chi nhánh|cuốn|đội|lớp)", context))
            unknown = bool(UNKNOWN.search(context))
            # Condition matching signals on domain without an unbounded Q/C ratio.
            # Short and long examples both contain both labels in the fit data.
            shortness = 40. / (40. + len(ct))
            basic = [
                len(qs & cs) / max(1, len(qs)), coverage,
                len(qs & cs) / max(1, len(qs | cs)), matched_sums[i] / max(1e-12, q_sums[i]),
                pair_cosines[i], best_cosine, best_content, len(qb & cb) / max(1, len(qb)),
                float(not (content & cc)), 1 - coverage,
                float(neg_c), float(neg_q), float(neg_q != neg_c), float(unknown),
                float(has_number), float(has_year), float(has_count),
                float(bool(re.search(r"\b(ở|tại|nằm|đặt)\b", context))),
                float(bool(re.search(r"\b(hiệu trưởng|giám đốc|trưởng nhóm|đội trưởng|phụ trách)\b", context))),
                shortness,
            ]
            if version == 1:
                basic = basic[:-1]
            question_type = qtype(question, types)
            type_flags = [float(question_type == j) for j in range(len(types) + 1)]
            # Learn which evidence/coverage signals matter for each question type.
            conditioned = [flag * value for flag in type_flags for value in basic]
            row = basic + type_flags + conditioned
            if version >= 2:
                localized = [shortness * value for value in basic]
                row += localized + [flag * value for flag in type_flags for value in localized]
            stats.append(row)
        numeric = np.clip(np.asarray(stats, dtype=np.float64), 0, 1)
        if not np.isfinite(numeric).all():
            raise ValueError("Evidence features contain NaN/Inf.")
        blocks.append(sparse.csr_matrix(numeric))
        return sparse.csr_matrix(sparse.hstack(blocks, format="csr"))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vectorizer_")
        words = self.vectorizer_.get_feature_names_out()
        prefixes = ["question", "context"]
        if self.interactions:
            prefixes += ["matched_question", "missing_question", "pair_product"]
        version = getattr(self, "schema_version_", 1)
        type_patterns = getattr(self, "question_types_", tuple(t for t in TYPES if t[0] != "what"))
        types = [name for name, _ in type_patterns] + ["other"]
        stat_names = self.STAT_NAMES if version >= 2 else self.STAT_NAMES[:-1]
        names = (
            [f"{prefix}__{word}" for prefix in prefixes for word in words]
            + [f"evidence__{s}" for s in stat_names]
            + [f"type__{t}" for t in types]
            + [f"type__{t}__{s}" for t in types for s in stat_names])
        if version >= 2:
            names += ([f"short_evidence__{s}" for s in stat_names]
                      + [f"short_type__{t}__{s}" for t in types for s in stat_names])
        return np.asarray(names, dtype=object)


def build_evidence_pipeline(C=1., class_weight=None, interactions=True):
    return Pipeline([
        ("features", EvidenceVectorizer(interactions=interactions)),
        ("classifier", LogisticRegression(C=C, class_weight=class_weight, solver="liblinear",
                                           max_iter=5000, random_state=42)),
    ])
