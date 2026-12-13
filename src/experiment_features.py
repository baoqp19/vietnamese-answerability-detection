"""Đặc trưng đối chứng và quan hệ Q/C; mọi ma trận văn bản luôn sparse."""

from itertools import chain
import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.utils.validation import check_is_fitted

from src.config import ExperimentConfig
from src.features import validate_model_inputs
from src.preprocessing import PREPROCESSING_PRESETS, VietnameseTextPreprocessor


class PairTextVectorizer(TransformerMixin, BaseEstimator):
    """Một từ vựng train dùng chung; có thể chỉ dùng một phía để đo thiên lệch."""

    def __init__(self, representation="tfidf", analyzer="word", ngram_range=(1, 1),
                 max_features=50000, min_df=2, max_df=1.0, input_fields=("question", "context"),
                 sublinear_tf=True):
        self.representation = representation
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.input_fields = input_fields
        self.sublinear_tf = sublinear_tf

    def fit(self, X, y=None):
        validate_model_inputs(X)
        options = dict(analyzer=self.analyzer, ngram_range=self.ngram_range,
                       max_features=self.max_features, min_df=self.min_df, max_df=self.max_df,
                       lowercase=False, strip_accents=None, dtype=np.float64)
        if self.analyzer == "word":
            options["token_pattern"] = r"(?u)\b\w+\b"
        if self.representation == "tfidf":
            self.vectorizer_ = TfidfVectorizer(sublinear_tf=self.sublinear_tf, **options)
        elif self.representation == "bow":
            self.vectorizer_ = CountVectorizer(**options)
        else:
            raise ValueError("Biểu diễn phải là tfidf hoặc bow.")
        self.vectorizer_.fit(chain.from_iterable(X[field] for field in self.input_fields))
        self.n_training_pairs_ = len(X)
        return self

    def transform(self, X):
        check_is_fitted(self, "vectorizer_")
        validate_model_inputs(X)
        return sparse.csr_matrix(sparse.hstack(
            [self.vectorizer_.transform(X[field]) for field in self.input_fields], format="csr"))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vectorizer_")
        return np.asarray([f"{field}__{term}" for field in self.input_fields
                           for term in self.vectorizer_.get_feature_names_out()], dtype=object)


class RelationFeatures(TransformerMixin, BaseEstimator):
    """Thống kê không âm, cosine toàn context và cosine câu gần nhất.

    Token dùng regex giữ dấu/số/phủ định. Câu được tách gần đúng theo . ! ? và
    xuống dòng; không diễn giải thành bộ tách câu ngôn ngữ học hoàn chỉnh.
    IDF chỉ học từ train; câu validation/test chỉ được transform.
    """

    NAMES = ("log_question_chars", "log_context_chars", "log_question_tokens",
             "log_context_tokens", "length_ratio", "question_coverage", "context_coverage",
             "jaccard", "missing_question_fraction", "pair_cosine", "max_sentence_cosine")

    def __init__(self, max_features=50000, min_df=2, max_df=1.0, sublinear_tf=True):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf

    def fit(self, X, y=None):
        validate_model_inputs(X)
        self.vectorizer_ = TfidfVectorizer(
            lowercase=False, token_pattern=r"(?u)\b\w+\b", sublinear_tf=self.sublinear_tf,
            max_features=self.max_features, min_df=self.min_df, max_df=self.max_df)
        self.vectorizer_.fit(chain(X.question, X.context))
        return self

    def transform(self, X):
        check_is_fitted(self, "vectorizer_")
        validate_model_inputs(X)
        q_matrix = self.vectorizer_.transform(X.question)
        c_matrix = self.vectorizer_.transform(X.context)
        pair_cosines = np.asarray(q_matrix.multiply(c_matrix).sum(axis=1)).ravel()
        # Chỉ giữ cache trong một lượt transform, không lưu văn bản đánh giá vào artifact.
        context_sentences, all_sentences = {}, []
        for context in X.context.unique():
            sentences = [s.strip() for s in re.split(r"[.!?\n]+", context) if s.strip()]
            if not sentences:
                sentences = [context]
            start = len(all_sentences)
            all_sentences.extend(sentences)
            context_sentences[context] = (start, len(all_sentences))
        sentence_matrix = self.vectorizer_.transform(all_sentences)
        rows = []
        for i, (question, context) in enumerate(zip(X.question, X.context)):
            qt, ct = (re.findall(r"(?u)\b\w+\b", text) for text in (question, context))
            qs, cs = set(qt), set(ct)
            common = len(qs & cs)
            start, end = context_sentences[context]
            similarities = sentence_matrix[start:end] @ q_matrix[i].T
            maximum = float(similarities.data.max()) if similarities.nnz else 0.0
            rows.append([
                np.log1p(len(question)), np.log1p(len(context)), np.log1p(len(qt)), np.log1p(len(ct)),
                len(qt) / max(1, len(ct)), common / max(1, len(qs)), common / max(1, len(cs)),
                common / max(1, len(qs | cs)), len(qs - cs) / max(1, len(qs)),
                pair_cosines[i], maximum,
            ])
        matrix = sparse.csr_matrix(np.asarray(rows, dtype=np.float64))
        if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError("Đặc trưng quan hệ phải hữu hạn và không âm.")
        return matrix

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.NAMES, dtype=object)


def build_experiment_features(config: ExperimentConfig) -> Pipeline:
    text = PairTextVectorizer(
        representation=config.representation, analyzer=config.analyzer,
        ngram_range=config.ngram_range, max_features=config.max_features,
        min_df=config.min_df, max_df=config.max_df, input_fields=config.input_fields,
        sublinear_tf=config.sublinear_tf)
    if config.relational:
        # MaxAbsScaler chỉ fit trên train, giữ sparse và không âm cho NB.
        features = FeatureUnion([
            ("text", text),
            ("relation", Pipeline([("stats", RelationFeatures(config.max_features, config.min_df,
                                                              config.max_df, config.sublinear_tf)),
                                    ("scale", MaxAbsScaler())])),
        ])
    else:
        features = text
    return Pipeline([
        ("preprocessing", VietnameseTextPreprocessor(PREPROCESSING_PRESETS[config.preprocessing])),
        ("vectorizer", features),
    ])
