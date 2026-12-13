"""TF-IDF cho cặp câu hỏi/ngữ cảnh với một từ vựng và IDF dùng chung."""

from itertools import chain

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import BaselineConfig, TEXT_COLUMNS
from src.preprocessing import (
    PREPROCESSING_PRESETS, VietnameseTextPreprocessor, _validate_text_frame,
)


def validate_model_inputs(frame: pd.DataFrame) -> None:
    """Từ chối thiếu/rỗng; không tự bỏ hàng hoặc chuyển thiếu thành chuỗi."""
    _validate_text_frame(frame)
    if frame.empty:
        raise ValueError("Đầu vào mô hình không được rỗng.")
    for column in TEXT_COLUMNS:
        if frame[column].isna().any():
            raise ValueError(f"Cột {column} chứa văn bản thiếu.")
        if frame[column].str.strip().eq("").any():
            raise ValueError(f"Cột {column} chứa văn bản rỗng.")



class PairTfidfVectorizer(TransformerMixin, BaseEstimator):
    """Fit trên 2N văn bản train, trả CSR [TFIDF(question), TFIDF(context)].

    Chỉ đọc hai cột TEXT_COLUMNS; metadata/nhãn không đi vào từ vựng.
    Lowercase do bước tiền xử lý quyết định, không lặp trong vectorizer.
    """


    def __init__(
        self, max_features=50_000, min_df=2, max_df=1.0,
        ngram_range=(1, 1), sublinear_tf=True,
    ):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf

    def fit(self, X: pd.DataFrame, y=None):
        validate_model_inputs(X)
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features, min_df=self.min_df, max_df=self.max_df,
            ngram_range=self.ngram_range, sublinear_tf=self.sublinear_tf,
            lowercase=False, strip_accents=None, stop_words=None,
            token_pattern=r"(?u)\b\w+\b", dtype=np.float64, norm="l2",
            use_idf=True, smooth_idf=True,
        )
        # Hai văn bản riêng mỗi mẫu, không nối chuỗi tạo n-gram qua ranh giới Q/C.
        self.vectorizer_.fit(chain(X["question"], X["context"]))
        self.n_features_in_ = len(TEXT_COLUMNS)
        self.feature_names_in_ = np.asarray(TEXT_COLUMNS, dtype=object)
        self.n_training_pairs_ = len(X)
        self.n_fit_documents_ = 2 * len(X)
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        check_is_fitted(self, "vectorizer_")
        validate_model_inputs(X)
        blocks = [self.vectorizer_.transform(X[column]) for column in TEXT_COLUMNS]
        matrix = sparse.csr_matrix(sparse.hstack(blocks, format="csr"))
        if not np.isfinite(matrix.data).all():
            raise ValueError("TF-IDF chứa NaN/Inf.")
        return matrix

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "vectorizer_")
        if input_features is not None and list(input_features) != list(TEXT_COLUMNS):
            raise ValueError("input_features phải theo thứ tự question, context.")
        vocabulary = self.vectorizer_.get_feature_names_out()
        return np.asarray([
            f"{column}__{term}" for column in TEXT_COLUMNS for term in vocabulary
        ], dtype=object)


def build_feature_pipeline(config: BaselineConfig | None = None) -> Pipeline:
    """Pipeline tiền xử lý + TF-IDF; fit chỉ với train, transform validation."""
    config = BaselineConfig() if config is None else config
    if config.preprocessing not in PREPROCESSING_PRESETS:
        raise ValueError(f"Cấu hình tiền xử lý không hợp lệ: {config.preprocessing}")
    return Pipeline([
        ("preprocessing", VietnameseTextPreprocessor(PREPROCESSING_PRESETS[config.preprocessing])),
        ("tfidf", PairTfidfVectorizer(
            max_features=config.max_features, min_df=config.min_df,
            max_df=config.max_df, ngram_range=config.ngram_range,
            sublinear_tf=config.sublinear_tf,
        )),
    ])


def describe_sparse_matrix(matrix) -> dict:
    """Thống kê bộ nhớ/số chiều mà không chuyển ma trận TF-IDF sang dense."""
    if not sparse.issparse(matrix):
        raise TypeError("Đặc trưng phải là ma trận sparse.")
    matrix = sparse.csr_matrix(matrix)
    rows, columns = matrix.shape
    return {
        "shape": [rows, columns], "format": matrix.format, "dtype": str(matrix.dtype),
        "nnz": int(matrix.nnz),
        "density": float(matrix.nnz / (rows * columns)) if rows * columns else 0.0,
        "csr_bytes": int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
        "estimated_dense_bytes": int(rows * columns * matrix.dtype.itemsize),
        "zero_rows": int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
        "all_finite": bool(np.isfinite(matrix.data).all()),
        "nonnegative": bool((matrix.data >= 0).all()),
    }
