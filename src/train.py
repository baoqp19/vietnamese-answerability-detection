"""Huấn luyện baseline Logistic Regression trên đặc trưng TF-IDF sparse."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import BaselineConfig, TARGET_COLUMN, TEXT_COLUMNS
from src.data import extract_labels, validate_binary_labels
from src.features import build_feature_pipeline, validate_model_inputs


def build_baseline_pipeline(config: BaselineConfig | None = None) -> Pipeline:
    config = BaselineConfig() if config is None else config
    features = build_feature_pipeline(config)
    # Mặc định regularization L2; không truyền penalty đã deprecated ở sklearn 1.9.
    classifier = LogisticRegression(
        C=config.C, class_weight=config.class_weight, solver=config.solver,
        max_iter=config.max_iter, tol=config.tol, random_state=config.random_state,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def train_model(pipeline: Pipeline, train_frame, labels=None) -> Pipeline:
    """Fit toàn pipeline một lần trên train; chưa hội tụ thì dừng rõ ràng."""
    validate_model_inputs(train_frame)
    if labels is None:
        labels = extract_labels(train_frame)
    else:
        labels = validate_binary_labels(labels)
        if TARGET_COLUMN in train_frame and not np.array_equal(labels, extract_labels(train_frame)):
            raise ValueError("Nhãn huấn luyện không khớp nhãn trong DataFrame.")
    if len(labels) != len(train_frame):
        raise ValueError("Số nhãn không khớp số hàng train.")
    if len(np.unique(labels)) != 2:
        raise ValueError("Train phải chứa đủ hai lớp 0 và 1.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            pipeline.fit(train_frame.loc[:, list(TEXT_COLUMNS)], labels)
        except ConvergenceWarning as error:
            raise RuntimeError("Logistic Regression chưa hội tụ; tăng max_iter và chạy lại.") from error
    return pipeline
