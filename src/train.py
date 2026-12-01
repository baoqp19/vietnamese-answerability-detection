"""Huấn luyện baseline Logistic Regression trên đặc trưng TF-IDF sparse."""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from src.config import BaselineConfig, TARGET_COLUMN, TEXT_COLUMNS
from src.data import extract_labels, validate_binary_labels
from src.features import build_feature_pipeline, validate_model_inputs


def build_classifier(config):
    if config.estimator == "nb":
        return MultinomialNB(alpha=config.alpha)
    if config.estimator == "svm":
        return LinearSVC(C=config.C, class_weight=config.class_weight, dual="auto",
                         max_iter=config.max_iter, tol=config.tol, random_state=config.random_state)
    return LogisticRegression(C=config.C, class_weight=config.class_weight, solver=config.solver,
                              max_iter=config.max_iter, tol=config.tol, random_state=config.random_state)


def build_experiment_pipeline(config):
    from src.experiment_features import build_experiment_features
    return Pipeline([("features", build_experiment_features(config)),
                     ("classifier", build_classifier(config))])


def class_one_scores(estimator, X):
    """Xác suất lớp 1 hoặc margin SVM; hai thang đo không được trộn."""
    if callable(getattr(estimator, "predict_proba", None)):
        column = list(estimator.classes_).index(1)
        return estimator.predict_proba(X)[:, column], "probability"
    return np.asarray(estimator.decision_function(X)).ravel(), "decision_score"


class ThresholdClassifier(ClassifierMixin, BaseEstimator):
    """Lưu cùng ngưỡng đã chọn trên validation để suy luận nhất quán."""

    def __init__(self, estimator, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    @classmethod
    def from_fitted(cls, estimator, threshold):
        check_is_fitted(estimator)
        result = cls(estimator, float(threshold))
        result.estimator_ = estimator
        result.classes_ = estimator.classes_
        return result

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        scores, _ = class_one_scores(self.estimator_, X)
        return (scores >= self.threshold).astype(np.int64)

    def _supports(self, method):
        return callable(getattr(getattr(self, "estimator_", self.estimator), method, None))

    @available_if(lambda self: self._supports("predict_proba"))
    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    @available_if(lambda self: self._supports("decision_function"))
    def decision_function(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.decision_function(X)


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
            raise RuntimeError("Mô hình chưa hội tụ; tăng max_iter và chạy lại.") from error
    return pipeline
