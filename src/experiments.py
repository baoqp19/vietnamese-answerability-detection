"""Kế hoạch thực nghiệm và chọn ngưỡng: không truy cập tập test."""

from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.data import validate_binary_labels
from src.evaluate import evaluate_predictions


def experiment_plan():
    base = ExperimentConfig(max_iter=5000)
    # Mỗi dòng ghi mốc đối chiếu và đúng yếu tố được thay đổi.
    specs = [
        ("baseline_logreg", None, "reference", base),
        ("baseline_nb", "baseline_logreg", "estimator", replace(base, estimator="nb")),
        ("baseline_svm", "baseline_logreg", "estimator", replace(base, estimator="svm")),
        ("raw_logreg", "baseline_logreg", "preprocessing", replace(base, preprocessing="raw")),
        ("lowercase_logreg", "baseline_logreg", "preprocessing", replace(base, preprocessing="lowercase")),
        ("segmented_logreg", "baseline_logreg", "preprocessing", replace(base, preprocessing="segmented")),
        ("segmented_lowercase_logreg", "segmented_logreg", "lowercase", replace(base, preprocessing="segmented_lowercase")),
        ("bow_logreg", "baseline_logreg", "representation", replace(base, representation="bow")),
        ("bigram_logreg", "baseline_logreg", "ngram_range", replace(base, ngram_range=(1, 2))),
        ("char_logreg", "baseline_logreg", "analyzer_and_ngram_range", replace(base, analyzer="char", ngram_range=(3, 5))),
        ("relation_logreg", "baseline_logreg", "relational", replace(base, relational=True)),
        ("question_only", "baseline_logreg", "input_fields", replace(base, input_fields=("question",))),
        ("context_only", "baseline_logreg", "input_fields", replace(base, input_fields=("context",))),
        ("balanced_logreg", "baseline_logreg", "class_weight", replace(base, class_weight="balanced")),
        ("logreg_c01", "baseline_logreg", "C", replace(base, C=0.1)),
        ("logreg_c10", "baseline_logreg", "C", replace(base, C=10.0)),
        ("nb_alpha01", "baseline_nb", "alpha", replace(base, estimator="nb", alpha=0.1)),
        ("nb_alpha10", "baseline_nb", "alpha", replace(base, estimator="nb", alpha=10.0)),
        ("svm_c01", "baseline_svm", "C", replace(base, estimator="svm", C=0.1)),
        ("svm_c10", "baseline_svm", "C", replace(base, estimator="svm", C=10.0)),
        ("relation_balanced_logreg", "relation_logreg", "class_weight", replace(base, relational=True, class_weight="balanced")),
    ]
    return specs


def feature_key(config):
    return (config.preprocessing, config.representation, config.analyzer, config.ngram_range,
            config.max_features, config.min_df, config.max_df, config.sublinear_tf,
            config.input_fields, config.relational)


def select_threshold(labels, scores, score_kind):
    """Grid cố định; Macro-F1 → F1 lớp 1 → recall → gần ngưỡng gốc.

    Đây là lựa chọn trên validation; điểm tối ưu không phải đánh giá độc lập.
    """
    labels = validate_binary_labels(labels)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Điểm dự đoán phải hữu hạn và khớp số nhãn.")
    if score_kind == "probability":
        if ((scores < 0) | (scores > 1)).any():
            raise ValueError("Xác suất phải nằm trong [0,1].")
        default, grid = 0.5, np.linspace(0.05, 0.95, 37)
    elif score_kind == "decision_score":
        default, grid = 0.0, np.linspace(-1.5, 1.5, 61)
    else:
        raise ValueError("Loại điểm không hợp lệ.")
    rows = []
    for threshold in sorted(set([default, *grid])):
        metrics = evaluate_predictions(labels, (scores >= threshold).astype(int))
        rows.append({"threshold": float(threshold), **{key: metrics[key] for key in
                     ("accuracy", "precision_class_1", "recall_class_1", "f1_class_1", "macro_f1")},
                     "distance_to_default": abs(float(threshold) - default)})
    table = pd.DataFrame(rows)
    best = table.sort_values(["macro_f1", "f1_class_1", "recall_class_1", "distance_to_default", "threshold"],
                             ascending=[False, False, False, True, True], kind="stable").iloc[0]
    return float(best.threshold), table
