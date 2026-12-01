"""Đánh giá nhị phân với lớp 1 = không đủ bằng chứng trả lời."""

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_recall_fscore_support,
)

from src.config import LABEL_NAMES
from src.data import validate_binary_labels


def evaluate_predictions(y_true, y_pred) -> dict:
    """Giữ thứ tự [0,1] kể cả khi một lớp không xuất hiện; zero_division=0."""
    y_true = validate_binary_labels(y_true, "y_true")
    y_pred = validate_binary_labels(y_pred, "y_pred")
    if len(y_true) != len(y_pred):
        raise ValueError("Số nhãn thật và dự đoán không khớp.")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "n_samples": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_class_1": float(precision), "recall_class_1": float(recall),
        "f1_class_1": float(f1),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0)),
        "confusion_matrix": matrix.tolist(), "confusion_matrix_labels": [0, 1],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=list(LABEL_NAMES.values()),
            output_dict=True, zero_division=0,
        ),
    }
