"""Phân tích mô tả dự đoán đã lưu; không huấn luyện hoặc chọn lại mô hình."""

import re
import unicodedata

import numpy as np
import pandas as pd

from src.data import extract_labels, validate_binary_labels
from src.evaluate import evaluate_predictions


def validate_prediction_rows(rows, frame):
    required = {"source_row", "question", "context", "y_true", "y_pred"}
    if not required.issubset(rows):
        raise ValueError("Bảng dự đoán thiếu cột truy vết hoặc nhãn.")
    if not pd.api.types.is_integer_dtype(rows.source_row):
        raise ValueError("source_row phải là số nguyên.")
    if not np.array_equal(rows.source_row.to_numpy(), np.arange(len(frame))):
        raise ValueError("Dự đoán phải phủ toàn bộ validation theo thứ tự nguồn.")
    for column in ("question", "context"):
        if rows[column].tolist() != frame[column].tolist():
            raise ValueError(f"Dự đoán không khớp văn bản {column}.")
    if not np.array_equal(validate_binary_labels(rows.y_true), extract_labels(frame)):
        raise ValueError("Nhãn thật đã lưu không khớp validation.")
    validate_binary_labels(rows.y_pred, "y_pred")


def question_type(text):
    """Nhóm theo dấu hiệu từ vựng, ưu tiên quy tắc đầu tiên; không phải nhãn ngữ nghĩa."""
    text = unicodedata.normalize("NFC", text).casefold()
    for name, pattern in (
        ("reason", r"\b(vì sao|tại sao)\b"),
        ("time", r"\b(khi nào|bao giờ|năm nào|năm bao nhiêu|tháng nào|ngày nào)\b"),
        ("quantity", r"\b(bao nhiêu|mấy)\b"),
        ("location", r"\b(ở đâu|nơi nào|địa điểm nào)\b"),
        ("person", r"\b(ai)\b"),
        ("manner", r"\b(như thế nào|bằng cách nào|thế nào)\b"),
        ("what_or_which", r"\b(gì|nào)\b"),
    ):
        if re.search(pattern, text):
            return name
    return "other"


def prediction_slices(rows):
    """Các khoảng cố định dùng cho mô tả; không dùng chúng để tune ngưỡng."""
    working = rows.copy()
    working["context_characters"] = working.context.str.len()
    working["context_length_group"] = pd.cut(
        working.context_characters, [-1, 500, 1000, np.inf],
        labels=["0-500", "501-1000", "1001+"], right=True)
    working["question_type"] = working.question.map(question_type)
    records = []
    score_names = ("n_samples", "accuracy", "precision_class_1", "recall_class_1",
                   "f1_class_1", "macro_f1", "tn", "fp", "fn", "tp")
    for dimension in ("context_length_group", "question_type"):
        for name, group in working.groupby(dimension, observed=True, sort=True):
            metrics = evaluate_predictions(group.y_true, group.y_pred)
            records.append({"dimension": dimension, "group": str(name),
                            "label_0": int(group.y_true.eq(0).sum()),
                            "label_1": int(group.y_true.eq(1).sum()),
                            **{key: metrics[key] for key in score_names}})
    return pd.DataFrame(records)
