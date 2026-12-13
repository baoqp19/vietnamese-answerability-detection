"""Kiểm chứng nhãn test; không suy nhãn từ dự đoán hay trường đáp án thiếu."""

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMN
from src.data import extract_labels, validate_binary_labels, validate_frame
from src.eda import annotation_audit


def audit_test_labels(frame):
    validate_frame(frame, source="test", require_labels=False)
    audit = annotation_audit(frame, "test")
    labels = frame.get(TARGET_COLUMN, pd.Series(pd.NA, index=frame.index, dtype="Int64"))
    audit["label_counts"] = {str(v): int((labels == v).sum()) for v in (0, 1)}
    audit["usable_for_final_evaluation"] = not audit["requires_annotation_review"]
    if audit["usable_for_final_evaluation"]:
        extract_labels(frame)  # Vẫn từ chối cột label mâu thuẫn khi dùng nhãn trong file.
    audit["status"] = "verified_from_annotations" if audit["usable_for_final_evaluation"] else "awaiting_verified_labels"
    return audit


def load_verified_labels(path, frame, provenance):
    """CSV phải phủ đúng mọi vị trí, khớp nguyên văn Q/C và chứa hai lớp.

    Provenance mô tả nguồn gold do người cung cấp chịu trách nhiệm; kiểm tra
    cơ học không tự chứng minh chất lượng chú thích của nguồn bên ngoài.
    """
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("Phải ghi nguồn nhãn đã xác minh bằng --label-source.")
    gold = pd.read_csv(path, keep_default_na=False)
    required = {"source_row", "question", "context", "is_impossible"}
    if not required.issubset(gold.columns):
        raise ValueError(f"CSV nhãn thiếu cột: {', '.join(sorted(required - set(gold.columns)))}")
    if not pd.api.types.is_integer_dtype(gold.source_row) or gold.source_row.duplicated().any():
        raise ValueError("source_row phải là vị trí nguyên duy nhất.")
    gold = gold.sort_values("source_row")
    if not np.array_equal(gold.source_row.to_numpy(), np.arange(len(frame))):
        raise ValueError("CSV nhãn phải phủ đúng mọi hàng test, không thiếu/thừa.")
    for column in ("question", "context"):
        if gold[column].tolist() != frame[column].tolist():
            raise ValueError(f"CSV nhãn không khớp văn bản {column} của test.")
    labels = validate_binary_labels(gold.is_impossible, "gold test labels")
    if np.unique(labels).size != 2:
        raise ValueError("Gold test phải có cả hai lớp để đánh giá phát hiện thiếu bằng chứng.")
    return labels
