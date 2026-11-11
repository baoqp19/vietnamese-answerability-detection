"""Kiểm tra chất lượng và tạo nhãn phân loại từ dữ liệu gốc."""

import pandas as pd

from src.config import TARGET_COLUMN, TEXT_COLUMNS
from src.data import validate_frame

SPLITS = ("train", "validation", "test")


def clean_split(
    frame: pd.DataFrame, split: str = "train",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lọc đầu vào thiếu/rỗng ở train/validation; giữ toàn bộ hàng test."""
    if split not in SPLITS:
        raise ValueError(f"Split không hợp lệ: {split}")
    validate_frame(frame, source=split)
    reasons = {}
    for column in TEXT_COLUMNS:
        reasons[f"missing_{column}"] = frame[column].isna()
        reasons[f"blank_{column}"] = frame[column].astype("string").str.strip().eq("").fillna(False)
    reasons["missing_label"] = frame[TARGET_COLUMN].isna()

    rejected = pd.Series(False, index=frame.index)
    records = []
    for reason, mask in reasons.items():
        rejected |= mask
        for position in mask.to_numpy().nonzero()[0]:
            row = frame.iloc[position]
            records.append({
                "split": split, "source_row": int(position),
                "id": row.get("id"), "uit_id": row.get("uit_id"),
                "reason": reason,
                "action": "retained" if split == "test" else "removed",
            })
    result = frame.copy() if split == "test" else frame.loc[~rejected].copy()
    label = result[TARGET_COLUMN].astype("Int64")
    if "label" in result and not result["label"].astype("Int64").equals(label):
        raise ValueError(f"{split}: cột label không khớp is_impossible.")
    result["label"] = label
    issues = pd.DataFrame(records, columns=[
        "split", "source_row", "id", "uit_id", "reason", "action",
    ])
    return result, issues
