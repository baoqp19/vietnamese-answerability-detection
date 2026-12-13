"""Đọc và xác thực dữ liệu UIT-ViQuAD 2.0."""

from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd


from src.config import DATASET_PATHS, TARGET_COLUMN, TEXT_COLUMNS

REQUIRED_COLUMNS = (*TEXT_COLUMNS, TARGET_COLUMN)


def validate_frame(frame: pd.DataFrame, source: str = "dataset", require_labels: bool = True) -> None:
    """Kiểm tra schema và giá trị không rỗng, giữ nguyên các giá trị thiếu."""
    if not frame.columns.is_unique:
        raise ValueError(f"{source}: tên cột phải duy nhất.")
    required = REQUIRED_COLUMNS if require_labels else TEXT_COLUMNS
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{source}: thiếu cột bắt buộc: {', '.join(missing)}.")
    for column in TEXT_COLUMNS:
        values = frame[column].dropna()
        invalid = ~values.map(lambda value: isinstance(value, str))
        if invalid.any():
            raise ValueError(
                f"{source}: cột {column} có {int(invalid.sum())} giá trị không phải chuỗi."
            )
    if TARGET_COLUMN not in frame:
        return
    labels = frame[TARGET_COLUMN].dropna()
    valid = labels.map(
        lambda value: isinstance(value, (Real, np.bool_)) and value in (0, 1)
    )
    if not valid.all():
        raise ValueError(
            f"{source}: {TARGET_COLUMN} chỉ chấp nhận boolean hoặc số 0/1; "
            f"có {int((~valid).sum())} giá trị không hợp lệ."
        )



def load_split(path: str | Path, require_labels: bool = True) -> pd.DataFrame:
    """Đọc một file Parquet; không làm sạch hoặc thay đổi nhãn."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")
    frame = pd.read_parquet(path, engine="pyarrow")
    validate_frame(frame, source=path.name, require_labels=require_labels)
    return frame


def load_datasets(
    paths: Mapping[str, str | Path] | None = None,
) -> dict[str, pd.DataFrame]:
    """Đọc riêng từng split theo cấu hình, không gộp hoặc chia lại dữ liệu."""
    selected = DATASET_PATHS if paths is None else paths
    if not selected:
        raise ValueError("Cấu hình đường dẫn dữ liệu đang rỗng.")
    return {split: load_split(path) for split, path in selected.items()}


def validate_binary_labels(values, name: str = "labels") -> np.ndarray:
    """Nhãn 1 chiều, không thiếu, chỉ boolean/số 0/1; không ép chuỗi thành nhãn."""
    array = np.asarray(values)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{name} phải là vector một chiều không rỗng.")
    if not all(isinstance(value, (Real, np.bool_)) and value in (0, 1) for value in array):
        raise ValueError(f"{name} chỉ chấp nhận boolean hoặc số 0/1, không có nhãn thiếu.")
    return array.astype(np.int64)


def extract_labels(frame: pd.DataFrame) -> np.ndarray:
    """Lấy nhãn chuẩn và đối chiếu label với is_impossible nếu có cả hai."""
    validate_frame(frame)
    labels = validate_binary_labels(frame[TARGET_COLUMN], TARGET_COLUMN)
    if "label" in frame:
        recorded = validate_binary_labels(frame["label"], "label")
        if not np.array_equal(labels, recorded):
            raise ValueError("Cột label không khớp is_impossible.")
    return labels
