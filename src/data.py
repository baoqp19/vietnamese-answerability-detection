"""Đọc và xác thực dữ liệu UIT-ViQuAD 2.0."""

from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATASET_PATHS, TARGET_COLUMN, TEXT_COLUMNS

REQUIRED_COLUMNS = (*TEXT_COLUMNS, TARGET_COLUMN)


def validate_frame(frame: pd.DataFrame, source: str = "dataset") -> None:
    """Kiểm tra schema và giá trị không rỗng, giữ nguyên các giá trị thiếu."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{source}: thiếu cột bắt buộc: {', '.join(missing)}.")
    for column in TEXT_COLUMNS:
        values = frame[column].dropna()
        invalid = ~values.map(lambda value: isinstance(value, str))
        if invalid.any():
            raise ValueError(
                f"{source}: cột {column} có {int(invalid.sum())} giá trị không phải chuỗi."
            )
    labels = frame[TARGET_COLUMN].dropna()
    valid = labels.map(
        lambda value: isinstance(value, (Real, np.bool_)) and value in (0, 1)
    )
    if not valid.all():
        raise ValueError(
            f"{source}: {TARGET_COLUMN} chỉ chấp nhận boolean hoặc số 0/1; "
            f"có {int((~valid).sum())} giá trị không hợp lệ."
        )


def load_split(path: str | Path) -> pd.DataFrame:
    """Đọc một file Parquet; không làm sạch hoặc thay đổi nhãn."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")
    frame = pd.read_parquet(path, engine="pyarrow")
    validate_frame(frame, source=path.name)
    return frame


def load_datasets(
    paths: Mapping[str, str | Path] | None = None,
) -> dict[str, pd.DataFrame]:
    """Đọc riêng từng split theo cấu hình, không gộp hoặc chia lại dữ liệu."""
    selected = DATASET_PATHS if paths is None else paths
    if not selected:
        raise ValueError("Cấu hình đường dẫn dữ liệu đang rỗng.")
    return {split: load_split(path) for split, path in selected.items()}
