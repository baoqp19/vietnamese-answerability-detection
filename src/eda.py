"""Thống kê mô tả và trực quan hóa chất lượng dữ liệu."""

from collections.abc import Mapping
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import LABEL_NAMES, TARGET_COLUMN, TEXT_COLUMNS
from src.data import validate_frame


def _valid_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    for column in TEXT_COLUMNS:
        mask &= frame[column].notna() & frame[column].astype("string").str.strip().ne("")
    return frame.loc[mask]


def summarize_split(frame: pd.DataFrame) -> dict[str, int | float]:
    """Đếm thiếu, rỗng và trùng lặp; số dòng trùng gồm mọi dòng trong nhóm."""
    validate_frame(frame)
    pairs = _valid_pairs(frame)
    labels = frame[TARGET_COLUMN]
    conflicts = pairs.groupby(list(TEXT_COLUMNS))[TARGET_COLUMN].nunique()
    summary = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "answerable": int(labels.eq(0).sum()),
        "unanswerable": int(labels.eq(1).sum()),
        "missing_label": int(labels.isna().sum()),
        "unanswerable_pct": float(labels.eq(1).fillna(False).sum() / len(frame) * 100)
        if len(frame) else np.nan,
        "unique_contexts": int(
            frame.loc[frame["context"].astype("string").str.strip().ne("").fillna(False), "context"].nunique()
        ),
        "duplicate_pair_rows": int(pairs.duplicated(list(TEXT_COLUMNS), keep=False).sum()),
        "redundant_pair_rows": int(pairs.duplicated(list(TEXT_COLUMNS)).sum()),
        "conflicting_pairs": int(conflicts.gt(1).sum()),
    }
    for column in TEXT_COLUMNS:
        summary[f"missing_{column}"] = int(frame[column].isna().sum())
        summary[f"blank_{column}"] = int(frame[column].astype("string").str.strip().eq("").sum())
    if "id" in frame:
        ids = frame["id"].dropna()
        summary["missing_id"] = int(frame["id"].isna().sum())
        summary["duplicate_id_rows"] = int(ids.duplicated(keep=False).sum())
        summary["redundant_id_rows"] = int(ids.duplicated().sum())
    return summary


def column_quality(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Thống kê giá trị thiếu và văn bản rỗng."""
    rows = []
    for column in frame.columns:
        missing = int(frame[column].isna().sum())
        rows.append({
            "split": split, "column": column, "dtype": str(frame[column].dtype),
            "missing_count": missing,
            "missing_pct": missing / len(frame) * 100 if len(frame) else np.nan,
            "blank_count": int(frame[column].astype("string").str.strip().eq("").sum())
            if column in TEXT_COLUMNS else None,
        })
    return pd.DataFrame(rows)


def label_distribution(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Tính tỷ lệ trên tổng số hàng, kể cả hàng thiếu nhãn."""
    return pd.DataFrame([
        {
            "split": split, "label": label, "class_name": name,
            "count": int(frame[TARGET_COLUMN].eq(label).sum()),
            "percentage": int(frame[TARGET_COLUMN].eq(label).sum()) / len(frame) * 100
            if len(frame) else np.nan,
        }
        for label, name in LABEL_NAMES.items()
    ])


def text_lengths(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Đếm ký tự và đơn vị cách trắng, không thực hiện tách từ tiếng Việt."""
    rows = pd.DataFrame({"split": split, "label": frame[TARGET_COLUMN]}, index=frame.index)
    for column in TEXT_COLUMNS:
        text = frame[column].astype("string")
        rows[f"{column}_characters"] = text.str.len().astype("Float64")
        rows[f"{column}_whitespace_units"] = text.str.split().str.len().astype("Float64")
    return rows


def length_statistics(lengths: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp độ dài theo split và đơn vị đo."""
    columns = [column for column in lengths if column not in ("split", "label")]
    records = []
    for split, group in lengths.groupby("split", sort=False):
        for column in columns:
            stats = group[column].dropna().astype(float).describe(
                percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]
            )
            records.append({"split": split, "measure": column, **stats.to_dict()})
    return pd.DataFrame(records)


def split_overlap(datasets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Đếm phần giao trên giá trị gốc, loại giá trị thiếu và văn bản rỗng."""
    records = []
    for (left_name, left), (right_name, right) in combinations(datasets.items(), 2):
        for field in ("context", "question_context", "id", "uit_id"):
            sets = []
            for frame in (left, right):
                if field == "question_context":
                    values = set(
                        _valid_pairs(frame)[list(TEXT_COLUMNS)].itertuples(index=False, name=None)
                    )
                elif field in frame:
                    values = {
                        value for value in frame[field].dropna()
                        if not isinstance(value, str) or value.strip()
                    }
                else:
                    values = None
                sets.append(values)
            available = all(values is not None for values in sets)
            records.append({
                "left_split": left_name, "right_split": right_name, "field": field,
                "left_unique": len(sets[0]) if sets[0] is not None else None,
                "right_unique": len(sets[1]) if sets[1] is not None else None,
                "shared_unique": len(sets[0] & sets[1]) if available else None,
            })
    return pd.DataFrame(records, columns=[
        "left_split", "right_split", "field", "left_unique", "right_unique", "shared_unique",
    ])


def sample_examples(frame: pd.DataFrame, per_label: int = 2) -> pd.DataFrame:
    """Chọn ví dụ theo thứ tự gốc, rút gọn văn bản khi hiển thị."""
    if per_label < 0:
        raise ValueError("Số ví dụ mỗi nhãn phải không âm.")
    columns = [column for column in ("id", "question", "context", TARGET_COLUMN) if column in frame]
    result = pd.concat([
        frame.loc[frame[TARGET_COLUMN].eq(label), columns].head(per_label)
        for label in LABEL_NAMES
    ]).copy()
    for column, width in (("question", 160), ("context", 240)):
        result[column] = result[column].map(
            lambda value: value[:width] + ("…" if len(value) > width else "")
            if isinstance(value, str) else value
        )
    return result


def annotation_audit(frame: pd.DataFrame, split: str) -> dict[str, int | str | bool]:
    """Đối chiếu nhãn ghi trong file với mức độ hiện diện của chú thích đáp án."""
    labels = frame.get(TARGET_COLUMN, pd.Series(pd.NA, index=frame.index, dtype="Int64"))
    result = {
        "split": split,
        "observed_label_classes": int(labels.nunique()),
        "missing_labels": int(labels.isna().sum()),
    }
    for column in ("answers", "plausible_answers"):
        if column not in frame:
            result[f"{column}_missing"] = len(frame)
            continue
        values = frame[column]
        def count_text(value):
            texts = value.get("text") if isinstance(value, dict) else None
            if not isinstance(texts, (list, tuple, np.ndarray)):
                return 0
            return sum(isinstance(text, str) and bool(text.strip()) for text in texts)

        counts = values.map(count_text)
        result[f"{column}_missing"] = int(values.isna().sum())
        result[f"{column}_with_text"] = int(counts.gt(0).sum())
        if column == "answers":
            result["label0_without_answer_text"] = int(
                (labels.eq(0) & counts.eq(0)).sum()
            )
            result["label1_with_answer_text"] = int(
                (labels.eq(1) & counts.gt(0)).sum()
            )
    result["requires_annotation_review"] = bool(
        result["observed_label_classes"] < 2
        or result["missing_labels"] > 0
        or result.get("label0_without_answer_text", 0) > 0
        or result.get("label1_with_answer_text", 0) > 0
        or "answers" not in frame
    )
    return result


def build_tables(datasets: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Tạo các bảng EDA độc lập với việc lưu file."""
    if not datasets:
        raise ValueError("Không có split để phân tích.")
    for split, frame in datasets.items():
        validate_frame(frame, source=split)
    lengths = pd.concat(
        [text_lengths(frame, split) for split, frame in datasets.items()], ignore_index=True
    )
    return {
        "split_summary": pd.DataFrame([
            {"split": split, **summarize_split(frame)} for split, frame in datasets.items()
        ]),
        "column_quality": pd.concat([
            column_quality(frame, split) for split, frame in datasets.items()
        ], ignore_index=True),
        "label_distribution": pd.concat([
            label_distribution(frame, split) for split, frame in datasets.items()
        ], ignore_index=True),
        "text_length_statistics": length_statistics(lengths),
        "split_overlap": split_overlap(datasets),
        "annotation_audit": pd.DataFrame([
            annotation_audit(frame, split) for split, frame in datasets.items()
        ]),
        "text_lengths": lengths,
    }


def plot_eda(tables: Mapping[str, pd.DataFrame], output_dir: Path) -> list[Path]:
    """Lưu phân bố nhãn và độ dài văn bản."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    labels = tables["label_distribution"]
    lengths = tables["text_lengths"].copy()
    measures = [column for column in lengths if column not in ("split", "label")]
    for column in measures:
        lengths[column] = lengths[column].astype(float)
    lengths["class_name"] = lengths["label"].astype("Int64").map(LABEL_NAMES)
    review_splits = tables["annotation_audit"].loc[
        tables["annotation_audit"]["requires_annotation_review"], "split"
    ].tolist()
    verified_lengths = lengths.loc[~lengths["split"].isin(review_splits)]
    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, measure, title in zip(
        axes, ("count", "percentage"), ("Label counts", "Label proportions (%)")
    ):
        sns.barplot(data=labels, x="split", y=measure, hue="class_name", ax=axis)
        axis.set_title(title)
        axis.set_xlabel("Split")
        axis.set_ylabel(measure)
    fig.suptitle("Recorded labels; annotation availability must be verified")
    fig.tight_layout()
    path = output_dir / "label_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    for filename, by_label in (
        ("text_length_distribution.png", False), ("text_length_by_label.png", True)
    ):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for axis, measure in zip(axes.flat, measures):
            if by_label:
                if verified_lengths[measure].notna().any():
                    sns.boxplot(
                        data=verified_lengths, x="split", y=measure, hue="class_name",
                        showfliers=False, ax=axis,
                    )
                else:
                    axis.text(0.5, 0.5, "No split with complete annotations", ha="center")
                axis.set_ylabel(measure)
            else:
                sns.histplot(
                    data=lengths, x=measure, hue="split", stat="density",
                    common_norm=False, element="step", fill=False, bins=60, ax=axis,
                )
            axis.set_title(measure.replace("_", " ").capitalize())
        if by_label:
            fig.suptitle("Length by class; annotation-review splits excluded; outliers hidden")
        fig.tight_layout()
        path = output_dir / filename
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths
