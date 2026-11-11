"""Làm sạch dữ liệu và xuất Parquet cùng thống kê theo từng split."""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.cleaning import clean_split
from src.config import DATASET_PATHS, PROCESSED_DIR
from src.data import load_datasets
from src.eda import annotation_audit


def run_cleaning(
    paths: dict[str, Path] | None = None,
    output_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Xác thực mọi split trước khi lưu; bảo toàn schema các cột gốc."""
    paths = {split: Path(path).resolve() for split, path in (DATASET_PATHS if paths is None else paths).items()}
    if set(paths) != {"train", "validation", "test"}:
        raise ValueError("Cần đủ ba split train, validation và test.")
    output_dir = Path(output_dir).resolve()
    # Không ghi sản phẩm xử lý vào thư mục chứa dữ liệu nguồn.
    if any(
        output_dir == path.parent or output_dir in path.parents or path.parent in output_dir.parents
        for path in paths.values()
    ):
        raise ValueError("Thư mục output phải tách khỏi thư mục dữ liệu nguồn.")
    datasets = load_datasets(paths)
    results = {split: clean_split(frame, split) for split, frame in datasets.items()}
    hashes = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in paths.items()}
    summaries = []
    for split, (frame, issues) in results.items():
        original = datasets[split]
        summaries.append({
            "split": split, "rows_before": len(original), "rows_after": len(frame),
            "rows_removed": len(original) - len(frame),
            "rows_with_issues": int(issues["source_row"].nunique()),
            "label_0": int(frame["label"].eq(0).sum()),
            "label_1": int(frame["label"].eq(1).sum()),
            "label_missing": int(frame["label"].isna().sum()),
            "annotation_review_required": annotation_audit(original, split)["requires_annotation_review"],
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("pandas", "numpy", "pyarrow")},
        "label_mapping": {"0": "answerable", "1": "unanswerable"},
        "rules": {
            "train_validation": "remove missing/blank question or context and missing label",
            "test": "retain every row and recorded label, including duplicates",
            "text": "preserve original text; no normalization or word segmentation",
            "duplicates": "retain all duplicate rows",
            "invalid_types": "fail validation; no automatic coercion",
        },
        "splits": {},
    }
    for split, (frame, issues) in results.items():
        source_schema = pq.read_schema(paths[split]).remove_metadata()
        if "label" not in source_schema.names:
            source_schema = source_schema.append(pa.field("label", pa.int64()))
        table = pa.Table.from_pandas(frame, schema=source_schema, preserve_index=False)
        destination = output_dir / f"{split}.parquet"
        pq.write_table(table, destination, compression="snappy")
        # So sánh bảng Arrow để kiểm tra cả cấu trúc answers dạng lồng nhau.
        restored = pq.read_table(destination)
        if not restored.equals(table):
            raise RuntimeError(f"{split}: Parquet lưu lại không khớp dữ liệu đã xử lý.")
        manifest["splits"][split] = {
            "source_file": paths[split].name, "source_sha256": hashes[split],
            "output_file": destination.name,
            "output_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "annotation_review_required": bool(summaries[list(results).index(split)]["annotation_review_required"]),
        }
    for split, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[split]:
            raise RuntimeError(f"File nguồn đã thay đổi trong lúc chạy: {path.name}")
    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / "cleaning_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat([issues for _, issues in results.values()], ignore_index=True).to_csv(
        output_dir / "cleaning_issues.csv", index=False, encoding="utf-8-sig"
    )
    (output_dir / "cleaning_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Thư mục ba Parquet nguồn.")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    paths = {
        split: args.data_dir / path.name if args.data_dir else path
        for split, path in DATASET_PATHS.items()
    }
    try:
        run_cleaning(paths, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Không thể hoàn thành cleaning: {error}\n")


if __name__ == "__main__":
    main()
