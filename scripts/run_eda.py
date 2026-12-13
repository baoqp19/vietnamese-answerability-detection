"""Xuất bảng, biểu đồ và thông tin tái lập cho EDA."""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pyarrow.parquet as pq

from src.config import DATASET_PATHS, RESULTS_DIR
from src.data import load_datasets
from src.eda import build_tables, plot_eda


def run_eda(paths: dict[str, Path], output_dir: Path) -> dict[str, pd.DataFrame]:
    """Phân tích các split và lưu kết quả, không ghi vào dữ liệu gốc."""
    datasets = load_datasets(paths)
    tables = build_tables(datasets)
    metrics_dir = output_dir / "metrics" / "eda"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name != "text_lengths":
            table.to_csv(metrics_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    schema_rows = [
        {"split": split, "column": field.name, "arrow_type": str(field.type)}
        for split, path in paths.items() for field in pq.read_schema(path)
    ]
    pd.DataFrame(schema_rows).to_csv(
        metrics_dir / "parquet_schema.csv", index=False, encoding="utf-8-sig"
    )
    figures = plot_eda(tables, output_dir / "figures" / "eda")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {
            package: version(package)
            for package in ("pandas", "numpy", "pyarrow", "matplotlib", "seaborn")
        },
        "datasets": {
            split: {
                "file": path.name, "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": len(datasets[split]),
            }
            for split, path in paths.items()
        },
        "length_unit": "characters and whitespace-separated units; no word segmentation",
        "test_usage": "descriptive statistics only; no model fitting or selection",
        "figures": [path.name for path in figures],
        "annotation_review_splits": tables["annotation_audit"].loc[
            tables["annotation_audit"]["requires_annotation_review"], "split"
        ].tolist(),
    }
    (metrics_dir / "eda_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(tables["split_summary"].to_string(index=False))
    review = manifest["annotation_review_splits"]
    if review:
        print(f"\nCần xác minh chú thích trước khi đánh giá: {', '.join(review)}.")
    print(f"\nKết quả: {output_dir.resolve()}")
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Thư mục chứa ba file Parquet.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    paths = {
        split: args.data_dir / path.name if args.data_dir else path
        for split, path in DATASET_PATHS.items()
    }
    try:
        run_eda(paths, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Không thể hoàn thành EDA: {error}\n")


if __name__ == "__main__":
    main()
