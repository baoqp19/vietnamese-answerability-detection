"""Kiểm tra schema và chất lượng dữ liệu Parquet."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from src.config import DATASET_PATHS
from src.data import load_datasets
from src.eda import annotation_audit, column_quality, sample_examples, summarize_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Thư mục chứa ba file Parquet.")
    parser.add_argument("--preview", type=int, default=0, help="Số ví dụ mỗi nhãn từ train.")
    args = parser.parse_args()
    if args.preview < 0:
        parser.error("--preview phải không âm.")
    paths = {
        split: args.data_dir / path.name if args.data_dir else path
        for split, path in DATASET_PATHS.items()
    }
    try:
        datasets = load_datasets(paths)
        for split, frame in datasets.items():
            print(f"\n{split}: {paths[split].name} ({paths[split].stat().st_size:,} bytes)")
            print(pq.read_schema(paths[split]))
            print(summarize_split(frame))
            print(column_quality(frame, split).to_string(index=False))
            print(annotation_audit(frame, split))
        if args.preview:
            print("\nVí dụ train:")
            print(sample_examples(datasets["train"], args.preview).to_string(index=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Lỗi dữ liệu: {error}\n")


if __name__ == "__main__":
    main()
