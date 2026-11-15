"""Tạo các biến thể tiền xử lý riêng, giữ nguyên dữ liệu processed."""

# .\.venv\Scripts\python.exe -m scripts.run_preprocessing

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import PREPROCESSING_DIR, PROCESSED_PATHS, TEXT_COLUMNS
from src.data import load_datasets
from src.eda import annotation_audit
from src.preprocessing import PREPROCESSING_PRESETS, PREPROCESSED_COLUMNS, preprocess_frame


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_preprocessing(
    paths: dict[str, Path] | None = None,
    output_dir: Path = PREPROCESSING_DIR,
    variants: tuple[str, ...] = ("normalized",),
) -> pd.DataFrame:
    """Xuất Parquet, summary và manifest cho từng cấu hình; không fit trên test."""
    paths = {split: Path(path).resolve() for split, path in (PROCESSED_PATHS if paths is None else paths).items()}
    if set(paths) != {"train", "validation", "test"}:
        raise ValueError("Cần đủ ba split train, validation và test.")
    variants = tuple(variants)
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Cần ít nhất một biến thể, không lặp tên.")
    unknown = set(variants) - PREPROCESSING_PRESETS.keys()
    if unknown:
        raise ValueError(f"Biến thể không hợp lệ: {', '.join(sorted(unknown))}.")
    output_dir = Path(output_dir).resolve()
    if any(
        output_dir == path.parent or output_dir in path.parents or path.parent in output_dir.parents
        for path in paths.values()
    ):
        raise ValueError("Thư mục output phải tách khỏi thư mục dữ liệu nguồn.")
    datasets = load_datasets(paths)
    for split, frame in datasets.items():
        if any(column in frame for column in PREPROCESSED_COLUMNS):
            raise ValueError(f"{split}: dữ liệu nguồn đã có cột tiền xử lý.")
    source_hashes = {split: _sha256(path) for split, path in paths.items()}
    sources = {split: pq.read_table(path) for split, path in paths.items()}
    packages = {name: version(name) for name in ("pandas", "pyarrow", "scikit-learn")}
    if any(PREPROCESSING_PRESETS[name].word_segmentation for name in variants):
        packages["underthesea"] = version("underthesea")
        packages["underthesea_core"] = version("underthesea_core")
    records = []
    for variant in variants:
        config = PREPROCESSING_PRESETS[variant]
        variant_dir = output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "packages": packages,
            "variant": variant, "config": asdict(config),
            "underthesea_use_token_normalize": False if config.word_segmentation else None,
            "segmentation_character_policy": "restore original Eth characters; reject unexpected character changes"
            if config.word_segmentation else None,
            "processing_order": ["unicode_nfc", "normalize_whitespace", "word_segmentation", "lowercase"],
            "input_columns": list(TEXT_COLUMNS),
            "output_columns": list(PREPROCESSED_COLUMNS),
            "token_unit": "underthesea words and punctuation; multi-syllable words joined by underscore"
            if config.word_segmentation else "whitespace-separated units, not segmented Vietnamese words",
            "test_usage": "stateless transformation only; recorded test labels remain unverified",
            "answer_offsets": "answer_start refers to the original context only",
            "splits": {},
        }
        variant_records = []
        for split, frame in datasets.items():
            print(f"Đang xử lý {variant}/{split} ({len(frame):,} mẫu)...", flush=True)
            processed = preprocess_frame(frame, config)
            source = sources[split]
            schema = source.schema.remove_metadata()
            for column in PREPROCESSED_COLUMNS:
                schema = schema.append(pa.field(column, pa.string()))
            table = pa.Table.from_pandas(processed, schema=schema, preserve_index=False)
            destination = variant_dir / f"{split}.parquet"
            pq.write_table(table, destination, compression="snappy")
            restored = pq.read_table(destination)
            if not restored.equals(table) or not restored.select(source.column_names).equals(source):
                raise RuntimeError(f"{variant}/{split}: dữ liệu lưu lại không bảo toàn nội dung.")
            for original, transformed in zip(TEXT_COLUMNS, PREPROCESSED_COLUMNS):
                before = frame[original].astype("string")
                after = processed[transformed].astype("string")
                variant_records.append({
                    "variant": variant, "split": split, "column": original, "rows": len(frame),
                    "changed_rows": int(before.ne(after).fillna(False).sum()),
                    "missing_before": int(before.isna().sum()),
                    "missing_after": int(after.isna().sum()),
                    "blank_before": int(before.str.strip().eq("").sum()),
                    "blank_after": int(after.str.strip().eq("").sum()),
                    "whitespace_units_before": int(before.str.split().str.len().sum()),
                    "whitespace_units_after": int(after.str.split().str.len().sum()),
                })
            manifest["splits"][split] = {
                "source_file": paths[split].name, "source_sha256": source_hashes[split],
                "output_file": destination.name, "output_sha256": _sha256(destination),
                "rows": len(frame), "original_columns_preserved": True,
                "annotation_review_required": annotation_audit(frame, split)["requires_annotation_review"],
            }
        pd.DataFrame(variant_records).to_csv(
            variant_dir / "preprocessing_summary.csv", index=False, encoding="utf-8-sig",
        )
        (variant_dir / "preprocessing_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        records.extend(variant_records)
    if any(_sha256(path) != source_hashes[split] for split, path in paths.items()):
        raise RuntimeError("File nguồn đã thay đổi trong lúc tiền xử lý.")
    summary = pd.DataFrame(records)
    print(summary.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Thư mục processed có train/validation/test.parquet.")
    parser.add_argument("--output-dir", type=Path, default=PREPROCESSING_DIR)
    parser.add_argument("--variants", nargs="+", choices=tuple(PREPROCESSING_PRESETS), default=["normalized"])
    args = parser.parse_args()
    paths = {
        split: args.data_dir / path.name if args.data_dir else path
        for split, path in PROCESSED_PATHS.items()
    }
    try:
        run_preprocessing(paths, args.output_dir, tuple(args.variants))
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Không thể hoàn thành tiền xử lý: {error}\n")


if __name__ == "__main__":
    main()
