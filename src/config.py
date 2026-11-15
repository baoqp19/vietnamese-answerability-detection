"""Đường dẫn dữ liệu và cấu hình nghiên cứu."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
PREPROCESSING_DIR = INTERIM_DIR / "preprocessing"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_PATHS = {
    "train": RAW_DIR / "train-00000-of-00001.parquet",
    "validation": RAW_DIR / "validation-00000-of-00001.parquet",
    "test": RAW_DIR / "test-00000-of-00001.parquet",
}

RANDOM_STATE = 42
PROCESSED_PATHS = {split: PROCESSED_DIR / f"{split}.parquet" for split in DATASET_PATHS}
TEXT_COLUMNS = ("question", "context")
TARGET_COLUMN = "is_impossible"
LABEL_NAMES = {0: "answerable", 1: "unanswerable"}
