"""Đường dẫn dữ liệu và cấu hình nghiên cứu."""

from pathlib import Path
from dataclasses import dataclass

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

BASELINE_RUN_NAME = "tfidf_logreg"
BASELINE_MODEL_PATH = MODELS_DIR / BASELINE_RUN_NAME / "pipeline.joblib"


@dataclass(frozen=True)
class BaselineConfig:
    """Cấu hình baseline cố định trước khi xem kết quả validation."""

    preprocessing: str = "normalized"
    max_features: int | None = 50_000
    min_df: int = 2
    max_df: float = 1.0
    ngram_range: tuple[int, int] = (1, 1)
    sublinear_tf: bool = True
    C: float = 1.0
    class_weight: str | None = None
    solver: str = "liblinear"
    max_iter: int = 1000
    tol: float = 1e-4
    random_state: int = RANDOM_STATE
