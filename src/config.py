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
SELECTED_MODEL_PATH = MODELS_DIR / "selected" / "pipeline.joblib"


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


@dataclass(frozen=True)
class ExperimentConfig(BaselineConfig):
    """Mỗi thực nghiệm giữ nguyên split và chỉ fit transformer trên train."""

    estimator: str = "logreg"
    representation: str = "tfidf"
    analyzer: str = "word"
    input_fields: tuple[str, ...] = TEXT_COLUMNS
    relational: bool = False
    alpha: float = 1.0

    def __post_init__(self):
        if self.preprocessing not in ("raw", "normalized", "lowercase", "segmented", "segmented_lowercase"):
            raise ValueError("Cấu hình tiền xử lý không hợp lệ.")
        if self.estimator not in ("nb", "logreg", "svm"):
            raise ValueError("estimator phải là nb, logreg hoặc svm.")
        if self.representation not in ("tfidf", "bow") or self.analyzer not in ("word", "char"):
            raise ValueError("Biểu diễn/analyzer không hợp lệ.")
        if self.input_fields not in (("question",), ("context",), TEXT_COLUMNS):
            raise ValueError("input_fields phải là question, context hoặc cả hai theo đúng thứ tự.")
        if self.relational and self.input_fields != TEXT_COLUMNS:
            raise ValueError("Đặc trưng quan hệ yêu cầu cả question và context.")
        if self.C <= 0 or self.alpha <= 0 or self.max_iter <= 0:
            raise ValueError("C, alpha và max_iter phải dương.")
        if (len(self.ngram_range) != 2 or self.ngram_range[0] < 1
                or self.ngram_range[0] > self.ngram_range[1]):
            raise ValueError("ngram_range phải có 1 <= min <= max.")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight phải là None hoặc balanced.")
        if self.estimator == "nb" and self.class_weight is not None:
            raise ValueError("MultinomialNB không hỗ trợ class_weight.")
