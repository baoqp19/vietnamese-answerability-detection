"""Tải pipeline đã fit và suy luận từ câu hỏi/ngữ cảnh gốc."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from src.config import BASELINE_MODEL_PATH, LABEL_NAMES, SELECTED_MODEL_PATH
from src.features import validate_model_inputs


def default_model_path() -> Path:
    return SELECTED_MODEL_PATH if SELECTED_MODEL_PATH.is_file() else BASELINE_MODEL_PATH


def load_pipeline(path: str | Path | None = None):
    """Tải artifact joblib tin cậy được tạo bởi dự án, không fit lại."""
    path = default_model_path() if path is None else Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy pipeline: {path}. Chạy scripts.run_baseline trước.")
    pipeline = joblib.load(path)
    if not callable(getattr(pipeline, "predict", None)):
        raise ValueError("Artifact không phải mô hình có thể dự đoán.")
    check_is_fitted(pipeline)
    if not np.array_equal(np.asarray(pipeline.classes_), [0, 1]):
        raise ValueError("Pipeline phải có hai lớp theo ánh xạ 0=answerable, 1=unanswerable.")
    return pipeline


def predict_answerability(question: str, context: str, pipeline) -> dict:
    """Trả nhãn; xác suất chỉ khi mô hình có predict_proba, không fit lại."""
    frame = pd.DataFrame({"question": [question], "context": [context]})
    validate_model_inputs(frame)
    label = int(pipeline.predict(frame)[0])
    if label not in LABEL_NAMES:
        raise ValueError("Mô hình trả nhãn không hợp lệ.")
    result = {
        "label": label, "class_name": LABEL_NAMES[label],
        "label_vi": "Không đủ bằng chứng trả lời" if label else "Có thể trả lời từ ngữ cảnh",
    }
    if hasattr(pipeline, "threshold"):
        result["decision_threshold"] = float(pipeline.threshold)
    if callable(getattr(pipeline, "predict_proba", None)):
        probabilities = pipeline.predict_proba(frame)[0]
        for name, probability in zip(pipeline.classes_, probabilities):
            result[f"probability_{LABEL_NAMES[int(name)]}"] = float(probability)
    elif callable(getattr(pipeline, "decision_function", None)):
        result["decision_score"] = float(np.asarray(pipeline.decision_function(frame)).ravel()[0])
    return result
