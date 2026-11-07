"""Dự đoán khả năng trả lời câu hỏi."""

from typing import Any


def predict_answerability(question: str, context: str, pipeline: Any) -> dict[str, Any]:
    """Dự đoán nhãn từ câu hỏi và ngữ cảnh bằng pipeline."""
    raise NotImplementedError
