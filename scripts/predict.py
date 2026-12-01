"""Dự đoán một cặp câu hỏi/ngữ cảnh bằng pipeline đã lưu."""

import argparse
import json
from pathlib import Path

from src.config import BASELINE_MODEL_PATH
from src.predict import load_pipeline, predict_answerability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=BASELINE_MODEL_PATH)
    parser.add_argument("--question", required=True)
    parser.add_argument("--context", required=True)
    args = parser.parse_args()
    try:
        result = predict_answerability(args.question, args.context, load_pipeline(args.model))
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Không thể dự đoán: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
