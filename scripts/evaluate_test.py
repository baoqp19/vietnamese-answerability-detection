"""Đóng băng mô hình đã chọn, dự đoán test và chỉ tính metrics khi có gold hợp lệ."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.run_baseline import _display_path, _sha256, _write_json
from scripts.run_experiments import export_evaluation
from src.config import PROCESSED_PATHS, RESULTS_DIR, SELECTED_MODEL_PATH, TEXT_COLUMNS
from src.data import extract_labels, load_split
from src.predict import load_pipeline
from src.test_labels import audit_test_labels, load_verified_labels
from src.train import class_one_scores


def evaluate_test(model_path=SELECTED_MODEL_PATH, test_path=PROCESSED_PATHS["test"],
                  output_dir=RESULTS_DIR / "metrics" / "final_test", labels_path=None, label_source=None):
    model_path, test_path, output_dir = (Path(p).resolve() for p in (model_path, test_path, output_dir))
    for source in (test_path, model_path):
        if output_dir == source.parent or output_dir in source.parents or source.parent in output_dir.parents:
            raise ValueError("Đầu ra đánh giá phải tách khỏi dữ liệu và mô hình.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Thư mục đánh giá đã có kết quả; chọn --output-dir mới để giữ dấu vết đánh giá trước.")
    model_hash, data_hash = _sha256(model_path), _sha256(test_path)
    pipeline = load_pipeline(model_path)
    test = load_split(test_path, require_labels=False).reset_index(drop=True)
    audit = audit_test_labels(test)
    labels = None
    if labels_path is not None:
        labels = load_verified_labels(labels_path, test, label_source)
        audit.update(status="external_verified_labels", usable_for_final_evaluation=True,
                     label_source=label_source, gold_file=_display_path(Path(labels_path)),
                     gold_sha256=_sha256(Path(labels_path)),
                     verified_label_counts={str(v): int((labels == v).sum()) for v in (0, 1)})
    elif audit["usable_for_final_evaluation"]:
        labels = extract_labels(test)
    # Mô hình được chọn trước khi hàm này đọc bất kỳ dữ liệu test nào.
    inputs = test[list(TEXT_COLUMNS)]
    predictions = pipeline.predict(inputs)
    scores, kind = class_one_scores(pipeline, inputs)
    output_dir.mkdir(parents=True, exist_ok=True)
    if labels is not None:
        labeled = test.copy()
        labeled["is_impossible"], labeled["label"] = labels, labels
        metrics = export_evaluation(labeled, predictions, scores, kind, output_dir, prefix="test")
    else:
        metrics = None
        rows = test[[c for c in ("id", "uit_id", *TEXT_COLUMNS) if c in test]].copy()
        rows.insert(0, "source_row", np.arange(len(test)))
        rows["y_pred"] = predictions
        rows["probability_unanswerable" if kind == "probability" else "decision_score"] = scores
        rows.to_csv(output_dir / "test_predictions_unlabeled.csv", index=False, encoding="utf-8-sig")
    if model_hash != _sha256(model_path) or data_hash != _sha256(test_path):
        raise RuntimeError("Mô hình hoặc dữ liệu bị thay đổi trong khi đánh giá.")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "audit": audit,
        "model": {"path": _display_path(model_path), "sha256": model_hash},
        "test": {"path": _display_path(test_path), "sha256": data_hash, "rows": len(test)},
        "model_refitted": False, "threshold_tuned_on_test": False, "score_kind": kind,
        "test_metrics": metrics,
        "next_step": None if metrics is not None else
            "Provide gold CSV source_row,question,context,is_impossible and --label-source; keep original test unchanged.",
    }
    _write_json(output_dir / "evaluation_status.json", report)
    print(f"Test status: {audit['status']}; metrics available: {metrics is not None}; {output_dir}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=SELECTED_MODEL_PATH)
    parser.add_argument("--test", type=Path, default=PROCESSED_PATHS["test"])
    parser.add_argument("--output-dir", type=Path,
                        help="Thư mục mới; mặc định tạo final_test_runs/<thời điểm UTC>.")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--label-source")
    args = parser.parse_args()
    output_dir = args.output_dir or (RESULTS_DIR / "metrics" / "final_test_runs" /
                                     datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    try:
        evaluate_test(args.model, args.test, output_dir, args.labels, args.label_source)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Không thể đánh giá test: {error}\n")


if __name__ == "__main__":
    main()
