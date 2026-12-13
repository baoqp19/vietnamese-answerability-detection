"""Xuất ablation và thống kê lỗi theo nhóm từ kết quả full đã lưu."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_baseline import _display_path, _sha256, _source_metadata, _write_json
from src.analysis import prediction_slices, validate_prediction_rows
from src.config import PROCESSED_PATHS, RESULTS_DIR
from src.data import load_split
from src.evaluate import evaluate_predictions


def analyze_results(report_dir=RESULTS_DIR / "metrics" / "experiments",
                    output_dir=RESULTS_DIR / "metrics" / "analysis"):
    report_dir, output_dir = Path(report_dir).resolve(), Path(output_dir).resolve()
    if output_dir == report_dir or output_dir in report_dir.parents or report_dir in output_dir.parents:
        raise ValueError("Đầu ra phân tích phải tách khỏi báo cáo thực nghiệm nguồn.")
    selection = json.loads((report_dir / "selection.json").read_text(encoding="utf-8"))
    suite = json.loads((report_dir / "manifest.json").read_text(encoding="utf-8"))
    if not selection["full_data"]:
        raise ValueError("Phân tích bàn giao yêu cầu suite full.")
    validation_path = PROCESSED_PATHS["validation"]
    if _sha256(validation_path) != suite["datasets"]["validation"]["sha256"]:
        raise ValueError("Validation hiện tại không khớp suite đã lưu.")
    frame = load_split(validation_path).reset_index(drop=True)
    predictions_path = report_dir / "selected" / "validation_predictions.csv"
    rows = pd.read_csv(predictions_path, keep_default_na=False)
    validate_prediction_rows(rows, frame)
    metrics = evaluate_predictions(rows.y_true, rows.y_pred)
    for key in ("accuracy", "macro_f1", "f1_class_1", "recall_class_1"):
        if not np.isclose(metrics[key], selection["validation_metrics"][key], rtol=0, atol=1e-12):
            raise ValueError("Dự đoán không khớp metrics của mô hình được chọn.")
    comparison = pd.read_csv(report_dir / "comparison.csv")
    reference = comparison[["name", "default_macro_f1", "macro_f1"]].rename(columns={
        "name": "reference", "default_macro_f1": "reference_default_macro_f1",
        "macro_f1": "reference_tuned_macro_f1"})
    ablation = comparison.merge(reference, on="reference", how="left", validate="many_to_one")
    ablation["delta_default_macro_f1"] = ablation.default_macro_f1 - ablation.reference_default_macro_f1
    ablation["delta_tuned_macro_f1"] = ablation.macro_f1 - ablation.reference_tuned_macro_f1
    slices = prediction_slices(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    ablation.to_csv(output_dir / "ablation.csv", index=False, encoding="utf-8-sig")
    slices.to_csv(output_dir / "validation_slices.csv", index=False, encoding="utf-8-sig")
    _write_json(output_dir / "manifest.json", {
        "purpose": "Descriptive analysis of saved validation predictions; no fitting or tuning",
        "model_name": selection["name"], "validation_is_selection_data": True,
        "context_length_bins": ["0-500", "501-1000", "1001+"],
        "question_groups": "First matching lexical rule in src.analysis.question_type; not semantic annotations",
        "small_groups_warning": "Report support and both label counts; small groups have unstable metrics",
        "sources": { _display_path(path): _sha256(path) for path in (
            validation_path, predictions_path, report_dir / "comparison.csv",
            report_dir / "selection.json", report_dir / "manifest.json")},
        "source_code": _source_metadata(),
    })
    print(slices.to_string(index=False))
    return {"ablation": ablation, "slices": slices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=RESULTS_DIR / "metrics" / "experiments")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "metrics" / "analysis")
    args = parser.parse_args()
    try:
        analyze_results(args.report_dir, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Không thể phân tích kết quả: {error}\n")


if __name__ == "__main__":
    main()
