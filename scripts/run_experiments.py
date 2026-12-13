"""So sánh ba thuật toán, ablation, chọn ngưỡng và lưu mô hình trên validation."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import groupby
import platform
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from scripts.run_baseline import _display_path, _sample_split, _sha256, _source_metadata, _write_json
from src.config import MODELS_DIR, PROCESSED_PATHS, RESULTS_DIR, SELECTED_MODEL_PATH, TEXT_COLUMNS
from src.data import extract_labels, load_datasets
from src.evaluate import evaluate_predictions
from src.experiment_features import build_experiment_features
from src.experiments import experiment_plan, feature_key, select_threshold
from src.features import describe_sparse_matrix
from src.predict import load_pipeline, predict_answerability
from src.train import ThresholdClassifier, build_classifier, class_one_scores


def export_evaluation(frame, predictions, scores, score_kind, directory, prefix="validation"):
    """Bảng dự đoán truy vết theo vị trí hàng gốc; report và lỗi thật từ dự đoán."""
    from matplotlib.figure import Figure
    directory.mkdir(parents=True, exist_ok=True)
    labels = extract_labels(frame)
    metrics = evaluate_predictions(labels, predictions)
    rows = frame[[column for column in ("id", "uit_id", *TEXT_COLUMNS) if column in frame]].copy()
    rows.insert(0, "source_row", frame.index)
    rows["y_true"], rows["y_pred"] = labels, predictions
    rows["probability_unanswerable" if score_kind == "probability" else "decision_score"] = scores
    rows["error_type"] = np.select([(labels == 1) & (predictions == 0),
                                    (labels == 0) & (predictions == 1)], ["FN", "FP"], default="correct")
    rows.to_csv(directory / f"{prefix}_predictions.csv", index=False, encoding="utf-8-sig")
    for name in ("FN", "FP"):
        rows.loc[rows.error_type.eq(name)].to_csv(directory / f"{prefix}_{name.lower()}.csv",
                                                index=False, encoding="utf-8-sig")
    report = metrics["classification_report"]
    pd.DataFrame({name: report[name] for name in ("answerable", "unanswerable", "macro avg", "weighted avg")}).T.to_csv(
        directory / "classification_report.csv", encoding="utf-8-sig", index_label="class")
    matrix = metrics["confusion_matrix"]
    pd.DataFrame(matrix, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
        directory / "confusion_matrix.csv", encoding="utf-8-sig")
    figure = Figure(figsize=(5, 4), layout="constrained")
    axis = figure.subplots()
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True", title=prefix.capitalize())
    for i in range(2):
        for j in range(2):
            axis.text(j, i, str(matrix[i][j]), ha="center", va="center",
                      color="white" if matrix[i][j] > np.max(matrix) / 2 else "black")
    figure.savefig(directory / "confusion_matrix.png", dpi=140)
    _write_json(directory / "metrics.json", metrics)
    return metrics


def run_experiments(paths=None, output_dir=RESULTS_DIR / "metrics" / "experiments",
                    model_dir=MODELS_DIR / "experiments", train_limit=None, validation_limit=None,
                    plan=None, publish_selected=True, replace_improved=False):
    """Không đọc test. Các giới hạn chỉ phục vụ smoke và không công bố mô hình chính."""
    started = perf_counter()
    paths = {split: Path(path).resolve() for split, path in (
        {s: PROCESSED_PATHS[s] for s in ("train", "validation")} if paths is None else paths).items()}
    if set(paths) != {"train", "validation"}:
        raise ValueError("Thực nghiệm chỉ nhận train và validation.")
    output_dir, model_dir = Path(output_dir).resolve(), Path(model_dir).resolve()
    for destination in (output_dir, model_dir):
        if any(destination == p.parent or destination in p.parents or p.parent in destination.parents
               for p in paths.values()):
            raise ValueError("Đầu ra phải tách khỏi thư mục dữ liệu nguồn.")
    specs = experiment_plan() if plan is None else plan
    if not specs or len({row[0] for row in specs}) != len(specs):
        raise ValueError("Kế hoạch phải có tên thực nghiệm duy nhất.")
    import re
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", row[0]) for row in specs):
        raise ValueError("Tên thực nghiệm không hợp lệ.")
    hashes = {split: _sha256(path) for split, path in paths.items()}
    datasets = {s: f.reset_index(drop=True) for s, f in load_datasets(paths).items()}
    train = _sample_split(datasets["train"], train_limit, 42)
    validation = _sample_split(datasets["validation"], validation_limit, 42)
    y_train, y_validation = extract_labels(train), extract_labels(validation)
    inputs, validation_inputs = train[list(TEXT_COLUMNS)], validation[list(TEXT_COLUMNS)]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, manifests = [], {}
    # Nhóm cấu hình dùng chung features: fit đúng một lần trên train, giảm RAM/CPU.
    ordered = sorted(specs, key=lambda spec: repr(feature_key(spec[3])))
    for _, group in groupby(ordered, key=lambda spec: feature_key(spec[3])):
        group = list(group)
        config = group[0][3]
        print(f"Features: {feature_key(config)}", flush=True)
        features = build_experiment_features(config)
        feature_started = perf_counter()
        x_train = features.fit_transform(inputs, y_train)
        x_validation = features.transform(validation_inputs)
        feature_seconds = perf_counter() - feature_started
        summaries = {"train": describe_sparse_matrix(x_train), "validation": describe_sparse_matrix(x_validation)}
        for name, reference, factor, config in group:
            print(f"Training {name}: train={len(train)}, validation={len(validation)}", flush=True)
            run_started = perf_counter()
            classifier = build_classifier(config)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                classifier.fit(x_train, y_train)
            base = Pipeline([("features", features), ("classifier", classifier)])
            default_predictions = classifier.predict(x_validation)
            scores, score_kind = class_one_scores(classifier, x_validation)
            default_metrics = evaluate_predictions(y_validation, default_predictions)
            threshold, thresholds = select_threshold(y_validation, scores, score_kind)
            predictions = (scores >= threshold).astype(int)
            metrics = evaluate_predictions(y_validation, predictions)
            wrapped = ThresholdClassifier.from_fitted(base, threshold)
            artifact_dir = model_dir / name
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact = artifact_dir / "pipeline.joblib"
            joblib.dump(wrapped, artifact, compress=3)
            restored = load_pipeline(artifact)
            # Toàn validation: xác nhận serialize không đổi nhãn hoặc score.
            restored_predictions = restored.predict(validation_inputs)
            restored_scores, restored_kind = class_one_scores(restored, validation_inputs)
            if not (np.array_equal(predictions, restored_predictions) and np.array_equal(scores, restored_scores)
                    and score_kind == restored_kind):
                raise RuntimeError(f"Artifact của {name} không khớp dự đoán trước lưu.")
            run_dir = output_dir / name
            run_dir.mkdir(exist_ok=True)
            # Báo cáo đầy đủ cả cấu hình gốc và cấu hình đã chọn ngưỡng.
            _write_json(run_dir / "metrics.json", {"default": default_metrics, "validation_tuned": metrics})
            thresholds.to_csv(run_dir / "threshold_search.csv", index=False)
            compact = pd.DataFrame({"source_row": validation.index, "y_true": y_validation,
                                    "y_pred_default": default_predictions, "y_pred": predictions, "score": scores})
            compact.to_csv(run_dir / "validation_predictions.csv", index=False)
            manifest = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "name": name, "reference": reference, "changed_factor": factor,
                "config": asdict(config), "threshold": threshold, "score_kind": score_kind,
                "feature_summary": summaries, "feature_fit_transform_seconds": feature_seconds,
                "classifier_fit_and_verification_seconds": perf_counter() - run_started,
                "artifact": {"path": _display_path(artifact), "sha256": _sha256(artifact)},
                "reload_labels_and_scores_identical": True,
            }
            _write_json(run_dir / "manifest.json", manifest)
            manifests[name] = manifest
            rows.append({"name": name, "reference": reference, "changed_factor": factor,
                         "estimator": config.estimator, "threshold": threshold, "score_kind": score_kind,
                         "eligible_for_selection": config.input_fields == TEXT_COLUMNS,
                         **{k: metrics[k] for k in ("accuracy", "precision_class_1", "recall_class_1", "f1_class_1", "macro_f1")},
                         **{f"default_{k}": default_metrics[k] for k in ("accuracy", "f1_class_1", "recall_class_1", "macro_f1")}})
            pd.DataFrame(rows).to_csv(output_dir / "comparison.csv", index=False)
            print(f"{name}: default Macro-F1={default_metrics['macro_f1']:.4f}; "
                  f"tuned={metrics['macro_f1']:.4f}, recall1={metrics['recall_class_1']:.4f}", flush=True)
        del features, x_train, x_validation
    comparison = pd.DataFrame(rows).sort_values(["macro_f1", "f1_class_1", "recall_class_1", "name"],
                                               ascending=[False, False, False, True], kind="stable")
    eligible = comparison.loc[comparison.eligible_for_selection]
    if eligible.empty:
        raise ValueError("Không có mô hình dùng đủ question/context để lựa chọn.")
    winner = eligible.iloc[0]
    selected = load_pipeline(model_dir / winner["name"] / "pipeline.joblib")
    scores, kind = class_one_scores(selected, validation_inputs)
    selected_metrics = export_evaluation(validation, selected.predict(validation_inputs), scores, kind,
                                         output_dir / "selected")
    examples = []
    for _, row in validation.groupby("is_impossible", sort=True).head(2).iterrows():
        examples.append({"source_row": int(row.name), "question": row.question, "context": row.context,
                         "y_true": int(row.is_impossible),
                         **predict_answerability(row.question, row.context, selected)})
    _write_json(output_dir / "selected" / "prediction_examples.json", {"examples": examples})
    is_full = train_limit is None and validation_limit is None
    selection = {
        "name": str(winner["name"]), "threshold": float(winner.threshold), "score_kind": kind,
        "config": manifests[winner["name"]]["config"], "validation_metrics": selected_metrics,
        "selection_rule": "Macro-F1, then F1 class 1, then recall class 1, then name; exclude one-sided probes",
        "validation_is_selection_data": True, "independent_test_metrics_available": False,
        "refit_on_train_plus_validation": False, "full_data": is_full,
        "artifact": manifests[winner["name"]]["artifact"],
    }
    if publish_selected and is_full:
        current_metadata = SELECTED_MODEL_PATH.parent / "selection.json"
        protected = (current_metadata.is_file()
                     and json.loads(current_metadata.read_text(encoding="utf-8")).get("training_scheme")
                     == "evidence_augmentation_v1")
        if protected and not replace_improved:
            selection["publication_skipped_reason"] = "Improved model retained; legacy suite is comparison only."
            print(selection["publication_skipped_reason"], flush=True)
        else:
            SELECTED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(selected, SELECTED_MODEL_PATH, compress=3)
            selection["published_artifact"] = {"path": _display_path(SELECTED_MODEL_PATH),
                                               "sha256": _sha256(SELECTED_MODEL_PATH)}
            _write_json(current_metadata, selection)
    _write_json(output_dir / "selection.json", selection)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    for split, path in paths.items():
        if hashes[split] != _sha256(path):
            raise RuntimeError("Dữ liệu nguồn đã thay đổi trong lúc thực nghiệm.")
    suite_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "source_code": _source_metadata(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "underthesea", "pyarrow")},
        "protocol": {"fit_split": "train", "selection_split": "validation", "test_used": False,
                     "seed": 42, "threshold_tuning": True,
                     "score_warning": "Validation used for model/threshold selection, not an independent estimate."},
        "datasets": {s: {"path": _display_path(paths[s]), "sha256": hashes[s], "source_rows": len(datasets[s]),
                         "used_rows": len(frame), "label_counts": {str(v): int((extract_labels(frame) == v).sum()) for v in (0, 1)},
                         "selected_source_rows": frame.index.tolist() if len(frame) < len(datasets[s]) else None}
                     for s, frame in (("train", train), ("validation", validation))},
        "planned_experiments": [{"name": n, "reference": r, "changed_factor": f, "config": asdict(c)} for n, r, f, c in specs],
        "completed_experiments": len(rows), "total_seconds": perf_counter() - started,
    }
    _write_json(output_dir / "manifest.json", suite_manifest)
    print(comparison[["name", "default_macro_f1", "macro_f1", "f1_class_1", "recall_class_1"]].to_string(index=False), flush=True)
    print(f"Selected: {winner['name']}; results: {output_dir}", flush=True)
    return {"comparison": comparison, "selection": selection, "manifest": suite_manifest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="1000 train/300 validation; không đổi mô hình chính.")
    parser.add_argument("--publish-legacy", action="store_true", help="Chủ động thay mô hình cải tiến bằng mô hình suite cũ.")
    args = parser.parse_args()
    options = {"replace_improved": args.publish_legacy}
    if args.smoke:
        options.update(dict(train_limit=1000, validation_limit=300,
                       output_dir=RESULTS_DIR / "metrics" / "experiments_smoke",
                       model_dir=MODELS_DIR / "experiments_smoke", publish_selected=False))
    try:
        run_experiments(**options)
    except (OSError, ValueError, TypeError, RuntimeError, ConvergenceWarning) as error:
        parser.exit(1, f"Thực nghiệm thất bại: {error}\n")


if __name__ == "__main__":
    main()
