"""Chạy TF-IDF + Logistic Regression: train → validation → lưu/tải → dự đoán."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from src.config import (
    BASELINE_RUN_NAME, BaselineConfig, MODELS_DIR, PROJECT_ROOT,
    PROCESSED_PATHS, RESULTS_DIR, TEXT_COLUMNS,
)
from src.data import extract_labels, load_datasets
from src.evaluate import evaluate_predictions
from src.features import describe_sparse_matrix, validate_model_inputs
from src.predict import load_pipeline, predict_answerability
from src.preprocessing import PREPROCESSING_PRESETS
from src.train import build_baseline_pipeline, train_model


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _source_metadata() -> dict:
    """Hash mã thực thi để truy vết cả khi working tree chưa được commit."""
    return {_display_path(path): _sha256(path)
            for directory in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts")
            for path in sorted(directory.glob("*.py"))}


def _sample_split(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    labels = extract_labels(frame)
    validate_model_inputs(frame)
    if np.unique(labels).size != 2:
        raise ValueError("Train/validation của thực nghiệm phải có đủ hai lớp.")
    if limit is None:
        return frame
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 2:
        raise ValueError("Giới hạn số mẫu phải là số nguyên >= 2.")
    if limit >= len(frame):
        return frame
    try:
        selected, _ = train_test_split(
            np.arange(len(frame)), train_size=limit, stratify=labels, random_state=seed,
        )
    except ValueError as error:
        raise ValueError("Không đủ mẫu mỗi lớp để lấy tập con stratified với giới hạn đã chọn.") from error
    return frame.iloc[np.sort(selected)]


def _save_confusion_matrix(matrix: list, path: Path) -> None:
    from matplotlib.figure import Figure
    figure = Figure(figsize=(6, 5), layout="constrained")
    axis = figure.subplots()
    axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=[0, 1], yticks=[0, 1], xticklabels=["0: answerable", "1: unanswerable"],
        yticklabels=["0: answerable", "1: unanswerable"],
        xlabel="Predicted label", ylabel="True label", title="Validation — TF-IDF + Logistic Regression",
    )
    cutoff = np.max(matrix) / 2
    for row in range(2):
        for column in range(2):
            value = matrix[row][column]
            axis.text(column, row, str(value), ha="center", va="center", color="white" if value > cutoff else "black")
    figure.savefig(path, dpi=160)


def run_baseline(
    config: BaselineConfig | None = None,
    paths: dict[str, Path] | None = None,
    output_dir: Path = RESULTS_DIR,
    model_dir: Path = MODELS_DIR,
    run_name: str = BASELINE_RUN_NAME,
    train_limit: int | None = None,
    validation_limit: int | None = None,
) -> dict:
    """Cấu hình cố định; chỉ đọc train/validation, không tải hoặc đánh giá test."""
    started = perf_counter()
    config = BaselineConfig() if config is None else config
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise ValueError("run_name chỉ được chứa chữ/số, _, -, . và bắt đầu bằng chữ/số.")
    selected_paths = {split: PROCESSED_PATHS[split] for split in ("train", "validation")} if paths is None else paths
    paths = {split: Path(path).resolve() for split, path in selected_paths.items()}
    if set(paths) != {"train", "validation"}:
        raise ValueError("Baseline chỉ nhận đúng hai split train và validation.")
    output_dir, model_dir = Path(output_dir).resolve(), Path(model_dir).resolve()
    for destination in (output_dir, model_dir):
        if any(
            destination == path.parent or destination in path.parents or path.parent in destination.parents
            for path in paths.values()
        ):
            raise ValueError("Thư mục kết quả/mô hình phải tách khỏi thư mục dữ liệu nguồn.")
    source_hashes = {split: _sha256(path) for split, path in paths.items()}
    # source_row luôn là vị trí hàng Parquet, không phụ thuộc pandas index lưu trong file.
    datasets = {split: frame.reset_index(drop=True) for split, frame in load_datasets(paths).items()}
    train = _sample_split(datasets["train"], train_limit, config.random_state)
    validation = _sample_split(datasets["validation"], validation_limit, config.random_state)
    y_train, y_validation = extract_labels(train), extract_labels(validation)
    train_inputs, validation_inputs = (frame.loc[:, list(TEXT_COLUMNS)] for frame in (train, validation))
    print(f"{run_name}: train={len(train):,}, validation={len(validation):,}; không sử dụng test.", flush=True)
    pipeline = build_baseline_pipeline(config)
    fit_started = perf_counter()
    train_model(pipeline, train, y_train)
    fit_seconds = perf_counter() - fit_started
    tfidf = pipeline.named_steps["features"].named_steps["tfidf"]
    vocabulary_before = tfidf.vectorizer_.vocabulary_.copy()
    idf_before = tfidf.vectorizer_.idf_.copy()
    evaluation_started = perf_counter()
    predictions = pipeline.predict(validation_inputs)
    probabilities = pipeline.predict_proba(validation_inputs)
    metrics = evaluate_predictions(y_validation, predictions)
    dummy = DummyClassifier(strategy="most_frequent", random_state=config.random_state)
    dummy.fit(np.zeros((len(train), 1)), y_train)
    dummy_metrics = evaluate_predictions(y_validation, dummy.predict(np.zeros((len(validation), 1))))
    feature_summary = {
        "vocabulary_size": len(tfidf.vectorizer_.vocabulary_),
        "fit_pairs": tfidf.n_training_pairs_, "fit_documents": tfidf.n_fit_documents_,
        "block_order": list(TEXT_COLUMNS),
    }
    for split, inputs in (("train", train_inputs), ("validation", validation_inputs)):
        matrix = pipeline.named_steps["features"].transform(inputs)
        feature_summary[split] = describe_sparse_matrix(matrix)
        del matrix
    if vocabulary_before != tfidf.vectorizer_.vocabulary_ or not np.array_equal(idf_before, tfidf.vectorizer_.idf_):
        raise RuntimeError("Từ vựng/IDF đã thay đổi khi transform validation.")
    evaluation_seconds = perf_counter() - evaluation_started
    metrics_dir = output_dir / "metrics" / run_name
    figures_dir = output_dir / "figures" / run_name
    errors_dir = output_dir / "error_analysis" / run_name
    artifact_dir = model_dir / run_name
    for directory in (metrics_dir, figures_dir, errors_dir, artifact_dir):
        directory.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "pipeline.joblib"
    joblib.dump(pipeline, artifact_path, compress=3)
    restored = load_pipeline(artifact_path)
    reload_labels_equal = np.array_equal(restored.predict(validation_inputs), predictions)
    reload_probabilities_equal = np.array_equal(restored.predict_proba(validation_inputs), probabilities)
    if not (reload_labels_equal and reload_probabilities_equal):
        raise RuntimeError("Pipeline sau khi tải lại không cho dự đoán/xác suất giống trước khi lưu.")
    probability_index = list(pipeline.classes_).index(1)
    rows = pd.DataFrame({"source_row": validation.index}, index=validation.index)
    for column in ("id", "uit_id", *TEXT_COLUMNS):
        if column in validation:
            rows[column] = validation[column]
    rows["y_true"], rows["y_pred"] = y_validation, predictions
    rows["probability_unanswerable"] = probabilities[:, probability_index]
    rows["error_type"] = np.select(
        [(y_validation == 1) & (predictions == 0), (y_validation == 0) & (predictions == 1)],
        ["FN", "FP"], default="correct",
    )
    rows.to_csv(metrics_dir / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    for error_type in ("FN", "FP"):
        rows.loc[rows.error_type.eq(error_type)].sort_values(
            "probability_unanswerable", ascending=error_type == "FN",
        ).to_csv(errors_dir / f"validation_{error_type.lower()}.csv", index=False, encoding="utf-8-sig")
    report = metrics["classification_report"]
    pd.DataFrame({name: report[name] for name in ("answerable", "unanswerable", "macro avg", "weighted avg")}).T.to_csv(
        metrics_dir / "classification_report.csv", encoding="utf-8-sig", index_label="class",
    )
    pd.DataFrame(metrics["confusion_matrix"], index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
        metrics_dir / "confusion_matrix.csv", encoding="utf-8-sig", index_label="true_label",
    )
    _save_confusion_matrix(metrics["confusion_matrix"], figures_dir / "confusion_matrix.png")
    coefficients = pd.DataFrame({
        "feature": tfidf.get_feature_names_out(),
        "coefficient_class_1": pipeline.named_steps["classifier"].coef_[0],
    })
    pd.concat([
        coefficients.nsmallest(20, "coefficient_class_1"),
        coefficients.nlargest(20, "coefficient_class_1"),
    ]).to_csv(metrics_dir / "top_coefficients.csv", index=False, encoding="utf-8-sig")
    examples = []
    for _, row in rows.groupby("y_true", sort=True).head(2).iterrows():
        result = predict_answerability(row.question, row.context, restored)
        if result["label"] != row.y_pred:
            raise RuntimeError("API dự đoán một cặp không khớp dự đoán theo batch.")
        examples.append({
            "source_row": int(row.source_row), "question": row.question, "context": row.context,
            "y_true": int(row.y_true), **result,
        })
    _write_json(metrics_dir / "reload_prediction_examples.json", {"examples": examples})
    all_metrics = {"logistic_regression": metrics, "dummy_most_frequent": dummy_metrics}
    _write_json(metrics_dir / "metrics.json", all_metrics)
    _write_json(metrics_dir / "feature_summary.json", feature_summary)
    score_names = ("accuracy", "precision_class_1", "recall_class_1", "f1_class_1", "macro_f1")
    summary = pd.DataFrame([
        {"model": name, **{score: values[score] for score in score_names}}
        for name, values in all_metrics.items()
    ])
    summary.to_csv(metrics_dir / "comparison.csv", index=False, encoding="utf-8-sig")
    packages = {package: version(package) for package in (
        "pandas", "numpy", "scipy", "scikit-learn", "pyarrow", "joblib", "matplotlib",
    )}
    if PREPROCESSING_PRESETS[config.preprocessing].word_segmentation:
        packages.update({package: version(package) for package in ("underthesea", "underthesea_core")})
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "run_name": run_name,
        "source_code": _source_metadata(),
        "python": platform.python_version(), "packages": packages,
        "config": asdict(config), "preprocessing_config": asdict(PREPROCESSING_PRESETS[config.preprocessing]),
        "protocol": {
            "fit_split": "train", "evaluation_split": "validation", "test_used": False,
            "threshold": 0.5, "threshold_tuned": False, "hyperparameter_search": False,
            "sampling": "all rows or stratified subset within each original split; original order retained",
            "tfidf_documents": "train questions followed by train contexts; repeated contexts retained",
            "token_pattern": r"(?u)\b\w+\b", "vectorizer_lowercase": False,
            "scaler": "none; L2-normalized TF-IDF per block", "classifier_regularization": "L2",
            "label_mapping": {"0": "answerable", "1": "unanswerable"},
        },
        "datasets": {
            split: {
                "source_file": _display_path(paths[split]), "sha256": source_hashes[split],
                "source_rows": len(datasets[split]), "used_rows": len(frame),
                "label_counts": {str(label): int(np.count_nonzero(labels == label)) for label in (0, 1)},
                "selected_source_rows": frame.index.tolist() if len(frame) != len(datasets[split]) else None,
            }
            for split, frame, labels in (("train", train, y_train), ("validation", validation, y_validation))
        },
        "verification": {
            "idf_and_vocabulary_unchanged_after_validation": True,
            "reload_labels_identical_on_all_validation": bool(reload_labels_equal),
            "reload_probabilities_identical_on_all_validation": bool(reload_probabilities_equal),
            "single_pair_api_matches_batch": True,
        },
        "classifier_n_iter": pipeline.named_steps["classifier"].n_iter_.tolist(),
        "fit_seconds": fit_seconds, "evaluation_and_feature_audit_seconds": evaluation_seconds,
        "total_seconds": perf_counter() - started,
        "artifact": {"path": _display_path(artifact_path), "sha256": _sha256(artifact_path)},
    }
    if any(_sha256(path) != source_hashes[split] for split, path in paths.items()):
        raise RuntimeError("Dữ liệu nguồn đã thay đổi trong lúc thực nghiệm.")
    _write_json(metrics_dir / "manifest.json", manifest)
    print(summary.to_string(index=False), flush=True)
    print(f"Pipeline: {artifact_path}\nBáo cáo: {metrics_dir}", flush=True)
    return {
        "run_name": run_name, "metrics": metrics, "dummy_metrics": dummy_metrics,
        "feature_summary": feature_summary, "pipeline_path": str(artifact_path),
        "metrics_dir": str(metrics_dir), "manifest": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = BaselineConfig()
    parser.add_argument("--data-dir", type=Path, help="Thư mục processed; chỉ đọc train/validation.parquet.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--run-name", default=BASELINE_RUN_NAME)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--preprocessing", choices=tuple(PREPROCESSING_PRESETS), default=defaults.preprocessing)
    parser.add_argument("--max-features", type=int, default=defaults.max_features)
    parser.add_argument("--min-df", type=int, default=defaults.min_df)
    parser.add_argument("--ngram-max", type=int, choices=[1, 2], default=defaults.ngram_range[1])
    parser.add_argument("--C", type=float, default=defaults.C)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--max-iter", type=int, default=defaults.max_iter)
    args = parser.parse_args()
    config = replace(
        defaults, preprocessing=args.preprocessing, max_features=args.max_features,
        min_df=args.min_df, ngram_range=(1, args.ngram_max), C=args.C,
        class_weight=None if args.class_weight == "none" else args.class_weight,
        max_iter=args.max_iter,
    )
    paths = {
        split: args.data_dir / f"{split}.parquet" if args.data_dir else PROCESSED_PATHS[split]
        for split in ("train", "validation")
    }
    try:
        run_baseline(config, paths, args.output_dir, args.model_dir, args.run_name, args.train_limit, args.validation_limit)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Không thể hoàn thành baseline: {error}\n")


if __name__ == "__main__":
    main()
