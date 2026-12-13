"""Train evidence-aware candidates, evaluate acceptance gates, and optionally publish.

Thresholds/configurations use a context-grouped holdout INSIDE original train.
Original validation and a separate controlled suite are acceptance audits only.
No test file is read. Known user regressions are excluded from augmentation.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from scripts.audit_training import challenge_cases
from scripts.run_baseline import _display_path, _sha256, _source_metadata, _write_json
from scripts.run_experiments import export_evaluation
from src.augmentation import annotated_crops, controlled_facts, exclude_pairs, pair_key
from src.config import MODELS_DIR, PROCESSED_PATHS, RESULTS_DIR, SELECTED_MODEL_PATH, TEXT_COLUMNS
from src.data import extract_labels, load_split
from src.evaluate import evaluate_predictions
from src.evidence import EvidenceVectorizer
from src.predict import load_pipeline, predict_answerability
from src.train import ThresholdClassifier


def summary(metrics):
    return {key: metrics[key] for key in ("n_samples", "accuracy", "macro_f1", "precision_class_1",
                                          "recall_class_1", "f1_class_1", "tn", "fp", "fn", "tp")}


def combine(original, crops, controlled):
    extract_labels(original)
    original = original.copy()
    original["source_kind"] = "original"
    combined = pd.concat([original, crops, controlled], ignore_index=True, sort=False)
    # Processed rows have a mirrored label column; new rows must have it too.
    combined["label"] = combined.is_impossible.astype("int64")
    return combined


def weights(frame, controlled_weight):
    result = frame.source_kind.map({"original": 1., "annotation_crop": .5,
                                     "controlled_fact": controlled_weight}).to_numpy(dtype=float, copy=True)
    # Controlled counterfactuals outnumber supports; keep positive evidence influential.
    result[frame.source_kind.eq("controlled_fact") & frame.is_impossible.eq(0)] *= 2.
    return result


def group_report(frame, predictions):
    rows = frame.copy()
    rows["y_pred"] = predictions
    return {str(category): summary(evaluate_predictions(extract_labels(part), part.y_pred))
            for category, part in rows.groupby("category", sort=True)}


def select_joint_threshold(long_labels, long_scores, short_labels, short_scores):
    candidates = []
    for threshold in np.linspace(.1, .8, 29):
        a = summary(evaluate_predictions(long_labels, long_scores >= threshold))
        b = summary(evaluate_predictions(short_labels, short_scores >= threshold))
        candidates.append({"threshold": float(threshold), "long": a, "short": b,
                           "objective": .7 * a["macro_f1"] + .3 * b["macro_f1"]})
    best = max(candidates, key=lambda r: (r["objective"], r["long"]["macro_f1"], -abs(r["threshold"] - .5)))
    return best, candidates


def publish_run(run_dir):
    """Publish a checked artifact, retaining an exact backup of the previous model."""
    run_dir = Path(run_dir).resolve()
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    if not selection["acceptance"]["passed"]:
        raise ValueError("Acceptance gates failed; selected model will not be replaced.")
    artifact = Path(selection["artifact"]["path"])
    if _sha256(artifact) != selection["artifact"]["sha256"]:
        raise ValueError("Candidate artifact no longer matches the evaluated artifact.")
    previous = selection["previous_selected"]
    if _sha256(SELECTED_MODEL_PATH) != previous["sha256"]:
        raise ValueError("Current model changed after the comparison; run a new acceptance audit.")
    for split, source in selection["datasets"].items():
        if _sha256(PROCESSED_PATHS[split]) != source["sha256"]:
            raise ValueError("Source data changed after evaluation.")
    for filename, expected in selection["source_code"].items():
        if filename.startswith("src/") and _sha256(Path(filename)) != expected:
            raise ValueError("Model implementation changed after evaluation; run a new acceptance audit.")
    backup = artifact.parent / "previous_selected"
    backup.mkdir(exist_ok=True)
    shutil.copy2(SELECTED_MODEL_PATH, backup / "pipeline.joblib")
    metadata = SELECTED_MODEL_PATH.parent / "selection.json"
    if metadata.is_file():
        shutil.copy2(metadata, backup / "selection.json")
    temporary = SELECTED_MODEL_PATH.with_suffix(".joblib.pending")
    shutil.copy2(artifact, temporary)
    restored = load_pipeline(temporary)
    regression = pd.DataFrame(challenge_cases(), columns=["case", "question", "context", "is_impossible"])
    saved = pd.read_csv(run_dir / "regression_predictions.csv")
    if not np.array_equal(restored.predict(regression[list(TEXT_COLUMNS)]), saved.y_pred):
        raise ValueError("Candidate failed reload verification during publication.")
    temporary.replace(SELECTED_MODEL_PATH)
    selection["published_artifact"] = {"path": _display_path(SELECTED_MODEL_PATH), "sha256": _sha256(SELECTED_MODEL_PATH)}
    selection["backup"] = _display_path(backup)
    _write_json(metadata, selection)
    _write_json(run_dir / "selection.json", selection)
    write_summary(selection)
    print("Published", SELECTED_MODEL_PATH, "backup", backup, flush=True)
    return selection


def write_summary(selection):
    directory = RESULTS_DIR / "metrics" / "improved"
    directory.mkdir(parents=True, exist_ok=True)
    groups = selection["controlled_evaluation"]["new"]
    summary_report = {
        "name": selection["name"], "threshold": selection["threshold"],
        "report_directory": selection["report_directory"],
        "previous_validation": selection["previous_selected"]["validation_metrics"],
        "current_validation": summary(selection["validation_metrics"]),
        "controlled_groups": groups,
        "controlled_total": sum(m["n_samples"] for m in groups.values()),
        "controlled_correct": sum(m["tn"] + m["tp"] for m in groups.values()),
        "regression_correct": selection["regression_correct"], "regression_total": selection["regression_total"],
        "augmentation": selection["augmentation"], "acceptance": selection["acceptance"],
        "published_artifact": selection["published_artifact"], "backup": selection.get("backup"),
        "protocol": selection["protocol"],
        "limitations": ["Controlled data are artificial and their evaluation has been inspected during development.",
                        "Regression cases were previously observed and are not an independent benchmark.",
                        "Original test has no verified gold; no independent test claim.",
                        "Output probabilities have not been independently calibrated."],
    }
    regression = pd.read_csv(Path(selection["report_directory"]) / "regression_predictions.csv")
    summary_report["failed_regressions"] = regression.loc[
        regression.y_pred.ne(regression.is_impossible), ["case", "question", "context", "is_impossible", "y_pred"]
    ].to_dict(orient="records")
    if summary_report["failed_regressions"]:
        summary_report["limitations"].append(
            f"{len(summary_report['failed_regressions'])} observed regression cases still fail; see failed_regressions.")
    _write_json(directory / "latest_summary.json", summary_report)
    return summary_report


def run_improved():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_dir = RESULTS_DIR / "metrics" / "improved" / stamp
    model_dir = MODELS_DIR / "improved" / stamp
    data_dir = PROCESSED_PATHS["train"].parent.parent / "interim" / "evidence_augmentation" / stamp
    for directory in (report_dir, model_dir, data_dir):
        directory.mkdir(parents=True, exist_ok=False)
    train, validation = (load_split(PROCESSED_PATHS[s]).reset_index(drop=True) for s in ("train", "validation"))
    data_hashes = {s: {"path": _display_path(PROCESSED_PATHS[s]), "sha256": _sha256(PROCESSED_PATHS[s])}
                   for s in ("train", "validation")}
    old = load_pipeline()
    old_hash = _sha256(SELECTED_MODEL_PATH)
    old_metrics = evaluate_predictions(extract_labels(validation), old.predict(validation[list(TEXT_COLUMNS)]))
    regression = pd.DataFrame(challenge_cases(), columns=["case", "question", "context", "is_impossible"])
    evaluation = controlled_facts("evaluation")
    excluded = {pair_key(q, c) for frame in (regression, evaluation)
                for q, c in zip(frame.question, frame.context)}
    fit_positions, dev_positions = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                                        .split(train, groups=train.context))
    fit, dev = train.iloc[fit_positions].copy(), train.iloc[dev_positions].copy()
    if set(fit.context) & set(dev.context):
        raise RuntimeError("Context leakage across internal train split.")
    controlled_train = exclude_pairs(controlled_facts("train"), excluded)
    controlled_dev = controlled_facts("dev")
    crops_fit = exclude_pairs(annotated_crops(fit, limit=4500), excluded)
    crops_dev = annotated_crops(dev, limit=1000)
    augmented_fit = combine(fit, crops_fit, controlled_train)
    short_dev = pd.concat([crops_dev, controlled_dev], ignore_index=True, sort=False)
    short_dev = short_dev.drop_duplicates(["question", "context"]).reset_index(drop=True)
    print("Internal fit:", len(fit), "+ crops", len(crops_fit), "+ controlled", len(controlled_train), flush=True)
    print("Internal long dev:", len(dev), "; short dev:", len(short_dev), flush=True)
    features = EvidenceVectorizer()
    x_fit = features.fit_transform(augmented_fit[list(TEXT_COLUMNS)])
    x_long = features.transform(dev[list(TEXT_COLUMNS)])
    x_short = features.transform(short_dev[list(TEXT_COLUMNS)])
    candidates = []
    for C in (.3, 1., 3.):
        for controlled_weight in (1., 3.):
            classifier = LogisticRegression(C=C, solver="liblinear", max_iter=5000, random_state=42)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                classifier.fit(x_fit, extract_labels(augmented_fit), sample_weight=weights(augmented_fit, controlled_weight))
            chosen, grid = select_joint_threshold(
                extract_labels(dev), classifier.predict_proba(x_long)[:, 1],
                extract_labels(short_dev), classifier.predict_proba(x_short)[:, 1])
            item = {"C": C, "controlled_weight": controlled_weight, **chosen}
            candidates.append(item)
            print("Candidate", json.dumps(item), flush=True)
    winner = max(candidates, key=lambda r: (r["objective"], r["long"]["macro_f1"], -r["C"]))
    _write_json(report_dir / "internal_selection.json", {"candidates": candidates, "winner": winner})
    del x_fit, x_long, x_short, features
    crops_full = exclude_pairs(annotated_crops(train, limit=6000), excluded)
    full = combine(train, crops_full, controlled_train)
    for name, frame in (("train_crops", crops_full), ("train_controlled", controlled_train),
                        ("dev_controlled", controlled_dev), ("evaluation_controlled", evaluation)):
        frame.to_parquet(data_dir / f"{name}.parquet", index=False)
    if any(pair_key(q, c) in excluded for q, c in zip(full.question, full.context)):
        raise RuntimeError("Evaluation or regression pair leaked into fitting.")
    print("Refit full training rows:", len(full), flush=True)
    features = EvidenceVectorizer()
    matrix = features.fit_transform(full[list(TEXT_COLUMNS)])
    classifier = LogisticRegression(C=winner["C"], solver="liblinear", max_iter=5000, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(matrix, extract_labels(full), sample_weight=weights(full, winner["controlled_weight"]))
    pipeline = ThresholdClassifier.from_fitted(Pipeline([("features", features), ("classifier", classifier)]), winner["threshold"])
    pipeline.model_name_ = "evidence_logreg_v1"
    artifact = model_dir / "pipeline.joblib"
    joblib.dump(pipeline, artifact, compress=3)
    restored = load_pipeline(artifact)
    validation_scores = pipeline.predict_proba(validation[list(TEXT_COLUMNS)])[:, 1]
    if not np.array_equal(validation_scores, restored.predict_proba(validation[list(TEXT_COLUMNS)])[:, 1]):
        raise RuntimeError("Saved pipeline changed validation scores.")
    new_metrics = export_evaluation(validation, pipeline.predict(validation[list(TEXT_COLUMNS)]), validation_scores,
                                     "probability", report_dir / "selected")
    examples = []
    for position, row in validation.groupby("is_impossible", sort=True).head(2).iterrows():
        examples.append({"source_row": int(position), "question": row.question, "context": row.context,
                         "y_true": int(row.is_impossible),
                         **predict_answerability(row.question, row.context, pipeline)})
    _write_json(report_dir / "selected" / "prediction_examples.json", {"examples": examples})
    regression["y_pred"] = pipeline.predict(regression[list(TEXT_COLUMNS)])
    regression["probability_unanswerable"] = pipeline.predict_proba(regression[list(TEXT_COLUMNS)])[:, 1]
    regression.to_csv(report_dir / "regression_predictions.csv", index=False, encoding="utf-8-sig")
    evaluation["y_pred"] = pipeline.predict(evaluation[list(TEXT_COLUMNS)])
    evaluation["probability_unanswerable"] = pipeline.predict_proba(evaluation[list(TEXT_COLUMNS)])[:, 1]
    evaluation.to_csv(report_dir / "challenge_predictions.csv", index=False, encoding="utf-8-sig")
    groups = group_report(evaluation, evaluation.y_pred)
    old_groups = group_report(evaluation, old.predict(evaluation[list(TEXT_COLUMNS)]))
    regression_correct = int((regression.y_pred == regression.is_impossible).sum())
    checks = {
        "validation_macro_f1_within_half_percentage_point": new_metrics["macro_f1"] >= old_metrics["macro_f1"] - .005,
        "validation_recall_not_lower": new_metrics["recall_class_1"] >= old_metrics["recall_class_1"],
        "controlled_each_category_accuracy_at_least_80_percent": all(m["accuracy"] >= .8 for m in groups.values()),
        "known_regressions_at_least_14_of_16": regression_correct >= 14,
        "user_three_examples_correct": bool((regression.iloc[:3].y_pred == regression.iloc[:3].is_impossible).all()),
    }
    selection = {
        "name": "evidence_logreg_v1", "training_scheme": "evidence_augmentation_v1",
        "config": {"C": winner["C"], "controlled_weight": winner["controlled_weight"],
                   "controlled_positive_multiplier": 2.,
                   "crop_weight": .5, "features": "bounded_evidence_and_sparse_pair_interactions"},
        "threshold": winner["threshold"], "score_kind": "probability", "full_data": True,
        "artifact": {"path": _display_path(artifact), "sha256": _sha256(artifact)},
        "report_directory": _display_path(report_dir),
        "previous_selected": {"sha256": old_hash, "validation_metrics": summary(old_metrics)},
        "validation_metrics": new_metrics,
        "controlled_evaluation": {"new": groups, "previous": old_groups},
        "regression_correct": regression_correct, "regression_total": len(regression),
        "acceptance": {"passed": all(checks.values()), "checks": checks},
        "datasets": data_hashes,
        "augmentation": {"directory": _display_path(data_dir), "annotation_crops": len(crops_full),
                         "controlled_training": len(controlled_train), "controlled_evaluation": len(evaluation),
                         "positive_crop_labels": "Inherited annotations; exact answer and question anchor checks, not manual semantic verification",
                         "controlled_labels": "Explicit checked fictional facts and reviewed counterfactual templates",
                         "hashes": {p.name: _sha256(p) for p in sorted(data_dir.glob("*.parquet"))}},
        "protocol": {"fit": "original train plus train-only augmentation", "configuration_and_threshold_selection": "context-grouped holdout inside train",
                     "validation": "historical acceptance benchmark, not independent test",
                     "controlled_evaluation": "held-out fictional entities and phrasing; artificial diagnostic suite",
                     "regression": "previously observed cases; acceptance only, excluded from fit",
                     "test_used": False, "calibration_verified": False},
        "validation_is_selection_data": True, "validation_used_for_threshold_tuning": False,
        "independent_test_metrics_available": False,
        "refit_on_train_plus_validation": False,
        "source_code": _source_metadata(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib")},
    }
    for split in data_hashes:
        if _sha256(PROCESSED_PATHS[split]) != data_hashes[split]["sha256"]:
            raise RuntimeError("Source data changed during training.")
    _write_json(report_dir / "selection.json", selection)
    print("VALIDATION OLD", summary(old_metrics), flush=True)
    print("VALIDATION NEW", summary(new_metrics), flush=True)
    print("GROUPS", groups, flush=True)
    print("REGRESSIONS", regression_correct, "/", len(regression), flush=True)
    print("ACCEPTANCE", selection["acceptance"], flush=True)
    print("REPORT_DIR", report_dir, flush=True)
    return report_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-run", type=Path, help="Publish an existing run only if all acceptance gates passed.")
    args = parser.parse_args()
    if args.publish_run:
        publish_run(args.publish_run)
    else:
        run_improved()


if __name__ == "__main__":
    main()
