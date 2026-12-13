"""Audit data alignment, saved training, and Q/C behavior without publishing a model.

Run: python -X utf8 -m scripts.audit_training --refit
Handwritten cases diagnose failures; they are never used for fitting or tuning.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit

from src.config import (
    BASELINE_MODEL_PATH, DATASET_PATHS, ExperimentConfig, MODELS_DIR, PROCESSED_PATHS, RESULTS_DIR,
    SELECTED_MODEL_PATH, TEXT_COLUMNS,
)
from src.data import extract_labels
from src.evaluate import evaluate_predictions
from src.predict import load_pipeline
from src.train import build_experiment_pipeline, class_one_scores, train_model


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compact(metrics):
    return {key: metrics[key] for key in (
        "n_samples", "accuracy", "macro_f1", "precision_class_1",
        "recall_class_1", "f1_class_1", "tn", "fp", "fn", "tp",
    )}


def audit_split(split):
    raw = pq.read_table(DATASET_PATHS[split])
    processed = pq.read_table(PROCESSED_PATHS[split])
    frame = processed.to_pandas().reset_index(drop=True)
    labels = extract_labels(frame)
    evidence_flags, offsets, mismatches, missing_answer_text = [], 0, [], 0
    for position, row in enumerate(frame.itertuples(index=False)):
        annotation = row.answers
        texts = annotation.get("text", []) if isinstance(annotation, dict) else []
        starts = annotation.get("answer_start", []) if isinstance(annotation, dict) else []
        evidence_flags.append(any(isinstance(text, str) and bool(text.strip()) for text in texts))
        if not row.is_impossible and not any(
            isinstance(text, str) and text.strip() and text in row.context for text in texts
        ):
            missing_answer_text += 1
        for text, start in zip(texts, starts):
            if not isinstance(text, str) or not text.strip():
                continue
            offsets += 1
            if row.context[int(start):int(start) + len(text)] != text:
                mismatches.append({"source_row": position, "question": row.question,
                                   "answer": text, "answer_start": int(start),
                                   "actual_span": row.context[int(start):int(start) + len(text)]})
    evidence_flags = np.asarray(evidence_flags)
    return frame, {
        "rows": len(frame), "labels": {str(v): int((labels == v).sum()) for v in (0, 1)},
        "original_columns_and_row_order_preserved": processed.select(raw.column_names).equals(raw),
        "label_column_agrees_with_is_impossible": True,
        "answerable_without_answer_text": int(((labels == 0) & ~evidence_flags).sum()),
        "unanswerable_with_answer_text": int(((labels == 1) & evidence_flags).sum()),
        "answerable_with_no_answer_text_anywhere_in_context": missing_answer_text,
        "answer_offsets_checked": offsets, "answer_offset_mismatches": len(mismatches),
        "answer_offset_mismatch_examples": mismatches[:5],
        "context_character_quantiles": {str(k): float(v) for k, v in
                                        frame.context.str.len().quantile([0, .01, .5, .99, 1]).items()},
        "source_sha256": sha256(DATASET_PATHS[split]),
        "processed_sha256": sha256(PROCESSED_PATHS[split]),
    }


def challenge_cases():
    # These labels concern evidence in the supplied context, not outside knowledge.
    return [
        ("user_unrelated_year", "việt nam có bao nhiêu dân tộc", "được thành lập năm 2010", 1),
        ("user_capital", "việt nam có bao nhiêu dân tộc", "thủ đô việt nam là Hà Nội", 1),
        ("user_supported", "việt nam có bao nhiêu dân tộc", "việt nam có 54 dân tộc anh em", 0),
        ("capital_supported", "Thủ đô của Việt Nam là gì?", "Hà Nội là thủ đô của Việt Nam.", 0),
        ("capital_wrong_attribute", "Thủ đô của Việt Nam là gì?", "Việt Nam có 54 dân tộc.", 1),
        ("year_supported", "Công ty An Bình được thành lập năm nào?", "Công ty An Bình được thành lập năm 2010.", 0),
        ("year_wrong_entity", "Công ty An Bình được thành lập năm nào?", "Công ty Minh Long được thành lập năm 2010.", 1),
        ("year_missing", "Công ty An Bình được thành lập năm nào?", "Công ty An Bình có 2010 nhân viên.", 1),
        ("quantity_supported", "Lớp 10A có bao nhiêu học sinh?", "Lớp 10A có 35 học sinh.", 0),
        ("quantity_missing", "Lớp 10A có bao nhiêu học sinh?", "Lớp 10A được thành lập năm 2010.", 1),
        ("person_supported", "Ai là hiệu trưởng trường Hoa Mai?", "Bà Lan là hiệu trưởng trường Hoa Mai.", 0),
        ("person_missing", "Ai là hiệu trưởng trường Hoa Mai?", "Trường Hoa Mai nằm tại Hà Nội.", 1),
        ("location_supported", "Trường Hoa Mai nằm ở đâu?", "Trường Hoa Mai nằm tại Hà Nội.", 0),
        ("location_wrong_attribute", "Trường Hoa Mai nằm ở đâu?", "Bà Lan là hiệu trưởng trường Hoa Mai.", 1),
        ("explicitly_unknown_quantity", "Lớp 10A có bao nhiêu học sinh?", "Chưa có thông tin về số học sinh của lớp 10A.", 1),
        ("negated_location", "Trường Hoa Mai nằm ở đâu?", "Trường Hoa Mai không nằm ở Hà Nội. Chưa rõ trường nằm ở đâu.", 1),
    ]


def trace_case(model, question, context):
    base = model.estimator_
    features = base.named_steps["features"]
    classifier = base.named_steps["classifier"]
    frame = pd.DataFrame({"question": [question], "context": [context]})
    x = features.transform(frame)
    if hasattr(features, "named_steps"):
        transformed = features.named_steps["preprocessing"].transform(frame)
        union = features.named_steps["vectorizer"]
        relation = union.transformer_list[1][1]
        stats = relation.named_steps["stats"]
        raw = stats.transform(transformed).toarray()[0]  # Only eleven numeric statistics.
        scaled = relation.transform(transformed).toarray()[0]
        names = union.get_feature_names_out()
        details = {name: {"raw": float(raw[i]), "scaled": float(scaled[i]),
                          "train_max_abs": float(relation.named_steps["scale"].max_abs_[i])}
                   for i, name in enumerate(stats.get_feature_names_out())}
    else:
        names = features.get_feature_names_out()
        details = {str(names[i]): {"value": float(v), "bounded_0_1": True}
                   for i, v in zip(x.indices, x.data) if str(names[i]).startswith(("evidence__", "type__"))}
    contributions = x.multiply(classifier.coef_).tocoo()
    ordered = np.argsort(contributions.data)
    logit = float(classifier.decision_function(x)[0])
    probability = float(base.predict_proba(frame)[0, 1])
    if not np.isclose(expit(logit), probability, rtol=0, atol=1e-12):
        raise RuntimeError("Trace does not match model probability.")
    return {
        "question": question, "context": context,
        "context_characters": len(context), "probability_unanswerable": probability,
        "predicted_label": int(model.predict(frame)[0]), "expected_label": 1,
        "intercept": float(classifier.intercept_[0]), "logit": logit,
        "relation_features": details,
        "largest_contributions_toward_answerable": [
            {"feature": str(names[contributions.col[i]]), "logit_contribution": float(contributions.data[i])}
            for i in [j for j in ordered if contributions.data[j] < 0][:8]
        ],
        "largest_contributions_toward_unanswerable": [
            {"feature": str(names[contributions.col[i]]), "logit_contribution": float(contributions.data[i])}
            for i in [j for j in ordered[::-1] if contributions.data[j] > 0][:5]
        ],
        "interpretation_warning": "Linear score decomposition; not a causal explanation or proof of evidence.",
    }


def compare_demo_models(challenge):
    """Compare the actual artifacts offered by the UI; do not select a winner here."""
    options = {
        "selected": SELECTED_MODEL_PATH,
        "baseline_logreg_original": BASELINE_MODEL_PATH,
        "baseline_nb": MODELS_DIR / "experiments" / "baseline_nb" / "pipeline.joblib",
        "baseline_svm": MODELS_DIR / "experiments" / "baseline_svm" / "pipeline.joblib",
    }
    records = []
    for name, path in options.items():
        if not path.is_file():
            continue
        model = load_pipeline(path)
        artifact_hash = sha256(path)
        predictions = model.predict(challenge[list(TEXT_COLUMNS)])
        scores, kind = class_one_scores(model, challenge[list(TEXT_COLUMNS)])
        for i, row in enumerate(challenge.itertuples(index=False)):
            records.append({
                "model": name, "artifact_sha256": artifact_hash, "case": row.case,
                "expected_label": int(row.expected_label), "y_pred": int(predictions[i]),
                "score": float(scores[i]), "score_kind": kind,
                "threshold": float(getattr(model, "threshold", .5 if kind == "probability" else 0)),
                "threshold_is_explicitly_saved": hasattr(model, "threshold"),
                "correct": bool(predictions[i] == row.expected_label),
            })
    return pd.DataFrame(records)


def audit_training(output_dir, refit=False):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a new output directory to preserve the previous audit.")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_hash = sha256(SELECTED_MODEL_PATH)
    frames, checks = {}, {}
    for split in ("train", "validation"):
        frames[split], checks[split] = audit_split(split)
        print(split, json.dumps(checks[split], ensure_ascii=False), flush=True)
    suite_dir = RESULTS_DIR / "metrics" / "experiments"
    suite = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    selection = json.loads((SELECTED_MODEL_PATH.parent / "selection.json").read_text(encoding="utf-8"))
    model = load_pipeline(SELECTED_MODEL_PATH)
    base = model.estimator_
    features = base.named_steps["features"]
    improved = selection.get("training_scheme") == "evidence_augmentation_v1"
    vocabulary = features if improved else features.named_steps["vectorizer"].transformer_list[0][1]
    if improved:
        suite_dir = Path(selection["report_directory"])
        suite = selection
    datasets_match = {split: checks[split]["processed_sha256"] == suite["datasets"][split]["sha256"]
                      for split in frames}
    metrics = {}
    scores = {}
    for split, frame in frames.items():
        predictions = model.predict(frame[list(TEXT_COLUMNS)])
        scores[split] = model.predict_proba(frame[list(TEXT_COLUMNS)])[:, 1]
        metrics[split] = compact(evaluate_predictions(extract_labels(frame), predictions))
        print(split, "metrics", json.dumps(metrics[split]), flush=True)
    recorded = pd.read_csv(suite_dir / "selected" / "validation_predictions.csv", keep_default_na=False)
    validation = frames["validation"]
    prediction_rows_match = (
        np.array_equal(recorded.source_row, np.arange(len(validation)))
        and all(recorded[column].tolist() == validation[column].tolist() for column in TEXT_COLUMNS)
        and np.array_equal(recorded.y_true, extract_labels(validation))
        and np.array_equal(recorded.y_pred, model.predict(validation[list(TEXT_COLUMNS)]))
        and np.allclose(recorded.probability_unanswerable, scores["validation"], rtol=0, atol=1e-12)
    )
    cases = challenge_cases()
    challenge = pd.DataFrame(cases, columns=["case", "question", "context", "expected_label"])
    challenge["y_pred"] = model.predict(challenge[list(TEXT_COLUMNS)])
    challenge["probability_unanswerable"] = model.predict_proba(challenge[list(TEXT_COLUMNS)])[:, 1]
    challenge["correct"] = challenge.expected_label.eq(challenge.y_pred)
    challenge.to_csv(output_dir / "challenge_predictions.csv", index=False, encoding="utf-8-sig")
    compare_demo_models(challenge).to_csv(
        output_dir / "demo_model_comparison.csv", index=False, encoding="utf-8-sig")
    traces = [trace_case(model, q, c) for _, q, c, label in cases[:2] if label == 1]
    if improved:
        all_names = features.get_feature_names_out()
        indices = [i for i, name in enumerate(all_names) if str(name).startswith(("evidence__", "type__"))]
        scalar_names = all_names[indices]
        scalar_weights = base.named_steps["classifier"].coef_[0, indices]
    else:
        relation = features.named_steps["vectorizer"].transformer_list[1][1]
        scalar_names = relation.named_steps["stats"].get_feature_names_out()
        scalar_weights = base.named_steps["classifier"].coef_[0, -len(scalar_names):]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"test_used": False, "selected_artifact_modified": False,
                     "challenge_used_for_fit_or_threshold": False,
                     "challenge_warning": "Handwritten diagnostic cases, not an independent benchmark.",
                     "annotation_warning": "Mechanical consistency does not establish semantic correctness of every annotation."},
        "data_checks": checks,
        "train_validation_shared_contexts": len(set(frames["train"].context) & set(validation.context)),
        "artifact_checks": {
            "path": str(SELECTED_MODEL_PATH), "sha256": model_hash,
            "matches_selection_hash": model_hash == selection["published_artifact"]["sha256"],
            "datasets_match_training_manifest": datasets_match,
            "saved_validation_rows_labels_scores_match": bool(prediction_rows_match),
            "classes": model.classes_.tolist(), "threshold": float(model.threshold),
            "vectorizer_training_pairs": int(vocabulary.n_training_pairs_),
            "classifier_n_iter": base.named_steps["classifier"].n_iter_.tolist(),
            "classifier_max_iter": int(base.named_steps["classifier"].max_iter),
        },
        "metrics": metrics,
        "challenge": {"correct": int(challenge.correct.sum()), "total": len(challenge),
                      "missing_evidence_correct": int((challenge.expected_label.eq(1) & challenge.correct).sum()),
                      "missing_evidence_total": int(challenge.expected_label.eq(1).sum()),
                      "supported_correct": int((challenge.expected_label.eq(0) & challenge.correct).sum()),
                      "supported_total": int(challenge.expected_label.eq(0).sum())},
        "relation_coefficients": dict(zip(scalar_names, map(float, scalar_weights))),
        "example_traces": traces,
        "source_sha256": {str(p): sha256(p) for directory in (Path("src"), Path("scripts"))
                          for p in sorted(directory.glob("*.py"))},
    }
    if refit:
        if improved:
            from scripts.run_improved import combine, weights
            from src.evidence import build_evidence_pipeline
            directory = Path(selection["augmentation"]["directory"])
            for filename, expected in selection["augmentation"]["hashes"].items():
                if sha256(directory / filename) != expected:
                    raise ValueError("Saved augmentation no longer matches its training manifest.")
            full = combine(frames["train"], pd.read_parquet(directory / "train_crops.parquet"),
                           pd.read_parquet(directory / "train_controlled.parquet"))
            settings = selection["config"]
            fit_rows = len(full)
            replica = build_evidence_pipeline(C=settings["C"]).fit(
                full[list(TEXT_COLUMNS)], extract_labels(full),
                classifier__sample_weight=weights(full, settings["controlled_weight"]))
        else:
            config_values = selection["config"].copy()
            for key in ("input_fields", "ngram_range"):
                config_values[key] = tuple(config_values[key])
            config = ExperimentConfig(**config_values)
            settings, fit_rows = asdict(config), len(frames["train"])
            print("Refitting selected configuration on original train; no model will be published.", flush=True)
            replica = train_model(build_experiment_pipeline(config), frames["train"])
        replica_scores = replica.predict_proba(validation[list(TEXT_COLUMNS)])[:, 1]
        report["refit_verification"] = {
            "config": settings, "fit_rows": fit_rows,
            "score_max_absolute_difference": float(np.max(np.abs(replica_scores - scores["validation"]))),
            "scores_match_at_1e_12": bool(np.allclose(replica_scores, scores["validation"], rtol=0, atol=1e-12)),
            "labels_match_at_saved_threshold": bool(np.array_equal(
                replica_scores >= model.threshold, scores["validation"] >= model.threshold)),
        }
    if sha256(SELECTED_MODEL_PATH) != model_hash:
        raise RuntimeError("Selected model changed while auditing.")
    (output_dir / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(challenge[["case", "expected_label", "y_pred", "probability_unanswerable"]].to_string(index=False))
    print("Challenge:", report["challenge"])
    print("Refit:", report.get("refit_verification"))
    print("Audit:", output_dir / "audit.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = args.output_dir or (RESULTS_DIR / "metrics" / "training_audit" /
                                      datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    audit_training(destination, args.refit)


if __name__ == "__main__":
    main()
