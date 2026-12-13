"""Evidence preservation, leakage controls, bounded extrapolation and deployment gates."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from scripts.run_improved import combine, publish_run, weights
from scripts.run_experiments import run_experiments
from src.config import ExperimentConfig
from scripts.audit_training import trace_case
from src.data import extract_labels
from src.augmentation import annotated_crops, controlled_facts, exclude_pairs, pair_key
from src.evidence import EvidenceVectorizer, build_evidence_pipeline
from src.train import ThresholdClassifier


class EvidenceTests(unittest.TestCase):
    def test_augmented_labels_agree_with_processed_label_mirror(self):
        original = pd.DataFrame({"question": ["Ở đâu?"], "context": ["Tại Huế."],
                                 "is_impossible": [0], "label": [0]})
        augmented = controlled_facts("dev").iloc[:5]
        result = combine(original, augmented.iloc[:2], augmented.iloc[2:])
        np.testing.assert_array_equal(extract_labels(result), result.is_impossible)
        self.assertFalse(result.label.isna().any())
        sample = pd.DataFrame({"source_kind": ["original", "annotation_crop", "controlled_fact", "controlled_fact"],
                               "is_impossible": [0, 1, 0, 1]})
        np.testing.assert_array_equal(weights(sample, 3.), [1., .5, 6., 3.])

    def test_bounded_numeric_features_on_short_and_very_long_contexts(self):
        fit = pd.DataFrame({"question": ["Nhóm có bao nhiêu thành viên?", "Nhóm ở đâu?"],
                            "context": ["Nhóm có 20 thành viên.", "Nhóm ở Huế."]})
        features = EvidenceVectorizer(min_df=1).fit(fit)
        probe = pd.DataFrame({"question": ["Nhóm có bao nhiêu thành viên?"] * 2,
                              "context": ["2010", "Nhóm có 20 thành viên. " * 100]})
        with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("dense")):
            matrix = features.transform(probe)
        self.assertTrue(sparse.issparse(matrix))
        numeric = matrix[:, 5 * len(features.vectorizer_.vocabulary_):]
        self.assertTrue(np.isfinite(matrix.data).all())
        self.assertTrue((numeric.data >= 0).all() and (numeric.data <= 1).all())
        self.assertFalse(any("length_ratio" in name for name in features.get_feature_names_out()))
        self.assertEqual(matrix.shape[1], len(features.get_feature_names_out()))

    def test_pair_interactions_change_when_evidence_is_removed_without_refitting(self):
        fit = controlled_facts("dev").iloc[:45]
        features = EvidenceVectorizer(min_df=1).fit(fit)
        vocabulary = features.vectorizer_.vocabulary_.copy()
        idf = features.vectorizer_.idf_.copy()
        probe = pd.DataFrame({"question": ["Nhóm có bao nhiêu thành viên?"] * 2,
                              "context": ["Nhóm có 20 thành viên.", "Được thành lập năm 2010."]})
        matrix = features.transform(probe)
        self.assertGreater((matrix[0] != matrix[1]).nnz, 0)
        changed = probe.assign(answers="FORBIDDEN", label=1, is_impossible=1)
        self.assertEqual((matrix != features.transform(changed)).nnz, 0)
        features.transform(probe.assign(question="TOKEN_ONLY_IN_EVALUATION"))
        self.assertEqual(vocabulary, features.vectorizer_.vocabulary_)
        np.testing.assert_array_equal(idf, features.vectorizer_.idf_)

    def test_controlled_evidence_and_separation_and_pair_exclusion(self):
        splits = {name: controlled_facts(name) for name in ("train", "dev", "evaluation")}
        keys = {}
        for name, frame in splits.items():
            keys[name] = {pair_key(q, c) for q, c in zip(frame.question, frame.context)}
            positive = frame.loc[frame.is_impossible.eq(0)]
            self.assertTrue(all(e in c for e, c in zip(positive.evidence, positive.context)))
            self.assertEqual(set(frame.is_impossible), {0, 1})
        self.assertFalse(keys["train"] & keys["dev"])
        self.assertFalse(keys["train"] & keys["evaluation"])
        frame = splits["train"]
        key = pair_key(frame.question.iloc[0], frame.context.iloc[0])
        filtered = exclude_pairs(frame, {key})
        self.assertFalse(any(pair_key(q, c) == key for q, c in zip(filtered.question, filtered.context)))
        # A negated statement may still answer a yes/no question.
        self.assertTrue(splits["evaluation"].loc[splits["evaluation"].category.eq("supported_negation"), "is_impossible"].eq(0).all())

    def test_crops_recover_offset_and_preserve_evidence_and_source(self):
        context = "Thông báo đầu tiên. Nhóm Trúc có 25 thành viên. Nhóm Trúc đang hoạt động. Ghi chú cuối. Một ghi chú khác."
        frame = pd.DataFrame({"question": ["Nhóm Trúc có bao nhiêu thành viên?", "Nhóm Trúc ở đâu?"],
                              "context": [context] * 2, "is_impossible": [0, 1],
                              "answers": [{"text": ["25"], "answer_start": [-100]}, {"text": [], "answer_start": []}]})
        original = frame.copy(deep=True)
        crops = annotated_crops(frame, limit=10)
        self.assertEqual(len(crops), 2)
        positive = crops.loc[crops.is_impossible.eq(0)].iloc[0]
        self.assertIn(positive.evidence, positive.context)
        self.assertLess(len(positive.context), len(context))
        self.assertEqual(set(crops.source_row), {0, 1})
        pd.testing.assert_frame_equal(original, frame)

    def test_new_pipeline_roundtrip_keeps_threshold_and_scores(self):
        frame = controlled_facts("dev").iloc[:90]
        base = build_evidence_pipeline(C=.3).fit(frame[["question", "context"]], frame.is_impossible)
        model = ThresholdClassifier.from_fitted(base, .4)
        trace = trace_case(model, frame.question.iloc[1], frame.context.iloc[1])
        self.assertTrue(trace["relation_features"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            with patch.object(EvidenceVectorizer, "fit", side_effect=AssertionError("refit")):
                np.testing.assert_array_equal(model.predict(frame), restored.predict(frame))
                np.testing.assert_array_equal(model.predict_proba(frame), restored.predict_proba(frame))

    def test_failed_acceptance_cannot_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "selection.json").write_text(json.dumps({"acceptance": {"passed": False}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Acceptance gates failed"):
                publish_run(root)

    def test_legacy_suite_cannot_silently_replace_improved_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            frame = controlled_facts("dev").iloc[:20]
            paths = {split: data / f"{split}.parquet" for split in ("train", "validation")}
            for path in paths.values():
                frame.to_parquet(path, index=False)
            selected = root / "current" / "pipeline.joblib"
            selected.parent.mkdir()
            selected.write_bytes(b"retained-current-model")
            (selected.parent / "selection.json").write_text(
                json.dumps({"training_scheme": "evidence_augmentation_v1"}), encoding="utf-8")
            with patch("scripts.run_experiments.SELECTED_MODEL_PATH", selected):
                result = run_experiments(paths, root / "reports", root / "models",
                                         plan=[("reference", None, "reference", ExperimentConfig(min_df=1))])
            self.assertEqual(selected.read_bytes(), b"retained-current-model")
            self.assertIn("publication_skipped_reason", result["selection"])


if __name__ == "__main__":
    unittest.main()
