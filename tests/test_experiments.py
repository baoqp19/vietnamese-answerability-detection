"""Kiểm thử leakage, ngưỡng, SVM, gold test và thực nghiệm end-to-end."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts.evaluate_test import evaluate_test, main as evaluate_test_main
from scripts.run_experiments import run_experiments
from src.config import ExperimentConfig
from src.experiment_features import PairTextVectorizer, RelationFeatures, build_experiment_features
from src.experiments import experiment_plan, feature_key, select_threshold
from src.predict import load_pipeline, predict_answerability
from src.test_labels import audit_test_labels, load_verified_labels
from src.train import ThresholdClassifier, build_experiment_pipeline, class_one_scores, train_model


def fixture():
    return pd.DataFrame({
        "question": ["Hà Nội ở đâu?", "Ai không đến?", "Huế thuộc nước nào?", "Ngày nào chưa đến?"] * 2,
        "context": ["Hà Nội ở Việt Nam. Có 2 người.", "Hà Nội ở Việt Nam.",
                    "Huế thuộc Việt Nam. Thành phố có sông Hương.", "Có 2 người."] * 2,
        "is_impossible": [0, 1, 0, 1] * 2,
        "id": [str(i) for i in range(8)],
        "answers": [{"text": ["Việt Nam"]}, {"text": []}] * 4,
    })


class ExperimentFeatureTests(unittest.TestCase):
    def test_sublinear_tf_changes_features_and_cache_key(self):
        frame = pd.DataFrame({"question": ["a a a b", "a b"], "context": ["a b b", "b b a"]})
        linear = ExperimentConfig(min_df=1, sublinear_tf=False, relational=True)
        logarithmic = replace(linear, sublinear_tf=True)
        a, b = build_experiment_features(linear), build_experiment_features(logarithmic)
        self.assertNotEqual(feature_key(linear), feature_key(logarithmic))
        self.assertGreater((a.fit_transform(frame) != b.fit_transform(frame)).nnz, 0)
        union = a.named_steps["vectorizer"]
        self.assertFalse(union.transformer_list[0][1].vectorizer_.sublinear_tf)
        stats = union.transformer_list[1][1].named_steps["stats"]
        self.assertFalse(stats.vectorizer_.sublinear_tf)

    def test_bow_char_and_one_sided_probes_remain_sparse_and_exclude_metadata(self):
        frame = fixture()
        for config in (ExperimentConfig(representation="bow", min_df=1),
                       ExperimentConfig(analyzer="char", ngram_range=(3, 5), min_df=1),
                       ExperimentConfig(input_fields=("question",), min_df=1),
                       ExperimentConfig(input_fields=("context",), min_df=1)):
            with self.subTest(config=config):
                transformer = build_experiment_features(config)
                with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("dense")):
                    matrix = transformer.fit_transform(frame)
                changed = frame.copy()
                changed["answers"], changed["id"] = "forbidden_metadata", "forbidden_id"
                self.assertEqual((matrix != transformer.transform(changed)).nnz, 0)
                self.assertTrue(sparse.issparse(matrix))
                self.assertTrue(np.isfinite(matrix.data).all())
                self.assertTrue((matrix.data >= 0).all())
                names = transformer.named_steps["vectorizer"].get_feature_names_out()
                for field in config.input_fields:
                    self.assertTrue(any(name.startswith(field + "__") for name in names))
        q = PairTextVectorizer(min_df=1, input_fields=("question",)).fit(frame)
        self.assertNotIn("Hương", q.vectorizer_.vocabulary_)

    def test_relation_values_idf_and_sentence_matching(self):
        train = pd.DataFrame({"question": ["a b", "b c"], "context": ["a b. c", "b c. a"]})
        stats = RelationFeatures(min_df=1).fit(train)
        original_idf = stats.vectorizer_.idf_.copy()
        matrix = stats.transform(pd.DataFrame({"question": ["a b", "never_seen"], "context": ["a b. c", "a"]}))
        values = dict(zip(stats.NAMES, matrix.getrow(0).toarray().ravel()))
        self.assertAlmostEqual(values["question_coverage"], 1)
        self.assertAlmostEqual(values["context_coverage"], 2 / 3)
        self.assertAlmostEqual(values["jaccard"], 2 / 3)
        self.assertAlmostEqual(values["max_sentence_cosine"], 1)
        self.assertGreaterEqual(values["max_sentence_cosine"], values["pair_cosine"])
        self.assertNotIn("never_seen", stats.vectorizer_.vocabulary_)
        np.testing.assert_array_equal(stats.vectorizer_.idf_, original_idf)
        self.assertTrue(np.isfinite(matrix.data).all())

    def test_nb_accepts_scaled_nonnegative_relational_features(self):
        pipeline = train_model(build_experiment_pipeline(ExperimentConfig(estimator="nb", relational=True, min_df=1)), fixture())
        self.assertEqual(pipeline.predict(fixture()).shape, (8,))
        validation = fixture().copy()
        validation["question"] = "word_only_in_validation"
        features = pipeline.named_steps["features"]
        scaler = features.named_steps["vectorizer"].transformer_list[1][1].named_steps["scale"]
        before = scaler.max_abs_.copy()
        features.transform(validation)
        np.testing.assert_array_equal(before, scaler.max_abs_)


class ThresholdTests(unittest.TestCase):
    def test_selection_is_reproducible_and_not_worse_than_default(self):
        y, scores = [0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]
        threshold, table = select_threshold(y, scores, "probability")
        self.assertGreater(threshold, 0.2)
        self.assertLessEqual(threshold, 0.3)
        self.assertAlmostEqual(table.macro_f1.max(), 1)
        self.assertEqual(threshold, select_threshold(y, scores, "probability")[0])
        self.assertGreaterEqual(table.macro_f1.max(), table.loc[table.threshold.eq(0.5), "macro_f1"].iloc[0])
        with self.assertRaises(ValueError):
            select_threshold(y, [float("nan")] * 4, "probability")

    def test_svm_score_is_never_probability_and_reload_never_refits(self):
        frame = fixture()
        for estimator in ("svm", "logreg", "nb"):
            with self.subTest(estimator=estimator), tempfile.TemporaryDirectory() as directory:
                base = train_model(build_experiment_pipeline(ExperimentConfig(estimator=estimator, min_df=1, max_iter=5000)), frame)
                scores, kind = class_one_scores(base, frame)
                threshold = float(np.max(scores) + 1)
                wrapped = ThresholdClassifier.from_fitted(base, threshold)
                model_path = Path(directory) / "pipeline.joblib"
                joblib.dump(wrapped, model_path)
                with patch.object(TfidfVectorizer, "fit", side_effect=AssertionError("refit")):
                    restored = load_pipeline(model_path)
                    result = predict_answerability(frame.question.iloc[0], frame.context.iloc[0], restored)
                self.assertEqual(result["label"], 0)
                self.assertEqual(result["decision_threshold"], threshold)
                if estimator == "svm":
                    self.assertEqual(kind, "decision_score")
                    self.assertIn("decision_score", result)
                    self.assertNotIn("probability_unanswerable", result)
                    self.assertFalse(hasattr(restored, "predict_proba"))
                else:
                    self.assertEqual(kind, "probability")
                    self.assertIn("probability_unanswerable", result)


class GoldLabelTests(unittest.TestCase):
    def test_cli_repeated_runs_use_separate_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            (root / "models").mkdir()
            model = root / "models" / "pipeline.joblib"
            joblib.dump(train_model(build_experiment_pipeline(ExperimentConfig(min_df=1)), fixture()), model)
            test = fixture()
            test["answers"], test["is_impossible"] = None, 0
            path = root / "data" / "test.parquet"
            test.to_parquet(path, index=False)
            with patch("scripts.evaluate_test.RESULTS_DIR", root / "results"), \
                 patch("sys.argv", ["evaluate_test", "--model", str(model), "--test", str(path)]):
                evaluate_test_main()
                evaluate_test_main()
            outputs = list((root / "results" / "metrics" / "final_test_runs").glob("*/evaluation_status.json"))
            self.assertEqual(len(outputs), 2)

    def test_missing_recorded_labels_still_allow_external_gold_and_unlabeled_predictions(self):
        frame = fixture()
        gold = frame[["question", "context", "is_impossible"]].copy()
        gold.insert(0, "source_row", range(len(gold)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            (root / "models").mkdir()
            model = root / "models" / "pipeline.joblib"
            joblib.dump(train_model(build_experiment_pipeline(ExperimentConfig(min_df=1)), frame), model)
            gold_path = root / "gold.csv"
            gold.to_csv(gold_path, index=False)
            for case in ("absent", "null", "partial"):
                test = frame.copy()
                if case == "absent":
                    test = test.drop(columns="is_impossible")
                else:
                    test["is_impossible"] = pd.array(test.is_impossible, dtype="Int64")
                    test.loc[:7 if case == "null" else 0, "is_impossible"] = pd.NA
                path = root / "data" / f"{case}.parquet"
                test.to_parquet(path, index=False)
                with self.subTest(case=case):
                    audit = audit_test_labels(test)
                    self.assertFalse(audit["usable_for_final_evaluation"])
                    unlabeled = evaluate_test(model, path, root / f"{case}_unlabeled")
                    self.assertIsNone(unlabeled["test_metrics"])
                    verified = evaluate_test(model, path, root / f"{case}_gold", gold_path, "synthetic fixture")
                    self.assertEqual(verified["test_metrics"]["n_samples"], len(frame))

    def test_placeholder_test_labels_cannot_produce_metrics(self):
        test = fixture()
        test["is_impossible"] = 0
        test["answers"] = None
        self.assertFalse(audit_test_labels(test)["usable_for_final_evaluation"])
        self.assertTrue(audit_test_labels(fixture())["usable_for_final_evaluation"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            (root / "data").mkdir()
            path = root / "models" / "pipeline.joblib"
            pipeline = train_model(build_experiment_pipeline(ExperimentConfig(min_df=1)), fixture())
            joblib.dump(pipeline, path)
            test_path = root / "data" / "test.parquet"
            test.to_parquet(test_path, index=False)
            result = evaluate_test(path, test_path, root / "results")
            self.assertIsNone(result["test_metrics"])
            self.assertFalse((root / "results" / "metrics.json").exists())
            rows = pd.read_csv(root / "results" / "test_predictions_unlabeled.csv")
            self.assertNotIn("y_true", rows)
            self.assertEqual(len(rows), len(test))
            with self.assertRaises(FileExistsError):
                evaluate_test(path, test_path, root / "results")
            gold = fixture()[["question", "context", "is_impossible"]].copy()
            gold.insert(0, "source_row", range(len(gold)))
            gold_path = root / "gold.csv"
            gold.to_csv(gold_path, index=False)
            verified = evaluate_test(path, test_path, root / "verified", gold_path, "synthetic test fixture")
            self.assertIsNotNone(verified["test_metrics"])
            self.assertEqual(verified["audit"]["verified_label_counts"], {"0": 4, "1": 4})
            np.testing.assert_array_equal(pd.read_csv(root / "verified" / "test_predictions.csv").y_true,
                                          fixture().is_impossible)

    def test_external_gold_requires_exact_rows_text_binary_labels_and_provenance(self):
        frame = fixture()
        gold = frame[["question", "context", "is_impossible"]].copy()
        gold.insert(0, "source_row", range(len(frame)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gold.csv"
            gold.to_csv(path, index=False)
            np.testing.assert_array_equal(load_verified_labels(path, frame, "manual annotation source"), frame.is_impossible)
            with self.assertRaises(ValueError):
                load_verified_labels(path, frame, "")
            for change in ("duplicate", "text", "missing", "single_class"):
                changed = gold.copy()
                if change == "duplicate": changed.loc[0, "source_row"] = 1
                if change == "text": changed.loc[0, "question"] = "wrong question"
                if change == "missing": changed = changed.iloc[:-1]
                if change == "single_class": changed["is_impossible"] = 0
                changed.to_csv(path, index=False)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_verified_labels(path, frame, "manual annotation source")


class ExperimentIntegrationTests(unittest.TestCase):
    def test_three_algorithms_and_artifacts_have_same_split_and_record_thresholds(self):
        plan = [(n, r, f, replace(c, min_df=1)) for n, r, f, c in experiment_plan()[:3]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            paths = {}
            for split in ("train", "validation"):
                paths[split] = data / f"{split}.parquet"
                fixture().to_parquet(paths[split], index=False)
            result = run_experiments(paths, root / "results", root / "models", plan=plan, publish_selected=False)
            self.assertEqual(len(result["comparison"]), 3)
            self.assertFalse(result["manifest"]["protocol"]["test_used"])
            self.assertTrue(result["selection"]["validation_is_selection_data"])
            for name, _, _, _ in plan:
                manifest = json.loads((root / "results" / name / "manifest.json").read_text(encoding="utf-8"))
                self.assertTrue(manifest["reload_labels_and_scores_identical"])
                rows = pd.read_csv(root / "results" / name / "validation_predictions.csv")
                self.assertEqual(rows.source_row.tolist(), list(range(8)))
                self.assertTrue((root / "results" / name / "threshold_search.csv").is_file())
            selected = root / "models" / result["selection"]["name"] / "pipeline.joblib"
            final = evaluate_test(selected, paths["validation"], root / "final")
            self.assertIsNotNone(final["test_metrics"])
            self.assertEqual(final["test_metrics"]["n_samples"], 8)


if __name__ == "__main__":
    unittest.main()
