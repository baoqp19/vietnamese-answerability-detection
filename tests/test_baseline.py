"""Kiểm thử chống leakage, sparse, metrics và pipeline từ Parquet đến suy luận."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from scripts.run_baseline import _sample_split, run_baseline
from src.config import BaselineConfig, PROJECT_ROOT
from src.data import extract_labels, validate_binary_labels
from src.evaluate import evaluate_predictions
from src.features import PairTfidfVectorizer, build_feature_pipeline, describe_sparse_matrix
from src.predict import load_pipeline, predict_answerability
from src.preprocessing import VietnameseTextPreprocessor
from src.train import build_baseline_pipeline, train_model


def example_frame():
    return pd.DataFrame({
        "id": [f"train_{index}" for index in range(8)],
        "question": ["Ai sống ở Hà Nội?", "Ở đâu có 2 người?", "Ai không đến?", "Vì sao chưa có?"] * 2,
        "context": ["Việt Nam có Hà Nội và 2 người.", "Tại Hà Nội, Việt Nam."] * 4,
        "is_impossible": [False, False, True, True] * 2,
        "label": pd.array([0, 0, 1, 1] * 2, dtype="Int64"),
        "answers": [{"text": ["ròrỉđápán"]}] * 8,
        "title": ["ròrỉtiêuđề"] * 8,
    })


class FeatureTests(unittest.TestCase):
    def test_shared_vocabulary_idf_and_two_separate_blocks(self):
        frame = pd.DataFrame({"question": ["Việt 2", "Nam"], "context": ["Nam", "Việt 2"]})
        features = PairTfidfVectorizer(min_df=1)
        matrix = features.fit_transform(frame)
        vocabulary_size = len(features.vectorizer_.vocabulary_)
        self.assertEqual(matrix.shape, (2, 2 * vocabulary_size))
        self.assertEqual((matrix[0, :vocabulary_size] != matrix[1, vocabulary_size:]).nnz, 0)
        self.assertEqual((matrix[1, :vocabulary_size] != matrix[0, vocabulary_size:]).nnz, 0)
        self.assertEqual(features.n_fit_documents_, 4)
        self.assertEqual(features.n_training_pairs_, 2)

    def test_validation_only_terms_do_not_enter_vocabulary_or_change_idf(self):
        train = example_frame()
        features = build_feature_pipeline(replace(BaselineConfig(), min_df=1))
        train_matrix = features.fit_transform(train)
        tfidf = features.named_steps["tfidf"]
        vocabulary = tfidf.vectorizer_.vocabulary_.copy()
        idf = tfidf.vectorizer_.idf_.copy()
        validation = pd.DataFrame({"question": ["chỉcóvalidation"], "context": ["chỉcóvalidation"]})
        validation_matrix = features.transform(validation)
        self.assertNotIn("chỉcóvalidation", tfidf.vectorizer_.vocabulary_)
        self.assertEqual(vocabulary, tfidf.vectorizer_.vocabulary_)
        np.testing.assert_array_equal(idf, tfidf.vectorizer_.idf_)
        self.assertEqual(train_matrix.shape[1], validation_matrix.shape[1])
        self.assertEqual(validation_matrix.nnz, 0)

    def test_only_text_inputs_enter_features_and_metadata_changes_have_no_effect(self):
        frame = example_frame()
        features = build_feature_pipeline(replace(BaselineConfig(), min_df=1))
        expected = features.fit_transform(frame)
        vocabulary = features.named_steps["tfidf"].vectorizer_.vocabulary_
        self.assertNotIn("ròrỉđápán", vocabulary)
        self.assertNotIn("ròrỉtiêuđề", vocabulary)
        changed = frame.copy()
        changed["id"], changed["answers"], changed["label"] = "bí mật", None, 99
        self.assertEqual((features.transform(changed) != expected).nnz, 0)

    def test_word_features_preserve_accents_case_negation_and_single_digit(self):
        frame = pd.DataFrame({"question": ["Đức không có 2 a"], "context": ["đức chưa có 3"]})
        features = PairTfidfVectorizer(min_df=1).fit(frame)
        vocabulary = features.vectorizer_.vocabulary_
        for term in ("Đức", "đức", "không", "chưa", "2", "3", "a"):
            self.assertIn(term, vocabulary)
        self.assertNotIn("Duc", vocabulary)

    def test_bigram_does_not_cross_question_context_boundary(self):
        frame = pd.DataFrame({"question": ["đầu cuối"], "context": ["ngữ cảnh"]})
        features = PairTfidfVectorizer(min_df=1, ngram_range=(1, 2)).fit(frame)
        self.assertIn("đầu cuối", features.vectorizer_.vocabulary_)
        self.assertNotIn("cuối ngữ", features.vectorizer_.vocabulary_)

    def test_sparse_shape_finite_nonnegative_and_memory_audit(self):
        features = PairTfidfVectorizer(min_df=1, max_features=5)
        matrix = features.fit_transform(example_frame())
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        self.assertLessEqual(matrix.shape[1], 10)
        self.assertTrue(np.isfinite(matrix.data).all())
        self.assertTrue((matrix.data >= 0).all())
        summary = describe_sparse_matrix(matrix)
        self.assertEqual(summary["shape"], list(matrix.shape))
        self.assertEqual(summary["csr_bytes"], matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
        with self.assertRaises(TypeError):
            describe_sparse_matrix(np.zeros((1, 1)))

    def test_names_clone_and_unfitted_errors(self):
        features = PairTfidfVectorizer(min_df=1, max_features=5)
        with self.assertRaises(NotFittedError):
            features.transform(example_frame())
        fitted = clone(features).fit(example_frame())
        names = fitted.get_feature_names_out(["question", "context"])
        size = len(names) // 2
        self.assertTrue(all(name.startswith("question__") for name in names[:size]))
        self.assertTrue(all(name.startswith("context__") for name in names[size:]))
        with self.assertRaises(ValueError):
            fitted.get_feature_names_out(["context", "question"])

    def test_missing_blank_nonstring_and_empty_inputs_are_rejected(self):
        for column, value in (("question", None), ("question", " \t"), ("context", 42)):
            frame = example_frame().astype({column: object})
            frame.loc[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                PairTfidfVectorizer(min_df=1).fit(frame)
        with self.assertRaises(ValueError):
            PairTfidfVectorizer().fit(example_frame().iloc[:0])
        with self.assertRaises(ValueError):
            PairTfidfVectorizer().fit(example_frame().drop(columns="context"))
        with self.assertRaises(ValueError):
            build_feature_pipeline(replace(BaselineConfig(), preprocessing="unknown"))


class LabelAndMetricTests(unittest.TestCase):
    def test_label_validation_rejects_missing_strings_and_nonbinary(self):
        for labels in ([0, None], [0, pd.NA], [0, np.nan], [0, 2], ["0", "1"], [[0], [1]], []):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                validate_binary_labels(labels)
        np.testing.assert_array_equal(validate_binary_labels([False, True]), [0, 1])

    def test_processed_label_must_agree_with_source_label(self):
        frame = example_frame()
        frame.loc[0, "label"] = 1
        with self.assertRaisesRegex(ValueError, "không khớp"):
            extract_labels(frame)

    def test_metric_values_and_confusion_matrix_orientation(self):
        metrics = evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 1])
        for key in ("accuracy", "precision_class_1", "recall_class_1", "f1_class_1", "macro_f1"):
            self.assertAlmostEqual(metrics[key], 0.5)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]), (1, 1, 1, 1))
        self.assertEqual(metrics["classification_report"]["unanswerable"]["support"], 2)

    def test_absent_class_has_stable_report_and_no_nan(self):
        metrics = evaluate_predictions([0, 0], [0, 0])
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 0]])
        self.assertEqual(metrics["f1_class_1"], 0)
        self.assertEqual(metrics["macro_f1"], 0.5)
        json.dumps(metrics, allow_nan=False)

    def test_invalid_or_mismatched_predictions_fail(self):
        for true, predicted in (([0], [0, 1]), ([0, 1], [0, "1"]), ([], [])):
            with self.subTest(true=true, predicted=predicted), self.assertRaises(ValueError):
                evaluate_predictions(true, predicted)


class TrainingAndPredictionTests(unittest.TestCase):
    def setUp(self):
        self.frame = example_frame()
        self.config = replace(BaselineConfig(), min_df=1)

    def test_training_and_inference_do_not_densify_tfidf(self):
        before = self.frame.copy(deep=True)
        with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("dense conversion")), \
             patch.object(sparse.csr_matrix, "todense", side_effect=AssertionError("dense conversion")):
            pipeline = train_model(build_baseline_pipeline(self.config), self.frame)
            probabilities = pipeline.predict_proba(self.frame)
            self.assertEqual(probabilities.shape, (8, 2))
        assert_frame_equal(self.frame, before)

    def test_load_and_predict_never_fit_transformers_or_classifier_again(self):
        pipeline = train_model(build_baseline_pipeline(self.config), self.frame)
        expected = pipeline.predict_proba(self.frame)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.joblib"
            joblib.dump(pipeline, path)
            with patch.object(TfidfVectorizer, "fit", side_effect=AssertionError("refit")), \
                 patch.object(LogisticRegression, "fit", side_effect=AssertionError("refit")), \
                 patch.object(VietnameseTextPreprocessor, "fit", side_effect=AssertionError("refit")):
                restored = load_pipeline(path)
                np.testing.assert_array_equal(expected, restored.predict_proba(self.frame))
                result = predict_answerability(self.frame.question.iloc[0], self.frame.context.iloc[0], restored)
                self.assertEqual(result["label"], int(restored.predict(self.frame.iloc[:1])[0]))
                self.assertAlmostEqual(result["probability_unanswerable"], expected[0, 1])
                self.assertAlmostEqual(result["probability_answerable"] + result["probability_unanswerable"], 1.0)

    def test_invalid_training_labels_and_single_class_fail(self):
        for labels in ([0], [0] * 8, [1, 0, 1, 1] * 2):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                train_model(build_baseline_pipeline(self.config), self.frame, labels)
        frame = self.frame.copy()
        frame["is_impossible"], frame["label"] = False, 0
        with self.assertRaisesRegex(ValueError, "hai lớp"):
            train_model(build_baseline_pipeline(self.config), frame)

    def test_convergence_warning_is_an_explicit_failure(self):
        pipeline = build_baseline_pipeline(self.config)
        with patch.object(pipeline, "fit", side_effect=ConvergenceWarning("not converged")):
            with self.assertRaisesRegex(RuntimeError, "hội tụ"):
                train_model(pipeline, self.frame)

    def test_missing_unfitted_or_wrong_class_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.joblib"
            with self.assertRaises(FileNotFoundError):
                load_pipeline(path)
            joblib.dump(build_baseline_pipeline(self.config), path)
            with self.assertRaises(NotFittedError):
                load_pipeline(path)
            joblib.dump(DummyClassifier().fit([[1], [1]], [0, 0]), path)
            with self.assertRaisesRegex(ValueError, "hai lớp"):
                load_pipeline(path)

    def test_prediction_rejects_missing_blank_or_nonstring_input(self):
        pipeline = train_model(build_baseline_pipeline(self.config), self.frame)
        for question, context in ((None, "Việt Nam"), ("  ", "Việt Nam"), ("Ai?", ""), (42, "Văn bản")):
            with self.subTest(question=question, context=context), self.assertRaises(ValueError):
                predict_answerability(question, context, pipeline)


class BaselineIntegrationTests(unittest.TestCase):
    def test_stratified_sample_is_reproducible_preserves_order_and_both_classes(self):
        frame = example_frame()
        selected = _sample_split(frame, 4, 42)
        assert_frame_equal(selected, _sample_split(frame, 4, 42))
        self.assertTrue(selected.index.is_monotonic_increasing)
        self.assertEqual(selected.label.value_counts().to_dict(), {0: 2, 1: 2})
        for limit in (0, -1, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                _sample_split(frame, limit, 42)

    def test_end_to_end_parquet_artifacts_metrics_error_rows_and_separate_prediction_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "processed"
            source_dir.mkdir()
            paths = {}
            frame = example_frame()
            frame.index = range(100, 108)
            for split in ("train", "validation"):
                paths[split] = source_dir / f"{split}.parquet"
                frame.to_parquet(paths[split], index=True)
            # Không tạo test.parquet: baseline không được phụ thuộc vào test.
            hashes = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in paths.items()}
            result = run_baseline(
                replace(BaselineConfig(), min_df=1), paths, root / "results", root / "models",
                "integration", train_limit=4, validation_limit=4,
            )
            metrics_dir = Path(result["metrics_dir"])
            manifest = json.loads((metrics_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["protocol"]["test_used"])
            self.assertEqual(manifest["datasets"]["train"]["used_rows"], 4)
            self.assertEqual(result["feature_summary"]["fit_documents"], 8)
            self.assertTrue(all(manifest["verification"].values()))
            rows = pd.read_csv(metrics_dir / "validation_predictions.csv")
            self.assertEqual(len(rows), 4)
            self.assertTrue(rows.source_row.between(0, 7).all())
            self.assertEqual(rows.question.tolist(), frame.iloc[rows.source_row].question.tolist())
            re_evaluated = evaluate_predictions(rows.y_true, rows.y_pred)
            self.assertEqual(result["metrics"]["confusion_matrix"], re_evaluated["confusion_matrix"])
            errors_dir = root / "results" / "error_analysis" / "integration"
            fn = pd.read_csv(errors_dir / "validation_fn.csv")
            fp = pd.read_csv(errors_dir / "validation_fp.csv")
            self.assertTrue((fn.y_true.eq(1) & fn.y_pred.eq(0)).all())
            self.assertTrue((fp.y_true.eq(0) & fp.y_pred.eq(1)).all())
            self.assertEqual(len(fn), result["metrics"]["fn"])
            self.assertEqual(len(fp), result["metrics"]["fp"])
            for split, path in paths.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), hashes[split])
            self.assertGreater((root / "results" / "figures" / "integration" / "confusion_matrix.png").stat().st_size, 0)
            command = [
                sys.executable, "-m", "scripts.predict", "--model", result["pipeline_path"],
                "--question", "Ai sống ở Hà Nội?", "--context", "Việt Nam có Hà Nội.",
            ]
            completed = subprocess.run(
                command, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True,
                encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            prediction = json.loads(completed.stdout)
            self.assertIn(prediction["label"], (0, 1))
            self.assertIn("probability_unanswerable", prediction)

    def test_invalid_run_names_splits_or_source_output_collisions_fail(self):
        for run_name in ("../escape", "", "a/b"):
            with self.subTest(run_name=run_name), self.assertRaises(ValueError):
                run_baseline(run_name=run_name)
        with self.assertRaises(ValueError):
            run_baseline(paths={})
        from src.config import PROCESSED_DIR
        for kwargs in ({"output_dir": PROCESSED_DIR}, {"model_dir": PROCESSED_DIR / "models"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_baseline(**kwargs)


if __name__ == "__main__":
    unittest.main()
