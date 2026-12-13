"""Kiểm tra giao diện Streamlit bằng artifact độc lập với dữ liệu thật."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import joblib
from streamlit.testing.v1 import AppTest

from src.config import ExperimentConfig, PROJECT_ROOT
from src.train import ThresholdClassifier, build_experiment_pipeline, train_model
from tests.test_experiments import fixture


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.selected = self.models / "selected.joblib"
        self.baseline = self.models / "baseline.joblib"
        self.config_patch = patch.multiple("src.config", SELECTED_MODEL_PATH=self.selected,
                                           BASELINE_MODEL_PATH=self.baseline, MODELS_DIR=self.models,
                                           RESULTS_DIR=self.root / "results")
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)

    def app(self):
        return AppTest.from_file(str(PROJECT_ROOT / "demo" / "app.py"), default_timeout=25).run()

    def test_missing_artifact_displays_training_instruction(self):
        app = self.app()
        self.assertFalse(app.exception)
        self.assertIn("Chưa có mô hình", app.error[0].value)

    def test_blank_inputs_and_prediction_use_saved_threshold(self):
        frame = fixture()
        model = train_model(build_experiment_pipeline(ExperimentConfig(min_df=1)), frame)
        joblib.dump(ThresholdClassifier.from_fitted(model, 0.99), self.selected)
        app = self.app()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertIn("nhập đầy đủ", app.warning[0].value)
        app.text_area(key="question").set_value(frame.question.iloc[0])
        app.text_area(key="context").set_value(frame.context.iloc[0])
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("Có thể trả lời", app.success[0].value)
        self.assertTrue(any("0.990" in element.value for element in app.caption))

    def test_svm_displays_margin_without_probability(self):
        frame = fixture()
        model = train_model(build_experiment_pipeline(ExperimentConfig(estimator="svm", min_df=1, max_iter=5000)), frame)
        joblib.dump(ThresholdClassifier.from_fitted(model, 0), self.selected)
        app = self.app()
        app.text_area(key="question").set_value(frame.question.iloc[0])
        app.text_area(key="context").set_value(frame.context.iloc[0])
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Điểm quyết định" in metric.label for metric in app.metric))
        self.assertFalse(any("Xác suất" in metric.label for metric in app.metric))

    def test_mismatched_selection_report_does_not_display_validation_metric(self):
        model = train_model(build_experiment_pipeline(ExperimentConfig(min_df=1)), fixture())
        joblib.dump(model, self.selected)
        (self.models / "selection.json").write_text(json.dumps({
            "name": "stale", "published_artifact": {"sha256": "wrong"},
            "validation_metrics": {"macro_f1": 1.0}}), encoding="utf-8")
        app = self.app()
        self.assertFalse(app.exception)
        self.assertFalse(any("Macro-F1" in metric.label for metric in app.metric))
        self.assertTrue(any("Không đọc được báo cáo" in element.value for element in app.info))


if __name__ == "__main__":
    unittest.main()
