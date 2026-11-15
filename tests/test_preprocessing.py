"""Kiểm tra bảo toàn tiếng Việt, dữ liệu và tính nhất quán khi suy luận."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import unicodedata

import joblib
import pandas as pd
from pandas.testing import assert_frame_equal
import pyarrow.parquet as pq
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from scripts.run_preprocessing import run_preprocessing
from src.config import PROCESSED_PATHS
from src.preprocessing import (
    PREPROCESSING_PRESETS, PreprocessingConfig, VietnameseTextPreprocessor,
    preprocess_frame, preprocess_text,
)


class TextPreprocessingTests(unittest.TestCase):
    def test_default_normalizes_nfd_and_unicode_whitespace(self):
        text = unicodedata.normalize("NFD", "  Việt\u00a0Nam\tKHÔNG\n có 2 đáp án!  ")
        self.assertEqual(preprocess_text(text), "Việt Nam KHÔNG có 2 đáp án!")

    def test_raw_is_exact_identity_including_whitespace_and_unicode(self):
        text = unicodedata.normalize("NFD", "  Việt\tNam\n KHÔNG!  ")
        self.assertEqual(preprocess_text(text, PREPROCESSING_PRESETS["raw"]), text)

    def test_normalization_switches_are_independent(self):
        text = unicodedata.normalize("NFD", "  Việt\tNam  ")
        self.assertEqual(
            preprocess_text(text, PreprocessingConfig(normalize_whitespace=False)),
            "  Việt\tNam  ",
        )
        self.assertEqual(
            preprocess_text(text, PreprocessingConfig(unicode_nfc=False)),
            unicodedata.normalize("NFD", "Việt Nam"),
        )

    def test_negation_numbers_names_and_punctuation_are_retained(self):
        text = "Nguyễn Văn An không, chưa, chẳng, chả mua 2,5 kg ngày 15/11/2026!"
        self.assertEqual(preprocess_text(text), text)
        self.assertEqual(preprocess_text(text, PREPROCESSING_PRESETS["lowercase"]), text.lower())

    def test_non_segmented_normalization_is_idempotent(self):
        text = unicodedata.normalize("NFD", "\nViệt Nam  KHÔNG\t có 2026!\n")
        for name in ("raw", "normalized", "lowercase"):
            with self.subTest(variant=name):
                config = PREPROCESSING_PRESETS[name]
                first = preprocess_text(text, config)
                self.assertEqual(preprocess_text(first, config), first)

    def test_empty_and_blank_text_is_not_removed(self):
        self.assertEqual(preprocess_text(""), "")
        self.assertEqual(preprocess_text(" \t\n"), "")
        with patch("src.preprocessing._get_word_tokenize") as loader:
            self.assertEqual(preprocess_text("  ", PREPROCESSING_PRESETS["segmented"]), "")
            loader.assert_not_called()

    def test_invalid_input_and_config_are_explicit_errors(self):
        for value in (None, pd.NA, 2026, ["Việt Nam"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                preprocess_text(value)
        with self.assertRaises(TypeError):
            preprocess_text("Việt Nam", {})
        with self.assertRaises(TypeError):
            PreprocessingConfig(lowercase="false")

    def test_normalization_does_not_require_underthesea(self):
        with patch("src.preprocessing._get_word_tokenize", side_effect=AssertionError):
            self.assertEqual(preprocess_text(" Việt Nam "), "Việt Nam")

    def test_lowercase_runs_after_segmentation(self):
        with patch("src.preprocessing._get_word_tokenize") as loader:
            loader.return_value.return_value = "Việt_Nam KHÔNG có 2 đáp_án !"
            result = preprocess_text("  Việt Nam KHÔNG có 2 đáp án! ", PREPROCESSING_PRESETS["segmented_lowercase"])
            loader.return_value.assert_called_once_with(
                "Việt Nam KHÔNG có 2 đáp án!", format="text", use_token_normalize=False,
            )
            self.assertEqual(result, "việt_nam không có 2 đáp_án !")

    def test_real_underthesea_preserves_vietnamese_content(self):
        text = "Việt Nam không có 2 đáp án. Hà Nội chưa có 2026 người."
        result = preprocess_text(text, PREPROCESSING_PRESETS["segmented"])
        self.assertIn("Việt_Nam", result)
        self.assertIn("Hà_Nội", result)
        self.assertEqual(result.replace("_", "").replace(" ", ""), text.replace(" ", ""))
        self.assertTrue(unicodedata.is_normalized("NFC", result))
        self.assertEqual(
            preprocess_text(text, PREPROCESSING_PRESETS["segmented_lowercase"]), result.lower(),
        )

    def test_segmentation_does_not_rewrite_tone_placement(self):
        text = "Hoà Bình, Thuý chưa có hoá đơn năm 2026."
        result = preprocess_text(text, PREPROCESSING_PRESETS["segmented"])
        self.assertEqual(result.replace("_", "").replace(" ", ""), text.replace(" ", ""))

    def test_segmentation_preserves_eth_characters_found_in_real_dataset(self):
        text = "Biển Ðông không có Ðức, Đạt chưa đến; ð và đ khác nhau."
        result = preprocess_text(text, PREPROCESSING_PRESETS["segmented"])
        self.assertEqual(result.replace("_", "").replace(" ", ""), text.replace(" ", ""))

    def test_segmentation_preserves_existing_underscores(self):
        text = "Việt_Nam không có mã AB_123."
        result = preprocess_text(text, PREPROCESSING_PRESETS["segmented"])
        self.assertGreaterEqual(result.count("_"), text.count("_"))
        self.assertEqual(result.replace("_", "").replace(" ", ""), text.replace("_", "").replace(" ", ""))
        self.assertIn("123", result)

    def test_unexpected_tokenizer_data_loss_fails_explicitly(self):
        for bad_output in ("Việt_Nam có 2 người .", "Việt_Nam không có người ."):
            with patch("src.preprocessing._get_word_tokenize") as loader:
                loader.return_value.return_value = bad_output
                with self.assertRaisesRegex(ValueError, "ký tự"):
                    preprocess_text("Việt Nam không có 2 người.", PREPROCESSING_PRESETS["segmented"])

    def test_segmentation_requires_nfc_and_normalizes_decomposed_input(self):
        with self.assertRaisesRegex(ValueError, "unicode_nfc"):
            PreprocessingConfig(unicode_nfc=False, word_segmentation=True)
        text = "Việt Nam chưa có 2 người."
        self.assertEqual(
            preprocess_text(unicodedata.normalize("NFD", text), PREPROCESSING_PRESETS["segmented"]),
            preprocess_text(text, PREPROCESSING_PRESETS["segmented"]),
        )


class FramePreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "id": ["a", "b"], "question": ["  Ai KHÔNG đến?\n", "Ở đâu?"],
            "context": [" Việt\tNam có 2 người. ", " Việt\tNam có 2 người. "],
            "is_impossible": [False, True], "label": pd.array([0, 1], dtype="Int64"),
            "answers": [{"text": ["Việt Nam"], "answer_start": [1]}, None],
        }, index=[5, 5])

    def test_frame_retains_original_columns_nested_answers_order_and_index(self):
        before = self.frame.copy(deep=True)
        result = preprocess_frame(self.frame)
        assert_frame_equal(result[self.frame.columns], before)
        assert_frame_equal(self.frame, before)
        self.assertEqual(result.question_preprocessed.tolist(), ["Ai KHÔNG đến?", "Ở đâu?"])
        self.assertEqual(result.context_preprocessed.tolist(), ["Việt Nam có 2 người."] * 2)

    def test_missing_and_blank_values_are_retained_without_string_coercion(self):
        frame = self.frame.copy()
        frame["question"] = [None, "  "]
        frame["context"] = [pd.NA, ""]
        result = preprocess_frame(frame)
        self.assertEqual(len(result), 2)
        self.assertTrue(pd.isna(result.question_preprocessed.iloc[0]))
        self.assertTrue(pd.isna(result.context_preprocessed.iloc[0]))
        self.assertEqual(result.question_preprocessed.iloc[1], "")
        assert_frame_equal(result[frame.columns], frame)

    def test_inference_does_not_require_or_output_labels_or_metadata(self):
        texts = self.frame[["question", "context"]]
        transformer = VietnameseTextPreprocessor().fit(texts)
        assert_frame_equal(transformer.transform(self.frame), transformer.transform(texts))
        self.assertEqual(list(transformer.transform(self.frame)), ["question", "context"])

    def test_sklearn_clone_pipeline_and_joblib_use_identical_processing(self):
        config = PREPROCESSING_PRESETS["segmented"]
        transformer = VietnameseTextPreprocessor(config)
        pipeline = Pipeline([("preprocessing", clone(transformer))])
        expected = pipeline.fit_transform(self.frame, self.frame["label"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.joblib"
            joblib.dump(pipeline, path)
            restored = joblib.load(path)
            assert_frame_equal(restored.transform(self.frame), expected)
        for column in ("question", "context"):
            self.assertEqual(expected[column].tolist(), [preprocess_text(text, config) for text in self.frame[column]])

    def test_invalid_frames_and_output_collisions_fail(self):
        with self.assertRaises(TypeError):
            preprocess_frame(["question", "context"])
        with self.assertRaisesRegex(ValueError, "question"):
            preprocess_frame(self.frame.drop(columns="question"))
        invalid = self.frame.copy()
        invalid["context"] = [42, "Văn bản"]
        with self.assertRaisesRegex(ValueError, "context"):
            preprocess_frame(invalid)
        with self.assertRaisesRegex(ValueError, "đã tồn tại"):
            preprocess_frame(preprocess_frame(self.frame))
        with self.assertRaises(ValueError):
            preprocess_frame(pd.concat([self.frame, self.frame], axis=1))

    def test_empty_frame_and_unfitted_transformer(self):
        result = preprocess_frame(self.frame.iloc[:0])
        self.assertEqual(len(result), 0)
        assert_frame_equal(result[self.frame.columns], self.frame.iloc[:0])
        with self.assertRaises(NotFittedError):
            VietnameseTextPreprocessor().transform(self.frame)


class PreprocessingExportTests(unittest.TestCase):
    def test_export_preserves_sources_and_records_config_hashes_and_test_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "source"
            source_dir.mkdir()
            paths = {}
            for split in ("train", "validation", "test"):
                frame = pd.DataFrame({
                    "id": ["a", "b"], "question": ["  Ai KHÔNG đến? ", None],
                    "context": [" Việt Nam. ", "\t"], "is_impossible": [False, False],
                    "label": pd.array([0, 0], dtype="Int64"),
                    "answers": [None, None],
                })
                paths[split] = source_dir / f"{split}.parquet"
                frame.to_parquet(paths[split], index=False)
            hashes = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in paths.items()}
            summary = run_preprocessing(paths, root / "output", ("raw", "normalized"))
            self.assertEqual(len(summary), 12)
            self.assertTrue(summary.missing_before.eq(summary.missing_after).all())
            self.assertTrue(summary.loc[summary.variant.eq("raw"), "changed_rows"].eq(0).all())
            for variant in ("raw", "normalized"):
                manifest = json.loads((root / "output" / variant / "preprocessing_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["config"], asdict(PREPROCESSING_PRESETS[variant]))
                self.assertTrue(manifest["splits"]["test"]["annotation_review_required"])
                for split, path in paths.items():
                    source = pq.read_table(path)
                    output_path = root / "output" / variant / f"{split}.parquet"
                    output = pq.read_table(output_path)
                    self.assertTrue(output.select(source.column_names).equals(source))
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), hashes[split])
                    self.assertEqual(hashlib.sha256(output_path.read_bytes()).hexdigest(), manifest["splits"][split]["output_sha256"])

    def test_unsafe_output_paths_and_invalid_variants_are_rejected_before_writes(self):
        source_dir = PROCESSED_PATHS["train"].parent
        for directory in (source_dir, source_dir.parent, source_dir / "normalized"):
            with self.subTest(directory=directory), self.assertRaises(ValueError):
                run_preprocessing(output_dir=directory)
        for variants in ((), ("unknown",), ("raw", "raw")):
            with self.subTest(variants=variants), self.assertRaises(ValueError):
                run_preprocessing(variants=variants)
        with self.assertRaises(ValueError):
            run_preprocessing(paths={"train": PROCESSED_PATHS["train"]})


if __name__ == "__main__":
    unittest.main()
