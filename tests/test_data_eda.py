"""Kiểm thử xác thực dữ liệu và các thống kê EDA."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
from pandas.testing import assert_frame_equal

matplotlib.use("Agg")

from src.data import load_datasets, load_split, validate_frame
from src.eda import (
    annotation_audit, build_tables, label_distribution, sample_examples,
    split_overlap, summarize_split, text_lengths, plot_eda,
)


class DataValidationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "question": ["Ai?", "Ở đâu?"],
            "context": ["Một ngữ cảnh.", "Một ngữ cảnh."],
            "is_impossible": [False, True],
        })

    def test_missing_column_has_explicit_error(self):
        with self.assertRaisesRegex(ValueError, "question"):
            validate_frame(self.frame.drop(columns="question"))

    def test_invalid_labels_are_rejected(self):
        for label in (2, -1, "False", "0", np.inf):
            with self.subTest(label=label):
                frame = self.frame.astype({"is_impossible": object})
                frame.loc[0, "is_impossible"] = label
                with self.assertRaisesRegex(ValueError, "is_impossible"):
                    validate_frame(frame)

    def test_non_string_input_is_rejected(self):
        frame = self.frame.astype({"question": object})
        frame.loc[0, "question"] = 123
        with self.assertRaisesRegex(ValueError, "question"):
            validate_frame(frame)

    def test_missing_values_are_preserved_for_eda(self):
        frame = self.frame.astype({"is_impossible": "boolean"})
        frame.loc[0, ["question", "context", "is_impossible"]] = pd.NA
        before = frame.copy(deep=True)
        validate_frame(frame)
        summary = summarize_split(frame)
        self.assertEqual(summary["missing_label"], 1)
        self.assertEqual(summary["missing_question"], 1)
        self.assertEqual(summary["missing_context"], 1)
        self.assertEqual(summary["unanswerable_pct"], 50.0)
        assert_frame_equal(frame, before)

    def test_parquet_round_trip_keeps_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            self.frame.to_parquet(path, index=False)
            assert_frame_equal(load_split(path), self.frame)

    def test_missing_file_and_empty_configuration(self):
        with self.assertRaises(FileNotFoundError):
            load_split(Path("__missing_dataset__") / "train.parquet")
        with self.assertRaises(ValueError):
            load_datasets({})


class EdaTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "id": ["a", "b", "c", "d"],
            "question": ["Ai?", "Ở đâu?", "Ai?", "Ai?"],
            "context": ["Chung ngữ cảnh"] * 4,
            "is_impossible": [False, False, False, True],
        })

    def test_shared_context_is_not_a_duplicate_pair(self):
        summary = summarize_split(self.frame.iloc[:2])
        self.assertEqual(summary["unique_contexts"], 1)
        self.assertEqual(summary["duplicate_pair_rows"], 0)

    def test_duplicate_and_conflict_counts_have_distinct_meanings(self):
        summary = summarize_split(self.frame)
        self.assertEqual(summary["duplicate_pair_rows"], 3)
        self.assertEqual(summary["redundant_pair_rows"], 2)
        self.assertEqual(summary["conflicting_pairs"], 1)
        self.assertEqual(summary["duplicate_id_rows"], 0)

    def test_overlap_uses_content_and_ids_separately(self):
        right = self.frame.iloc[:1].copy()
        right["id"] = "different"
        table = split_overlap({"train": self.frame, "validation": right})
        self.assertEqual(table.loc[table.field.eq("context"), "shared_unique"].item(), 1)
        self.assertEqual(table.loc[table.field.eq("question_context"), "shared_unique"].item(), 1)
        self.assertEqual(table.loc[table.field.eq("id"), "shared_unique"].item(), 0)
        self.assertTrue(table.loc[table.field.eq("uit_id"), "shared_unique"].isna().all())

    def test_whitespace_units_are_not_vietnamese_words(self):
        frame = self.frame.iloc[:1].copy()
        frame["question"] = "Việt Nam không có"
        lengths = text_lengths(frame, "train")
        self.assertEqual(lengths.question_whitespace_units.item(), 4)
        self.assertEqual(lengths.question_characters.item(), len("Việt Nam không có"))

    def test_missing_text_and_blank_text_are_separate(self):
        frame = self.frame.iloc[:2].copy()
        frame["question"] = [None, "  "]
        summary = summarize_split(frame)
        self.assertEqual(summary["missing_question"], 1)
        self.assertEqual(summary["blank_question"], 1)

    def test_absent_class_is_kept_in_distribution(self):
        table = label_distribution(self.frame.iloc[:1], "test")
        self.assertEqual(table["count"].tolist(), [1, 0])
        self.assertEqual(table["percentage"].tolist(), [100.0, 0.0])

    def test_missing_annotations_trigger_review(self):
        frame = self.frame.iloc[:2].copy()
        frame["answers"] = None
        audit = annotation_audit(frame, "test")
        self.assertTrue(audit["requires_annotation_review"])
        self.assertEqual(audit["label0_without_answer_text"], 2)

    def test_blank_or_malformed_answer_text_is_not_annotation_evidence(self):
        for text in ([""], ["  "], [None], None, "answer"):
            frame = self.frame.iloc[:2].copy()
            frame["is_impossible"] = [0, 1]
            frame["answers"] = [{"text": text}, {"text": []}]
            with self.subTest(text=text):
                audit = annotation_audit(frame, "test")
                self.assertTrue(audit["requires_annotation_review"])
                self.assertEqual(audit["answers_with_text"], 0)

    def test_all_missing_text_is_supported(self):
        frame = self.frame.iloc[:1].copy()
        frame[["question", "context"]] = None
        tables = build_tables({"train": frame})
        self.assertEqual(tables["split_summary"]["missing_question"].item(), 1)

    def test_empty_frame_is_supported(self):
        frame = self.frame.iloc[:0]
        tables = build_tables({"train": frame})
        self.assertEqual(tables["split_summary"]["rows"].item(), 0)
        self.assertTrue(np.isnan(tables["split_summary"]["unanswerable_pct"].item()))

    def test_eda_does_not_mutate_source(self):
        before = self.frame.copy(deep=True)
        build_tables({"train": self.frame})
        sample_examples(self.frame, per_label=1)
        assert_frame_equal(self.frame, before)

    def test_plots_support_boolean_labels_and_unverified_test(self):
        train = self.frame.copy()
        train["answers"] = [
            {"text": ["Một đáp án"]} if not label else {"text": []}
            for label in train["is_impossible"]
        ]
        test = train.copy()
        test["answers"] = None
        test["is_impossible"] = False
        tables = build_tables({"train": train, "test": test})
        with tempfile.TemporaryDirectory() as directory:
            paths = plot_eda(tables, Path(directory))
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.stat().st_size > 0 for path in paths))

    def test_plots_handle_no_split_with_complete_annotations(self):
        tables = build_tables({"test": self.frame})
        with tempfile.TemporaryDirectory() as directory:
            paths = plot_eda(tables, Path(directory))
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.stat().st_size > 0 for path in paths))


if __name__ == "__main__":
    unittest.main()
