"""Kiểm thử quy tắc cleaning và bảo toàn dữ liệu."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from pandas.testing import assert_frame_equal

from scripts.run_cleaning import run_cleaning
from src.cleaning import clean_split
from src.config import DATASET_PATHS


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "id": ["a", "b"], "question": ["Ai không đến?", "Ở đâu?"],
            "context": ["Việt Nam, năm 2024.", "Việt Nam, năm 2024."],
            "is_impossible": [False, True],
            "answers": [{"text": ["Việt Nam"], "answer_start": [0]}, None],
        })

    def test_labels_and_source_columns_are_preserved(self):
        before = self.frame.copy(deep=True)
        cleaned, issues = clean_split(self.frame)
        self.assertEqual(cleaned["label"].tolist(), [0, 1])
        self.assertEqual(str(cleaned["label"].dtype), "Int64")
        self.assertTrue(issues.empty)
        assert_frame_equal(cleaned.drop(columns="label"), before)
        assert_frame_equal(self.frame, before)

    def test_missing_and_blank_inputs_are_logged(self):
        frame = pd.concat([self.frame] * 3, ignore_index=True)
        frame["is_impossible"] = frame["is_impossible"].astype("boolean")
        frame.loc[0, "question"] = None
        frame.loc[1, "context"] = "  "
        frame.loc[2, "is_impossible"] = pd.NA
        frame.loc[3, ["question", "context"]] = [None, None]
        for split in ("train", "validation"):
            cleaned, issues = clean_split(frame, split)
            self.assertEqual(len(cleaned), 2)
            self.assertEqual(issues.source_row.nunique(), 4)
            self.assertEqual(len(issues), 5)
            self.assertEqual(set(issues.action), {"removed"})
            self.assertEqual(set(issues.source_row), {0, 1, 2, 3})

    def test_test_rows_and_missing_labels_are_retained(self):
        frame = self.frame.copy()
        frame["is_impossible"] = frame["is_impossible"].astype("boolean")
        frame.loc[0, "question"] = ""
        frame.loc[1, "is_impossible"] = pd.NA
        cleaned, issues = clean_split(frame, "test")
        self.assertEqual(len(cleaned), len(frame))
        assert_frame_equal(cleaned.drop(columns="label"), frame)
        self.assertTrue(pd.isna(cleaned["label"].iloc[1]))
        self.assertEqual(set(issues.action), {"retained"})

    def test_duplicate_pairs_and_missing_answers_do_not_remove_rows(self):
        frame = pd.concat([self.frame, self.frame], ignore_index=True)
        cleaned, issues = clean_split(frame)
        self.assertEqual(len(cleaned), 4)
        self.assertTrue(issues.empty)

    def test_invalid_values_fail_without_coercion(self):
        for column, value in (("question", 42), ("is_impossible", "False")):
            frame = self.frame.astype({column: object})
            frame.loc[0, column] = value
            with self.assertRaises(ValueError):
                clean_split(frame)
        with self.assertRaises(ValueError):
            clean_split(self.frame.drop(columns="context"))
        with self.assertRaises(ValueError):
            clean_split(self.frame, "unknown")

    def test_repeated_cleaning_is_idempotent(self):
        first, _ = clean_split(self.frame)
        second, _ = clean_split(first)
        assert_frame_equal(first, second)
        first["label"] = 1
        with self.assertRaisesRegex(ValueError, "label"):
            clean_split(first)

    def test_empty_frame_has_integer_label(self):
        cleaned, issues = clean_split(self.frame.iloc[:0])
        self.assertEqual(len(cleaned), 0)
        self.assertEqual(str(cleaned["label"].dtype), "Int64")
        self.assertTrue(issues.empty)

    def test_output_cannot_be_source_directory_or_ancestor(self):
        source_dir = DATASET_PATHS["train"].parent
        for directory in (source_dir, source_dir.parent, source_dir / "processed"):
            with self.subTest(directory=directory), self.assertRaises(ValueError):
                run_cleaning(output_dir=directory)

    def test_real_data_round_trip_preserves_original_columns(self):
        hashes = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in DATASET_PATHS.items()}
        with tempfile.TemporaryDirectory() as directory:
            summary = run_cleaning(output_dir=Path(directory))
            self.assertTrue(summary.rows_removed.eq(0).all())
            for split, path in DATASET_PATHS.items():
                original = pq.read_table(path)
                cleaned = pq.read_table(Path(directory) / f"{split}.parquet")
                self.assertTrue(cleaned.select(original.column_names).equals(original))
                self.assertEqual(len(cleaned), len(original))
                self.assertEqual(
                    cleaned.column("label").to_pylist(),
                    [int(value) for value in original.column("is_impossible").to_pylist()],
                )
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), hashes[split])


if __name__ == "__main__":
    unittest.main()
