"""Kiểm tra căn chỉnh và tổng số mẫu trong phân tích mô tả."""

import unittest

import pandas as pd

from src.analysis import prediction_slices, validate_prediction_rows


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "question": ["Ai đến?", "Tại sao?", "Ở đâu?", "Có bao nhiêu người?"],
            "context": ["a", "b" * 600, "c" * 1200, "d"],
            "is_impossible": [0, 1, 0, 1]})
        self.rows = self.frame.rename(columns={"is_impossible": "y_true"})
        self.rows.insert(0, "source_row", range(4))
        self.rows["y_pred"] = [0, 0, 1, 1]

    def test_each_dimension_covers_all_samples_and_error_counts(self):
        validate_prediction_rows(self.rows, self.frame)
        slices = prediction_slices(self.rows)
        for _, group in slices.groupby("dimension"):
            self.assertEqual(group.n_samples.sum(), 4)
            self.assertEqual(group.fn.sum(), 1)
            self.assertEqual(group.fp.sum(), 1)
        self.assertEqual(set(slices.loc[slices.dimension.eq("question_type"), "group"]),
                         {"person", "reason", "location", "quantity"})

    def test_misaligned_source_text_labels_and_positions_are_rejected(self):
        for column, value in (("source_row", 2), ("question", "wrong"), ("y_true", 1)):
            changed = self.rows.copy()
            changed.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_prediction_rows(changed, self.frame)


if __name__ == "__main__":
    unittest.main()
