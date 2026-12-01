import unittest

import numpy as np
import pandas as pd

from src.recency import chronological_splits


class FixedSplitTests(unittest.TestCase):
    def setUp(self):
        self.windows = pd.DataFrame({
            "window_start": pd.to_datetime(["2026-11-29 08:15", "2026-11-30 12:00", "2026-11-30 23:45",
                                            "2026-12-01 09:05", "2026-12-01 09:10", "2026-12-01 10:00"]),
            "task_label": ['["coding"]'] * 6,
            "training_source": ["collection"] * 6,
        })

    def test_explicit_boundaries_keep_later_evaluation_windows_fixed(self):
        parts, reference = chronological_splits(self.windows, validation_start="2026-11-30 23:45", test_start="2026-12-01 09:10")
        for actual, expected in zip(parts, ([0, 1], [2, 3], [4, 5])):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(reference, pd.Timestamp("2026-11-30 23:45"))
        reduced = self.windows.iloc[1:].reset_index(drop=True)
        reduced_parts, _ = chronological_splits(reduced, validation_start="2026-11-30 23:45", test_start="2026-12-01 09:10")
        for original_idx, reduced_idx in zip(parts[1:], reduced_parts[1:]):
            self.assertEqual(self.windows.iloc[original_idx].window_start.tolist(), reduced.iloc[reduced_idx].window_start.tolist())

    def test_missing_or_reversed_boundaries_are_rejected(self):
        for kwargs in ({"validation_start": "2026-11-30"}, {"test_start": "2026-12-01"},
                       {"validation_start": "2026-12-01", "test_start": "2026-11-30"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                chronological_splits(self.windows, **kwargs)
