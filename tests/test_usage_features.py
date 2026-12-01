import unittest

import numpy as np
import pandas as pd

from src.data_pipeline import build_windows, model_inputs
from src.inference import restore_model


class UsageFeatureTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-11-16 09:00", "2026-11-16 09:05"]),
                "source": ["program", "website"],
                "name": ["code.exe", "example.com"],
                "duration_sec": [300, 150],
                "task_label": ["coding", "research"],
            }
        )

    def test_clock_and_weekday_do_not_change_inputs(self):
        original = build_windows(self.events)
        shifted = build_windows(
            self.events.assign(
                timestamp=self.events.timestamp + pd.Timedelta(days=5, hours=11)
            )
        )
        self.assertEqual(original.feature_cols, original.usage_cols)
        self.assertEqual(original.feature_cols, shifted.feature_cols)
        for input_type in ("window", "sequence", "pooled"):
            with self.subTest(input_type=input_type):
                first = model_inputs(
                    original.windows, original.feature_cols, input_type, 3, 5
                )
                second = model_inputs(
                    shifted.windows, shifted.feature_cols, input_type, 3, 5
                )
                np.testing.assert_array_equal(first, second)
        self.assertEqual(original.windows[original.usage_cols].to_numpy().sum(), 450)

    def test_legacy_checkpoint_cannot_be_restored(self):
        for name in (
            "hour_sin",
            "hour_cos",
            "weekday_sin",
            "weekday_cos",
            "is_weekend",
        ):
            with self.subTest(feature=name), self.assertRaises(ValueError):
                restore_model({"feature_cols": ["program__vscode", name]})

    def test_metadata_cannot_be_selected_as_model_input(self):
        windows = build_windows(self.events).windows
        for name in ("window_start", "timestamp", "hour", "weekday", "participant_id"):
            with self.subTest(feature=name), self.assertRaises(ValueError):
                model_inputs(windows, [name], "window", 3, 5)


if __name__ == "__main__":
    unittest.main()
