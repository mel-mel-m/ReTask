import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data_pipeline import WindowDataset, model_inputs
from src.retrainer import fit_task_model, load_training_data
from src.source_weights import SOURCE_WEIGHTS, source_weights
from src.task_episodes import training_examples
from src.trainer import make_data_loader


class SourceWeightTests(unittest.TestCase):
    def setUp(self):
        self.windows = pd.DataFrame(
            {
                "participant_id": ["generated"] * 2
                + ["participant"] * 2
                + ["local"] * 2,
                "window_start": pd.to_datetime(
                    ["2026-11-20 10:00", "2026-11-20 10:05"] * 3
                ),
                "data_origin": ["synthetic"] * 2 + ["collected"] * 4,
                "training_source": ["synthetic"] * 2
                + ["collection"] * 2
                + ["personal"] * 2,
                "task_label": ['["coding"]', '["research"]'] * 3,
                "confirmed": [True] * 6,
                "program__vscode": np.arange(1, 7, dtype=float),
            }
        )
        self.features = ["program__vscode"]

    def test_sources_and_legacy_fallback(self):
        np.testing.assert_array_equal(source_weights(self.windows), [1, 1, 2, 2, 4, 4])
        legacy = pd.DataFrame({"data_origin": ["synthetic", "collected", "unknown"]})
        np.testing.assert_array_equal(source_weights(legacy), [1, 4, 1])
        legacy["participant_id"] = ["synthetic_student", "real_student", "old_student"]
        np.testing.assert_array_equal(source_weights(legacy), [1, 2, 1])
        # File placement cannot turn generated observations into real observations.
        legacy["training_source"] = "personal"
        self.assertEqual(source_weights(legacy)[0], 1)

    def test_source_ratios_survive_every_training_policy(self):
        values = self.windows[self.features].to_numpy(dtype=np.float32)
        targets = np.tile(np.eye(2, dtype=np.float32), (3, 1))
        for policy in ("stream", "episode", "hybrid"):
            with self.subTest(policy=policy):
                x, _, weights, _ = training_examples(
                    self.windows,
                    np.arange(6),
                    values,
                    values,
                    targets,
                    np.ones(6),
                    "window",
                    3,
                    5,
                    policy,
                    0.4,
                    source_multipliers=source_weights(self.windows),
                )
                # Same labels, age, and episode shape: only provenance differs.
                mass = [
                    weights[(x[:, 0] >= low) & (x[:, 0] <= low + 1)].sum()
                    for low in (1, 3, 5)
                ]
                np.testing.assert_allclose(np.asarray(mass) / mass[0], [1, 2, 4])

    def test_fit_weights_scaler_and_replay_without_erasing_source_ratios(self):
        torch.set_num_threads(2)
        dataset = WindowDataset(self.windows, self.features, self.features)
        options = dict(
            epochs=1,
            device="cpu",
            training_policy="stream",
            _full_fit=True,
            reference_time=pd.Timestamp("2026-11-20 10:10"),
        )
        with patch("src.retrainer.make_data_loader", wraps=make_data_loader) as loader:
            checkpoint, _ = fit_task_model(
                dataset, self.windows, "MLP", 5, 3, **options
            )
            actual = loader.call_args_list[0].args[2]
        np.testing.assert_allclose(actual[::2] / actual[0], [1, 2, 4])
        self.assertEqual(checkpoint["training"]["source_weights"], SOURCE_WEIGHTS)
        self.assertAlmostEqual(
            checkpoint["feature_mean"][0],
            np.average(self.windows.program__vscode, weights=actual),
        )
        with patch("src.retrainer.make_data_loader", wraps=make_data_loader) as loader:
            fit_task_model(
                dataset,
                self.windows.iloc[2:].reset_index(drop=True),
                "MLP",
                5,
                3,
                baseline=checkpoint,
                replay=self.windows.iloc[:2],
                **options,
            )
            actual = loader.call_args_list[0].args[2]
        # Training rows are collection, personal, then synthetic replay.
        np.testing.assert_allclose(actual[::2] / actual[-2], [2, 4, 1])

    def test_loads_all_files_without_sharing_histories_or_personal_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                root / "data/activity_log.csv",
                root / "data/activity_log.csv",
                root / "data/activity_log.local.csv",
            ]
            for index, path in enumerate(paths):
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    {
                        "timestamp": [
                            "2026-11-20 10:00",
                            "2026-11-20 10:05",
                            "2026-11-20 10:10",
                        ],
                        "source": ["program"] * 3,
                        "name": [f"app{index}.exe"] * 3,
                        "duration_sec": [300] * 3,
                        "task_label": ['["coding"]', '["research"]', '["coding"]'],
                        "participant_id": ["local"] * 3,
                        "data_origin": ["synthetic" if index == 0 else "collected"] * 3,
                    }
                ).to_csv(
                    path,
                    mode="a" if path.exists() else "w",
                    header=not path.exists(),
                    index=False,
                )
            pd.DataFrame(
                {"timestamp": ["2026-11-20 10:00"], "actual_task": ['["corrected"]']}
            ).to_csv(root / "data/feedback.csv", index=False)
            cutoff = pd.Timestamp("2026-11-20 10:10")
            dataset = load_training_data(root, 5, cutoff)
            windows = dataset.windows
            self.assertEqual(len(windows), 6)
            self.assertEqual(windows.participant_id.nunique(), 3)
            self.assertEqual(
                set(windows.training_source), {"synthetic", "collection", "personal"}
            )
            self.assertFalse(windows[dataset.usage_cols].isna().any().any())
            self.assertFalse(
                windows.loc[windows.training_source.eq("synthetic"), "task_label"]
                .str.contains("corrected")
                .any()
            )
            self.assertTrue(
                windows.loc[windows.training_source.eq("personal"), "task_label"]
                .str.contains("corrected")
                .any()
            )
            # First sequence for every source repeats its own first row only.
            sequences = model_inputs(windows, dataset.usage_cols, "sequence", 3, 5)
            for _, group in windows.groupby("participant_id"):
                first = group.index[0]
                np.testing.assert_array_equal(
                    sequences[first],
                    np.tile(
                        windows.loc[first, dataset.usage_cols].to_numpy(
                            dtype=np.float32
                        ),
                        (3, 1),
                    ),
                )
            personal = load_training_data(root, 5, cutoff, include_synthetic=False)
            self.assertEqual(
                set(personal.windows.training_source), {"collection", "personal"}
            )


if __name__ == "__main__":
    unittest.main()
