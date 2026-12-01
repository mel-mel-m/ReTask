import unittest

import numpy as np
import pandas as pd
import torch

from src.data_pipeline import WindowDataset, model_inputs
from src.inference import checkpoint_inputs, restore_model
from src.labels import dump_labels, parse_labels
from src.retrainer import fit_task_model
from src.task_episodes import (
    extract_task_episodes,
    episode_prefix_samples,
    training_examples,
    episode_detection_metrics,
)


class TaskEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.windows = pd.DataFrame(
            {
                "participant_id": ["A"] * 6 + ["B"] * 3,
                "window_start": pd.to_datetime(
                    [
                        "2026-11-01 09:00",
                        "2026-11-01 09:05",
                        "2026-11-01 09:10",
                        "2026-11-01 09:15",
                        "2026-11-01 09:20",
                        "2026-11-01 10:00",
                        "2026-11-01 09:00",
                        "2026-11-01 09:05",
                        "2026-11-01 09:10",
                    ]
                ),
                "task_label": [
                    dump_labels(x)
                    for x in [
                        ["coding"],
                        ["coding", "music"],
                        ["coding"],
                        ["research"],
                        [],
                        ["coding"],
                        ["coding"],
                        ["coding", "music"],
                        ["research"],
                    ]
                ],
                "confirmed": [True] * 9,
                "program__vscode": np.arange(1, 10, dtype=float),
                "website__docs": np.arange(11, 20, dtype=float),
            }
        )
        self.features = ["program__vscode", "website__docs"]
        self.values = self.windows[self.features].to_numpy(dtype=np.float32)
        self.targets = np.asarray(
            [
                [
                    label in parse_labels(text)
                    for label in ["coding", "music", "research"]
                ]
                for text in self.windows.task_label
            ],
            dtype=np.float32,
        )

    def test_label_presence_survives_other_labels_and_cuts_people_gaps_unknowns(self):
        episodes = extract_task_episodes(self.windows)
        coding = [(e.participant, e.rows) for e in episodes if e.label == "coding"]
        self.assertEqual(coding, [("A", (0, 1, 2)), ("A", (5,)), ("B", (6, 7))])
        music = [e.rows for e in episodes if e.label == "music"]
        self.assertEqual(music, [(1,), (7,)])

    def test_splits_and_unconfirmed_rows_cannot_bridge_training_episodes(self):
        pieces = extract_task_episodes(self.windows, allowed_rows=[0, 2])
        self.assertEqual([e.rows for e in pieces], [(0,), (2,)])
        changed = self.windows.copy()
        changed.loc[1, "confirmed"] = False
        episodes = extract_task_episodes(changed, confirmed_only=True)
        self.assertNotIn((0, 1, 2), [e.rows for e in episodes])

    def test_prefixes_are_causal_and_keep_full_positive_and_negative_targets(self):
        batch = episode_prefix_samples(
            self.windows,
            [0, 1, 2, 3, 6, 7, 8],
            self.values,
            self.targets,
            "sequence",
            3,
            5,
        )
        for x, y, row in zip(batch["x"], batch["y"], batch["target_rows"]):
            donors = x[:, 0].astype(int) - 1
            self.assertTrue((donors <= row).all())
            self.assertTrue(
                (
                    self.windows.iloc[donors].participant_id
                    == self.windows.iloc[row].participant_id
                ).all()
            )
            np.testing.assert_array_equal(y, self.targets[row])
            self.assertNotIn(4, donors)
            self.assertNotIn(5, donors)
        # The music prefix at A's second row starts there, while coding starts earlier.
        variants = batch["x"][batch["target_rows"] == 1]
        self.assertEqual(len(variants), 2)
        self.assertFalse(np.array_equal(variants[0], variants[1]))

    def test_hybrid_loss_mass_does_not_depend_on_number_of_prefixes(self):
        rows = np.array([0, 1, 2, 3, 6, 7, 8])
        stream = model_inputs(self.windows, self.features, "sequence", 3, 5)
        x, y, weights, info = training_examples(
            self.windows,
            rows,
            self.values,
            stream,
            self.targets,
            np.ones(9),
            "sequence",
            3,
            5,
            "hybrid",
            0.4,
        )
        count = info["n_episode_prefixes"]
        self.assertAlmostEqual(weights[:count].sum(), 0.4)
        self.assertAlmostEqual(weights[count:].sum(), 0.6)
        np.testing.assert_array_equal(y[count:], self.targets[rows])

    def test_stream_inference_never_reads_ground_truth_labels_or_boundaries(self):
        original = model_inputs(self.windows, self.features, "sequence", 3, 5)
        changed = model_inputs(
            self.windows.assign(task_label='["different"]'),
            self.features,
            "sequence",
            3,
            5,
        )
        np.testing.assert_array_equal(original, changed)

    def test_episode_detection_penalizes_extra_predictions(self):
        rows = np.array([0, 1, 2, 3, 6, 7, 8])
        actual = self.targets[rows].astype(bool)
        perfect = episode_detection_metrics(
            self.windows, rows, actual, actual, ["coding", "music", "research"]
        )
        self.assertEqual(perfect["episode_f1"], 1.0)
        excessive = actual.copy()
        excessive[:, 1] = True
        metrics = episode_detection_metrics(
            self.windows, rows, actual, excessive, ["coding", "music", "research"]
        )
        self.assertLess(metrics["episode_f1"], 1.0)

    def test_fit_roundtrip_uses_episodes_and_new_personal_classes(self):
        torch.set_num_threads(2)
        frames = []
        for day in range(5):
            frame = self.windows.iloc[:4].copy()
            frame.window_start += pd.Timedelta(days=day)
            frames.append(frame)
        windows = pd.concat(frames, ignore_index=True)
        dataset = WindowDataset(windows, self.features, self.features)
        checkpoint, result = fit_task_model(
            dataset,
            windows,
            "GRU",
            5,
            3,
            benchmark=True,
            epochs=1,
            device="cpu",
            training_policy="hybrid",
            episode_fraction=0.4,
            evaluate_test=False,
        )
        self.assertGreater(result["n_episodes"], 0)
        self.assertGreater(result["n_training_examples"], result["n_train"])
        self.assertEqual(
            checkpoint["training"]["inference"], "boundary_free_causal_stream"
        )
        self.assertIsNone(result["test_macro_f1"])
        _, model = restore_model(checkpoint)
        with torch.no_grad():
            self.assertEqual(
                model(torch.from_numpy(checkpoint_inputs(windows, checkpoint))).shape,
                (20, 3),
            )
        personal = windows.copy()
        personal.task_label = personal.task_label.map(
            lambda x: dump_labels(["new_task", *parse_labels(x)])
        )
        updated, adaptation = fit_task_model(
            dataset,
            personal,
            "GRU",
            5,
            3,
            baseline=checkpoint,
            replay=windows,
            benchmark=True,
            epochs=1,
            device="cpu",
        )
        self.assertIn("new_task", updated["class_names"])
        self.assertEqual(updated["training"]["episode_fraction"], 0.4)
        self.assertGreater(adaptation["n_replay"], 0)
        _, restored = restore_model(updated)
        with torch.no_grad():
            self.assertEqual(
                restored(torch.from_numpy(checkpoint_inputs(personal, updated))).shape,
                (20, 4),
            )

        # The GUI path evaluates the past first, then refits on all eligible personal records.
        deployed, full_result = fit_task_model(
            dataset,
            personal,
            "GRU",
            5,
            3,
            baseline=checkpoint,
            replay=windows,
            epochs=1,
            device="cpu",
        )
        self.assertTrue(full_result["refit_all"])
        self.assertEqual(full_result["n_train"], len(personal))
        self.assertEqual(deployed["training"]["episode_fraction"], 0.4)
        self.assertEqual(
            deployed["evaluation"]["scope"], "chronological_before_full_fit"
        )


if __name__ == "__main__":
    unittest.main()
