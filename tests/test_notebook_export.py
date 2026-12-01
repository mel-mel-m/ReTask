import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data_pipeline import model_inputs
from src.inference import TaskPredictor, checkpoint_inputs, restore_model
from src.models import MODEL_REGISTRY, create_model
from src.notebook_export import publish_notebook_models
from src.retrainer import save_checkpoint


class NotebookExportTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model_dir = self.root / "models"
        self.features = ["program__vscode", "website__docs"]
        self.windows = pd.DataFrame(
            {
                "participant_id": ["A"] * 4 + ["B"] * 2,
                "window_start": pd.to_datetime(
                    [
                        "2026-11-25 09:00",
                        "2026-11-25 09:05",
                        "2026-11-25 09:10",
                        "2026-11-25 10:00",
                        "2026-11-25 09:00",
                        "2026-11-25 09:05",
                    ]
                ),
                "program__vscode": [10, 20, 30, 40, 50, 60],
                "website__docs": [60, 50, 40, 30, 20, 10],
            }
        )

    def checkpoint(self, name):
        params = {}
        model = create_model(name, 2, 2, **params).eval()
        checkpoint = {
            "model_name": name,
            "feature_cols": self.features,
            "feature_mean": [0.0, 0.0],
            "feature_scale": [10.0, 10.0],
            "class_names": ["coding", "research"],
            "input_type": MODEL_REGISTRY[name]["input_type"],
            "window_minutes": 5,
            "seq_len": 3,
            "model_params": params,
            "task_type": "multilabel",
            "state_dict": model.state_dict(),
        }
        with torch.no_grad():
            probabilities = (
                model(torch.from_numpy(checkpoint_inputs(self.windows, checkpoint)))
                .sigmoid()
                .numpy()
            )
        return checkpoint, probabilities

    def test_pooled_history_has_no_padding_people_or_gap_contamination(self):
        x = model_inputs(self.windows, self.features, "pooled", 3, 5)
        np.testing.assert_array_equal(x[:, :2], self.windows[self.features])
        np.testing.assert_array_equal(x[0, 2:], [0, 0])
        np.testing.assert_array_equal(x[1, 2:], [10, 60])
        np.testing.assert_array_equal(x[2, 2:], [15, 55])
        np.testing.assert_array_equal(x[3, 2:], [0, 0])
        np.testing.assert_array_equal(x[4, 2:], [0, 0])
        np.testing.assert_array_equal(x[5, 2:], [50, 20])

    def test_all_four_candidates_publish_and_active_takes_precedence(self):
        self.assertEqual(set(MODEL_REGISTRY), {"MLP", "POOLED_MLP", "GRU", "TCN"})
        checkpoints, expected = {}, {}
        for name in MODEL_REGISTRY:
            checkpoints[name], expected[name] = self.checkpoint(name)
        paths = publish_notebook_models(
            checkpoints, "POOLED_MLP", self.model_dir, self.windows, expected
        )
        self.assertTrue(all(path.exists() for path in paths.values()))
        self.assertEqual(len(list(self.model_dir.glob("*_baseline.pt"))), 4)
        with patch("src.inference.project_root", return_value=self.root):
            predictor = TaskPredictor(device="cpu")
        self.assertEqual(predictor.model_name, "POOLED_MLP")
        np.testing.assert_allclose(
            predictor.predict_probabilities(self.windows),
            expected["POOLED_MLP"],
            atol=1e-6,
        )
        # Same-family replacement must reload even though the displayed name stays the same.
        before = predictor.predict_probabilities(self.windows)
        checkpoint, _ = self.checkpoint("POOLED_MLP")
        checkpoint["state_dict"]["net.6.bias"] = torch.full((2,), 20.0)
        save_checkpoint(checkpoint, paths["active"])
        self.assertTrue(predictor.reload_if_changed())
        self.assertFalse(predictor.reload_if_changed())
        self.assertFalse(
            np.allclose(before, predictor.predict_probabilities(self.windows))
        )

    def test_failed_verification_keeps_existing_app_checkpoint(self):
        checkpoint, probabilities = self.checkpoint("POOLED_MLP")
        active = self.model_dir / "active_task_model.pt"
        save_checkpoint(checkpoint, active)
        original = active.read_bytes()
        with self.assertRaises(AssertionError):
            publish_notebook_models(
                {"POOLED_MLP": checkpoint},
                "POOLED_MLP",
                self.model_dir,
                self.windows,
                {"POOLED_MLP": np.zeros_like(probabilities)},
            )
        self.assertEqual(active.read_bytes(), original)
        self.assertFalse((self.model_dir / "pooled_mlp_baseline.pt").exists())

    def test_personalization_preserves_both_pooled_feature_groups(self):
        checkpoint, _ = self.checkpoint("POOLED_MLP")
        _, old = restore_model(checkpoint)
        _, expanded = restore_model(checkpoint, extra_features=1)
        old.eval()
        expanded.eval()
        x = torch.from_numpy(checkpoint_inputs(self.windows, checkpoint))
        zeros = torch.zeros((len(x), 1))
        new_x = torch.cat([x[:, :2], zeros, x[:, 2:], zeros], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(old(x), expanded(new_x))


if __name__ == "__main__":
    unittest.main()
