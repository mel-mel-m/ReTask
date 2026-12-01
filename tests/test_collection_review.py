import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from src.activity_collector import participant_activity_path
from src.activity_labels import label_activity, read_predictions, record_predictions
from src.data_pipeline import build_windows, load_activity_log
from src.inference import TaskPredictor
from src.labels import parse_labels
from src.models import create_model


class CollectionReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        model = create_model("MLP", 1, 2)
        for param in model.parameters():
            torch.nn.init.zeros_(param)
        checkpoint = self.root / "model.pt"
        torch.save(
            {
                "model_name": "MLP",
                "feature_cols": ["program__code.exe"],
                "class_names": ["coding", "research"],
                "input_type": "window",
                "window_minutes": 5,
                "task_type": "multilabel",
                "state_dict": model.state_dict(),
            },
            checkpoint,
        )
        self.predictor = TaskPredictor(checkpoint, device="cpu")

    def events(self, person, timestamp="2026-11-24 10:00:00"):
        path = participant_activity_path(person, self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(
            [
                dict(
                    timestamp=timestamp,
                    source="program",
                    name="code.exe",
                    duration_sec=60,
                    task_label="[]",
                    participant_id=person,
                    data_origin="collected",
                )
            ]
        )
        if path.exists():
            frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
        frame.to_csv(path, index=False)
        return path

    def test_final_partial_window_is_saved_only_when_requested(self):
        path = self.events("a")
        now = "2026-11-24 10:02:00"
        self.assertEqual(record_predictions(self.predictor, path, now=now), 0)
        self.assertEqual(
            record_predictions(self.predictor, path, now=now, include_incomplete=True),
            1,
        )
        self.assertEqual(
            record_predictions(self.predictor, path, now=now, include_incomplete=True),
            0,
        )

    def test_gui_prediction_correction_export_and_participant_isolation(self):
        from collect_gui import CollectionApp

        first = self.events("a")
        second = self.events("b")
        with (
            patch("collect_gui.TaskPredictor", return_value=self.predictor),
            patch(
                "collect_gui.participant_activity_path",
                side_effect=lambda person: participant_activity_path(person, self.root),
            ),
        ):
            app = CollectionApp()
            app.withdraw()
            self.addCleanup(app.destroy)
            app.participant.set("a")
            key = next(iter(app.rows))
            self.assertEqual(
                len(read_predictions(first.with_name("predicted_labels.csv"))), 0
            )
            app.tree.selection_set(key)
            app._select_window()
            self.assertEqual(
                set(parse_labels(app.label_entry.get())), {"coding", "research"}
            )
            app.label_entry.delete(0, "end")
            app.label_entry.insert(0, "코딩")
            app._update_suggestions()
            self.assertIn("coding", app.suggested_labels)
            app.label_entry.delete(0, "end")
            app.label_entry.insert(0, "coding, custom_task")
            app._refresh_review()
            app._select_window()
            self.assertEqual(app.label_entry.get(), "coding, custom_task")
            app._save_labels()
            windows = label_activity(
                build_windows(
                    load_activity_log(first).loc[lambda x: x.participant_id.eq("a")]
                ).windows,
                first.with_name("unused.csv"),
                5,
            )
            self.assertTrue(windows.confirmed.all())
            self.assertEqual(
                parse_labels(windows.iloc[0].task_label), ["coding", "custom_task"]
            )
            app._export_labels()
            exported = pd.read_csv(first.with_name("labeled_windows_a.csv"))
            self.assertEqual(exported.iloc[0].participant_id, "a")
            self.assertTrue(exported.iloc[0].confirmed)
            app.participant.set("b")
            self.assertFalse((second.parent / "participants").exists())
            self.assertEqual(app.label_entry.get(), "")
            key = next(iter(app.rows))
            app.tree.selection_set(key)
            app._select_window()
            self.assertNotIn("custom_task", app.label_entry.get())
            # Accepting an unchanged prediction also creates confirmed truth.
            app._save_labels()
            other = label_activity(
                build_windows(
                    load_activity_log(second).loc[lambda x: x.participant_id.eq("b")]
                ).windows,
                second.with_name("unused.csv"),
                5,
            )
            self.assertTrue(other.confirmed.all())
            self.assertEqual(
                set(parse_labels(other.iloc[0].task_label)), {"coding", "research"}
            )


if __name__ == "__main__":
    unittest.main()
