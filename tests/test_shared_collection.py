"""공통 활동 파일의 출처 보존과 참가자별 정답 연결을 검증한다."""

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.activity_store import ActivityStore
from src.retrainer import load_training_data


class SharedCollectionTests(unittest.TestCase):
    def test_collect_two_people_preserve_synthetic_and_load_corrections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data/activity_log.csv"
            path.parent.mkdir(parents=True)
            row = dict(
                timestamp="2026-11-20 10:00:00",
                source="program",
                name="code.exe",
                duration_sec=300,
                task_label='["coding"]',
                participant_id="a",
                data_origin="synthetic",
            )
            pd.DataFrame([row]).to_csv(path, index=False)
            for person in ("a", "b"):
                with ActivityStore(path, person) as store:
                    with store.transaction():
                        store.record_session(
                            person,
                            "program",
                            "code.exe",
                            row["timestamp"],
                            "2026-11-20 10:05:00",
                            ended=True,
                        )
                    store.export()
                with ActivityStore(path) as store:
                    with store.transaction():
                        store.set_window_label(
                            person, row["timestamp"], 5, f"task_{person}"
                        )
                    store.export()
            with ActivityStore(path) as store:
                path.unlink()
                store.export()
            with path.open(encoding="utf-8-sig", newline="") as file:
                saved = list(csv.DictReader(file))
            self.assertEqual(len(saved), 3)
            self.assertEqual(
                [r["data_origin"] for r in saved],
                ["synthetic", "collected", "collected"],
            )
            self.assertEqual([r["participant_id"] for r in saved], ["a", "a", "b"])
            data = load_training_data(
                root,
                5,
                pd.Timestamp("2026-11-21"),
                include_personal=False,
                confirmed_only=True,
            )
            self.assertEqual(
                set(data.windows.task_label), {'["coding"]', '["task_a"]', '["task_b"]'}
            )
            self.assertEqual(data.windows.participant_id.nunique(), 3)


if __name__ == "__main__":
    unittest.main()
