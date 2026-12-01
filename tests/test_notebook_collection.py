"""배포 모델용 자료 연결과 참가자·출처별 이력 분리를 검증한다."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.retrainer import load_training_data, load_replay
from src.recency import chronological_splits
from src.task_episodes import extract_task_episodes


class NotebookCollectionTests(unittest.TestCase):
    def test_different_source_dates_each_reach_training_and_evaluation(self):
        windows = pd.DataFrame(
            {
                "window_start": list(
                    pd.date_range("2026-11-11", periods=9, freq="5min")
                )
                + list(pd.date_range("2026-11-30", periods=9, freq="5min")),
                "training_source": ["synthetic"] * 9 + ["collection"] * 9,
                "task_label": ['["coding"]'] * 18,
            }
        )
        parts, _ = chronological_splits(windows)
        for rows in parts:
            self.assertEqual(
                set(windows.iloc[rows].training_source), {"synthetic", "collection"}
            )
        for source in ("synthetic", "collection"):
            times = [
                windows.iloc[rows].loc[
                    lambda x: x.training_source.eq(source), "window_start"
                ]
                for rows in parts
            ]
            self.assertLess(times[0].max(), times[1].min())
            self.assertLess(times[1].max(), times[2].min())

    def test_confirmed_collection_and_synthetic_without_personal_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative, origin, labels in [
                ("data/activity_log.csv", "synthetic", ['["coding"]'] * 3),
                (
                    "data/activity_log.csv",
                    "collected",
                    ['["coding", "research"]', "[]", "[]"],
                ),
                ("data/activity_log.local.csv", "collected", ['["personal_only"]'] * 3),
            ]:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    {
                        "timestamp": pd.date_range(
                            "2026-11-20 10:00", periods=3, freq="5min"
                        ),
                        "source": "program",
                        "name": "editor",
                        "duration_sec": 300,
                        "participant_id": "student_01",
                        "data_origin": origin,
                        "task_label": labels,
                    }
                ).to_csv(
                    path,
                    mode="a" if path.exists() else "w",
                    header=not path.exists(),
                    index=False,
                )
            cutoff = pd.Timestamp("2026-11-20 10:10")
            dataset = load_training_data(
                root, 5, cutoff, include_personal=False, confirmed_only=True
            )
            windows = dataset.windows
            self.assertEqual(set(windows.training_source), {"synthetic", "collection"})
            self.assertEqual(windows.participant_id.nunique(), 2)
            self.assertEqual(len(windows), 4)
            collected = windows.loc[windows.training_source.eq("collection")]
            self.assertEqual(
                collected.task_label.tolist(), ['["coding", "research"]', ""]
            )
            self.assertEqual(collected.confirmed.tolist(), [True, False])
            episodes = extract_task_episodes(windows, confirmed_only=True)
            self.assertEqual(sum(e.label == "coding" for e in episodes), 2)
            # 같은 클래스는 공통 학습 대상이지만 서로 다른 참가자 구간은 이어 붙이지 않는다.
            self.assertEqual(len({e.participant for e in episodes}), 2)
            only_collection = load_training_data(
                root,
                5,
                cutoff,
                include_synthetic=False,
                include_personal=False,
                confirmed_only=True,
            )
            self.assertEqual(
                set(only_collection.windows.training_source), {"collection"}
            )
            snapshot = root / "replay.csv"
            windows.to_csv(snapshot, index=False)
            replay = load_replay(
                root,
                {
                    "replay_windows_path": "replay.csv",
                    "replay_until": "2026-11-20 10:00",
                },
                5,
                root / "data/activity_log.local.csv",
            )
            self.assertEqual(len(replay), 2)
            self.assertEqual(set(replay.training_source), {"synthetic", "collection"})


if __name__ == "__main__":
    unittest.main()
