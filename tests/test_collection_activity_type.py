"""직접 지정한 활동 유형과 구간별 교정이 세션 갱신 후에도 보존되는지 확인한다."""

import tempfile
import unittest
from pathlib import Path

from src.activity_store import ActivityStore
from src.data_pipeline import load_activity_log, build_windows


class CollectionActivityTypeTests(unittest.TestCase):
    def test_window_correction_splits_event_and_survives_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "activity_log.csv"
            with ActivityStore(path, "a") as store:
                store.default_task_label = '["coding"]'
                with store.transaction():
                    store.record_session(
                        "one",
                        "program",
                        "editor",
                        "2026-11-30 10:03:00",
                        "2026-11-30 10:08:00",
                    )
                    store.set_window_label("a", "2026-11-30 10:05:00", 5, "research")
                store.export()
            with ActivityStore(path, "b") as store:
                with store.transaction():
                    store.record_session(
                        "two",
                        "website",
                        "example.org",
                        "2026-11-30 10:05:00",
                        "2026-11-30 10:06:00",
                    )
                store.export()
            with ActivityStore(path, "a") as store:
                with store.transaction():
                    store.record_session(
                        "one",
                        "program",
                        "editor",
                        "2026-11-30 10:03:00",
                        "2026-11-30 10:11:00",
                    )
                path.unlink()
                store.export()
            events = load_activity_log(path)
            a = events.loc[events.participant_id.eq("a")]
            self.assertEqual(a.duration_sec.sum(), 480)
            self.assertEqual(
                a.task_label.tolist(), ['["coding"]', '["research"]', '["coding"]']
            )
            self.assertEqual(
                events.loc[events.participant_id.eq("b"), "task_label"].tolist(), [""]
            )
            self.assertEqual(
                build_windows(a).windows.task_label.tolist(),
                ['["coding"]', '["research"]', '["coding"]'],
            )
            self.assertFalse((path.parent / "participants").exists())


if __name__ == "__main__":
    unittest.main()
