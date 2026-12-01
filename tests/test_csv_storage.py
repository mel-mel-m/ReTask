import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.activity_store import ActivityStore


class CsvStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "activity.csv"

    def read(self):
        with self.path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def start(self, store, last_seen="2026-12-01 10:00:10"):
        store.record_session("live", "program", "Code.exe", "2026-12-01 10:00:00", last_seen)

    def test_only_csv_files_are_created_and_backup_recovers_a_missing_activity_file(self):
        with ActivityStore(self.path, "a") as store:
            with store.transaction():
                self.start(store)
        rows = self.read()
        self.assertEqual({p.name for p in self.path.parent.iterdir()},
                         {"activity.csv", "activity.backup.csv", "activity.state.csv"})
        self.path.unlink()
        with ActivityStore(self.path) as store:
            store.export()
        self.assertEqual(self.read(), rows)

    def test_failed_batch_does_not_modify_activity_csv_or_advance_cursor(self):
        with ActivityStore(self.path, "a") as store:
            with store.transaction():
                self.start(store)
                store.set("website_cursor", "first")
            original = self.path.read_bytes()
            with self.assertRaises(RuntimeError):
                with store.transaction():
                    self.start(store, "2026-12-01 10:00:20")
                    store.set("website_cursor", "second")
                    raise RuntimeError("batch interrupted")
            store.export()
            self.assertEqual(self.path.read_bytes(), original)
            self.assertEqual(store.get("website_cursor"), "first")

    def test_state_write_failure_replays_without_duplicate_or_lost_session_time(self):
        with ActivityStore(self.path, "a") as store:
            store.default_task_label = '["coding"]'
            atomic_write = store._atomic_write

            def fail_state(path, contents):
                if path == store.state_path:
                    raise OSError("interrupted before cursor save")
                atomic_write(path, contents)

            with patch.object(store, "_atomic_write", side_effect=fail_state):
                with self.assertRaises(OSError):
                    with store.transaction():
                        self.start(store)
        with ActivityStore(self.path, "a") as store:
            with store.transaction():
                self.start(store)
                self.start(store, "2026-12-01 10:00:20")
        rows = self.read()
        self.assertEqual(len(rows), 1)
        self.assertEqual(float(rows[0]["duration_sec"]), 20)
        self.assertEqual(rows[0]["task_label"], '["coding"]')

    def test_reopened_session_keeps_person_and_never_counts_offline_time(self):
        with ActivityStore(self.path, "a") as store:
            with store.transaction():
                self.start(store)
        with ActivityStore(self.path, "b") as store:
            with store.transaction():
                store.recover_sessions()
        rows = self.read()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["participant_id"], "a")
        self.assertEqual(float(rows[0]["duration_sec"]), 10)


if __name__ == "__main__":
    unittest.main()
