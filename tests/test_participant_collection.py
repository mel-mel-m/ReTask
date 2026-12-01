import csv
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from src.activity_collector import PersonalActivityCollector, participant_activity_path
from src.activity_store import ActivityStore


class ParticipantCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_participant_path_validation(self):
        self.assertEqual(
            participant_activity_path(" student_01 ", self.root),
            self.root / "data/activity_log.csv",
        )
        for invalid in ("", "../other", "a/b", "a\\b", "con", "LPT1", "a" * 65):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                participant_activity_path(invalid, self.root)

    def test_participant_survives_sessions_recovery_and_reopen(self):
        path = self.root / "activity.csv"
        with ActivityStore(path, "student_01") as store:
            with store.transaction():
                store.record_session(
                    "program",
                    "program",
                    "code.exe",
                    "2026-11-25 10:00:00",
                    "2026-11-25 10:00:10",
                )
                store.record_session(
                    "web",
                    "website",
                    "example.com",
                    "2026-11-25 10:00:00",
                    "2026-11-25 10:00:05",
                )
            store.export()
        with ActivityStore(path) as store:
            with store.transaction():
                store.recover_sessions()
            path.unlink()  # CSV is recoverable from its CSV backup.
            store.export()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["participant_id"] for row in rows], ["student_01"] * 2)
        self.assertEqual([float(row["duration_sec"]) for row in rows], [10, 5])
        with ActivityStore(path, "student_02") as store:
            with store.transaction():
                store.record_session(
                    "second",
                    "program",
                    "code.exe",
                    "2026-11-25 11:00:00",
                    "2026-11-25 11:00:10",
                )
            store.export()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            self.assertEqual(
                [r["participant_id"] for r in csv.DictReader(handle)],
                ["student_01", "student_01", "student_02"],
            )

    def test_personal_csv_still_has_no_participant_column(self):
        path = self.root / "personal.csv"
        with ActivityStore(path) as store:
            store.export()
        self.assertNotIn("participant_id", path.read_text(encoding="utf-8-sig"))
        with ActivityStore(path, "student_01") as store:
            store.export()

    def test_web_history_exclusion_and_collection_boundary(self):
        path = self.root / "activity.csv"
        collector = PersonalActivityCollector(path, participant_id="student_01")
        collector.collection_start = datetime(2026, 11, 25, 10, 0, 0)
        collector.collection_end = datetime(2026, 11, 25, 10, 0, 10)
        queue = self.root / "web.jsonl"
        base = dict(
            source="website",
            name="example.com",
            duration_sec=30,
            timestamp="2026-11-25 09:59:50",
        )
        events = [
            dict(base, timestamp="2026-11-24 09:00:00"),
            dict(base, participant_id="synthetic_student"),
            dict(
                base, session_id="live", last_seen="2026-11-25 10:00:20", action="end"
            ),
            dict(base, event_id="segment"),
        ]
        queue.write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
        )
        with patch("src.activity_collector.WEBSITE_QUEUE", queue):
            collector._read_website_events()
            collector._read_website_events()  # Reading twice cannot duplicate events.
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["participant_id"] == "student_01" for row in rows))
        self.assertEqual([float(row["duration_sec"]) for row in rows], [10, 10])

    def test_participants_and_restarted_runs_have_separate_web_sessions(self):
        event = dict(
            timestamp="2026-11-25 10:00:00",
            last_seen="2026-11-25 10:00:10",
            session_id="browser-session",
            duration_sec=10,
        )
        first = PersonalActivityCollector(self.root / "a.csv", participant_id="a")
        second = PersonalActivityCollector(self.root / "b.csv", participant_id="b")
        for collector in (first, second):
            collector.collection_start = datetime(2026, 11, 25, 10, 0)
            collector.collection_end = datetime(2026, 11, 25, 10, 0, 10)
        self.assertNotEqual(
            first._collection_event(event)["session_id"],
            second._collection_event(event)["session_id"],
        )

    def test_deleted_or_replaced_website_queue_preserves_saved_history(self):
        path = self.root / "activity.csv"
        queue = self.root / "website_events.jsonl"
        collector = PersonalActivityCollector(path, participant_id="student_01")
        collector.collection_start = datetime(2026, 11, 25, 10, 0)
        collector.collection_end = datetime(2026, 11, 25, 11, 0)
        first = dict(timestamp="2026-11-25 10:00:00", source="website",
                     name="www.youtube.com", duration_sec=30, event_id="first")
        queue.write_text(json.dumps(first) + "\n", encoding="utf-8")
        with patch("src.activity_collector.WEBSITE_QUEUE", queue):
            collector._read_website_events()
            original = path.read_bytes()
            queue.unlink()
            collector._read_website_events()
            self.assertEqual(path.read_bytes(), original)
            # The queue is not needed even when the activity CSV needs its backup.
            path.unlink()
            with ActivityStore(path) as store:
                store.export()
            with path.open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual([r["name"] for r in csv.DictReader(handle)], ["www.youtube.com"])
            second = dict(first, timestamp="2026-11-25 10:05:00", name="www.instagram.com", event_id="second")
            queue.write_text(json.dumps(second) + "\n", encoding="utf-8")
            collector._read_website_events()
            collector._read_website_events()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            self.assertEqual([r["name"] for r in csv.DictReader(handle)],
                             ["www.youtube.com", "www.instagram.com"])

    def test_collection_gui_locks_id_until_stopped(self):
        from collect_gui import CollectionApp

        app = CollectionApp()
        app.withdraw()
        self.addCleanup(app.destroy)
        app.participant.set("student_01")
        with patch("collect_gui.PersonalActivityCollector") as factory:
            collector = factory.return_value
            collector.csv_path = self.root / "mock.csv"
            collector.start.return_value = True
            app._start()
            factory.assert_called_once_with(participant_id="student_01")
            self.assertEqual(str(app.entry.cget("state")), "disabled")
            app._stop()
            collector.stop.assert_called_once()
            self.assertEqual(str(app.entry.cget("state")), "normal")


if __name__ == "__main__":
    unittest.main()
