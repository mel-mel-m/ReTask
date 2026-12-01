import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.activity_store import ActivityStore


FIELDS = ["timestamp", "source", "name", "duration_sec", "task_label", "data_origin", "participant_id"]


class CsvSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "activity.csv"

    def row(self, person="25039", origin="collected", label='["coding"]'):
        return dict(timestamp="2026-11-30 10:00:00", source="program", name="Code.exe",
                    duration_sec="60", task_label=label, data_origin=origin, participant_id=person)

    def write(self, rows):
        fields = FIELDS + (["event_key"] if any("event_key" in row for row in rows) else [])
        for row in rows:
            for field in fields:
                row.setdefault(field, "")
        with self.path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def read(self):
        with self.path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_csv_edits_do_not_restore_deleted_synthetic_or_lose_new_person(self):
        self.write([self.row("student_01", "synthetic"), self.row()])
        with ActivityStore(self.path) as store:
            store.export()
        self.write([self.row(), self.row("vvvvv", label='["gaming"]')])
        with ActivityStore(self.path, "25039") as store:
            with store.transaction():
                store.record_session("new", "program", "chrome.exe", "2026-12-01 10:00:00",
                                     "2026-12-01 10:01:00", ended=True)
            store.export()
        rows = self.read()
        self.assertEqual([r["participant_id"] for r in rows], ["25039", "vvvvv", "25039"])
        self.assertFalse(any(r["data_origin"] == "synthetic" for r in rows))
        with ActivityStore(self.path) as store:
            self.path.unlink()
            store.export()
        self.assertEqual(self.read(), rows)

    def test_manual_labels_override_materialized_window_labels_and_preserve_duplicates(self):
        self.write([self.row()])
        with ActivityStore(self.path) as store:
            with store.transaction():
                store.set_window_label("25039", "2026-11-30 10:00:00", 5, "research")
            store.export()
        revised = self.row(label='["writing"]')
        self.write([revised, revised, self.row("25039", "reconstructed", '["entertainment"]')])
        with ActivityStore(self.path) as store:
            store.export()
            self.path.unlink()
            store.export()
        rows = self.read()
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["task_label"] for r in rows], ['["writing"]', '["writing"]', '["entertainment"]'])

    def test_conflicting_external_edit_during_capture_is_not_overwritten(self):
        self.write([self.row()])
        with ActivityStore(self.path, "25039") as store:
            with store.transaction():
                store.record_session("live", "program", "chrome.exe", "2026-12-01 10:00:00",
                                     "2026-12-01 10:00:10")
            store.export()
            edited = self.read() + [self.row("vvvvv")]
            self.write(edited)
            with self.assertRaises(ValueError):
                store.export()
            self.assertEqual(self.read(), edited)
            self.assertEqual(len(self.read()), 3)

    def test_external_edit_while_export_is_being_written_is_preserved(self):
        self.write([self.row()])
        with ActivityStore(self.path) as store:
            store.append(self.row("b"), "new")
            export_rows = store._export_rows
            edited = [self.row(), self.row("vvvvv")]

            def edit_during_export(has_people):
                self.write(edited)
                yield from export_rows(has_people)

            with patch.object(store, "_export_rows", side_effect=edit_during_export):
                with self.assertRaises(ValueError):
                    store.export()
            self.assertEqual(self.read(), edited)


if __name__ == "__main__":
    unittest.main()
