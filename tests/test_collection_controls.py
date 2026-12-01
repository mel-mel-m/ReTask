import importlib.util
import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from src.activity_collector import PersonalActivityCollector
from src.activity_store import ActivityStore
from src.data_pipeline import build_windows, load_activity_log, personal_activity_path


class CollectionControlTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_personal_path_is_separate_even_without_base_file(self):
        self.assertEqual(
            personal_activity_path(self.root), self.root / "data/activity_log.local.csv"
        )

    def test_origin_survives_recovery_and_window_export(self):
        path = self.root / "activity.csv"
        with ActivityStore(path, "a") as store:
            with store.transaction():
                store.record_session(
                    "one",
                    "program",
                    "code.exe",
                    "2026-11-25 10:00:00",
                    "2026-11-25 10:00:10",
                )
            store.export()
        path.unlink()
        with ActivityStore(path) as store:
            store.export()
        windows = build_windows(load_activity_log(path))
        self.assertEqual(windows.windows.data_origin.tolist(), ["collected"])
        self.assertNotIn("data_origin", windows.feature_cols)

    def test_synthetic_origin_is_preserved_in_shared_store(self):
        path = self.root / "synthetic.csv"
        path.write_text(
            "timestamp,source,name,duration_sec,task_label,data_origin\n"
            "2026-11-25 10:00:00,program,code.exe,10,[],synthetic\n",
            encoding="utf-8",
        )
        with ActivityStore(path) as store:
            with store.transaction():
                store.record_session(
                    "new",
                    "program",
                    "code.exe",
                    "2026-11-25 11:00:00",
                    "2026-11-25 11:00:10",
                )
            store.export()
        self.assertEqual(
            load_activity_log(path).data_origin.tolist(), ["synthetic", "collected"]
        )

    def test_stop_before_start_does_not_read_history_or_create_files(self):
        collector = PersonalActivityCollector(self.root / "personal.csv")
        with patch.object(collector, "_read_website_events") as read:
            collector.stop()
            read.assert_not_called()
        self.assertFalse(collector.csv_path.exists())

    def test_personal_mode_clips_web_activity_to_active_run(self):
        collector = PersonalActivityCollector(self.root / "personal.csv")
        collector.collection_start = datetime(2026, 11, 25, 10)
        collector.collection_end = datetime(2026, 11, 25, 10, 0, 10)
        event = dict(
            timestamp="2026-11-25 09:59:00",
            duration_sec=100,
            session_id="web",
            last_seen="2026-11-25 10:00:40",
        )
        clipped = collector._collection_event(event)
        self.assertEqual(clipped["duration_sec"], 10)
        collector.collection_run = "new-run"
        self.assertNotEqual(
            collector._collection_event(event)["session_id"], clipped["session_id"]
        )

    def test_native_host_collection_status_defaults_off_and_expires(self):
        spec = importlib.util.spec_from_file_location(
            "host",
            Path(__file__).resolve().parents[1]
            / "chrome_activity_tracker/native_host/host.py",
        )
        host = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(host)
        control = self.root / "control.json"
        with (
            patch.object(host, "CONTROL_PATH", control),
            patch.object(host, "write_message") as reply,
        ):
            host.process_message({"type": "collection_status", "event_id": "status"})
            self.assertFalse(reply.call_args.args[0]["active"])
            control.write_text(
                json.dumps(
                    dict(
                        active=True,
                        run_id="run",
                        expires_at_ms=time.time() * 1000 + 15000,
                    )
                )
            )
            host.process_message({"type": "collection_status", "event_id": "status"})
            self.assertTrue(reply.call_args.args[0]["active"])
            self.assertEqual(reply.call_args.args[0]["event_id"], "status")
            control.write_text(json.dumps(dict(active=True, expires_at_ms=1)))
            host.process_message({"type": "collection_status"})
            self.assertFalse(reply.call_args.args[0]["active"])

    def test_user_gui_starts_stopped_and_buttons_control_collector(self):
        from app_gui import ReTaskApp

        with patch("app_gui.PersonalActivityCollector") as factory:
            factory.return_value.csv_path = self.root / "personal.csv"
            app = ReTaskApp()
            app.withdraw()
            self.addCleanup(app.destroy)
            factory.return_value.start.assert_not_called()
            self.assertEqual(str(app.collection_stop_button.cget("state")), "disabled")
            app._start_activity_collection()
            factory.return_value.start.assert_called_once()
            self.assertEqual(str(app.collection_start_button.cget("state")), "disabled")
            app._stop_activity_collection()
            factory.return_value.stop.assert_called_once()
            self.assertEqual(str(app.collection_start_button.cget("state")), "normal")
