"""활동, 수집 상태와 복구 사본을 CSV로만 저장한다."""

import copy
import csv
import hashlib
import io
import json
import math
import os
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

FIELDS = ["timestamp", "source", "name", "duration_sec", "task_label"]


def website_key(event):
    if event.get("event_id"):
        return "website:" + event["event_id"]
    values = [event["timestamp"], event["name"], round(float(event["duration_sec"]))]
    return "legacy:" + hashlib.sha256(json.dumps(values).encode()).hexdigest()


class ActivityStore:
    def __init__(self, csv_path, participant_id=None):
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path = self.path.with_name(self.path.stem + ".state.csv")
        self.backup_path = self.path.with_name(self.path.stem + ".backup.csv")
        self.default_task_label = "[]"
        self._original_contents = self.path.read_bytes() if self.path.exists() else None
        contents = self._original_contents
        if contents is None and self.backup_path.exists():
            contents = self.backup_path.read_bytes()
        self._events = []
        self._fieldnames = FIELDS + ["data_origin"]
        if contents:
            reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
            if not set(FIELDS).issubset(reader.fieldnames or []):
                raise ValueError("활동 CSV의 필수 열을 확인하세요.")
            self._fieldnames = list(reader.fieldnames)
            self._events = list(reader)
        self._metadata, self._sessions, self._labels = {}, {}, {}
        if self.state_path.exists():
            with self.state_path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    target = {"metadata": self._metadata, "session": self._sessions,
                              "label": self._labels}.get(row["kind"])
                    if target is not None:
                        target[row["key"]] = json.loads(row["value"])
        self.participant_id = participant_id or self.get("participant_id")
        self._events_dirty = self._state_dirty = False
        for row in self._events:
            duration = float(row["duration_sec"])
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("활동 시간은 0 이상의 유한한 값이어야 합니다.")
            datetime.fromisoformat(row["timestamp"])
            row.setdefault("data_origin", "collected")
            row.setdefault("event_key", "")
        # 외부 CSV 편집을 오래된 교정 상태로 되돌리지 않는다.
        if self.path.exists() and self.get("csv_version") != self._file_version():
            self._labels.clear()
            keys = {row.get("event_key") for row in self._events}
            for key, session in self._sessions.items():
                if "session:" + key not in keys:
                    session["ended"] = True
            self._state_dirty = self.state_path.exists()
        if participant_id and not self.get("participant_id"):
            self.set("participant_id", participant_id)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @contextmanager
    def transaction(self):
        previous = copy.deepcopy((self._events, self._metadata, self._sessions,
                                  self._labels, self._events_dirty, self._state_dirty))
        try:
            yield self
        except Exception:
            (self._events, self._metadata, self._sessions, self._labels,
             self._events_dirty, self._state_dirty) = previous
            raise
        else:
            self.export()

    def get(self, key):
        return self._metadata.get(key)

    def set(self, key, value):
        self._metadata[key] = str(value)
        self._state_dirty = True

    def append(self, event, key=None):
        matches = [row for row in self._events if key and row.get("event_key") == key]
        if matches:
            if key.startswith("program:") and len(matches) == 1:
                matches[0]["duration_sec"] = str(max(float(matches[0]["duration_sec"]), float(event["duration_sec"])))
                self._events_dirty = True
            return
        row = {field: event.get(field, "[]" if field == "task_label" else "") for field in FIELDS}
        row.update(data_origin=event.get("data_origin", "collected"),
                   participant_id=event.get("participant_id", self.participant_id or ""), event_key=key or "")
        self._events.extend(self._split_labels(row))
        self._events_dirty = True

    def record_session(self, session_id, source, name, started_at, last_seen, ended=False):
        start, last = datetime.fromisoformat(started_at), datetime.fromisoformat(last_seen)
        if last < start:
            raise ValueError("Activity checkpoint precedes its start.")
        old = self._sessions.get(session_id)
        key = "session:" + session_id
        matches = [row for row in self._events if row.get("event_key") == key]
        if old:
            if (old["source"], old["name"], datetime.fromisoformat(old["started_at"])) != (source, name, start):
                raise ValueError("Activity session identity changed.")
            if old["ended"] and not old.get("recovered"):
                return
        # 활동 CSV가 상태 CSV보다 먼저 저장됐을 수 있다.
        observed = max((datetime.fromisoformat(row["timestamp"]) + timedelta(seconds=float(row["duration_sec"]))
                        for row in matches), default=start)
        if old:
            observed = max(observed, datetime.fromisoformat(old["last_seen"]))
        if last < observed:
            return
        base_label = old["task_label"] if old else (matches[0]["task_label"] if matches else self.default_task_label)
        person = old["participant_id"] if old else (matches[0].get("participant_id", "") if matches else self.participant_id or "")
        self._sessions[session_id] = dict(source=source, name=name, started_at=started_at,
            last_seen=last_seen, ended=bool(ended), recovered=False, task_label=base_label, participant_id=person)
        self._state_dirty = True
        if last > observed or not matches:
            if last > start:
                self._events = [row for row in self._events
                                if row.get("event_key") != key or float(row["duration_sec"]) > 0]
            row = dict(timestamp=observed.isoformat(sep=" "), source=source, name=name,
                duration_sec=str((last-observed).total_seconds()), task_label=base_label,
                data_origin="collected", participant_id=person, event_key=key)
            for segment in self._split_labels(row):
                tail = next((item for item in reversed(self._events) if item.get("event_key") == key), None)
                if (tail and tail["task_label"] == segment["task_label"]
                    and datetime.fromisoformat(tail["timestamp"]) + timedelta(seconds=float(tail["duration_sec"]))
                        == datetime.fromisoformat(segment["timestamp"])):
                    tail["duration_sec"] = str(float(tail["duration_sec"]) + float(segment["duration_sec"]))
                else:
                    self._events.append(segment)
            self._events_dirty = True

    def _split_labels(self, row):
        start = datetime.fromisoformat(row["timestamp"])
        end = start + timedelta(seconds=float(row["duration_sec"]))
        matches = []
        for value in self._labels.values():
            left = datetime.fromisoformat(value["start"])
            right = left + timedelta(minutes=value["minutes"])
            if (row.get("data_origin") == "collected"
                and row.get("participant_id", "").casefold() == value["participant_id"].casefold()
                and left < end and right > start):
                matches.append((left, right, value["labels"]))
        cuts = sorted({start, end, *[max(start, v[0]) for v in matches], *[min(end, v[1]) for v in matches]})
        segments = []
        for left, right in list(zip(cuts, cuts[1:])) or [(start, end)]:
            label = next((v[2] for v in reversed(matches) if v[0] <= left < v[1]), row["task_label"])
            segments.append(dict(row, timestamp=left.isoformat(sep=" "),
                                 duration_sec=str((right-left).total_seconds()), task_label=label))
        return segments

    def set_window_label(self, participant_id, start, minutes, labels):
        from src.labels import dump_labels, parse_labels
        if not parse_labels(labels):
            raise ValueError("활동 유형을 하나 이상 입력하세요.")
        start = datetime.fromisoformat(str(start)).isoformat(sep=" ")
        key = json.dumps([participant_id.casefold(), start, int(minutes)])
        self._labels[key] = dict(participant_id=participant_id, start=start, minutes=int(minutes), labels=dump_labels(labels))
        self._events = [segment for row in self._events for segment in self._split_labels(row)]
        self._events_dirty = self._state_dirty = True

    def recover_sessions(self):
        for session in self._sessions.values():
            if not session["ended"]:
                session.update(ended=True, recovered=True)
                self._state_dirty = True

    def _export_rows(self, has_people):
        for row in self._events:
            result = dict(row)
            if not has_people:
                result.pop("participant_id", None)
            yield result

    def _file_version(self):
        stat = self.path.stat()
        return f"{stat.st_mtime_ns}:{stat.st_size}"

    @staticmethod
    def _serialize(fields, rows):
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        return output.getvalue().encode("utf-8-sig")

    @staticmethod
    def _atomic_write(path, contents):
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(contents)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def export(self):
        current = self.path.read_bytes() if self.path.exists() else None
        if current is not None and current != self._original_contents:
            raise ValueError("CSV가 외부에서 변경됐습니다. 수정한 기록을 덮어쓰지 않았습니다.")
        if self._events_dirty or current is None:
            has_people = bool(self.participant_id or "participant_id" in self._fieldnames
                              or any(row.get("participant_id") for row in self._events))
            fields = list(self._fieldnames)
            for field in ["data_origin", "event_key"] + (["participant_id"] if has_people else []):
                if field not in fields:
                    fields.append(field)
            contents = self._serialize(fields, self._export_rows(has_people))
            if (self.path.read_bytes() if self.path.exists() else None) != current:
                raise ValueError("저장 중 CSV가 변경됐습니다. 변경된 파일은 덮어쓰지 않았습니다.")
            self._atomic_write(self.path, contents)
            self._original_contents = contents
            self._fieldnames = fields
            self._events_dirty = False
            self._state_dirty = True
        else:
            contents = current
        if self._state_dirty or not self.backup_path.exists():
            self._atomic_write(self.backup_path, contents)
        if self._state_dirty or not self.state_path.exists():
            self._metadata["csv_version"] = self._file_version()
            rows = []
            for kind, values in (("metadata", self._metadata), ("session", self._sessions), ("label", self._labels)):
                rows.extend(dict(kind=kind, key=key, value=json.dumps(value, ensure_ascii=False))
                            for key, value in values.items())
            self._atomic_write(self.state_path, self._serialize(["kind", "key", "value"], rows))
            self._state_dirty = False
