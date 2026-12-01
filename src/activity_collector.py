"""사용자 맞춤형 활동 수집기.

프로그램과 웹사이트 활동을 수집해 개인 활동 CSV에 기록한다.
작업 레이블은 수집 시 비워 두고 앱에서 완료된 활동 창에 지정한다.
"""

from __future__ import annotations

import hashlib
from src.labels import dump_labels
from src.activity_store import ActivityStore, website_key
import ctypes
import json
import os
import re
import threading
import time
import uuid
from ctypes import wintypes
from datetime import datetime, timedelta
from pathlib import Path

POLL_INTERVAL_SEC = 1.0
SAVE_INTERVAL_SEC = 5.0

WEBSITE_QUEUE = (
    Path(__file__).resolve().parent.parent
    / "chrome_activity_tracker"
    / "native_host"
    / "dist"
    / "website_events.jsonl"
)
COLLECTION_CONTROL = WEBSITE_QUEUE.with_name("collection_control.json")

MUTEX_NAME = "Local\\ReTaskPersonalActivityCollector"
ERROR_ALREADY_EXISTS = 183

_csv_lock = threading.Lock()

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [
    wintypes.HWND,
    ctypes.POINTER(wintypes.DWORD),
]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
kernel32.CreateMutexW.restype = wintypes.HANDLE
kernel32.SetLastError.argtypes = [wintypes.DWORD]
kernel32.SetLastError.restype = None
kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
kernel32.ReleaseMutex.restype = wintypes.BOOL

EVENT_SYSTEM_FOREGROUND = 0x0003
WinEventProc = ctypes.WINFUNCTYPE(
    None,
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.HWND,
    wintypes.LONG,
    wintypes.LONG,
    wintypes.DWORD,
    wintypes.DWORD,
)
user32.SetWinEventHook.argtypes = [
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HMODULE,
    WinEventProc,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.DWORD,
]
user32.SetWinEventHook.restype = wintypes.HANDLE
user32.UnhookWinEvent.argtypes = [wintypes.HANDLE]
user32.UnhookWinEvent.restype = wintypes.BOOL
user32.PeekMessageW.argtypes = [
    ctypes.POINTER(wintypes.MSG),
    wintypes.HWND,
    wintypes.UINT,
    wintypes.UINT,
    wintypes.UINT,
]
user32.PeekMessageW.restype = wintypes.BOOL
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.restype = ctypes.c_ssize_t


def project_root() -> Path:
    here = Path(__file__).resolve().parent.parent
    if (here / "data").exists() or (here / "src").exists():
        return here
    cwd = Path.cwd().resolve()
    if cwd.name in ("notebooks", "src", "scratch"):
        return cwd.parent
    return cwd


def get_activity_log_path() -> Path:
    from src.data_pipeline import personal_activity_path

    path = personal_activity_path(project_root())
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_csv_lock() -> threading.Lock:
    return _csv_lock


def participant_activity_path(participant_id: str, root: Path | None = None) -> Path:
    """참가자 ID를 검증하고 수집 원본을 함께 저장할 공통 CSV 경로를 반환한다."""
    participant_id = participant_id.strip()
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", participant_id)
        or participant_id.upper() in reserved
    ):
        raise ValueError(
            "참가자 ID는 영문·숫자·밑줄·하이픈 1~64자로 입력하세요. Windows 예약어는 사용할 수 없습니다."
        )
    return (root or project_root()) / "data" / "activity_log.csv"


def get_active_program(self_pid: int | None = None, hwnd=None) -> str | None:
    hwnd = hwnd or user32.GetForegroundWindow()
    if not hwnd:
        return None

    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return None
    if self_pid is not None and pid.value == self_pid:
        return None

    process = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not process:
        return None

    try:
        buffer = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buffer))
        success = kernel32.QueryFullProcessImageNameW(
            process, 0, buffer, ctypes.byref(size)
        )
        if success:
            return os.path.basename(buffer.value)
        return None
    finally:
        kernel32.CloseHandle(process)


def save_activity(
    timestamp: datetime,
    name: str,
    duration: float,
    task_label: str = "",
    source: str = "program",
    csv_path: Path | None = None,
) -> None:
    """CSV에 한 행을 추가한다. 라벨이 비어 있어도 기록한다."""
    if duration < 1:
        return

    path = Path(csv_path) if csv_path is not None else get_activity_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "name": name,
        "duration_sec": round(duration),
        "task_label": dump_labels(task_label),
    }

    with _csv_lock, ActivityStore(path) as store:
        with store.transaction():
            identity = json.dumps([row["timestamp"], row["name"], row["source"]])
            key = "program:" + hashlib.sha256(identity.encode()).hexdigest()
            store.append(row, key if source == "program" else website_key(row))
        store.export()


class PersonalActivityCollector:
    """GUI와 독립적으로 프로그램/웹사이트 사용 기록을 수집하는 백그라운드 수집기."""

    def __init__(
        self, csv_path: Path | str | None = None, *, participant_id: str | None = None
    ):
        self.participant_id = (
            participant_id.strip() if participant_id is not None else None
        )
        default_path = (
            participant_activity_path(self.participant_id)
            if participant_id is not None
            else None
        )
        self.csv_path = (
            Path(csv_path)
            if csv_path is not None
            else (default_path or get_activity_log_path())
        )
        self.activity_type = ""
        self.collection_start = None
        self.collection_end = None
        self.collection_run = str(uuid.uuid4())
        self.self_pid = os.getpid()
        self.current_program: str | None = None
        self.activity_start: datetime | None = None
        self.last_save: float | None = None
        self.current_session: str | None = None
        self._hook = None
        self._hook_callback = None
        self.website_queue_offset = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._mutex_handle = None
        self.started = False
        self.status_message = "대기"

    def start(self) -> bool:
        """수집 스레드를 시작한다. 이미 실행 중이면 False."""
        if self._thread is not None and self._thread.is_alive():
            self.status_message = "이미 이 프로세스에서 수집 중입니다."
            return False

        if not self._acquire_instance_mutex():
            self.status_message = "다른 ReTask 인스턴스에서 이미 활동 수집 중입니다."
            return False

        self.collection_start = datetime.now()
        self.collection_end = None
        self.collection_run = str(uuid.uuid4())
        try:
            self._init_website_offset()
            self._publish_collection_state(True)
        except Exception:
            self._release_instance_mutex()
            raise
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            name="ReTaskActivityCollector",
            daemon=True,
        )
        self._thread.start()
        self.started = True
        self.status_message = f"수집 중 → {self.csv_path}"
        return True

    def stop(self, timeout: float = 3.0) -> None:
        """수집을 중단하고 마지막 구간을 저장한다."""
        if not self.started:
            return
        self.collection_end = self.collection_end or datetime.now()
        self._publish_collection_state(False)
        self._running = False
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise RuntimeError(
                    "수집 종료를 기다리는 중입니다. 잠시 후 수집 중지를 다시 누르세요."
                )
        self._publish_collection_state(False)
        self._flush_activity(closing=True)
        self._read_website_events()
        self._release_instance_mutex()
        self.started = False
        self._thread = None
        self.status_message = "중지됨"

    def _publish_collection_state(self, active):
        """짧은 유효 기간으로 앱이 비정상 종료되어도 Chrome 수집이 계속되지 않게 한다."""
        COLLECTION_CONTROL.parent.mkdir(parents=True, exist_ok=True)
        temporary = COLLECTION_CONTROL.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "active": active,
                    "run_id": self.collection_run,
                    "expires_at_ms": int(time.time() * 1000) + (15000 if active else 0),
                }
            ),
            encoding="utf-8",
        )
        temporary.replace(COLLECTION_CONTROL)

    def _acquire_instance_mutex(self) -> bool:
        kernel32.SetLastError(0)
        handle = kernel32.CreateMutexW(None, True, MUTEX_NAME)
        last_error = ctypes.get_last_error()
        if not handle:
            return True
        if last_error == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._mutex_handle = handle
        return True

    def _release_instance_mutex(self) -> None:
        if self._mutex_handle:
            kernel32.ReleaseMutex(self._mutex_handle)
            kernel32.CloseHandle(self._mutex_handle)
            self._mutex_handle = None

    def _init_website_offset(self) -> None:
        # 중단된 세션을 정리하고 CSV 사본에서 필요한 기록을 복구한다.
        with _csv_lock, self._open_store() as store:
            with store.transaction():
                store.recover_sessions()
            store.export()
            cursor = json.loads(store.get("website_cursor") or "{}")
            self.website_queue_offset = cursor.get("offset", 0)

    def _open_store(self):
        store = ActivityStore(self.csv_path, participant_id=self.participant_id)
        # 수집자가 시작 전에 지정한 활동 유형을 새 이벤트에 저장한다.
        store.default_task_label = dump_labels(self.activity_type)
        return store

    def _collection_event(self, event):
        """웹 활동을 현재 수집 구간으로 잘라 이전에 큐에 쌓인 기록을 제외한다."""
        if self.collection_start is None:
            return None
        start = datetime.fromisoformat(event["timestamp"])
        end = (
            datetime.fromisoformat(event["last_seen"])
            if event.get("session_id")
            else start + timedelta(seconds=float(event["duration_sec"]))
        )
        start = max(start, self.collection_start)
        end = min(end, self.collection_end or datetime.now())
        if end < start:
            return None
        event = dict(
            event,
            timestamp=start.isoformat(sep=" ", timespec="milliseconds"),
            duration_sec=(end - start).total_seconds(),
        )
        if event.get("session_id"):
            event["session_id"] = self.collection_run + ":" + event["session_id"]
            event["last_seen"] = end.isoformat(sep=" ", timespec="milliseconds")
        if event.get("event_id"):
            event["event_id"] = self.collection_run + ":" + event["event_id"]
        return event

    def _on_foreground(self, _hook, _event, hwnd, _object, _child, _thread, _time):
        if not self._running:
            return
        try:
            program = get_active_program(self.self_pid, hwnd)
            with self._state_lock:
                if self._running and program != self.current_program:
                    self._change_program_unlocked(program)
        except Exception as exc:
            print(f"[activity_collector] foreground event error: {exc}")

    def _run_loop(self) -> None:
        # 외부 WinEvent 콜백을 받으려면 훅을 설치한 스레드에서 메시지 루프를 실행해야 한다.
        self._hook_callback = WinEventProc(self._on_foreground)
        self._hook = user32.SetWinEventHook(
            EVENT_SYSTEM_FOREGROUND,
            EVENT_SYSTEM_FOREGROUND,
            None,
            self._hook_callback,
            0,
            0,
            0,
        )
        message = wintypes.MSG()
        next_reconcile = 0.0
        try:
            while self._running and not self._stop_event.is_set():
                while user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
                    user32.DispatchMessageW(ctypes.byref(message))
                if time.monotonic() >= next_reconcile:
                    try:
                        self._tick()
                        self._read_website_events()
                        if self._running:
                            self._publish_collection_state(True)
                    except Exception as exc:
                        print(f"[activity_collector] {exc}")
                    next_reconcile = time.monotonic() + POLL_INTERVAL_SEC
                self._stop_event.wait(0.05)
        finally:
            if self._hook:
                user32.UnhookWinEvent(self._hook)
            self._hook = None
            self._hook_callback = None

    def _change_program_unlocked(self, program):
        now = datetime.now()
        started = now.isoformat(sep=" ", timespec="milliseconds")
        session_id = str(uuid.uuid4()) if program else None
        with _csv_lock, self._open_store() as store:
            with store.transaction():
                if self.current_session:
                    store.record_session(
                        self.current_session,
                        "program",
                        self.current_program,
                        self.activity_start.isoformat(sep=" ", timespec="milliseconds"),
                        started,
                        ended=True,
                    )
                if session_id:
                    store.record_session(
                        session_id, "program", program, started, started
                    )
            # 시작 기록과 세션 상태를 CSV에 저장한다.
            self.current_program = program
            self.current_session = session_id
            self.activity_start = now if program else None
            self.last_save = time.monotonic() if program else None
            store.export()

    def _tick(self) -> None:
        program = get_active_program(self.self_pid)
        with self._state_lock:
            if not self._running:
                return
            if program != self.current_program:
                self._change_program_unlocked(program)
            elif (
                program
                and self.last_save is not None
                and time.monotonic() - self.last_save >= SAVE_INTERVAL_SEC
            ):
                self._flush_activity_unlocked()

    def _flush_activity(self, closing=False) -> None:
        with self._state_lock:
            self._flush_activity_unlocked(closing)

    def _flush_activity_unlocked(self, closing=False) -> None:
        if not self.current_session:
            return
        with _csv_lock, self._open_store() as store:
            with store.transaction():
                store.record_session(
                    self.current_session,
                    "program",
                    self.current_program,
                    self.activity_start.isoformat(sep=" ", timespec="milliseconds"),
                    (
                        self.collection_end
                        if closing and self.collection_end
                        else datetime.now()
                    ).isoformat(sep=" ", timespec="milliseconds"),
                    ended=closing,
                )
            self.last_save = time.monotonic()
            if closing:
                self.current_session = None
                self.current_program = None
                self.activity_start = None
            store.export()

    def _read_website_events(self) -> None:
        # JSONL은 입력 큐일 뿐이다. 삭제·교체되어도 이미 DB/CSV에 저장한 이력은 유지한다.
        try:
            website_file = WEBSITE_QUEUE.open("rb")
        except FileNotFoundError:
            return

        with website_file as file, _csv_lock, self._open_store() as store:
            stat = os.fstat(file.fileno())
            identity = [stat.st_dev, stat.st_ino]
            cursor = json.loads(store.get("website_cursor") or "{}")
            offset = cursor.get("offset", 0)
            valid = cursor.get("identity") == identity and offset <= stat.st_size
            if valid and offset:
                file.seek(max(0, offset - 64))
                valid = hashlib.sha256(
                    file.read(min(64, offset))
                ).hexdigest() == cursor.get("tail")
            file.seek(offset if valid else 0)

            with store.transaction():
                while True:
                    start = file.tell()
                    line = file.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        # 호스트가 아직 이 이벤트를 쓰는 중일 수 있으므로 완성된 뒤 다시 읽는다.
                        file.seek(start)
                        break
                    try:
                        event = json.loads(line.decode("utf-8"))
                        if "participant_id" not in event:
                            event = self._collection_event(event)
                            if event is None:
                                continue
                            timestamp = datetime.fromisoformat(event["timestamp"])
                            duration = float(event["duration_sec"])
                            if event.get("session_id"):
                                store.record_session(
                                    event["session_id"],
                                    "website",
                                    event["name"],
                                    event["timestamp"],
                                    event["last_seen"],
                                    ended=event.get("action") == "end",
                                )
                            elif duration >= 1:
                                row = {
                                    "timestamp": timestamp.strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    ),
                                    "source": "website",
                                    "name": event["name"],
                                    "duration_sec": round(duration),
                                    "task_label": dump_labels(self.activity_type),
                                }
                                store.append(row, website_key(event))
                    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
                        print(f"[activity_collector] website event error: {exc}")
                offset = file.tell()
                file.seek(max(0, offset - 64))
                tail = hashlib.sha256(file.read(min(64, offset))).hexdigest()
                store.set(
                    "website_cursor",
                    json.dumps(
                        {
                            "identity": identity,
                            "offset": offset,
                            "tail": tail,
                        }
                    ),
                )
            self.website_queue_offset = offset
            store.export()
