import json
import math
import os
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

# PyInstaller 실행 파일이 있는 폴더를 기준으로 저장
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent

QUEUE_PATH = (
    BASE_DIR if getattr(sys, "frozen", False) else BASE_DIR / "dist"
) / "website_events.jsonl"
CONTROL_PATH = QUEUE_PATH.with_name("collection_control.json")


def read_message():
    """Chrome이 보낸 길이 헤더와 JSON 본문을 읽고 불완전한 메시지는 종료 처리한다."""
    raw_length = sys.stdin.buffer.read(4)
    if len(raw_length) == 0:
        return None
    if len(raw_length) != 4:
        return None

    message_length = struct.unpack("<I", raw_length)[0]
    if message_length > 1024 * 1024:
        return None

    message = sys.stdin.buffer.read(message_length)
    if len(message) != message_length:
        return None

    return json.loads(message.decode("utf-8"))


def write_message(payload):
    """표준 출력에는 프로토콜 데이터만 쓰고 즉시 전송한다."""
    encoded = json.dumps(payload).encode("utf-8")
    sys.stdout.buffer.write(struct.pack("<I", len(encoded)))
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


def process_message(message):
    """상태 조회에 응답하거나 검증한 웹 이벤트를 디스크에 저장한다."""
    if not isinstance(message, dict):
        write_message({"ok": False, "error": "invalid message"})
        return

    if message.get("type") == "collection_status":
        # 앱이 종료되어 상태 파일만 남아 있어도 유효 기간이 지나면 수집을 허용하지 않는다.
        try:
            control = json.loads(CONTROL_PATH.read_text(encoding="utf-8"))
            active = (
                control.get("active") is True
                and control.get("expires_at_ms", 0) > time.time() * 1000
            )
        except (OSError, ValueError, TypeError):
            control, active = {}, False
        write_message(
            {
                "ok": True,
                "event_id": message.get("event_id"),
                "active": active,
                "run_id": control.get("run_id"),
            }
        )
        return

    if message.get("type") not in ("website_segment", "website_activity"):
        write_message({"ok": False, "error": "unsupported message"})
        return

    domain = str(message.get("domain", "")).strip().lower()
    try:
        duration = float(message.get("duration_sec", 0))
        started_at_ms = int(message.get("started_at_ms", 0))
    except (TypeError, ValueError):
        write_message({"ok": False, "error": "invalid numeric fields"})
        return

    # 호스트 이름 형태만 허용해 전체 URL이나 경로가 저장되지 않게 한다.
    if not domain or any(ch in domain for ch in "/?#@ "):
        write_message({"ok": False, "error": "invalid domain"})
        return
    if not math.isfinite(duration) or duration < 0 or started_at_ms <= 0:
        write_message({"ok": False, "error": "invalid numeric fields"})
        return
    if duration < 1 and message.get("type") == "website_segment":
        write_message({"ok": True, "ignored": True})
        return

    event = {
        "timestamp": datetime.fromtimestamp(started_at_ms / 1000).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "source": "website",
        "name": domain,
        "duration_sec": round(duration),
    }

    if message.get("type") == "website_activity":
        session_id = message.get("session_id")
        action = message.get("action")
        if (
            not isinstance(session_id, str)
            or not session_id
            or len(session_id) > 128
            or action not in ("start", "checkpoint", "end")
        ):
            write_message({"ok": False, "error": "invalid activity session"})
            return
        try:
            last_seen_ms = int(message["last_seen_ms"])
        except (KeyError, TypeError, ValueError):
            write_message({"ok": False, "error": "invalid checkpoint"})
            return
        if last_seen_ms < started_at_ms:
            write_message({"ok": False, "error": "checkpoint precedes start"})
            return
        event.update(
            timestamp=datetime.fromtimestamp(started_at_ms / 1000).isoformat(
                sep=" ", timespec="milliseconds"
            ),
            last_seen=datetime.fromtimestamp(last_seen_ms / 1000).isoformat(
                sep=" ", timespec="milliseconds"
            ),
            duration_sec=(last_seen_ms - started_at_ms) / 1000,
            session_id=session_id,
            action=action,
        )

    event_id = message.get("event_id")
    if event_id is not None:
        if not isinstance(event_id, str) or not event_id or len(event_id) > 128:
            write_message({"ok": False, "error": "invalid event id"})
            return
        event["event_id"] = event_id
    # 중단된 마지막 불완전 행을 제거한 뒤 완전한 이벤트를 추가한다.
    with QUEUE_PATH.open("a+b") as file:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        if size:
            file.seek(size - 1)
            if file.read(1) != b"\n":
                position = size
                while position:
                    start = max(0, position - 4096)
                    file.seek(start)
                    chunk = file.read(position - start)
                    newline = chunk.rfind(b"\n")
                    if newline >= 0:
                        file.truncate(start + newline + 1)
                        break
                    position = start
                else:
                    file.truncate(0)
        file.seek(0, os.SEEK_END)
        file.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
        file.flush()
        # 디스크 동기화를 마친 후에만 응답해야 확장이 안전하게 대기 이벤트를 지울 수 있다.
        os.fsync(file.fileno())

    write_message({"ok": True, "event_id": event_id})


def main():
    while True:
        message = read_message()
        if message is None:
            return
        try:
            process_message(message)
        except Exception:
            write_message({"ok": False, "error": "host failure"})


if __name__ == "__main__":
    main()
