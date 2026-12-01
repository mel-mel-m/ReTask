# Native Messaging 호스트 안내 · Windows

Chrome 확장과 ReTask 사이에서 웹 활동을 전달합니다. 처음 설치할 때는 [프로젝트 README](../../README.md)의 확장 설치와 호스트 빌드·등록을 순서대로 진행하세요. `install_host.py`는 빌드하지 않으므로 `dist/host.exe`를 먼저 만들어야 합니다.

## 재빌드와 등록

프로젝트 가상 환경이 준비되어 있다면 이 폴더에서 실행합니다.

```powershell
..\..\.venv\Scripts\python.exe -m pip install pyinstaller
..\..\.venv\Scripts\python.exe -m PyInstaller --noconfirm host.spec
..\..\.venv\Scripts\python.exe install_host.py
```

등록 후 `com.thesoro.activity_tracker.json`의 `REPLACE_WITH_EXTENSION_ID`를 실제 확장 ID로 교체하고 마지막 `/`를 유지하세요. `path`는 `dist/host.exe`의 절대 경로입니다. 재등록하면 ID도 다시 설정해야 합니다. 프로젝트를 옮긴 경우 새 위치에서 다시 등록하세요.

Chrome이 호스트를 실행하므로 직접 실행할 필요는 없습니다. 변경 후 확장을 새로고침하고 ReTask를 다시 실행합니다.

## 큐와 통신

소스 실행과 패키지 실행 모두 `dist/website_events.jsonl`에 이벤트를 한 줄씩 저장합니다. `collection_status` 요청은 같은 폴더의 `collection_control.json`을 읽습니다. 앱 상태 파일이 없거나 중지됐거나 유효 기간이 만료되면 `active: false`로 응답합니다.

`website_activity` 메시지는 `start`, `checkpoint`, `end` 동작과 `session_id`로 세션을 연결합니다. 시작은 0초로 즉시 저장하고 확인 이벤트는 누적 시간을 갱신합니다. 기존 `website_segment` 형식도 받습니다. `event_id`는 앱의 재전송 중복 방지에 사용됩니다.

표준 입력·출력으로 4바이트 길이와 JSON 본문을 주고받습니다. 이벤트를 디스크에 동기화한 다음 완료 응답을 보냅니다. 디버그 메시지를 표준 출력에 추가하면 통신 형식이 깨질 수 있습니다.

앱은 활동 CSV를 직접 저장하고 큐 처리 위치와 세션 상태를 별도 state.csv에 저장합니다. 재전송 중복은 활동 CSV의 event_key로 방지합니다. 큐 파일이 삭제되어도 이미 저장된 기록은 유지됩니다. 사용자용은 `data/activity_log.local.csv`, 수집용은 `data/activity_log.csv`를 사용합니다. 중단된 세션은 마지막 관측 시각까지만 복구합니다.
