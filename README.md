# ReTask 설치 및 사용 안내

Windows의 프로그램·웹사이트 사용 시간을 수집하고, 시간 창별 작업을 예측·교정·재학습하는 앱입니다.

## 1. 실행 환경 준비

Windows와 Python이 필요합니다. 명령은 이 파일이 있는 프로젝트 폴더의 PowerShell에서 실행하세요.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app_gui.py
```

가상 환경을 활성화하지 않아도 위처럼 실행 경로를 지정하면 됩니다. 첫 패키지 설치에는 인터넷이 필요합니다. `tkinter` 오류가 나면 Python 설치 프로그램에서 Tcl/Tk 지원을 추가하세요.

## 2. 크롬 확장 프로그램 설치

1. Chrome 주소창에 `chrome://extensions`를 입력합니다.
2. 오른쪽 위 **개발자 모드**를 켭니다.
3. **압축해제된 확장 프로그램을 로드합니다**를 누릅니다.
4. 프로젝트의 `chrome_activity_tracker/extension` 폴더를 선택합니다. `manifest.json`이 바로 들어 있는 폴더입니다.
5. **Activity Website Tracker** 카드에 표시된 확장 프로그램 ID를 복사합니다.

웹 수집은 다음 호스트 설치까지 완료해야 작동합니다.

## 3. 웹 수집 호스트 빌드 및 등록

호스트는 확장의 웹 활동을 앱에 전달합니다. PyInstaller는 빌드용 패키지로 별도 설치합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
Push-Location chrome_activity_tracker/native_host
..\..\.venv\Scripts\python.exe -m PyInstaller --noconfirm host.spec
..\..\.venv\Scripts\python.exe install_host.py
Pop-Location
```

1. `chrome_activity_tracker/native_host/dist/host.exe`가 생성됐는지 확인합니다.
2. `chrome_activity_tracker/native_host/com.thesoro.activity_tracker.json`을 편집기로 엽니다.
3. `allowed_origins`의 `REPLACE_WITH_EXTENSION_ID`를 복사한 ID로 바꿉니다. `chrome-extension://실제확장ID/`처럼 마지막 `/`를 유지합니다.
4. `path`가 생성된 `host.exe`의 절대 경로인지 확인합니다. 등록 스크립트가 현재 위치를 기준으로 생성합니다.
5. `chrome://extensions`에서 확장 새로고침 버튼을 누르고 ReTask를 다시 실행합니다.

등록 위치는 현재 사용자의 `HKEY_CURRENT_USER\Software\Google\Chrome\NativeMessagingHosts\com.thesoro.activity_tracker`입니다. `install_host.py`를 다시 실행하면 매니페스트가 덮어써지므로 ID도 다시 입력해야 합니다. 프로젝트를 옮겼다면 새 위치에서 재등록하세요. Chrome이 호스트를 실행하므로 `host.exe`를 직접 켜 둘 필요는 없습니다.

## 4. 수집과 작업 확인

1. `app_gui.py`를 실행한 뒤 **사용자 모드** 또는 **수집 모드**를 선택합니다. 두 모드 모두 처음에는 중지 상태입니다.
2. 수집 모드는 참가자 ID를 입력합니다. 영문·숫자·밑줄·하이픈 1~64자를 사용하며 Windows 예약어는 사용할 수 없습니다. 같은 ID로 다시 수집하면 이전 기록에 이어 저장합니다.
3. 수집 모드에서는 **현재 활동 유형**에 `coding, research`처럼 입력한 뒤 **수집 시작**을 누릅니다. 새 기록의 `task_label`에 직접 저장됩니다. 유형을 바꾸려면 수집을 중지한 뒤 입력을 바꾸고 재개합니다. 비워 두었다면 나중에 목록에서 지정할 수 있습니다. 프로그램이나 Chrome 웹사이트를 사용합니다. 두 모드는 동시에 수집할 수 없습니다.
4. 확장 아이콘의 `ON` 표시와 팝업으로 웹 수집 상태를 확인합니다. 팝업에서는 웹 수집만 중지·재개할 수 있습니다. 앱이 중지된 상태에서는 팝업만으로 시작할 수 없습니다.
5. 예측 목록에서 활동 창을 골라 실제 작업을 입력하고 저장합니다. 여러 작업은 `research, coding`처럼 쉼표로 구분합니다. 수집 모드의 **확인 / 수정 저장**은 예측이 맞을 때 정답 확인용으로도 사용합니다.
6. **수집 중지**를 눌러 구간을 마칩니다. 참가자를 바꾸려면 중지 후 ID를 변경하세요.

확장은 Chrome 창에 포커스가 있고 `http` 또는 `https` 탭이 활성화된 시간의 도메인을 기록합니다. 전체 URL 경로·검색 문자열, 본문, 폼 입력은 기록하지 않습니다. `chrome://` 페이지는 수집 대상이 아닙니다. 앱 상태는 약 5초 간격으로 확인합니다. 앱 비정상 종료 시 마지막 갱신 후 15초에 연결 유효 기간이 만료되고 다음 확인 때 웹 수집을 멈춥니다.

## 5. 배포 모델 학습과 개인화

### 수집 데이터로 공통 배포 모델 만들기

1. 수집 모드에서 참가자별 활동을 모으고 작업을 **확인 / 수정 저장**합니다. 예측이 맞아도 확인해야 정답으로 사용됩니다.
2. 수집을 중지한 뒤 `notebooks/04_unified_train_eval.ipynb`를 열어 위에서부터 전체 실행합니다.
3. 노트북은 `data/activity_log.csv`의 수집·추가 기록과 `task_label`을 참가자별로 나누어 읽습니다. 극초기 모델용 `data/activity_log.synthetic.csv`는 읽지 않습니다. 참가자 폴더는 사용하지 않습니다. 별도로 내보내거나 CSV를 합칠 필요가 없습니다.
4. 미확인 자동 예측은 학습·평가 정답에서 제외하고 과거 활동 이력만 유지합니다. 사용자용 `activity_log.local.csv`는 포함하지 않습니다.
5. 학습 구간의 레이블 불균형·동시 작업·시간 패턴을 확인한 뒤 MLP → Pooled MLP → GRU·TCN 순서로 학습합니다. 각 전환은 이전 모델의 검증 오류와 입력 표현의 한계로 설명합니다. 구조 비교를 위해 같은 연속 창 학습을 적용하고 참가자·공백을 넘어 이력을 연결하지 않습니다. 검증 시작 2026-11-30 23:45, 테스트 시작 2026-12-01 09:10을 고정해 11/29 추가분을 학습에만 사용합니다. 기존 개발에서 본 평가 기간이라는 한계도 명시합니다.
6. 기본값 `DEPLOY_TO_APP=False`는 분석·학습만 수행합니다. `True`로 바꾸면 완료 후 모델별 베이스라인과 공통 기본·활성 모델을 저장합니다.

Macro-F1을 주 지표로, Micro-F1·Average Precision·ROC-AUC를 보조 지표로 사용합니다. 레이블별 support와 유효 AUC 클래스 수, 전환·유지 구간 및 참가자별 성능도 표시합니다. 확인된 정답과 서로 다른 시각의 활동 창이 충분히 필요하며, 학습에 등장하지 않은 작업은 노트북에 표시됩니다.

`data/self_reported_20261129.json`과 `data/inferred_websites_vvvvv.json`은 추가 기록의 근거와 보완 범위를 남긴 분석용 메타데이터입니다. 후자는 노트북의 보완 웹 제외 비교에 사용하므로 데이터와 함께 보관합니다.

`05_personalized_feedback_retrain.ipynb`는 활성 모델과 피드백 조회용입니다. 공통 모델의 학습·평가는 `04`에서 실행합니다.

학습·예측 전처리는 1초 이상 이벤트를 포함하고, 1초 미만 이벤트를 제외합니다. 집계 창은 기존의 5분을 유지합니다.

모델은 **MLP, Pooled MLP, GRU, TCN** 네 가지입니다. MLP는 현재 창만 사용하고, 나머지는 과거 이력을 사용합니다. 노트북은 모델마다 하나의 학습 설정으로 비교한 뒤 검증 점수로 선택합니다. 선택한 구조에서는 11/29 제외·중복 후보 제거·보완 웹 기록 제외의 민감도 분석도 수행하며, 테스트에서는 보완 웹 입력에 대한 의존성까지 확인합니다.

### 배포 후 사용자 개인화

사용자 모드의 재학습 탭에서 모델, **처음부터 학습** 또는 **베이스라인에서 개인화**, 에포크 수를 선택하고 **맞춤 AI 재학습 시작**을 누릅니다. 반감기 기본값은 14일이며 최대 학습 기간을 비우면 모든 과거 기록에 감쇠를 적용합니다. 완료된 모델은 활성 모델로 저장됩니다. 수집 모드에서는 재학습을 실행하지 않습니다.

모델이 없거나 기존 체크포인트가 호환되지 않으면 처음부터 학습하세요. 다음 명령으로 베이스라인 비교 학습도 가능합니다.

```powershell
.\.venv\Scripts\python.exe -m src.benchmark
```

## 6. 저장과 내보내기

활동 CSV가 유일한 원본입니다. 중지 상태에서 직접 추가·삭제·수정한 내용은 다음 수집에서도 그대로 사용합니다. 활동 CSV가 없어진 경우에는 마지막 CSV 복구 사본에서 복구합니다. 웹 입력 큐 `website_events.jsonl`을 삭제하거나 새로 만들어도 이미 저장된 웹사이트 기록은 유지됩니다.

- `data/activity_log.csv`: 수집 모드의 활동과 추가·보완한 기록을 저장합니다. 초기 생성 데이터는 `data/activity_log.synthetic.csv`에 별도 보관하며 노트북 학습에서 제외합니다. `data_origin`과 `participant_id`로 구분합니다.
- `data/activity_log.local.csv`: 사용자 모드의 실제 수집 기록입니다.
- `activity_log.state.csv`, `activity_log.local.state.csv`: 세션·웹 큐 처리 위치·교정 상태를 저장합니다.
- `activity_log.backup.csv`, `activity_log.local.backup.csv`: 마지막으로 저장한 활동 CSV의 복구 사본입니다.
- `predicted_labels.csv`, `feedback.csv`: 사용자 모드의 예측·교정 파일입니다. 수집 모드에서는 별도로 만들지 않습니다.
- 수집 모드의 **레이블 포함 데이터 내보내기**: `data/labeled_windows_<ID>.csv`에 참가자별 시간 창 자료를 생성합니다.
- `models/active_task_model.pt`: 최근 완료한 앱 학습의 활성 모델입니다.

수집 모드의 활동 유형은 공통 CSV의 `task_label`에 JSON 배열로 저장합니다. 확인·수정한 창이 이벤트 중간에 있으면 해당 구간을 나누어 저장하며 총 사용 시간은 보존합니다. 미지정 유형은 `[]`이고 AI 제안을 정답으로 자동 저장하지 않습니다. 교정 결과는 활동 CSV에 직접 반영하고, 진행 중인 세션에 적용할 교정 상태도 CSV로 저장합니다. 새 이벤트의 `event_key`는 웹 재전송 중복 방지와 세션 갱신에 사용하는 식별자이며 모델 입력에는 넣지 않습니다. 백업하려면 앱을 닫고 `data`와 `models` 폴더를 함께 복사하세요.

## 7. 문제 해결

- **웹 기록이 없음**: 앱에서 수집을 시작했는지, 확장 팝업에서 중지했는지 확인합니다. `host.exe` 존재 여부, 매니페스트의 경로와 확장 ID를 확인한 후 확장을 새로고침하세요.
- **호스트 코드 변경이 반영되지 않음**: 앱을 닫고 호스트를 다시 빌드한 뒤 확장을 새로고침하고 앱을 실행하세요.
- **기록이 바로 표시되지 않음**: 웹사이트를 잠시 사용한 뒤 목록을 새로고침하세요. 확장은 약 5초마다 저장하고 수집 모드는 약 30초마다 예측 목록을 갱신합니다.
- **모델 로드 오류**: 화면의 오류를 확인하고 처음부터 학습으로 호환 모델을 생성하세요. 수집 모드의 직접 레이블 지정은 계속 사용할 수 있습니다.

파일별 역할과 학습 구조는 [FILES.md](FILES.md), 확장 동작은 [확장 안내](chrome_activity_tracker/extension/README.md), 통신 형식은 [호스트 안내](chrome_activity_tracker/native_host/README.md)를 참고하세요.
