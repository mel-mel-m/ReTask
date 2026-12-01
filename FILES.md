# ReTask 파일별 역할

ReTask는 프로그램과 웹사이트 사용 기록을 시간 창으로 묶어 현재 작업을 분류한다. 앱은 완료된 창의 예측을 학습 레이블로 자동 저장하고, 사용자가 수정한 레이블이 있으면 교정값을 적용한다.

## 다중 레이블 저장과 예측

`task_label`에는 `["research", "coding"]` 형태의 JSON 문자열 배열을 저장한다. 수집 중 정답을 아직 모르는 이벤트는 `[]`로 저장한다. 이전 단일 레이블 문자열도 읽을 수 있다. 사용자가 앱에서 수정할 때는 작업들을 쉼표로 나누어 입력한다. 피드백의 `predicted_task`, `actual_task`도 JSON 배열 형식을 사용한다.

5분 창에 포함된 이벤트의 모든 작업을 합쳐 정답 집합을 만든다. 연구 중 코딩처럼 목적과 활동이 겹친 경우와, 같은 창 안에서 서로 다른 작업을 차례로 수행한 경우를 모두 포함한다. 학생별로 창을 만들고 학생 경계와 활동 공백에서 이력을 끊는다.

현재 합성 데이터는 기존 11월 11~17일 학생 3명의 활동 흐름에 복수 정답을 부여했다. 연구 중 코드 편집·분석 도구 사용, 발표 준비 중 디자인처럼 관련 있는 작업을 함께 붙였고, 보조 작업은 여러 이벤트 동안 이어지도록 구성했다. 전체 1,000개 이벤트 중 383개가 레이블 2개, 12개가 레이블 3개를 가진다. student_01은 334행, student_02와 student_03은 각각 333행이며, 날짜별 비율에 맞춰 하루의 연속된 앞 구간을 남겼다. 웹 큐는 실제 수집 형식에 맞춰 시각·도메인·사용 시간·참가자 ID를 담고, 정답은 CSV에 저장한다.

모델은 sigmoid 출력과 BCEWithLogitsLoss로 학습한다. 기본 임계값 0.5 이상인 작업을 모두 채택하고, 없으면 최고 점수 작업 하나를 선택한다. 앱에는 작업별 신뢰도를 표시한다. 자동 레이블 기록에는 전체 작업의 점수도 JSON 객체로 저장한다.

Accuracy는 레이블 집합이 전부 맞은 창의 비율이다. 개별 작업의 판단 정확도, Macro-F1, Micro-F1, 계산 가능한 클래스의 평균 ROC-AUC도 확인할 수 있다.

## 최근 기록을 반영하는 학습

학습 시각에서 각 활동 창의 종료 시각을 빼서 경과 일수를 계산한다. 샘플 가중치는 `2 ** (-경과일수 / 반감기)`다. 기본 반감기는 14일이며, 오늘 기록은 1, 14일 전은 0.5, 28일 전은 0.25가 된다. 미래 시각의 창에는 학습 가중치 0을 부여한다.

경과 일수는 학습 손실과 훈련 표준화 통계에 반영한다. 개인화에서는 기존 특징의 전처리 설정을 이어 쓰고 새 특징의 표준화에 최근 가중치를 사용한다. 모든 출처의 자료는 같은 기준 시각으로 나이를 계산하며, 출처 가중치는 **생성 데이터 1배 < 수집용 수집 데이터 2배 < 사용자용 수집 데이터 4배**다. 최종 가중치는 출처 가중치와 최근성 가중치, 구간·연속 이력 학습의 기본 가중치를 곱해 계산한다. 구간·연속 이력의 비중을 맞춘 뒤 출처 가중치를 적용하므로 정규화로 출처 차이가 사라지지 않는다. 클래스 불균형 보정도 가중된 훈련 빈도로 계산한다.

앱에서 처음부터 학습할 때는 공통 activity_log.csv와 사용자 수집 데이터를 읽는다. 생성 행이 공통 파일에 남아 있으면 기존 로더는 처리할 수 있지만, 별도로 분리한 activity_log.synthetic.csv를 자동으로 합치지 않는다. 개인화는 참가자·사용자 수집 데이터와 베이스라인 체크포인트가 지정한 학습 구간의 복습 자료를 사용한다. 각 파일은 따로 집계하고 레이블을 적용하며, 출처·참가자 사이의 이력은 연결하지 않는다. 수집 중인 미완료 창은 제외한다. 출처가 불명확한 기존 데이터는 기본 1배로 취급하며, 생성 데이터가 수집 파일에 있어도 생성 데이터 가중치를 유지한다. 출처 가중치는 체크포인트에도 저장한다.

앱에서 반감기와 최대 학습 기간을 조절할 수 있다. 최대 기간을 비워 두면 모든 과거 기록에 감쇠를 적용한다. 최대 기간을 지정하면 오래된 목표 창을 학습에서 제외하며 원본 기록은 보존한다. 모델 입력은 프로그램·웹사이트별 사용 시간뿐이며 시각·날짜·요일·주말 여부는 입력에 포함하지 않는다. 타임스탬프는 창 집계, 활동 순서, 피드백 연결, 시간순 평가와 경과 일수 가중치 계산에만 사용한다.

시각 특징을 포함한 기존 체크포인트는 예측과 개인화 학습에서 거부한다. 앱의 새로 학습을 실행하거나 `python -m src.benchmark`로 베이스라인을 다시 생성해야 한다. 기존 모델 파일과 실험 결과는 자동으로 갱신되지 않는다.

앱은 먼저 시간순으로 분리한 자료로 평가한 뒤, 선택한 에포크 수로 최신 기록까지 포함한 전체 유효 자료를 다시 학습해 저장한다. 화면의 평가 점수는 전체 자료 재학습 전의 홀드아웃 결과이며 체크포인트에도 이 범위를 표시한다. 이렇게 하면 최신 구간이 평가용으로만 남아 배포 모델 학습에서 빠지는 일을 방지할 수 있다.

과거 로그 실험은 검증 시작일 0시를 학습 기준 시각으로 사용한다. 현재 데이터는 모든 학생에게 공통으로 11월 11~15일을 학습, 16일을 검증, 17일을 테스트에 배정한다. 검증·테스트 지표는 경과 일수로 가중하지 않는다. 체크포인트에는 기준 시각, 반감기, 최대 기간을 함께 저장한다.

## 실행과 의존성

- [`app_gui.py`](app_gui.py) — ReTask 통합 실행 파일. 프로젝트 폴더에서 `python app_gui.py`로 실행한 뒤 GUI에서 **사용자 모드** 또는 **수집 모드**를 선택한다. 사용자 모드에서는 개인 활동 수집, 최근 작업 예측, 레이블 추천·수정, 맞춤 AI 재학습을 제공한다. 모드 선택 창을 닫으면 앱을 종료한다.
- [`requirements.txt`](requirements.txt) — 전처리, PyTorch 학습, 평가 그래프, Jupyter 노트북에 필요한 Python 패키지 목록.

## 수집부터 학습까지

`data/activity_log.csv`는 실제 수집 기록을 보관한다. 초기 생성 자료는 `data/activity_log.synthetic.csv`로 분리했으며 현재 노트북은 이 파일을 읽지 않는다. 사용자용은 `data/activity_log.local.csv`를 사용한다. 출처 열이 없는 외부·기존 CSV는 읽을 때 `unknown`으로 표시한다. 내보낸 활동 창에도 출처가 유지되며 출처 열은 모델 입력에 포함하지 않는다.

두 모드 모두 **중지 상태로 실행**된다. **수집 시작 / 수집 중지**로 기록 구간을 선택한다. Chrome 확장도 앱의 상태를 약 5초 간격으로 확인하며 앱이 중지되면 웹 수집을 멈춘다. 확장 팝업에서는 웹 수집만 별도로 중지·재개할 수 있다. 앱을 다시 시작한 새 수집 구간에서는 웹 수집도 재개된다. 앱 비정상 종료 시에는 마지막 상태 갱신 후 최대 15초에 연결이 만료되고 다음 확인 시 중지된다.

수집용 모드는 `python app_gui.py` 실행 후 **수집 모드**를 선택한다. 기존 `--collect` 옵션과 `collect_gui.py` 직접 실행도 호환된다. 참가자 ID(예: `student_01`)를 입력하고 **수집 시작**을 누르면 프로그램·웹 활동이 `data/activity_log.csv`에 직접 저장된다. CSV의 모든 행에는 `participant_id`가 붙는다. ID는 영문·숫자·밑줄·하이픈 1~64자이며 Windows 예약어는 사용할 수 없다. 같은 ID로 다시 수집하면 기존 기록에 이어 저장한다. Windows에서는 ID의 대소문자만 달리해 다른 참가자를 구분하지 않는다.

수집 중에는 ID 입력을 잠근다. **수집 중지** 후 ID를 바꾸어 다음 참가자를 수집할 수 있다. 창을 닫아도 마지막 활동을 저장한다. 웹 활동은 수집 시간 안의 구간만 저장하며, 과거 큐와 합성 참가자 이벤트는 제외한다. Chrome 웹 수집은 기존 확장·Native Messaging 호스트 설치가 필요하다. 사용자용 모드는 시작 화면에서 **사용자 모드**를 선택하며 참가자 ID를 요구하지 않는다. 두 모드는 동시에 활동을 수집할 수 없다.

수집용 화면에서 현재 활동 유형을 입력하면 새 이벤트의 task_label에 저장한다. 목록의 확인 / 수정 저장도 activity_log.csv에 직접 반영하고 진행 중인 세션용 교정 상태는 activity_log.state.csv에 저장한다. AI 제안만으로는 정답을 저장하지 않는다. 유형 변경은 중지 후 재개하며 참가자별 폴더는 사용하지 않는다.

공통 `activity_log.csv`는 관측 기록과 직접 지정·확인한 활동 유형을 task_label에 함께 보존한다. 유형을 지정하지 않은 행만 []다. 노트북은 별도 교정 파일 없이 이 레이블을 사용한다. **레이블 포함 데이터 내보내기**는 전체 기록을 집계한 `labeled_windows.csv`를 data/labeled_windows_<ID>.csv에 저장한다. 이 파일은 참가자 ID, 창 시작 시각, 프로그램·웹별 사용 시간, 다중 작업 레이블, `confirmed`를 담는 창 단위 분석 자료이며 원본 이벤트 CSV와는 형식이 다르다. `confirmed=True`는 원본 정답 또는 사용자가 확인·수정한 레이블이고 자동 예측은 False다. 모델이 없거나 로드에 실패하면 화면에 안내하며 직접 레이블 지정은 계속 지원한다.

1. `src/activity_collector.py`가 Windows의 활성 프로그램과 Chrome 호스트의 웹 활동을 개인 활동 CSV에 기록한다. 사용자용 기록은 항상 `data/activity_log.local.csv`를 사용한다.
2. `src/data_pipeline.py`가 로그를 시간 창별 특징으로 변환한다. `src/inference.py`가 활성 체크포인트를 읽어 작업과 신뢰도를 예측한다.
3. `src/activity_labels.py`가 완료된 창의 예측을 저장한다. 사용자가 수정하면 `src/feedback_manager.py`가 사용자가 선택한 레이블을 별도 CSV에 기록한다.
4. `src/retrainer.py`가 자동 레이블과 사용자 교정을 적용해 학습하고, 학습된 모델을 앱의 활성 체크포인트로 저장한다. 검증과 테스트는 확인된 레이블이 있는 창으로 수행한다.

## 파이썬 모듈

- [`src/__init__.py`](src/__init__.py) — `src` 패키지에서 공통으로 사용할 수 있는 함수와 클래스를 노출한다.
- [`src/activity_collector.py`](src/activity_collector.py) — 활성 프로그램의 사용 시간을 추적하고 웹 활동 큐를 읽는 백그라운드 수집기. 수집 모드에서 지정한 현재 활동 유형을 새 행의 작업 레이블에 기록한다.
- [`src/activity_store.py`](src/activity_store.py) — 활동 CSV를 직접 갱신한다. 세션·웹 큐 처리 위치·교정 상태는 state.csv, 복구 사본은 backup.csv에 저장한다. 파일은 임시 파일에 완성한 뒤 교체하며 외부 편집을 오래된 내용으로 덮어쓰지 않는다.
- [`src/activity_labels.py`](src/activity_labels.py) — 완료된 창의 첫 예측을 저장하고, 학습용 창에 원본 레이블·사용자 교정·자동 레이블을 결합한다. 사용자 교정이 있으면 우선 적용한다.
- [`src/feedback_manager.py`](src/feedback_manager.py) — 수정 시각, 당시 예측, 사용자가 지정한 작업을 저장하며 앱에 피드백 이력과 통계를 제공한다.
- [`src/label_suggestions.py`](src/label_suggestions.py) — 입력 중인 작업명과 철자·표기·관련 키워드를 비교해 후보를 정렬한다. 학습 및 개인화 데이터에 있는 레이블에 우선순위를 주고, 관련 새 후보도 제안한다.
- [`src/labels.py`](src/labels.py) — 레이블 목록의 파싱, 중복 제거, JSON 배열 저장, 화면 표시를 통일한다.
- [`src/multilabel.py`](src/multilabel.py) — 임계값에 따른 복수 레이블 선택과 후보가 없는 경우의 최고 점수 선택, 다중 레이블 평가 지표를 제공한다.
- [`src/recency.py`](src/recency.py) — 경과 일수와 반감기 가중치, 최대 학습 기간 제외, 시간순 분할을 계산하며 노트북의 고정 검증·테스트 시작 시각도 지원한다.
- [`src/data_pipeline.py`](src/data_pipeline.py) — CSV 컬럼과 프로그램 이름을 정리하고, 1초 이상 이벤트의 프로그램·웹사이트별 사용 시간을 집계한다. 모델에 맞는 단일 창 또는 과거부터 현재까지의 시퀀스 입력을 만든다. 시각 특징이 있는 기존 모델의 입력을 차단한다.
- [`src/models.py`](src/models.py) — MLP, POOLED_MLP, GRU, TCN의 구조와 모델을 생성하는 레지스트리를 정의한다.
- [`src/inference.py`](src/inference.py) — 체크포인트에서 모델과 전처리 설정을 복원하고, 최근 활동의 작업·신뢰도·주요 프로그램을 반환한다.
- [`src/trainer.py`](src/trainer.py) — 데이터 로더, 클래스 불균형 가중치, 공통 학습·평가 루프, 모델 비교 그래프를 제공한다.
- [`src/retrainer.py`](src/retrainer.py) — 처음부터 학습하거나 베이스라인에서 개인화한다. 개인화 시 새 클래스와 입력 특징을 확장할 수 있으며, 출처별 가중치와 최근성 가중치를 학습에 반영한다.
- [`src/benchmark.py`](src/benchmark.py) — 시간순으로 나눈 동일한 활동 창에서 네 모델을 비교한다. 모델별 베이스라인과 결과 CSV를 저장하고, 검증 Macro-F1이 가장 높은 모델을 앱 기본 모델로 저장한다.

## 데이터

- [`data/activity_log.csv`](data/activity_log.csv) — 참가자 수집 기록과 11/29 추가분·vvvvv 웹 보완 기록. 보완 근거와 시간 범위는 data의 분석용 JSON에 보존한다. 초기 합성 자료는 `data/activity_log.synthetic.csv`로 분리했다. `participant_id`로 참가자를 구분한다. 시각, 출처, 프로그램명 또는 웹 도메인, 사용 시간, 작업 레이블을 담는다. `research`는 연구를 뜻한다.
- `data/activity_log.local.csv` — 합친 학생 로그가 있는 상태에서 앱을 실행하면 개인 활동을 수집하는 파일.
- `data/activity_log.state.csv`, `data/activity_log.local.state.csv` — 세션과 처리 위치, 교정 상태를 보존한다.
- `data/activity_log.backup.csv`, `data/activity_log.local.backup.csv` — 마지막 활동 CSV의 복구 사본. 활동 CSV가 존재하면 그 파일을 우선한다.
- 활동 CSV의 `event_key` — 새 수집 이벤트의 중복 방지와 세션 갱신 식별자. 기존 행은 빈 값으로 보존하고 학습 특징에서는 제외한다.
- `data/predicted_labels.csv` — 앱 실행 중 생성된다. 완료된 활동 창의 자동 레이블, 신뢰도, 창 길이, 예측한 모델을 기록한다.
- `data/feedback.csv` — 사용자가 교정을 저장할 때 생성된다. 활동 창의 시각과 교정 레이블을 기록한다.

## 모델과 실험 결과

- [`models/mlp_baseline.pt`](models/mlp_baseline.pt) — 현재 창을 입력으로 사용하는 다층 퍼셉트론의 베이스라인.
- [`models/pooled_mlp_baseline.pt`](models/pooled_mlp_baseline.pt) — 현재 창과 이전 창의 평균 사용량을 입력으로 받는 Pooled MLP의 베이스라인.
- [`models/gru_baseline.pt`](models/gru_baseline.pt) — 활동 이력을 순차적으로 처리하는 GRU의 베이스라인.
- [`models/tcn_baseline.pt`](models/tcn_baseline.pt) — 활동 이력에 인과 합성곱을 적용하는 TCN의 베이스라인.
- [`models/best_task_model.pt`](models/best_task_model.pt) — 비교 실험에서 선택한 기본 체크포인트. 사용자가 학습한 활성 모델이 없을 때 앱이 읽는다.
- `models/<모델명>_scratch.pt`, `models/<모델명>_personal.pt` — 앱에서 각각 처음부터 학습하거나 개인화하면 생성되는 결과 체크포인트.
- `models/active_task_model.pt` — 앱에서 가장 최근에 완료한 학습의 체크포인트. 앱을 다시 열 때 기본 체크포인트보다 먼저 읽는다.
- [`models/unified_benchmark_results.csv`](models/unified_benchmark_results.csv) — 현재 네 모델의 검증 Macro-F1, 테스트 Accuracy·Macro-F1, 창 수, 파라미터 수를 담는다.
- [`models/mlp_experiment_results.csv`](models/mlp_experiment_results.csv) — 통합 벤치마크 이전의 MLP 개별 실험 기록.
- [`models/gru_experiment_results.csv`](models/gru_experiment_results.csv) — 통합 벤치마크 이전의 GRU 개별 실험 기록.

## 노트북

- [`notebooks/04_unified_train_eval.ipynb`](notebooks/04_unified_train_eval.ipynb) — 실제 `data/activity_log.csv`를 분석하고 MLP → Pooled MLP → GRU·TCN 전환 근거와 검증 결과를 단계별로 출력한다. 시간순 분할·불균형 지표·세 seed 선택·최종 테스트·선택적 앱 저장을 수행한다.
- [`notebooks/05_personalized_feedback_retrain.ipynb`](notebooks/05_personalized_feedback_retrain.ipynb) — 앱의 활성 모델과 최근 자동 레이블·사용자 교정 기록을 조회한다. 학습 실행은 앱에서 시작한다.

## Chrome 웹 활동 수집

- [`chrome_activity_tracker/extension/manifest.json`](chrome_activity_tracker/extension/manifest.json) — Chrome 확장의 이름, 권한, 백그라운드 서비스 워커를 선언한다.
- [`chrome_activity_tracker/extension/service_worker.js`](chrome_activity_tracker/extension/service_worker.js) — 활성 탭의 도메인과 활동 시간을 계산해 Native Messaging 호스트로 보낸다.
- [`chrome_activity_tracker/extension/README.md`](chrome_activity_tracker/extension/README.md) — Chrome 확장 설치 및 동작 안내.
- [`chrome_activity_tracker/native_host/host.py`](chrome_activity_tracker/native_host/host.py) — Chrome에서 받은 이벤트를 검사하고 웹 활동 큐에 JSON 한 줄씩 기록한다.
- [`chrome_activity_tracker/native_host/host.spec`](chrome_activity_tracker/native_host/host.spec) — Python 호스트를 Windows 실행 파일로 빌드하는 PyInstaller 설정.
- [`chrome_activity_tracker/native_host/install_host.py`](chrome_activity_tracker/native_host/install_host.py) — Chrome Native Messaging 호스트의 매니페스트를 생성하고 Windows 레지스트리에 등록한다.
- [`chrome_activity_tracker/native_host/com.thesoro.activity_tracker.json`](chrome_activity_tracker/native_host/com.thesoro.activity_tracker.json) — 실행 파일 경로와 호스트에 연결할 수 있는 Chrome 확장을 지정하는 매니페스트.
- [`chrome_activity_tracker/native_host/dist/host.exe`](chrome_activity_tracker/native_host/dist/host.exe) — Chrome이 웹 활동을 전달할 때 실행하는 호스트.
- [`chrome_activity_tracker/native_host/dist/website_events.jsonl`](chrome_activity_tracker/native_host/dist/website_events.jsonl) — 호스트가 쌓고 파이썬 수집기가 읽는 웹 활동 큐. 도메인, 시각, 사용 시간을 담는다.
- [`chrome_activity_tracker/native_host/README.md`](chrome_activity_tracker/native_host/README.md) — Native Messaging 호스트 설치와 출력 형식 안내.

## 갑작스러운 종료에 대비한 저장

앱 전환은 Windows의 `SetWinEventHook(EVENT_SYSTEM_FOREGROUND)`로 감지한다. 새 앱 이름과 시작 시각을 사용 시간 0초인 기록부터 저장한다. 이벤트 처리 스레드에서 메시지 루프를 실행하고, 1초 주기의 상태 확인도 함께 둔다.

웹 확장은 탭·주소·포커스 변경 이벤트에서 이전 세션의 종료와 새 세션의 시작을 함께 저장한다. 새 사이트의 시작 기록은 사용 시간 0초이며 `session_id`로 식별한다. 같은 도메인의 다른 탭도 새 세션을 시작한다. 미전송 이벤트는 `chrome.storage.local`에 보관하고 응답을 받은 뒤 지운다. 전송 대기는 새 전환의 관측과 저장을 막지 않는다.

활동이 유지되는 동안 5초마다 같은 세션의 마지막 확인 시각과 누적 사용 시간을 갱신한다. 호스트는 시작·확인·종료 메시지를 JSONL에 쓰고 flush와 fsync를 수행한 뒤 응답한다. 지속적인 Native Messaging 연결은 확장의 주기 저장을 지원한다. [Chrome 서비스 워커 수명 문서](https://developer.chrome.com/docs/extensions/develop/concepts/service-workers/lifecycle)

앱은 활동 CSV를 먼저 저장하고 세션·웹 큐 처리 위치를 state.csv에 저장한다. 중간에 종료돼 웹 큐를 다시 읽어도 활동 CSV의 event_key로 중복을 방지한다. JSONL 끝의 불완전한 행은 다음 읽기에서 처리한다. 복구 사본도 CSV이며 큐 파일 삭제로 이미 저장한 활동은 사라지지 않는다. 미완료 세션은 마지막 관측 지점에서 종료해 앱이 꺼진 시간을 더하지 않는다.

변경한 확장을 적용할 때는 Chrome 확장 관리 화면에서 새로고침하고 ReTask 앱을 다시 실행한다.

## 공통 배포 모델의 노트북 데이터 연결

`04_unified_train_eval.ipynb`는 `data/activity_log.csv`의 실제 수집 자료만 읽고 개인화·synthetic 파일은 제외한다. 학습 구간의 불균형·레이블 동시 발생·작업 구간·주사용 특징 모호성을 분석한 뒤 MLP → Pooled MLP → GRU·TCN을 순서대로 학습한다. 각 전환에서 검증 성능과 seed별 차이를 계산하며, 결과 해석은 별도 Markdown 셀에 직접 작성했다. 노트북 내부에 사용자 정의 함수를 두지 않고 표는 셀 마지막 표현식으로 출력한다. 공통 stream 정책으로 구조와 학습 방식의 효과를 분리하고, 고정 검증 경계(11/30 23:45)와 테스트 경계(12/1 09:10)를 사용해 학습 165창·검증 24창·테스트 23창으로 비교한다. Macro-F1로 선택한 뒤 Micro-F1·AP·ROC-AUC와 레이블·참가자·전환별 성능을 보고한다. 추가 기록·중복·웹 보완을 제외한 재학습과 보완 웹 입력 제거 진단도 수행한다. 기본 배포는 꺼져 있으며 명시적으로 켜면 기존 앱 로더 검증 후 저장한다.

노트북 배포 시 `models/baseline_training_windows_<실행 시각>.csv`에 훈련 창만 보존하고 체크포인트에 경로를 기록한다. 이후 개인화 복습은 이 스냅샷을 읽어 당시의 참가자 구분과 레이블을 유지한다. 모델을 다른 위치로 옮길 때 이 스냅샷도 함께 보관한다.

## 수집 원본 통합 저장

수집 모드는 `data/activity_log.csv`에 직접 기록한다. 실제 수집 행은 collected로 보존하며 각 행의 참가자 ID를 유지한다. 극초기 합성 자료는 activity_log.synthetic.csv에 별도로 보관한다. 출처와 참가자, 교정 레이블은 활동 CSV 행에 보존한다. 사용자 모드는 activity_log.local.csv를 계속 사용한다. 참가자 폴더 없이 수집·교정·노트북 학습이 동작한다. 다른 저장소에서 활동을 다시 가져오지 않으며 현재 활동 CSV를 기준으로 수집을 이어 간다.
