"""GUI에서 사용자용 / 수집용 모드를 선택하는 ReTask 통합 실행 파일."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk

# ReTask 모듈 임포트
from src.activity_collector import PersonalActivityCollector
from src.activity_labels import read_predictions, record_predictions
from src.data_pipeline import load_activity_log, normalize_task_label_value
from src.label_suggestions import key as label_key, suggest_labels
from src.models import MODEL_REGISTRY
from src.feedback_manager import (
    get_feedback_stats,
    load_feedback_df,
    save_feedback,
)
from src.inference import TaskPredictor
from src.retrainer import run_retraining
from src.labels import parse_labels, dump_labels, display_labels

UNLABELED_DISPLAY = "미지정"


class ReTaskApp(tk.Tk):
    """ReTask 사용자 맞춤 AI 관리 프로그램 메인 윈도우."""

    def __init__(self):
        super().__init__()
        self.title("ReTask — 사용자 맞춤 AI 관리자")
        self.geometry("980x740")
        self.minsize(860, 640)

        # 시스템 추론기 로드
        self.predictor = TaskPredictor()
        self.is_training = False
        self.training_thread: threading.Thread | None = None
        self.collector = PersonalActivityCollector()

        self.known_labels = set()

        self._setup_style()
        self._create_widgets()
        self._load_recent_predictions()
        self._refresh_feedback_history()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30_000, self._record_activity_labels)

    def _setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # 폰트 및 색상 설정
        self.configure(bg="#f4f6f9")
        style.configure("TNotebook", background="#f4f6f9")
        style.configure(
            "TNotebook.Tab", font=("Malgun Gothic", 10, "bold"), padding=[14, 6]
        )
        style.configure("TFrame", background="#f4f6f9")
        style.configure("Card.TFrame", background="#ffffff", relief="groove")
        style.configure(
            "Header.TLabel",
            font=("Malgun Gothic", 14, "bold"),
            background="#f4f6f9",
            foreground="#1a237e",
        )
        style.configure(
            "SubHeader.TLabel",
            font=("Malgun Gothic", 10),
            background="#f4f6f9",
            foreground="#555555",
        )
        style.configure(
            "Primary.TButton", font=("Malgun Gothic", 10, "bold"), padding=6
        )
        style.configure("Accent.TButton", font=("Malgun Gothic", 11, "bold"), padding=8)
        style.configure("Treeview.Heading", font=("Malgun Gothic", 9, "bold"))
        style.configure("Treeview", font=("Malgun Gothic", 9), rowheight=24)

    def _create_widgets(self):
        # 상단 헤더
        header_frame = ttk.Frame(self, padding=(16, 12))
        header_frame.pack(fill=tk.X)

        title_lbl = ttk.Label(
            header_frame,
            text="ReTask — 개인 맞춤형 작업(Task) AI 프로그램",
            style="Header.TLabel",
        )
        title_lbl.pack(anchor=tk.W)

        self.model_info_lbl = ttk.Label(
            header_frame,
            text=f"현재 활성 모델: [{self.predictor.model_name}]  |  디바이스: {self.predictor.device}",
            style="SubHeader.TLabel",
        )
        self.model_info_lbl.pack(anchor=tk.W, pady=(2, 0))

        self.collector_info_lbl = ttk.Label(
            header_frame,
            text=f"실제 수집 데이터 · 중지됨 | {self.collector.csv_path}",
            style="SubHeader.TLabel",
        )
        self.collector_info_lbl.pack(anchor=tk.W, pady=(2, 0))
        controls = ttk.Frame(header_frame)
        controls.pack(anchor=tk.W, pady=(6, 0))
        self.collection_start_button = ttk.Button(
            controls, text="수집 시작", command=self._start_activity_collection
        )
        self.collection_start_button.pack(side=tk.LEFT)
        self.collection_stop_button = ttk.Button(
            controls,
            text="수집 중지",
            command=self._stop_activity_collection,
            state=tk.DISABLED,
        )
        self.collection_stop_button.pack(side=tk.LEFT, padx=8)

        # 탭(Notebook) 구성
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 16))

        # 탭 1: AI 예측 및 라벨 수정 (피드백)
        self.tab_predict = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.tab_predict, text=" 🔍  AI 작업 예측 & 피드백 수정 ")

        # 탭 2: 맞춤 AI 재학습
        self.tab_retrain = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(
            self.tab_retrain, text=" ⚙️  맞춤 AI 재학습 (Active Retraining) "
        )

        self._build_prediction_tab()
        self._build_retraining_tab()

    # =========================================================================
    # 탭 1: 예측 조회 및 사용자 라벨 수정(피드백)
    # =========================================================================
    def _build_prediction_tab(self):
        top_bar = ttk.Frame(self.tab_predict)
        top_bar.pack(fill=tk.X, pady=(0, 8))

        lbl = ttk.Label(
            top_bar,
            text="최근 5분 활동 창 목록 및 AI 예측 결과",
            font=("Malgun Gothic", 11, "bold"),
        )
        lbl.pack(side=tk.LEFT)

        refresh_btn = ttk.Button(
            top_bar, text="🔄 목록 새로고침", command=self._load_recent_predictions
        )
        refresh_btn.pack(side=tk.RIGHT)

        # 예측 결과 트리뷰 테이블
        table_frame = ttk.Frame(self.tab_predict)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        columns = (
            "window_start",
            "top_apps",
            "predicted_task",
            "confidence",
            "current_task",
            "status",
        )
        self.tree_pred = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=8
        )

        self.tree_pred.heading("window_start", text="시각 (Window Start)")
        self.tree_pred.heading("top_apps", text="주요 활동 프로그램/웹사이트")
        self.tree_pred.heading("predicted_task", text="AI 예측 작업")
        self.tree_pred.heading("confidence", text="레이블별 신뢰도")
        self.tree_pred.heading("current_task", text="학습 레이블")
        self.tree_pred.heading("status", text="상태")

        self.tree_pred.column("window_start", width=140, anchor=tk.CENTER)
        self.tree_pred.column("top_apps", width=280)
        self.tree_pred.column("predicted_task", width=110, anchor=tk.CENTER)
        self.tree_pred.column("confidence", width=70, anchor=tk.CENTER)
        self.tree_pred.column("current_task", width=110, anchor=tk.CENTER)
        self.tree_pred.column("status", width=90, anchor=tk.CENTER)

        tree_scroll = ttk.Scrollbar(
            table_frame, orient=tk.VERTICAL, command=self.tree_pred.yview
        )
        self.tree_pred.configure(yscrollcommand=tree_scroll.set)

        self.tree_pred.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree_pred.bind("<<TreeviewSelect>>", self._on_prediction_select)

        # 피드백 입력 폼 카드
        form_card = ttk.LabelFrame(
            self.tab_predict,
            text="   사용자 피드백 (예측 결과가 틀렸다면 올바른 작업으로 수정하세요) ",
            padding=12,
        )
        form_card.pack(fill=tk.X, pady=(0, 10))

        row1 = ttk.Frame(form_card)
        row1.pack(fill=tk.X, pady=4)

        ttk.Label(
            row1, text="선택된 시각:", font=("Malgun Gothic", 9, "bold"), width=12
        ).pack(side=tk.LEFT)
        self.lbl_sel_time = ttk.Label(
            row1,
            text="위 목록에서 활동 창을 선택하세요",
            foreground="#1565c0",
            font=("Malgun Gothic", 9),
        )
        self.lbl_sel_time.pack(side=tk.LEFT, padx=6)

        ttk.Label(
            row1, text="AI 예측 작업:", font=("Malgun Gothic", 9, "bold"), width=12
        ).pack(side=tk.LEFT, padx=(30, 0))
        self.lbl_sel_pred = ttk.Label(
            row1, text="-", foreground="#d32f2f", font=("Malgun Gothic", 9, "bold")
        )
        self.lbl_sel_pred.pack(side=tk.LEFT, padx=6)

        row2 = ttk.Frame(form_card)
        row2.pack(fill=tk.X, pady=6)

        ttk.Label(
            row2,
            text="작업들 (쉼표 구분):",
            font=("Malgun Gothic", 9, "bold"),
            width=12,
        ).pack(side=tk.LEFT)
        self.combo_actual_task = ttk.Combobox(row2, width=42, font=("Malgun Gothic", 9))
        self.combo_actual_task.pack(side=tk.LEFT, padx=6)

        submit_btn = ttk.Button(
            row2,
            text="💾 피드백 저장 (feedback.csv 기록)",
            style="Primary.TButton",
            command=self._submit_feedback,
        )
        submit_btn.pack(side=tk.LEFT, padx=12)

        self.combo_actual_task.bind("<KeyRelease>", self._update_suggestions)
        self.combo_actual_task.configure(postcommand=self._update_suggestions)
        self.suggestions = tk.Listbox(
            form_card, height=3, exportselection=False, font=("Malgun Gothic", 9)
        )
        self.suggestions.pack(fill=tk.X, padx=8)
        self.suggestions.bind("<<ListboxSelect>>", self._choose_suggestion)
        self.feedback_status_lbl = ttk.Label(
            row2, text="", foreground="#2e7d32", font=("Malgun Gothic", 9)
        )
        self.feedback_status_lbl.pack(side=tk.LEFT, padx=8)

        # 피드백 히스토리 테이블 요약
        hist_frame = ttk.LabelFrame(
            self.tab_predict,
            text=" 📋 최근 저장된 사용자 피드백 내역 (data/feedback.csv) ",
            padding=8,
        )
        hist_frame.pack(fill=tk.BOTH, expand=True)

        hist_cols = ("fb_time", "fb_pred", "fb_actual")
        self.tree_hist = ttk.Treeview(
            hist_frame, columns=hist_cols, show="headings", height=4
        )
        self.tree_hist.heading("fb_time", text="피드백 대상 시각 (timestamp)")
        self.tree_hist.heading("fb_pred", text="당시 예측 (predicted_task)")
        self.tree_hist.heading("fb_actual", text="수정된 실제 작업 (actual_task)")

        self.tree_hist.column("fb_time", width=180, anchor=tk.CENTER)
        self.tree_hist.column("fb_pred", width=140, anchor=tk.CENTER)
        self.tree_hist.column("fb_actual", width=140, anchor=tk.CENTER)

        hist_scroll = ttk.Scrollbar(
            hist_frame, orient=tk.VERTICAL, command=self.tree_hist.yview
        )
        self.tree_hist.configure(yscrollcommand=hist_scroll.set)

        self.tree_hist.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        hist_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    # =========================================================================
    # 탭 2: 맞춤 AI 재학습 (Progress Bar 연동)
    # =========================================================================
    def _build_retraining_tab(self):
        # 1. 안내 배너
        info_banner = ttk.LabelFrame(
            self.tab_retrain, text=" 💡 재학습 안내 ", padding=10
        )
        info_banner.pack(fill=tk.X, pady=(0, 10))

        guide_text = (
            "완료된 활동 창의 AI 예측은 학습 레이블로 자동 저장됩니다. 사용자 교정이 있으면 교정값이 우선합니다.\n"
            "개인화는 선택한 모델의 베이스라인에서 시작합니다. 평가에는 확인된 레이블만 사용합니다."
        )
        ttk.Label(
            info_banner, text=guide_text, justify=tk.LEFT, font=("Malgun Gothic", 9)
        ).pack(anchor=tk.W)

        # 2. 피드백 현황 카드
        status_card = ttk.LabelFrame(
            self.tab_retrain, text=" 📊 피드백 반영 현황 ", padding=10
        )
        status_card.pack(fill=tk.X, pady=(0, 10))

        self.lbl_fb_summary = ttk.Label(
            status_card,
            text="누적된 피드백 현황을 불러오는 중...",
            font=("Malgun Gothic", 10, "bold"),
            foreground="#1565c0",
        )
        self.lbl_fb_summary.pack(anchor=tk.W)

        # 3. 재학습 모드 및 옵션 설정
        config_card = ttk.LabelFrame(
            self.tab_retrain, text=" 🛠️ 재학습 모드 및 설정 ", padding=12
        )
        config_card.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(
            config_card,
            text="출처 가중치: 생성 1배 < 수집용 2배 < 사용자용 4배. 개인화는 기준 모델의 학습 설정을 이어받습니다.",
            wraplength=800,
        ).pack(anchor=tk.W, pady=(0, 6))

        mode_frame = ttk.Frame(config_card)
        mode_frame.pack(fill=tk.X, pady=4)
        ttk.Label(mode_frame, text="모델", width=10).pack(side=tk.LEFT)
        self.var_mode = tk.StringVar(
            value=self.predictor.model_name
            if self.predictor.model_name in MODEL_REGISTRY
            else "TCN"
        )
        ttk.Combobox(
            mode_frame,
            values=list(MODEL_REGISTRY),
            textvariable=self.var_mode,
            state="readonly",
            width=15,
        ).pack(side=tk.LEFT)

        opt_frame = ttk.Frame(config_card)
        opt_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(opt_frame, text="학습 방식", width=10).pack(side=tk.LEFT)
        self.var_training = tk.StringVar(value="scratch")
        ttk.Radiobutton(
            opt_frame, text="처음부터 학습", value="scratch", variable=self.var_training
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            opt_frame,
            text="베이스라인에서 개인화",
            value="personal",
            variable=self.var_training,
        ).pack(side=tk.LEFT, padx=8)

        ttk.Label(opt_frame, text="에포크(Epochs):", font=("Malgun Gothic", 9)).pack(
            side=tk.LEFT, padx=(30, 4)
        )
        self.spin_epochs = ttk.Spinbox(opt_frame, from_=5, to=60, width=5)
        self.spin_epochs.set(25)
        self.spin_epochs.pack(side=tk.LEFT)

        age_frame = ttk.Frame(config_card)
        age_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(age_frame, text="최근 기록 반감기 (일)").pack(side=tk.LEFT)
        self.spin_half_life = ttk.Spinbox(age_frame, from_=1, to=365, width=6)
        self.spin_half_life.set(14)
        self.spin_half_life.pack(side=tk.LEFT, padx=6)
        ttk.Label(age_frame, text="최대 학습 기간 (일, 빈칸이면 전체)").pack(
            side=tk.LEFT, padx=(16, 0)
        )
        self.spin_max_age = ttk.Spinbox(age_frame, from_=1, to=3650, width=7)
        self.spin_max_age.set("")
        self.spin_max_age.pack(side=tk.LEFT, padx=6)

        # 4. 재학습 실행 및 Progress Bar 카드
        exec_card = ttk.LabelFrame(
            self.tab_retrain, text=" 🚀 재학습 실행 & 진행 상태 ", padding=14
        )
        exec_card.pack(fill=tk.BOTH, expand=True)

        btn_box = ttk.Frame(exec_card)
        btn_box.pack(fill=tk.X, pady=(0, 10))

        self.btn_start_retrain = ttk.Button(
            btn_box,
            text="▶ 맞춤 AI 재학습 시작 (Start Retraining)",
            style="Accent.TButton",
            command=self._start_retraining,
        )
        self.btn_start_retrain.pack(side=tk.LEFT, padx=(0, 12))

        self.lbl_progress_status = ttk.Label(
            btn_box,
            text="대기 중 (재학습을 시작하려면 위 버튼을 누르세요)",
            font=("Malgun Gothic", 9),
            foreground="#555555",
        )
        self.lbl_progress_status.pack(side=tk.LEFT, padx=4)

        # 실시간 Progress Bar
        self.progress_bar = ttk.Progressbar(
            exec_card, orient=tk.HORIZONTAL, mode="determinate", length=400
        )
        self.progress_bar.pack(fill=tk.X, pady=(4, 10))

        # 결과 및 메트릭 출력 텍스트 박스
        self.txt_log = tk.Text(
            exec_card,
            height=10,
            font=("Consolas", 9),
            bg="#1e1e1e",
            fg="#e0e0e0",
            relief="sunken",
        )
        self.txt_log.pack(fill=tk.BOTH, expand=True)
        self.txt_log.insert(tk.END, "=== ReTask 맞춤 AI 학습 콘솔 준비 완료 ===\n")

    # =========================================================================
    # 이벤트 핸들러 및 비즈니스 로직
    # =========================================================================
    def _reload_active_model(self):
        if self.predictor.reload_if_changed():
            self.model_info_lbl.config(
                text=f"현재 활성 모델: {self.predictor.model_name}  |  {self.predictor.device}"
            )

    def _record_activity_labels(self):
        try:
            self._reload_active_model()
            record_predictions(self.predictor, self.collector.csv_path)
        except (OSError, ValueError) as exc:
            self.collector_info_lbl.config(text=f"자동 레이블 저장 오류: {exc}")
        finally:
            self.after(30_000, self._record_activity_labels)

    def _refresh_known_labels(self):
        path = self.collector.csv_path
        known = set(self.predictor.class_names)
        if path.exists():
            known.update(load_activity_log(path)["task_label"])
        known.update(load_feedback_df()["actual_task"])
        known.update(
            read_predictions(path.with_name("predicted_labels.csv"))["task_label"]
        )
        self.known_labels = {label for value in known for label in parse_labels(value)}

    def _update_suggestions(self, event=None):
        query = self.combo_actual_task.get().split(",")[-1].strip()
        labels = suggest_labels(query, self.known_labels)
        self.combo_actual_task.configure(values=[])
        self.suggestions.delete(0, tk.END)
        for label in labels:
            status = "" if label in self.known_labels else "  (새 레이블)"
            self.suggestions.insert(tk.END, label + status)
        self.suggested_labels = labels

    def _choose_suggestion(self, event):
        selected = self.suggestions.curselection()
        if selected:
            text = self.combo_actual_task.get()
            prefix = text.rsplit(",", 1)[0] + ", " if "," in text else ""
            labels = parse_labels(prefix + self.suggested_labels[selected[0]])
            self.combo_actual_task.set(", ".join(labels) + ", ")

    def _load_recent_predictions(self):
        """최근 활동 창들을 로드하여 예측 테이블에 표시."""
        for item in self.tree_pred.get_children():
            self.tree_pred.delete(item)

        try:
            self._reload_active_model()
            record_predictions(self.predictor, self.collector.csv_path)
            self._refresh_known_labels()
            self._update_suggestions()
            results = self.predictor.predict_recent_windows(20, self.collector.csv_path)
        except (OSError, ValueError) as exc:
            self.feedback_status_lbl.config(
                text=f"활동 기록 로드 오류: {exc}", foreground="#d32f2f"
            )
            return
        if not results:
            self.feedback_status_lbl.config(
                text="표시할 활동 창이 없습니다. 수집이 쌓이면 새로고침하세요.",
                foreground="#d32f2f",
            )
            return

        for r in results:
            match_flag = r.get("is_match")
            current_task = r["current_task"] or UNLABELED_DISPLAY
            if r["automatic"]:
                status_text = "자동 채택"
                tag = "unknown"
            elif match_flag is None:
                status_text = "미지정" if r["predicted_task"] == "-" else "창 진행 중"
                tag = "unknown"
            elif match_flag:
                status_text = "일치"
                tag = "match"
            else:
                status_text = "불일치 ❌"
                tag = "mismatch"
            self.tree_pred.insert(
                "",
                tk.END,
                values=(
                    r["window_start"],
                    r["top_apps"],
                    r["predicted_task"],
                    ", ".join(
                        f"{name} {score:g}%"
                        for name, score in r["task_confidences"].items()
                    )
                    + (" (낮음)" if r["low_confidence"] else ""),
                    current_task,
                    status_text,
                ),
                tags=(tag,),
            )

        self.tree_pred.tag_configure("mismatch", background="#ffebee")
        self.tree_pred.tag_configure("match", background="#ffffff")
        self.tree_pred.tag_configure("unknown", background="#fff8e1")
        self._refresh_feedback_summary()

    def _on_prediction_select(self, event):
        """테이블에서 행 선택 시 수정 폼에 정보 바인딩."""
        selected = self.tree_pred.selection()
        if not selected:
            return
        item = self.tree_pred.item(selected[0])
        vals = item["values"]
        if len(vals) >= 4:
            self.lbl_sel_time.config(text=str(vals[0]))
            self.lbl_sel_pred.config(text=str(vals[2]))
            # 콤보박스 기본값을 예측값 또는 기존 라벨로 세팅
            current_task = str(vals[4])
            if current_task in (UNLABELED_DISPLAY, "", "-", "None"):
                self.combo_actual_task.set(
                    str(vals[2]) if str(vals[2]) not in ("-", "") else ""
                )
            else:
                self.combo_actual_task.set(current_task)
            self._update_suggestions()
            self.feedback_status_lbl.config(text="")

    def _submit_feedback(self):
        """사용자가 수정한 실제 작업을 feedback.csv에 저장."""
        time_val = self.lbl_sel_time.cget("text")
        pred_val = self.lbl_sel_pred.cget("text")
        try:
            labels = parse_labels(self.combo_actual_task.get())
            labels = [
                next(
                    (
                        known
                        for known in sorted(self.known_labels)
                        if label_key(known) == label_key(label)
                    ),
                    label,
                )
                for label in labels
            ]
            actual_val = normalize_task_label_value(labels)
        except ValueError as exc:
            messagebox.showwarning("레이블 입력", str(exc))
            return

        if time_val == "위 목록에서 활동 창을 선택하세요" or not time_val:
            messagebox.showwarning(
                "입력 필요", "수정할 활동 창을 먼저 위 목록에서 선택하세요."
            )
            return

        if not actual_val or actual_val in (UNLABELED_DISPLAY, "-"):
            messagebox.showwarning(
                "입력 필요", "올바른 실제 작업(actual_task)을 선택하거나 입력하세요."
            )
            return

        ok = save_feedback(
            timestamp=time_val, predicted_task=pred_val, actual_task=actual_val
        )
        if ok:
            self.feedback_status_lbl.config(
                text=f"✓ 피드백 저장 완료! ({time_val} -> {actual_val})",
                foreground="#2e7d32",
            )
            messagebox.showinfo(
                "피드백 기록 성공",
                f"성공적으로 기록되었습니다!\n\n시각: {time_val}\n실제 작업: {actual_val}\n\n[맞춤 AI 재학습] 탭에서 재학습을 진행하면 모델에 반영됩니다.",
            )
            self._refresh_feedback_history()
            self._refresh_feedback_summary()
            self._load_recent_predictions()
        else:
            messagebox.showerror("저장 오류", "피드백을 저장하지 못했습니다.")

    def _refresh_feedback_history(self):
        """feedback.csv 내역을 테이블에 갱신."""
        for item in self.tree_hist.get_children():
            self.tree_hist.delete(item)

        df = load_feedback_df()
        if df.empty:
            return

        # 최신 30건 시간 역순 표시
        for _, row in df.tail(30).iloc[::-1].iterrows():
            self.tree_hist.insert(
                "",
                tk.END,
                values=(
                    row["timestamp"],
                    display_labels(row["predicted_task"]),
                    display_labels(row["actual_task"]),
                ),
            )

    def _refresh_feedback_summary(self):
        """재학습 탭의 피드백 현황 텍스트 갱신."""
        stats = get_feedback_stats()
        cnt = stats["total_count"]
        top = stats["most_common_correction"]
        last_t = stats["latest_timestamp"]

        self.lbl_fb_summary.config(
            text=f"누적 피드백 수: {cnt}건  |  주요 수정 작업: {top}  |  최근 수정 시각: {last_t}"
        )

    # =========================================================================
    # 재학습 실행 스레드 관리
    # =========================================================================
    def _start_retraining(self):
        """사용자가 클릭하여 재학습 시작."""
        if self.is_training:
            messagebox.showwarning("진행 중", "이미 재학습이 진행 중입니다.")
            return

        mode = self.var_mode.get()
        training_mode = self.var_training.get()
        try:
            epochs = int(self.spin_epochs.get())
            half_life_days = float(self.spin_half_life.get())
            max_age_days = (
                float(self.spin_max_age.get())
                if self.spin_max_age.get().strip()
                else None
            )
            import math

            if epochs < 1 or not math.isfinite(half_life_days) or half_life_days <= 0:
                raise ValueError
            if max_age_days is not None and (
                not math.isfinite(max_age_days) or max_age_days <= 0
            ):
                raise ValueError
        except ValueError:
            messagebox.showwarning(
                "학습 설정", "에포크와 반감기·최대 기간에는 0보다 큰 수를 입력하세요."
            )
            return

        try:
            record_predictions(self.predictor, self.collector.csv_path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("자동 레이블 저장 오류", str(exc))
            return

        self.is_training = True
        self.btn_start_retrain.config(state=tk.DISABLED)
        self.progress_bar["value"] = 0
        self.lbl_progress_status.config(
            text=f"[{mode} 모드] 재학습 초기화 중...", foreground="#1565c0"
        )
        self.txt_log.delete("1.0", tk.END)
        self._log(
            f">>> 맞춤 AI 재학습 시작 (모드: {mode}, 학습 방식: {training_mode}, 에포크: {epochs})"
        )

        # 백그라운드 스레드에서 학습 실행 (UI 블로킹 방지)
        self.training_thread = threading.Thread(
            target=self._run_retraining_worker,
            args=(mode, training_mode, epochs, half_life_days, max_age_days),
            daemon=True,
        )
        self.training_thread.start()

    def _run_retraining_worker(
        self,
        mode: str,
        training_mode: str,
        epochs: int,
        half_life_days=14.0,
        max_age_days=None,
    ):
        def progress_cb(cur_epoch: int, total_epochs: int, metrics: dict, msg: str):
            # Tkinter 메인 스레드에 안전하게 UI 갱신 전달
            self.after(0, self._update_progress, cur_epoch, total_epochs, metrics, msg)

        try:
            res = run_retraining(
                model_mode=mode,
                training_mode=training_mode,
                epochs=epochs,
                half_life_days=half_life_days,
                max_age_days=max_age_days,
                progress_callback=progress_cb,
            )
            self.after(0, self._on_retraining_complete, res)
        except Exception as e:
            self.after(0, self._on_retraining_error, str(e))

    def _update_progress(
        self, cur_epoch: int, total_epochs: int, metrics: dict, msg: str
    ):
        pct = int((cur_epoch / max(total_epochs, 1)) * 100)
        self.progress_bar["value"] = pct
        self.lbl_progress_status.config(text=msg, foreground="#1565c0")
        if metrics:
            log_line = f"[{cur_epoch:02d}/{total_epochs:02d}] Train Loss: {metrics['train_loss']:.4f}"
            if "val_f1" in metrics:
                log_line += f" | Val Loss: {metrics['val_loss']:.4f} | Val Macro-F1: {metrics['val_f1']:.4f}"
            self._log(log_line)
        else:
            self._log(f">> {msg}\n")

    def _on_retraining_complete(self, result: dict):
        self.is_training = False
        self.btn_start_retrain.config(state=tk.NORMAL)
        self.progress_bar["value"] = 100
        self.lbl_progress_status.config(
            text="학습 완료 · 새 모델 활성화", foreground="#2e7d32"
        )
        saved_path = result["saved_path"]
        if result["test_acc"] is None:
            evaluation = "확인된 테스트 레이블 부족으로 평가 생략"
        else:
            evaluation = (
                f"확인된 테스트 {result['n_test']}창  |  "
                f"완전일치 Accuracy {result['test_acc']:.4f}  |  Macro-F1 {result['test_macro_f1']:.4f}"
            )
        if result.get("refit_all"):
            evaluation = "전체 자료 재학습 전 시간순 평가 · " + evaluation
        self._log(
            f"{result['model_mode']} 학습 완료 · 자동 레이블 {result['n_auto_train']}창 포함\n"
            f"반감기 {result['half_life_days']:g}일 · 오래된 기록 제외 {result['n_excluded_old']}창\n"
            f"{evaluation}\n{saved_path}"
        )
        if self.predictor.load_model(saved_path):
            self.model_info_lbl.config(
                text=f"현재 활성 모델: {self.predictor.model_name}  |  {self.predictor.device}"
            )
            self._load_recent_predictions()
        else:
            self._on_retraining_error("저장한 모델을 다시 불러오지 못했습니다.")

    def _on_retraining_error(self, err_msg: str):
        self.is_training = False
        self.btn_start_retrain.config(state=tk.NORMAL)
        self.lbl_progress_status.config(
            text="재학습 중 오류 발생", foreground="#d32f2f"
        )
        self._log(f"\n[ERROR] 재학습 실패: {err_msg}\n")
        messagebox.showerror(
            "재학습 실패", f"재학습 도중 오류가 발생했습니다:\n{err_msg}"
        )

    def _log(self, text: str):
        self.txt_log.insert(tk.END, text)
        self.txt_log.see(tk.END)

    def _start_activity_collection(self):
        """GUI와 독립된 백그라운드 스레드에서 활동 수집을 시작한다."""
        try:
            ok = self.collector.start()
        except Exception as exc:
            messagebox.showerror("수집 시작 실패", str(exc), parent=self)
            return
        if ok:
            self.collection_start_button.config(state=tk.DISABLED)
            self.collection_stop_button.config(state=tk.NORMAL)
            self.collector_info_lbl.config(
                text=f"활동 수집 및 자동 레이블링 중  |  {self.collector.csv_path}"
            )
        else:
            self.collector_info_lbl.config(
                text=f"활동 수집: {self.collector.status_message}"
            )

    def _stop_activity_collection(self):
        try:
            self.collector.stop()
        except Exception as exc:
            messagebox.showerror("수집 중지 실패", str(exc), parent=self)
            return
        self.collection_start_button.config(state=tk.NORMAL)
        self.collection_stop_button.config(state=tk.DISABLED)
        self.collector_info_lbl.config(
            text=f"실제 수집 데이터 · 중지됨 | {self.collector.csv_path}"
        )
        record_predictions(
            self.predictor, self.collector.csv_path, include_incomplete=True
        )
        self._load_recent_predictions()

    def _on_close(self):
        """GUI 종료 시 수집 스레드를 안전하게 종료한다."""
        try:
            self.collector.stop()
            record_predictions(self.predictor, self.collector.csv_path)
        except Exception as exc:
            print(f"활동 수집 종료 오류: {exc}")
        self.destroy()


class ModeSelectionApp(tk.Tk):
    """활동 수집을 시작하기 전에 사용할 모드를 선택한다."""

    def __init__(self):
        super().__init__()
        self.selected_mode = None
        self.title("ReTask — 모드 선택")
        self.geometry("560x340")
        self.resizable(False, False)

        frame = ttk.Frame(self, padding=28)
        frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frame, text="ReTask", font=("Malgun Gothic", 20, "bold")).pack(
            anchor=tk.W
        )
        ttk.Label(
            frame, text="사용할 모드를 선택하세요.", font=("Malgun Gothic", 11)
        ).pack(anchor=tk.W, pady=(4, 20))

        user_button = ttk.Button(
            frame, text="사용자 모드", command=lambda: self._select_mode("user")
        )
        user_button.pack(fill=tk.X, ipady=6)
        ttk.Label(
            frame, text="개인 활동 수집 · AI 작업 예측과 레이블 수정 · 맞춤 AI 재학습"
        ).pack(anchor=tk.W, pady=(4, 16))
        ttk.Button(
            frame, text="수집 모드", command=lambda: self._select_mode("collect")
        ).pack(fill=tk.X, ipady=6)
        ttk.Label(
            frame, text="참가자 ID별 활동 수집 · AI 예측 확인과 레이블 수정"
        ).pack(anchor=tk.W, pady=(4, 16))
        ttk.Label(
            frame, text="두 모드 모두 ‘수집 시작’을 눌러야 기록을 시작합니다."
        ).pack(anchor=tk.W)
        user_button.focus_set()

    def _select_mode(self, mode):
        self.selected_mode = mode
        self.destroy()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ReTask 사용자용 / 수집용 앱")
    parser.add_argument(
        "--collect", action="store_true", help="참가자 ID를 입력하는 수집용 모드"
    )
    args = parser.parse_args()
    if args.collect:
        mode = "collect"
    else:
        selector = ModeSelectionApp()
        selector.mainloop()
        mode = selector.selected_mode

    # 선택 창을 닫으면 종료하고, 선택했다면 해당 모드의 창 하나만 연다.
    if mode is None:
        return
    if mode == "collect":
        from collect_gui import CollectionApp

        app = CollectionApp()
    else:
        app = ReTaskApp()
    app.mainloop()


if __name__ == "__main__":
    main()
