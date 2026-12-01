"""참가자 ID를 지정해 연구용 활동을 수집하는 화면."""

import tkinter as tk
from tkinter import messagebox, ttk

from src.activity_collector import PersonalActivityCollector, participant_activity_path
from src.data_pipeline import build_windows, load_activity_log
from src.activity_store import ActivityStore
from src.activity_collector import get_csv_lock
from src.inference import TaskPredictor
from src.label_suggestions import suggest_labels
from src.labels import display_labels, parse_labels


class CollectionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ReTask — 수집용 모드")
        self.geometry("1100x740")
        self.collector = None
        self.activity_path = None
        self.predictor = TaskPredictor()
        self.rows = {}
        self.known_labels = set(self.predictor.class_names)
        self._editing_key = None
        self.suggested_labels = []
        self.participant = tk.StringVar()
        self.status = tk.StringVar(value="참가자 ID를 입력한 뒤 수집 시작을 누르세요.")
        self.destination = tk.StringVar()
        frame = ttk.Frame(self, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frame, text="수집용 모드", font=("Malgun Gothic", 16, "bold")).pack(
            anchor=tk.W
        )
        ttk.Label(
            frame, text="참가자 ID (예: student_01) · 영문, 숫자, 밑줄, 하이픈 1~64자"
        ).pack(anchor=tk.W, pady=(12, 4))
        self.entry = ttk.Entry(frame, textvariable=self.participant)
        self.entry.pack(fill=tk.X)
        self.participant.trace_add("write", self._update_destination)
        ttk.Label(frame, textvariable=self.destination, wraplength=670).pack(
            anchor=tk.W, pady=8
        )
        ttk.Label(
            frame, text="현재 활동 유형 (예: coding, research · 비우면 나중에 확인)"
        ).pack(anchor=tk.W)
        self.activity_type = tk.StringVar()
        self.activity_type_entry = ttk.Entry(frame, textvariable=self.activity_type)
        self.activity_type_entry.pack(fill=tk.X, pady=(4, 8))
        buttons = ttk.Frame(frame)
        buttons.pack(anchor=tk.W)
        self.start_button = ttk.Button(buttons, text="수집 시작", command=self._start)
        self.start_button.pack(side=tk.LEFT)
        self.stop_button = ttk.Button(
            buttons, text="수집 중지", command=self._stop, state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.LEFT, padx=8)
        ttk.Label(frame, textvariable=self.status, wraplength=670).pack(
            anchor=tk.W, pady=12
        )
        review = ttk.LabelFrame(frame, text="AI 예측 확인 · 레이블 수정", padding=10)
        review.pack(fill=tk.BOTH, expand=True)
        ttk.Label(
            review,
            text="AI는 활동 유형을 제안하며, 확인 / 수정 저장하면 activity_log.csv에 기록됩니다. 행을 선택하고 맞으면 그대로 확인하거나, 틀린 레이블을 수정하세요.",
        ).pack(anchor=tk.W)
        toolbar = ttk.Frame(review)
        toolbar.pack(fill=tk.X, pady=6)
        ttk.Button(toolbar, text="예측 새로고침", command=self._refresh_review).pack(
            side=tk.LEFT
        )
        ttk.Button(
            toolbar, text="레이블 포함 데이터 내보내기", command=self._export_labels
        ).pack(side=tk.LEFT, padx=8)
        self.review_status = tk.StringVar(
            value="참가자 ID를 입력하면 기존 기록도 검토할 수 있습니다."
        )
        ttk.Label(review, textvariable=self.review_status, wraplength=1000).pack(
            anchor=tk.W
        )
        table = ttk.Frame(review)
        table.pack(fill=tk.BOTH, expand=True, pady=6)
        columns = ("time", "apps", "prediction", "confidence", "label", "status")
        self.tree = ttk.Treeview(table, columns=columns, show="headings", height=10)
        for name, title, width in zip(
            columns,
            (
                "활동 창 시작",
                "주요 프로그램 / 웹사이트",
                "AI 예측",
                "레이블별 신뢰도",
                "학습 레이블",
                "확인 상태",
            ),
            (145, 240, 150, 160, 150, 100),
        ):
            self.tree.heading(name, text=title)
            self.tree.column(name, width=width)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(table, orient=tk.VERTICAL, command=self.tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self._select_window)
        self.selected_status = tk.StringVar(value="활동 창을 선택하세요.")
        ttk.Label(review, textvariable=self.selected_status).pack(anchor=tk.W)
        edit = ttk.Frame(review)
        edit.pack(fill=tk.X, pady=6)
        ttk.Label(edit, text="활동 유형 (쉼표 구분)").pack(side=tk.LEFT)
        self.label_entry = ttk.Entry(edit, width=48)
        self.label_entry.pack(side=tk.LEFT, padx=8)
        self.label_entry.bind("<KeyRelease>", self._update_suggestions)
        ttk.Button(edit, text="확인 / 수정 저장", command=self._save_labels).pack(
            side=tk.LEFT
        )
        self.suggestions = tk.Listbox(review, height=3, exportselection=False)
        self.suggestions.pack(fill=tk.X)
        self.suggestions.bind("<<ListboxSelect>>", self._choose_suggestion)
        self.entry.focus_set()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(30_000, self._poll)

    def _update_destination(self, *_):
        try:
            path = participant_activity_path(self.participant.get())
            self.destination.set(f"실제 수집 데이터 (collected) · 저장 위치: {path}")
        except ValueError:
            path = None
            self.destination.set("유효한 참가자 ID를 입력하세요.")
        self.activity_path = path
        self._clear_review()
        if path is not None:
            self._refresh_review()

    def _clear_review(self):
        self._editing_key = None
        self.tree.delete(*self.tree.get_children())
        self.rows = {}
        self.known_labels = set(self.predictor.class_names)
        self.label_entry.delete(0, tk.END)
        self.suggestions.delete(0, tk.END)
        self.selected_status.set("활동 창을 선택하세요.")
        self.review_status.set("활동 기록이 없습니다.")

    def _poll(self):
        try:
            if self.collector is not None:
                self._refresh_review()
        finally:
            self.after(30_000, self._poll)

    def _refresh_review(self, *, include_incomplete=False):
        path = self.activity_path
        if path is None or not path.is_file():
            return
        try:
            self.predictor.reload_if_changed()
            rows = self.predictor.predict_recent_windows(
                n_windows=200,
                activity_csv_path=path,
                participant_id=self.participant.get().strip(),
            )
            selected = self.tree.selection()
            selected = selected[0] if selected else None
            self.rows = {row["window_start"]: row for row in rows}
            self.known_labels = set(self.predictor.class_names)
            for row in rows:
                self.known_labels.update(parse_labels(row["current_task"]))
            self.tree.delete(*self.tree.get_children())
            for key, row in self.rows.items():
                state = (
                    "자동 예측"
                    if row["automatic"]
                    else ("확인됨" if row["is_match"] is not None else "미지정")
                )
                confidence = ", ".join(
                    f"{label} {score:.1f}%"
                    for label, score in row["task_confidences"].items()
                )
                self.tree.insert(
                    "",
                    tk.END,
                    iid=key,
                    values=(
                        key,
                        row["top_apps"],
                        row["predicted_task"],
                        confidence,
                        row["current_task"],
                        state,
                    ),
                )
            # 주기적으로 목록을 갱신해도 아직 저장하지 않은 입력은 유지한다.
            if selected in self.rows:
                self.tree.selection_set(selected)
            elif selected:
                self.label_entry.delete(0, tk.END)
                self.selected_status.set("활동 창을 선택하세요.")
            self.review_status.set(
                "최근 최대 200개 활동 창 · 자동 예측은 미확인 레이블입니다. 확인 / 수정 저장을 누르면 정답으로 저장됩니다."
                if self.predictor.model is not None
                else "예측 모델을 불러오지 못했습니다. 일반 앱이나 노트북에서 모델을 학습한 뒤 새로고침하세요. 레이블 직접 입력은 가능합니다."
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self.review_status.set(f"예측 / 레이블 읽기 실패: {exc}")

    def _select_window(self, event=None):
        selection = self.tree.selection()
        if not selection or selection[0] not in self.rows:
            return
        row = self.rows[selection[0]]
        # 행 갱신으로 선택 이벤트가 다시 발생해도 사용자가 입력한 내용을 덮어쓰지 않는다.
        key = (str(self.activity_path), selection[0])
        if getattr(self, "_editing_key", None) == key:
            return
        self._editing_key = key
        self.selected_status.set(
            f"선택: {selection[0]} · AI 예측: {row['predicted_task']}"
        )
        value = (
            row["current_task"]
            if row["current_task"] != "미지정"
            else row["predicted_task"]
        )
        self.label_entry.delete(0, tk.END)
        self.label_entry.insert(0, display_labels(value))
        self._update_suggestions()

    def _update_suggestions(self, event=None):
        query = self.label_entry.get().split(",")[-1].strip()
        self.suggested_labels = suggest_labels(query, self.known_labels)
        self.suggestions.delete(0, tk.END)
        for label in self.suggested_labels:
            self.suggestions.insert(
                tk.END, label + ("" if label in self.known_labels else "  (새 레이블)")
            )

    def _choose_suggestion(self, event=None):
        selection = self.suggestions.curselection()
        if not selection:
            return
        text = self.label_entry.get()
        prefix = text.rsplit(",", 1)[0] + ", " if "," in text else ""
        value = display_labels(prefix + self.suggested_labels[selection[0]]) + ", "
        self.label_entry.delete(0, tk.END)
        self.label_entry.insert(0, value)

    def _save_labels(self):
        selection = self.tree.selection()
        if not selection or selection[0] not in self.rows or self.activity_path is None:
            self.review_status.set("먼저 활동 창을 선택하세요.")
            return
        try:
            row = self.rows[selection[0]]
            if not parse_labels(self.label_entry.get()):
                self.review_status.set("활동 유형을 하나 이상 입력하세요.")
                return
            with get_csv_lock(), ActivityStore(self.activity_path) as store:
                with store.transaction():
                    store.set_window_label(
                        self.participant.get().strip(),
                        selection[0],
                        self.predictor.window_minutes,
                        self.label_entry.get(),
                    )
                store.export()
            self._refresh_review()
            self.review_status.set(
                "활동 유형을 activity_log.csv에 저장했습니다. 다음 수집·학습에서도 유지됩니다."
            )
        except (OSError, ValueError) as exc:
            self.review_status.set(f"레이블 저장 실패: {exc}")

    def _export_labels(self):
        if self.activity_path is None or not self.activity_path.is_file():
            self.review_status.set("내보낼 활동 기록이 없습니다.")
            return
        try:
            self._refresh_review()
            events = load_activity_log(self.activity_path)
            events = events.loc[
                events.participant_id.str.casefold().eq(
                    self.participant.get().strip().casefold()
                )
                & events.data_origin.eq("collected")
            ]
            windows = build_windows(events, self.predictor.window_minutes).windows
            windows["confirmed"] = windows.task_label.ne("")
            path = self.activity_path.with_name(
                f"labeled_windows_{self.participant.get().strip()}.csv"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            windows.to_csv(path, index=False, encoding="utf-8-sig")
            self.review_status.set(
                f"레이블 포함 활동 창 저장: {path} (confirmed=True는 확인된 정답)"
            )
        except (OSError, ValueError) as exc:
            self.review_status.set(f"내보내기 실패: {exc}")

    def _start(self):
        try:
            collector = PersonalActivityCollector(participant_id=self.participant.get())
            collector.activity_type = self.activity_type.get()
            if not collector.start():
                self.status.set(collector.status_message)
                return
        except Exception as exc:
            messagebox.showerror("수집 시작 실패", str(exc), parent=self)
            return
        self.collector = collector
        self.activity_path = collector.csv_path
        self.entry.configure(state=tk.DISABLED)
        self.activity_type_entry.configure(state=tk.DISABLED)
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.status.set(
            f"참가자 {collector.participant_id}의 프로그램·웹 활동을 수집 중입니다."
        )
        self._refresh_review()

    def _stop(self):
        if self.collector is None:
            return
        try:
            self.collector.stop()
        except Exception as exc:
            messagebox.showerror("수집 중지 실패", str(exc), parent=self)
            return
        self.collector = None
        self.entry.configure(state=tk.NORMAL)
        self.activity_type_entry.configure(state=tk.NORMAL)
        self.start_button.configure(state=tk.NORMAL)
        self.stop_button.configure(state=tk.DISABLED)
        self.status.set(
            "수집을 중지하고 저장했습니다. ID를 바꾸면 다른 참가자를 수집할 수 있습니다."
        )
        self._refresh_review(include_incomplete=True)

    def _close(self):
        self._stop()
        if self.collector is None:
            self.destroy()


def main():
    CollectionApp().mainloop()


if __name__ == "__main__":
    main()
