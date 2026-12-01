"""모델 체크포인트를 불러와 관측된 활동 창의 작업을 예측한다."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pickle import UnpicklingError

from src.activity_labels import label_activity, read_predictions
from src.data_pipeline import (
    build_windows,
    load_activity_log,
    model_inputs,
    personal_activity_path,
    project_root,
    validate_usage_features,
)
from src.models import MODEL_REGISTRY, create_model
from src.labels import dump_labels, parse_labels, display_labels
from src.multilabel import select_labels


def restore_model(checkpoint, extra_features=0):
    validate_usage_features(checkpoint["feature_cols"])
    name = checkpoint.get("model_name", checkpoint.get("model_type"))
    if name not in MODEL_REGISTRY:
        keys = checkpoint["state_dict"]
        name = (
            "TCN"
            if any(k.startswith("tcn.") for k in keys)
            else ("GRU" if any(k.startswith("gru.") for k in keys) else "MLP")
        )
    defaults = MODEL_REGISTRY[name]["default_params"]
    params = {
        key: checkpoint[key] for key in defaults if checkpoint.get(key) is not None
    }
    params.update(checkpoint.get("model_params", {}))
    old_width = len(checkpoint["feature_cols"])
    new_width = old_width + extra_features
    if (
        extra_features
        and name == "TCN"
        and "tcn.0.downsample.weight" in checkpoint["state_dict"]
    ):
        params["project_input"] = True
    model = create_model(name, new_width, len(checkpoint["class_names"]), **params)
    state = checkpoint["state_dict"].copy()
    if extra_features:
        for key, target in model.state_dict().items():
            source = state.get(key)
            if source is None:
                # 기존 항등 잔차 연결은 새 너비에 맞는 명시적 항등 투영으로 확장한다.
                projection = torch.zeros_like(target)
                if target.ndim == 3:
                    projection[:, :, 0] = torch.eye(target.shape[0], target.shape[1])
                state[key] = projection
                continue
            if target.shape == source.shape:
                continue
            expanded = torch.zeros_like(target)
            if name == "POOLED_MLP":
                expanded.reshape(target.shape[0], -1, new_width)[:, :, :old_width] = (
                    source.reshape(source.shape[0], -1, old_width)
                )
            else:
                expanded[:, :old_width] = source
            state[key] = expanded
    model.load_state_dict(state)
    return name, model


def checkpoint_inputs(windows, checkpoint):
    return model_inputs(
        windows,
        checkpoint["feature_cols"],
        checkpoint["input_type"],
        checkpoint.get("seq_len") or 12,
        checkpoint["window_minutes"],
        checkpoint.get("feature_mean"),
        checkpoint.get("feature_scale"),
    )


class TaskPredictor:
    def __init__(
        self, checkpoint_path: Path | str | None = None, device: str | None = None
    ):
        self.root = project_root()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = None
        self.meta = {}
        self.class_names = []
        self.model_name = "Unknown"
        self.window_minutes = 5
        self._follow_app_model = checkpoint_path is None
        self._loaded_signature = None
        model_dir = self.root / "models"
        candidates = [
            model_dir / filename
            for filename in (
                "active_task_model.pt",
                "best_task_model.pt",
            )
        ]
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path
            else next((path for path in candidates if path.exists()), candidates[1])
        )
        if self.checkpoint_path.exists():
            self.load_model(self.checkpoint_path)

    def load_model(self, checkpoint_path: Path | str) -> bool:
        path = Path(checkpoint_path)
        try:
            stat = path.stat()
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            name, model = restore_model(checkpoint)
            model.to(self.device).eval()
        except (OSError, RuntimeError, KeyError, ValueError, UnpicklingError) as exc:
            print(f"모델 로드 실패: {exc}")
            return False

        self.model_name = name
        self.model = model
        self.meta = checkpoint
        self.meta.setdefault("input_type", MODEL_REGISTRY[name]["input_type"])
        self.meta.setdefault("window_minutes", 5)
        self.class_names = checkpoint["class_names"]
        self.window_minutes = self.meta["window_minutes"]
        self.checkpoint_path = path
        self._loaded_signature = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        return True

    def reload_if_changed(self) -> bool:
        """재시작 없이 노트북이나 앱에서 파일 교체가 완료된 모델을 다시 읽는다."""
        candidates = (
            [
                self.root / "models" / name
                for name in ("active_task_model.pt", "best_task_model.pt")
            ]
            if self._follow_app_model
            else [self.checkpoint_path]
        )
        path = next(
            (candidate for candidate in candidates if candidate.is_file()), None
        )
        if path is None:
            return False
        stat = path.stat()
        signature = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        return self.load_model(path) if signature != self._loaded_signature else False

    @torch.inference_mode()
    def predict_probabilities(self, windows):
        if self.model is None or windows.empty:
            return np.empty((0, len(self.class_names)), dtype=np.float32)
        x = checkpoint_inputs(windows, self.meta)
        scores = []
        for batch in np.array_split(x, max(1, (len(x) + 255) // 256)):
            logits = self.model(torch.from_numpy(batch).to(self.device))
            probabilities = (
                logits.sigmoid()
                if self.meta.get("task_type") == "multilabel"
                else logits.softmax(dim=1)
            )
            scores.append(probabilities.cpu().numpy())
        return np.concatenate(scores)

    def predict_windows(self, windows):
        scores = self.predict_probabilities(windows)
        if not len(scores):
            return [], []
        if self.meta.get("task_type") == "multilabel":
            selected = select_labels(scores, self.meta.get("threshold", 0.5))
        else:
            selected = np.eye(len(self.class_names), dtype=bool)[scores.argmax(axis=1)]
        labels = [
            dump_labels([name for name, active in zip(self.class_names, row) if active])
            for row in selected
        ]
        return labels, scores.max(axis=1)

    def predict_recent_windows(
        self,
        n_windows: int = 15,
        activity_csv_path: Path | str | None = None,
        participant_id=None,
    ):
        path = (
            Path(activity_csv_path)
            if activity_csv_path
            else personal_activity_path(self.root)
        )
        if not path.is_file():
            return []
        try:
            events = load_activity_log(path)
            if participant_id is not None:
                events = events.loc[
                    events.participant_id.str.casefold().eq(participant_id.casefold())
                    & events.data_origin.eq("collected")
                ]

            if events.empty:
                return []
            dataset = build_windows(events, window_minutes=self.window_minutes)
        except ValueError as exc:
            print(f"활동 창 생성 실패: {exc}")
            return []

        if participant_id is not None:
            windows = dataset.windows.copy()
            windows["confirmed"] = windows.task_label.ne("")
            saved = read_predictions(
                path.with_name("__unused_collection_predictions.csv")
            )
        else:
            windows = label_activity(dataset.windows, path, self.window_minutes)
            saved = read_predictions(path.with_name("predicted_labels.csv"))
        saved = saved.loc[saved["window_minutes"].eq(self.window_minutes)]
        saved = saved.drop_duplicates("window_start", keep="last").set_index(
            "window_start"
        )

        # 첫 표시 창의 예측에도 필요한 이전 활동 이력을 함께 읽는다.
        history = self.meta.get("seq_len") or 1
        windows = windows.tail(n_windows + history - 1).reset_index(drop=True)
        predictions, scores = self.predict_windows(windows)
        probabilities = self.predict_probabilities(windows)

        results = []
        for idx, row in windows.tail(n_windows).iloc[::-1].iterrows():
            actual = row["task_label"]
            predicted = predictions[idx] if len(predictions) else "-"
            confidence = float(scores[idx]) if len(scores) else 0.0
            task_scores = (
                dict(zip(self.class_names, map(float, probabilities[idx])))
                if len(probabilities)
                else {}
            )
            if row["window_start"] in saved.index:
                prior = saved.loc[row["window_start"]]
                predicted, confidence = prior["task_label"], prior["confidence"]
                if pd.notna(prior.get("task_scores")):
                    task_scores = json.loads(prior["task_scores"])
            top_apps = row[dataset.usage_cols].astype(float).nlargest(3)
            results.append(
                {
                    "window_start": str(row["window_start"]),
                    "current_task": display_labels(actual) or "미지정",
                    "predicted_task": display_labels(predicted)
                    if predicted != "-"
                    else "-",
                    "task_confidences": {
                        name: round(task_scores.get(name, 0) * 100, 1)
                        for name in parse_labels(predicted)
                    },
                    "low_confidence": bool(
                        confidence < self.meta.get("threshold", 0.5)
                    ),
                    "confidence": round(confidence * 100, 1),
                    "is_match": (parse_labels(actual) == parse_labels(predicted))
                    if row["confirmed"] and predicted != "-"
                    else None,
                    "automatic": bool(actual and not row["confirmed"]),
                    "top_apps": ", ".join(
                        f"{key.split('__', 1)[1]} ({int(seconds)}초)"
                        for key, seconds in top_apps.items()
                        if seconds > 0
                    )
                    or "활동 없음",
                }
            )
        return results
