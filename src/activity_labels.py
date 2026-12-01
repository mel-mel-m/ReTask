"""모델의 자동 레이블과 사용자 교정을 파일에 보존한다."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from src.data_pipeline import (
    MIN_DURATION_SEC,
    apply_feedback_to_windows,
    build_windows,
    load_activity_log,
    load_feedback,
    normalize_task_label_value,
)

PREDICTION_COLUMNS = [
    "window_start",
    "window_minutes",
    "task_label",
    "confidence",
    "model",
    "task_scores",
]


def read_predictions(path):
    if not path.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    frame = pd.read_csv(path, parse_dates=["window_start"], dtype={"task_label": str})
    frame["task_label"] = frame["task_label"].map(normalize_task_label_value)
    return frame.reindex(columns=PREDICTION_COLUMNS)


def record_predictions(
    predictor, activity_path, now=None, *, include_incomplete=False, participant_id=None
):
    """완료된 미분류 활동 창마다 첫 예측만 저장해 학습 정답의 기준을 유지한다."""
    if predictor.model is None or not activity_path.exists():
        return 0
    minutes = predictor.window_minutes
    events = load_activity_log(activity_path)
    if participant_id is not None:
        # 수집 모드의 AI 제안은 화면에만 표시한다. 확인한 활동 유형은 공통 CSV에 쓴다.
        return 0
    if events.empty:
        return 0
    if "participant_id" in events and events["participant_id"].nunique() > 1:
        raise ValueError("자동 레이블 저장에는 한 사용자의 활동 파일을 지정하세요.")
    if not events["duration_sec"].ge(MIN_DURATION_SEC).any():
        return 0
    windows = build_windows(events, minutes).windows
    path = activity_path.with_name("predicted_labels.csv")
    prior = read_predictions(path)
    saved = prior.loc[prior["window_minutes"].eq(minutes), "window_start"]
    cutoff = (pd.Timestamp.now() if now is None else pd.Timestamp(now)).floor(
        f"{minutes}min"
    )
    if include_incomplete:
        cutoff += pd.Timedelta(minutes=minutes)
    eligible = (
        windows["window_start"].lt(cutoff)
        & windows["task_label"].eq("")
        & ~windows["window_start"].isin(saved)
    )
    feedback_path = activity_path.with_name("feedback.csv")
    if feedback_path.exists():
        corrected = apply_feedback_to_windows(
            windows, load_feedback(feedback_path), minutes
        )
        eligible &= corrected["task_label"].eq("")
    if not eligible.any():
        return 0

    # 모델을 나중에 교체해도 이미 저장한 예측은 바꾸지 않는다.
    labels, confidence = predictor.predict_windows(
        windows.loc[windows["window_start"].lt(cutoff)]
    )
    new = windows.loc[eligible, ["window_start"]].copy()
    new["window_minutes"] = minutes
    new["task_label"] = pd.Series(labels).loc[new.index]
    new["confidence"] = pd.Series(confidence).loc[new.index]
    new["model"] = predictor.model_name
    probabilities = predictor.predict_probabilities(
        windows.loc[windows["window_start"].lt(cutoff)]
    )
    new["task_scores"] = [
        json.dumps(dict(zip(predictor.class_names, map(float, probabilities[index]))))
        for index in new.index
    ]
    combined = pd.concat([prior, new[PREDICTION_COLUMNS]], ignore_index=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".csv", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        combined.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(new)


def label_activity(windows, activity_path, minutes):
    """원본 정답과 사용자 교정을 자동 레이블보다 우선 적용한다."""
    feedback_path = activity_path.with_name("feedback.csv")
    if feedback_path.exists():
        windows = apply_feedback_to_windows(
            windows, load_feedback(feedback_path), minutes
        )
    else:
        windows = windows.copy()
    windows["confirmed"] = windows["task_label"].ne("")
    predictions = read_predictions(activity_path.with_name("predicted_labels.csv"))
    matching = predictions.loc[predictions["window_minutes"].eq(minutes)]
    labels = matching.drop_duplicates("window_start", keep="last").set_index(
        "window_start"
    )["task_label"]
    automatic = windows["window_start"].map(labels).fillna("")
    windows["task_label"] = windows["task_label"].where(windows["confirmed"], automatic)
    return windows
