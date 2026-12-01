"""ReTask 데이터 전처리.

예상 원본 CSV (`data/activity_log.csv`):
    timestamp, source, name, duration_sec, task_label

- timestamp: 활동 시각 (YYYY-MM-DD HH:MM:SS)
- source: program | website
- name: 프로그램 이름 또는 웹사이트 유형(도메인/카테고리). 전체 URL은 쓰지 않음
- duration_sec: 해당 활동 지속 시간(초)
- task_label: 그 순간 사용자가 하던 작업

수집 프로그램이 다른 열 이름을 쓰면 COLUMN_ALIASES만 맞추면 된다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from src.labels import parse_labels, normalized_labels, dump_labels


MIN_DURATION_SEC = 1.0


COLUMN_ALIASES = {
    "time": "timestamp",
    "datetime": "timestamp",
    "ts": "timestamp",
    "event_type": "source",
    "type": "source",
    "app": "name",
    "program": "name",
    "domain": "name",
    "site_type": "name",
    "website_type": "name",
    "duration": "duration_sec",
    "usage_sec": "duration_sec",
    "label": "task_label",
    "task": "task_label",
}

# 프로그램 이름 통합 (수집기가 프로세스명을 주는 경우를 대비)
PROGRAM_ALIASES = {
    "chrome.exe": "chrome",
    "google chrome": "chrome",
    "msedge.exe": "edge",
    "microsoft edge": "edge",
    "firefox.exe": "firefox",
    "code.exe": "vscode",
    "code": "vscode",
    "devenv.exe": "visual_studio",
    "winword.exe": "word",
    "excel.exe": "excel",
    "powerpnt.exe": "powerpoint",
    "notepad.exe": "notepad",
    "discord.exe": "discord",
    "kakaotalk.exe": "kakaotalk",
    "slack.exe": "slack",
    "spotify.exe": "spotify",
    "steam.exe": "steam",
    "explorer.exe": "explorer",
}

# 호환되지 않는 기존 체크포인트를 감지하기 위해서만 남겨 둔 과거 특징 이름이다.
TIME_FEATURE_COLS = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "is_weekend"]

UNLABELED_TOKENS = {"", "nan", "none", "null", "nat", "<na>", "미지정", "unspecified"}


def normalize_task_label_value(value) -> str:
    """레이블 집합을 표준 문자열로 바꾼다. 빈 문자열은 정답이 없는 관측이다."""
    return normalized_labels(value)


def is_unlabeled_label(value) -> bool:
    return normalize_task_label_value(value) == ""


@dataclass
class WindowDataset:
    windows: pd.DataFrame
    feature_cols: list[str]
    usage_cols: list[str]
    label_col: str = "task_label"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def personal_activity_path(root: Path) -> Path:
    """실제 수집 기록은 합성 학습 데이터와 별도 파일에 저장한다."""
    return root / "data" / "activity_log.local.csv"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    out = out.rename(
        columns={k: v for k, v in COLUMN_ALIASES.items() if k in out.columns}
    )
    required = {"timestamp", "source", "name", "duration_sec", "task_label"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(
            f"필수 열이 없습니다: {sorted(missing)}. "
            "activity_log.csv는 timestamp, source, name, duration_sec, task_label 형식이어야 합니다."
        )
    return out


def load_activity_log(path: Path) -> pd.DataFrame:
    try:
        from src.activity_collector import get_csv_lock

        csv_lock = get_csv_lock()
    except Exception:
        csv_lock = None

    if csv_lock is not None:
        with csv_lock:
            df = pd.read_csv(path, dtype={"participant_id": str})
    else:
        df = pd.read_csv(path, dtype={"participant_id": str})
    df = normalize_columns(df)
    if "data_origin" not in df:
        # 출처가 없는 기존 파일을 실제 관측 자료로 임의 분류하지 않는다.
        df["data_origin"] = "unknown"
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
    df["source"] = df["source"].astype(str).str.strip().str.lower()
    df["name"] = df["name"].astype(str).str.strip()
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce")
    df["task_label"] = df["task_label"].map(normalize_task_label_value)

    # task_label이 비어 있어도 활동 자체는 유지한다 (개인화 수집 로그).
    df = df.dropna(subset=["timestamp", "name", "duration_sec"])
    df = df[df["duration_sec"] >= 0]
    df = df[df["source"].isin(["program", "website"])]
    order = ["participant_id", "timestamp"] if "participant_id" in df else ["timestamp"]
    if "participant_id" in df:
        if df["participant_id"].isna().any():
            raise ValueError("모든 참가자 행에 participant_id가 필요합니다.")
    df = df.sort_values(order, kind="stable").reset_index(drop=True)
    return df


def unify_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    key = out["name"].str.lower()
    out["name"] = key.map(lambda x: PROGRAM_ALIASES.get(x, x))
    out["feature_key"] = (
        out["source"]
        + "__"
        + out["name"].str.replace(r"[^0-9a-zA-Z가-힣_]+", "_", regex=True)
    )
    return out


def validate_usage_features(feature_cols: Iterable[str]) -> None:
    """모델에는 사용 시간만 넣고 날짜는 집계와 평가용 메타데이터로 유지한다."""
    invalid = [
        name for name in feature_cols if not name.startswith(("program__", "website__"))
    ]
    if invalid:
        raise ValueError(
            f"시각 등 사용 시간 이외의 입력 특징은 허용하지 않습니다: {invalid}. "
            "기존 모델은 새로 학습하고, 개인화용 베이스라인은 비교 실험을 다시 실행하세요."
        )


def build_windows(
    events: pd.DataFrame,
    window_minutes: int = 5,
    min_duration_sec: float = MIN_DURATION_SEC,
) -> WindowDataset:
    """사용 시간만 집계하며 타임스탬프는 창과 활동 이력 구성에만 사용한다."""
    df = unify_names(events)
    df = df.loc[df["duration_sec"].ge(min_duration_sec)].copy()
    if df.empty:
        raise ValueError("전처리 후 남은 이벤트가 없습니다.")
    has_person = "participant_id" in df
    if "data_origin" in df and df["data_origin"].nunique() > 1:
        raise ValueError("서로 다른 출처의 데이터는 별도로 집계하세요 (data_origin).")
    keys = (["participant_id"] if has_person else []) + ["window_start"]
    step = pd.Timedelta(minutes=window_minutes)
    segments = []
    for event in df.to_dict("records"):
        start = event["timestamp"]
        end = start + pd.Timedelta(seconds=event["duration_sec"])
        window = start.floor(f"{window_minutes}min")
        while window < end:
            used = (min(end, window + step) - max(start, window)).total_seconds()
            item = {
                "window_start": window,
                "feature_key": event["feature_key"],
                "duration_sec": used,
                "task_label": normalize_task_label_value(event["task_label"]),
            }
            if has_person:
                item["participant_id"] = event["participant_id"]
            segments.append(item)
            window += step
    frame = pd.DataFrame(segments)
    usage = frame.pivot_table(
        index=keys,
        columns="feature_key",
        values="duration_sec",
        aggfunc="sum",
        fill_value=0,
    ).sort_index()
    labels = frame.groupby(keys)["task_label"].agg(
        lambda values: normalized_labels(
            [label for value in values for label in parse_labels(value)]
        )
    )
    windows = usage.join(labels).reset_index()
    if "data_origin" in df:
        windows["data_origin"] = df["data_origin"].iloc[0]
    usage_cols = usage.columns.tolist()
    return WindowDataset(
        windows=windows, feature_cols=usage_cols.copy(), usage_cols=usage_cols
    )


def time_split_indices(
    n: int, train_ratio: float = 0.7, val_ratio: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    idx = np.arange(n)
    train = idx[:n_train]
    val = idx[n_train : n_train + n_val]
    test = idx[n_train + n_val :]
    if len(test) == 0 or len(val) == 0 or len(train) == 0:
        raise ValueError(
            f"데이터가 너무 적습니다 (n={n}). 창 구간을 줄이거나 수집량을 늘리세요."
        )
    return train, val, test


def fit_transform_features(
    windows: pd.DataFrame,
    feature_cols: Iterable[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(
        windows.loc[train_idx, feature_cols].to_numpy(dtype=np.float32)
    )
    x_val = scaler.transform(
        windows.loc[val_idx, feature_cols].to_numpy(dtype=np.float32)
    )
    x_test = scaler.transform(
        windows.loc[test_idx, feature_cols].to_numpy(dtype=np.float32)
    )
    return x_train, x_val, x_test, scaler


def encode_labels(
    labels: pd.Series,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, LabelEncoder]:
    encoder = LabelEncoder()
    encoder.fit(labels.iloc[train_idx])
    known = set(encoder.classes_)
    mapped = labels.where(labels.isin(known), other=encoder.classes_[0])
    y = encoder.transform(mapped)
    return y, encoder


def make_sequences(
    x: np.ndarray,
    y: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """연속된 창을 길이 seq_len 시퀀스로 묶고, 마지막 창의 라벨을 예측 대상으로 둔다."""
    if len(x) <= seq_len:
        raise ValueError(f"시퀀스 길이({seq_len})보다 샘플 수({len(x)})가 적습니다.")
    xs, ys = [], []
    for i in range(seq_len, len(x)):
        xs.append(x[i - seq_len : i])
        ys.append(y[i - 1])
    return np.stack(xs).astype(np.float32), np.asarray(ys)


def history_features(values, indices, valid, input_type):
    """지정된 과거 이력을 인코딩하며 날짜나 정답 레이블은 입력에 넣지 않는다."""
    if input_type == "window":
        return values[indices[:, -1]]
    history = values[indices]
    if input_type == "pooled":
        mask = valid[:, :-1]
        past = (history[:, :-1] * mask[:, :, None]).sum(axis=1) / np.maximum(
            mask.sum(axis=1, keepdims=True), 1
        )
        return np.concatenate([history[:, -1], past], axis=1).astype(np.float32)
    if input_type != "sequence":
        raise ValueError(f"지원하지 않는 input_type입니다: {input_type}")
    return history


def model_inputs(
    windows: pd.DataFrame,
    feature_cols: list[str],
    input_type: str,
    seq_len: int,
    window_minutes: int,
    mean=None,
    scale=None,
) -> np.ndarray:
    """각 창의 과거 이력 입력을 만들고 활동 공백이 생기면 이력을 새로 시작한다."""
    validate_usage_features(feature_cols)
    if input_type not in ("window", "sequence", "pooled"):
        raise ValueError(f"지원하지 않는 input_type입니다: {input_type}")
    if seq_len < 1:
        raise ValueError("이력 길이는 1 이상이어야 합니다.")
    x = windows.reindex(columns=feature_cols).fillna(0).to_numpy(dtype=np.float32)
    if mean is not None:
        x = ((x - np.asarray(mean)) / np.asarray(scale)).astype(np.float32)
    if input_type == "window":
        return x
    if not len(x):
        return (
            np.empty((0, 2 * len(feature_cols)), dtype=np.float32)
            if input_type == "pooled"
            else np.empty((0, seq_len, len(feature_cols)), dtype=np.float32)
        )

    gaps = windows["window_start"].diff().ne(pd.Timedelta(minutes=window_minutes))
    if "participant_id" in windows:
        gaps |= windows["participant_id"].ne(windows["participant_id"].shift())
    row = np.arange(len(x))
    starts = np.maximum.accumulate(np.where(gaps.to_numpy(), row, 0))
    offsets = np.arange(1 - seq_len, 1)
    indices = np.maximum(row[:, None] + offsets, starts[:, None])
    valid = row[:, None] + offsets >= starts[:, None]
    return history_features(x, indices, valid, input_type)


def load_feedback(path: Path) -> pd.DataFrame:
    fb = pd.read_csv(path)
    fb.columns = [str(c).strip().lower() for c in fb.columns]
    rename = {
        "predicted": "predicted_task",
        "actual": "actual_task",
        "time": "timestamp",
    }
    fb = fb.rename(columns={k: v for k, v in rename.items() if k in fb.columns})
    if "timestamp" not in fb.columns or "actual_task" not in fb.columns:
        raise ValueError(
            "feedback.csv는 timestamp, predicted_task, actual_task 열이 필요합니다."
        )
    fb["timestamp"] = pd.to_datetime(fb["timestamp"], format="mixed", errors="coerce")
    fb = fb.dropna(subset=["timestamp", "actual_task"])
    return fb


def apply_feedback_to_windows(
    windows: pd.DataFrame, feedback: pd.DataFrame, window_minutes: int
) -> pd.DataFrame:
    """피드백의 실제 작업을 해당 시간 창 라벨에 덮어쓴다."""
    out = windows.copy()
    fb = feedback.copy()
    fb["window_start"] = fb["timestamp"].dt.floor(f"{window_minutes}min")
    mapping = fb.drop_duplicates("window_start", keep="last").set_index("window_start")[
        "actual_task"
    ]
    out = out.set_index("window_start")
    overlap = out.index.intersection(mapping.index)
    out.loc[overlap, "task_label"] = mapping.loc[overlap].map(
        normalize_task_label_value
    )
    out["task_label"] = out["task_label"].map(normalize_task_label_value)
    return out.reset_index()
