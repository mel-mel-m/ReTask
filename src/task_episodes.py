"""참가자·레이블별 작업 구간과 과거 이력 기반 학습 샘플을 구성한다.

레이블은 학습 샘플과 분석용 구간 경계에만 사용한다. 실제 예측 입력은
model_inputs로 구성하며 정답 레이블을 포함하지 않는다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_pipeline import history_features
from src.labels import parse_labels, dump_labels


@dataclass(frozen=True)
class TaskEpisode:
    participant: str
    label: str
    rows: tuple[int, ...]


def extract_task_episodes(
    windows, window_minutes=5, allowed_rows=None, confirmed_only=False
):
    """같은 레이블이 이어지는 최대 구간을 찾고 참가자 변경·공백·제외 행에서 끊는다.

    다른 레이블의 시작과 종료는 해당 레이블의 구간을 끊지 않는다.
    반환하는 행 번호는 원본 활동 창의 위치 인덱스다.
    """
    if windows.empty:
        return []
    allowed = np.ones(len(windows), dtype=bool)
    if allowed_rows is not None:
        allowed[:] = False
        allowed[np.asarray(allowed_rows, dtype=int)] = True
    if confirmed_only and "confirmed" in windows:
        allowed &= windows.confirmed.to_numpy(dtype=bool)
    people = (
        windows.participant_id.astype(str).to_numpy()
        if "participant_id" in windows
        else np.repeat("local", len(windows))
    )
    times = pd.to_datetime(windows.window_start).to_numpy()
    order = sorted(range(len(windows)), key=lambda i: (people[i], times[i]))
    step = np.timedelta64(window_minutes, "m")
    episodes, active = [], {}
    previous = None

    def flush(labels):
        for label in list(labels):
            rows = active.pop(label)
            episodes.append(TaskEpisode(people[rows[0]], label, tuple(rows)))

    for row in order:
        if (
            previous is not None
            and people[row] == people[previous]
            and times[row] == times[previous]
        ):
            raise ValueError("참가자·시각이 중복된 창은 먼저 하나로 집계하세요.")
        adjacent = (
            previous is not None
            and people[row] == people[previous]
            and times[row] - times[previous] == step
        )
        if not adjacent or not allowed[row]:
            flush(active)
        labels = (
            set(parse_labels(windows.iloc[row].task_label)) if allowed[row] else set()
        )
        flush(set(active) - labels)
        for label in sorted(labels):
            active.setdefault(label, []).append(row)
        previous = row
    flush(active)
    return episodes


def episode_table(windows, episodes, window_minutes=5):
    columns = [
        "episode_id",
        "participant_id",
        "label",
        "start",
        "end",
        "n_windows",
        "minutes",
    ]
    return pd.DataFrame(
        [
            {
                "episode_id": i,
                "participant_id": e.participant,
                "label": e.label,
                "start": windows.iloc[e.rows[0]].window_start,
                "end": windows.iloc[e.rows[-1]].window_start
                + pd.Timedelta(minutes=window_minutes),
                "n_windows": len(e.rows),
                "minutes": len(e.rows) * window_minutes,
            }
            for i, e in enumerate(episodes)
        ],
        columns=columns,
    )


def episode_prefix_samples(
    windows,
    allowed_rows,
    values,
    targets,
    input_type,
    seq_len,
    window_minutes,
    temporal_weights=None,
    confirmed_only=True,
):
    """각 입력은 목표 창에서 끝나며 미래 이벤트나 다른 참가자를 포함하지 않는다.

    목표 창의 전체 다중 레이블 정답을 유지한다. 각 레이블에 같은 기본 비중을
    주고 그 안의 구간과 과거 이력 샘플에 균등 배분한 뒤 최근성 가중치를 곱한다.
    """
    episodes = extract_task_episodes(
        windows, window_minutes, allowed_rows, confirmed_only
    )
    if not episodes:
        return None
    label_counts = {}
    for e in episodes:
        label_counts[e.label] = label_counts.get(e.label, 0) + 1
    histories, valid, rows, weights = [], [], [], []
    for e in episodes:
        for offset, target in enumerate(e.rows):
            local = np.arange(offset - seq_len + 1, offset + 1)
            histories.append(np.asarray(e.rows)[np.maximum(local, 0)])
            valid.append(local >= 0)
            rows.append(target)
            recent = 1.0 if temporal_weights is None else temporal_weights[target]
            weights.append(recent / (label_counts[e.label] * len(e.rows)))
    rows = np.asarray(rows, dtype=int)
    return {
        "x": history_features(
            values, np.asarray(histories), np.asarray(valid), input_type
        ),
        "y": targets[rows],
        "weights": np.asarray(weights, dtype=np.float64),
        "target_rows": rows,
        "episodes": episodes,
    }


def training_examples(
    windows,
    rows,
    values,
    stream_inputs,
    targets,
    weights,
    input_type,
    seq_len,
    window_minutes,
    policy="hybrid",
    episode_fraction=0.5,
    source_multipliers=None,
):
    """학습 목적 간 비중을 맞춘 뒤 출처 가중치를 적용해 출처 차이를 유지한다."""
    if policy not in ("stream", "episode", "hybrid"):
        raise ValueError(f"지원하지 않는 학습 정책: {policy}")
    if not 0 < episode_fraction < 1:
        raise ValueError("구간 학습 비중은 0과 1 사이여야 합니다.")
    stream = (stream_inputs[rows], targets[rows], np.asarray(weights)[rows])
    source = (
        np.ones(len(windows))
        if source_multipliers is None
        else np.asarray(source_multipliers)
    )
    episode = (
        episode_prefix_samples(
            windows, rows, values, targets, input_type, seq_len, window_minutes, weights
        )
        if policy != "stream"
        else None
    )
    if policy == "episode" and episode is None:
        raise ValueError("구간 학습에는 확인된 레이블이 있는 연속 구간이 필요합니다.")
    if policy == "stream" or episode is None:
        return (
            stream[0],
            stream[1],
            stream[2] * source[rows],
            {
                "policy": policy,
                "effective_policy": "stream",
                "n_episodes": 0,
                "n_episode_prefixes": 0,
                "n_stream_samples": len(rows),
            },
        )
    episode_data = (episode["x"], episode["y"], episode["weights"])
    info = {
        "policy": policy,
        "effective_policy": policy,
        "n_episodes": len(episode["episodes"]),
        "n_episode_prefixes": len(episode["x"]),
        "n_stream_samples": 0,
    }
    if policy == "episode":
        return (
            episode_data[0],
            episode_data[1],
            episode_data[2] * source[episode["target_rows"]],
            info,
        )
    info["n_stream_samples"] = len(rows)
    # 샘플 수 대신 가중치 합으로 두 학습 목적의 비중을 조절한다.
    # 레이블 중첩으로 같은 목표에 샘플이 여러 개 생겨도 두 목적의 비중은 절반씩 유지한다.
    mix = np.concatenate(
        [
            episode_data[2] / episode_data[2].sum() * episode_fraction,
            stream[2] / stream[2].sum() * (1 - episode_fraction),
        ]
    )
    mix *= np.concatenate([source[episode["target_rows"]], source[rows]])
    return (
        np.concatenate([episode_data[0], stream[0]]),
        np.concatenate([episode_data[1], stream[1]]),
        mix,
        info,
    )


def episode_detection_metrics(
    windows, rows, actual, predicted, class_names, window_minutes=5, iou_threshold=0.5
):
    """정답 경계를 쓰지 않은 예측에서 구간을 일대일 탐욕 방식으로 대응시킨다.

    평가하는 확인된 행으로 경계를 제한하고 관측된 5분 창으로 IoU를 계산한다.
    따라서 실제 이벤트 발생 시각 단위의 정확한 경계 지표는 아니다.
    """
    frames = []
    for matrix in (actual, predicted):
        frame = windows.copy()
        frame["task_label"] = ""
        frame.iloc[np.asarray(rows), frame.columns.get_loc("task_label")] = [
            dump_labels(
                [label for label, present in zip(class_names, flags) if present]
            )
            for flags in matrix
        ]
        frames.append(extract_task_episodes(frame, window_minutes, rows))
    truth, guesses = frames
    pairs = []
    for i, a in enumerate(truth):
        a_rows = set(a.rows)
        for j, b in enumerate(guesses):
            if a.label != b.label or a.participant != b.participant:
                continue
            b_rows = set(b.rows)
            iou = len(a_rows & b_rows) / len(a_rows | b_rows)
            if iou >= iou_threshold:
                pairs.append((iou, i, j))
    used_true, used_pred = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_true and j not in used_pred:
            used_true.add(i)
            used_pred.add(j)
    tp = len(used_true)
    precision = tp / len(guesses) if guesses else 0.0
    recall = tp / len(truth) if truth else 0.0
    return {
        "episode_precision": precision,
        "episode_recall": recall,
        "episode_f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "true_episodes": len(truth),
        "predicted_episodes": len(guesses),
        "matched_episodes": tp,
    }
