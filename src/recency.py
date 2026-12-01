"""각 관측 창의 경과 일수에 따라 학습 가중치를 지수적으로 줄인다."""

import numpy as np
import pandas as pd

DEFAULT_HALF_LIFE_DAYS = 14.0


def recency_weights(
    timestamps, reference_time, half_life_days=DEFAULT_HALF_LIFE_DAYS, max_age_days=None
):
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        raise ValueError("반감기는 0보다 큰 유한한 일수여야 합니다.")
    if max_age_days is not None and (
        not np.isfinite(max_age_days) or max_age_days <= 0
    ):
        raise ValueError("최대 학습 기간은 0보다 큰 유한한 일수여야 합니다.")
    times = pd.Series(pd.to_datetime(timestamps, format="mixed")).reset_index(drop=True)
    reference = pd.Timestamp(reference_time)
    if times.isna().any() or pd.isna(reference):
        raise ValueError("데이터 시각과 학습 기준 시각을 확인하세요.")
    if times.dt.tz is None and reference.tzinfo is not None:
        reference = reference.tz_convert("Asia/Seoul").tz_localize(None)
    elif times.dt.tz is not None and reference.tzinfo is None:
        reference = reference.tz_localize("Asia/Seoul").tz_convert(times.dt.tz)
    age = (reference - times).dt.total_seconds().to_numpy() / 86400
    weights = np.exp2(-np.maximum(age, 0) / half_life_days)
    weights[age < 0] = 0
    if max_age_days is not None:
        weights[age > max_age_days] = 0
    return age, weights


def chronological_splits(windows, *, validation_start=None, test_start=None):
    """출처별 시간순 분할을 적용하고 같은 출처의 참가자는 날짜 경계를 공유한다."""
    fixed = validation_start is not None or test_start is not None
    if fixed:
        if validation_start is None or test_start is None:
            raise ValueError("검증 시작과 테스트 시작을 함께 지정하세요.")
        validation_start, test_start = pd.Timestamp(validation_start), pd.Timestamp(test_start)
        if pd.isna(validation_start) or pd.isna(test_start) or validation_start >= test_start:
            raise ValueError("검증 시작은 테스트 시작보다 빨라야 합니다.")
    if not fixed and "training_source" in windows and windows.training_source.nunique() > 1:
        # 생성 날짜와 실제 수집 날짜가 달라도 한 출처가 테스트에만 몰리지 않게 한다.
        # 출처 안에서는 모든 참가자에게 같은 시간 경계를 적용한다.
        combined = [[], [], []]
        references = []
        for _, positions in windows.groupby(
            "training_source", sort=True
        ).indices.items():
            group = (
                windows.iloc[positions]
                .drop(columns="training_source")
                .reset_index(drop=True)
            )
            if not group.task_label.ne("").any():
                continue
            parts, reference = chronological_splits(group)
            for target, rows in zip(combined, parts):
                target.extend(np.asarray(positions)[rows])
            references.append(reference)
        if not references:
            raise ValueError("시간순 평가에 사용할 확인된 작업 레이블이 없습니다.")
        return tuple(np.asarray(sorted(rows), dtype=int) for rows in combined), max(
            references
        )
    timestamps = windows["window_start"]
    labeled = windows["task_label"].ne("")
    dates = sorted(timestamps.loc[labeled].dt.normalize().unique())
    if fixed:
        pass
    elif len(dates) >= 3:
        train_days = min(len(dates) - 2, max(1, int(np.ceil(len(dates) * 0.7))))
        val_days = min(
            len(dates) - 1, max(train_days + 1, int(np.ceil(len(dates) * 0.85)))
        )
        validation_start, test_start = (
            pd.Timestamp(dates[train_days]),
            pd.Timestamp(dates[val_days]),
        )
    else:
        distinct = sorted(timestamps.loc[labeled].unique())
        if len(distinct) < 3:
            raise ValueError(
                "시간순 평가를 위해 서로 다른 활동 창이 3개 이상 필요합니다."
            )
        train_end = min(len(distinct) - 2, max(1, int(len(distinct) * 0.7)))
        val_end = min(len(distinct) - 1, max(train_end + 1, int(len(distinct) * 0.85)))
        validation_start, test_start = (
            pd.Timestamp(distinct[train_end]),
            pd.Timestamp(distinct[val_end]),
        )
    masks = (
        timestamps.lt(validation_start),
        timestamps.ge(validation_start) & timestamps.lt(test_start),
        timestamps.ge(test_start),
    )
    return tuple(np.flatnonzero(labeled & mask) for mask in masks), validation_start
