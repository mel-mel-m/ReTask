"""모델 입력과 분리하여 자료 출처별 학습 가중치를 계산한다."""

import numpy as np
import pandas as pd


SOURCE_WEIGHTS = {"synthetic": 1.0, "collection": 2.0, "personal": 4.0, "unknown": 1.0}


def source_weights(windows):
    """명시된 파일 출처를 우선하고 기존 창의 출처는 보수적으로 추정한다."""
    origin = windows.get("data_origin", pd.Series("unknown", index=windows.index))
    source = pd.Series("unknown", index=windows.index)
    source.loc[origin.eq("synthetic")] = "synthetic"
    collected = origin.eq("collected")
    source.loc[collected] = "personal"
    if "participant_id" in windows:
        source.loc[collected & windows["participant_id"].notna()] = "collection"
    if "training_source" in windows:
        explicit = windows["training_source"]
        # 합성 기록에는 실제 수집 자료의 높은 가중치를 적용하지 않는다.
        source.loc[explicit.isin(SOURCE_WEIGHTS) & ~origin.eq("synthetic")] = explicit
    return source.map(SOURCE_WEIGHTS).to_numpy(dtype=np.float64)
