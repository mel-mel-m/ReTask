"""사용자 피드백 관리 모듈.

사용자가 AI의 예측 결과를 검토하고 수정한 피드백(actual_task)을
data/feedback.csv에 기록하고, 통계 및 히스토리를 제공한다.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from src.data_pipeline import project_root
from src.labels import dump_labels, parse_labels


FEEDBACK_COLS = ["timestamp", "predicted_task", "actual_task"]


def get_feedback_path() -> Path:
    """프로젝트 루트 기준 feedback.csv 경로 반환."""
    data_dir = project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "feedback.csv"


def load_feedback_df() -> pd.DataFrame:
    """사용자가 저장한 피드백만 읽는다."""
    fb_path = get_feedback_path()
    if not fb_path.exists():
        return pd.DataFrame(columns=FEEDBACK_COLS)

    try:
        df = pd.read_csv(fb_path, dtype=str)
        df.columns = [str(c).strip().lower() for c in df.columns]
        # 컬럼 이름 정규화
        rename_map = {
            "time": "timestamp",
            "datetime": "timestamp",
            "predicted": "predicted_task",
            "actual": "actual_task",
            "true_task": "actual_task",
            "label": "actual_task",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        for col in FEEDBACK_COLS:
            if col not in df.columns:
                df[col] = ""

        df = df[FEEDBACK_COLS].dropna(subset=["timestamp", "actual_task"])
        df["timestamp"] = df["timestamp"].astype(str).str.strip()
        df["predicted_task"] = df["predicted_task"].astype(str).str.strip()
        df["actual_task"] = df["actual_task"].astype(str).str.strip()
        return df.reset_index(drop=True)
    except Exception as e:
        print(f"피드백 로드 오류: {e}")
        return pd.DataFrame(columns=FEEDBACK_COLS)


def save_feedback(
    timestamp: str,
    predicted_task: str,
    actual_task: str,
    *,
    path: Path | None = None,
) -> bool:
    """새로운 사용자 피드백을 data/feedback.csv에 기록(append)한다."""
    fb_path = Path(path) if path is not None else get_feedback_path()
    timestamp = str(timestamp).strip()
    predicted_task = dump_labels(predicted_task)
    actual_task = dump_labels(actual_task)

    if not timestamp or not parse_labels(actual_task):
        return False

    fb_path.parent.mkdir(parents=True, exist_ok=True)

    new_row = pd.DataFrame(
        [
            {
                "timestamp": timestamp,
                "predicted_task": predicted_task,
                "actual_task": actual_task,
            }
        ]
    )

    if fb_path.exists():
        # 파일이 이미 있으면 append
        new_row.to_csv(fb_path, mode="a", header=False, index=False, encoding="utf-8")
    else:
        # 파일이 없으면 헤더와 함께 생성
        new_row.to_csv(fb_path, mode="w", header=True, index=False, encoding="utf-8")

    return True


def get_feedback_count() -> int:
    """현재 기록된 총 피드백 개수를 반환한다."""
    df = load_feedback_df()
    return len(df)


def get_feedback_stats() -> dict[str, any]:
    """피드백 통계 요약 (총 개수, 라벨별 수정 빈도, 최근 피드백 일시 등)."""
    df = load_feedback_df()
    if df.empty:
        return {
            "total_count": 0,
            "most_common_correction": "없음",
            "latest_timestamp": "없음",
            "unique_actual_tasks": [],
        }

    actual_counts = df["actual_task"].map(parse_labels).explode().value_counts()
    top_task = (
        f"{actual_counts.index[0]} ({actual_counts.iloc[0]}회)"
        if len(actual_counts) > 0
        else "없음"
    )

    return {
        "total_count": len(df),
        "most_common_correction": top_task,
        "latest_timestamp": df["timestamp"].iloc[-1],
        "unique_actual_tasks": sorted(actual_counts.index.tolist()),
    }
