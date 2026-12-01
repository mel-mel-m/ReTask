"""노트북 체크포인트를 검증한 뒤 데스크톱 앱에 반영한다."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.inference import TaskPredictor
from src.models import MODEL_REGISTRY
from src.retrainer import save_checkpoint


def publish_notebook_models(
    checkpoints, selected, model_dir, verification_windows, expected_probabilities=None
):
    """모든 후보를 임시 저장하고 다시 읽어 검증한 뒤 앱 파일을 하나씩 원자적으로 교체한다.

    호출자는 검증 자료만으로 모델 종류를 고르고 종류별 고정 시드 체크포인트를
    전달한다. 이 함수는 최적화나 테스트 결과에 따른 모델 선택을 하지 않는다.
    """
    if selected not in checkpoints:
        raise ValueError("선택한 모델의 체크포인트가 없습니다.")
    if verification_windows.empty:
        raise ValueError("저장 검증에 사용할 활동 창이 필요합니다.")
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="notebook-export-", dir=model_dir) as staging:
        for name, checkpoint in checkpoints.items():
            if name not in MODEL_REGISTRY or checkpoint.get("model_name") != name:
                raise ValueError(f"앱에서 지원하지 않는 체크포인트입니다: {name}")
            if checkpoint.get("input_type") != MODEL_REGISTRY[name]["input_type"]:
                raise ValueError(f"체크포인트 입력 형식이 일치하지 않습니다: {name}")
            path = Path(staging) / f"{name.lower()}_baseline.pt"
            save_checkpoint(checkpoint, path)
            predictor = TaskPredictor(path, device="cpu")
            if predictor.model is None:
                raise ValueError(f"앱에서 체크포인트를 불러오지 못했습니다: {name}")
            probabilities = predictor.predict_probabilities(verification_windows)
            expected_shape = (len(verification_windows), len(checkpoint["class_names"]))
            if (
                probabilities.shape != expected_shape
                or not np.isfinite(probabilities).all()
            ):
                raise ValueError(f"체크포인트 예측 검증에 실패했습니다: {name}")
            if expected_probabilities is not None:
                np.testing.assert_allclose(
                    probabilities,
                    expected_probabilities[name],
                    rtol=1e-5,
                    atol=1e-6,
                    err_msg=f"노트북과 앱 예측이 다릅니다: {name}",
                )
        # 모든 후보가 앱 로더 검증을 통과하기 전에는 배포 파일을 바꾸지 않는다.
        for name in checkpoints:
            filename = f"{name.lower()}_baseline.pt"
            (Path(staging) / filename).replace(model_dir / filename)
        checkpoint = checkpoints[selected]
        save_checkpoint(checkpoint, model_dir / "best_task_model.pt")
        # TaskPredictor는 활성 모델을 기본 모델보다 먼저 읽으므로 두 파일을 모두 갱신한다.
        save_checkpoint(checkpoint, model_dir / "active_task_model.pt")
    return {
        "best": model_dir / "best_task_model.pt",
        "active": model_dir / "active_task_model.pt",
    }
