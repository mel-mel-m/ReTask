"""공통 시간순 평가 창으로 등록된 모델들을 비교한다."""

import argparse

import pandas as pd

from src.data_pipeline import build_windows, load_activity_log, project_root
from src.retrainer import fit_task_model, save_checkpoint, load_training_data
from src.recency import chronological_splits
from pathlib import Path
import hashlib
from src.models import create_model

EXPERIMENTS = {
    "MLP": "같은 입력에서 프로그램 조합 등 비선형 관계가 도움이 되는가?",
    "POOLED_MLP": "레이블별 구간과 연속 이력의 사용량 요약으로 개선되는가?",
    "GRU": "같은 활동 이력을 GRU의 게이트로 누적하면 개선되는가?",
    "TCN": "같은 활동 이력을 시간 간격별 인과 합성곱으로 처리하면 개선되는가?",
}


def run_benchmark(
    data_path=None,
    epochs=40,
    device=None,
    half_life_days=14.0,
    max_age_days=None,
    training_policy="hybrid",
    seq_len=6,
):
    root = project_root()
    path = Path(data_path or root / "data" / "activity_log.csv")
    if path.resolve() == (root / "data/activity_log.csv").resolve():
        # 수집 모드와 같은 공통 자료를 사용하며 개인화 기록은 제외한다.
        dataset = load_training_data(
            root,
            5,
            pd.Timestamp.now().floor("5min"),
            include_personal=False,
            confirmed_only=True,
        )
    else:
        dataset = build_windows(load_activity_log(path), 5)
    windows = dataset.windows.assign(confirmed=lambda table: table["task_label"].ne(""))
    model_dir = root / "models"
    rows, checkpoints = [], {}
    # 복습용 자료도 혼합 CSV를 다시 집계하지 않고 실제 훈련 창만 보존한다.
    parts, _ = chronological_splits(windows)
    replay_csv = windows.iloc[parts[0]].to_csv(index=False)
    digest = hashlib.sha256(replay_csv.encode("utf-8")).hexdigest()[:16]
    replay_path = Path("models") / f"baseline_training_windows_{digest}.csv"
    model_dir.mkdir(parents=True, exist_ok=True)
    (root / replay_path).write_text(replay_csv, encoding="utf-8")
    for name, question in EXPERIMENTS.items():
        print(f"{name} | {question}", flush=True)
        checkpoint, result = fit_task_model(
            dataset,
            windows,
            name,
            5,
            seq_len,
            benchmark=True,
            epochs=epochs,
            device=device,
            half_life_days=half_life_days,
            max_age_days=max_age_days,
            training_policy=training_policy,
        )
        checkpoint["replay_windows_path"] = replay_path.as_posix()
        checkpoint["replay_until"] = result["train_end"]
        checkpoint["replay_participants"] = result["train_participants"]
        checkpoint["test_acc"] = result["test_acc"]
        checkpoint["test_macro_f1"] = result["test_macro_f1"]
        checkpoint["val_best_f1"] = result["val_best_f1"]
        checkpoints[name] = checkpoint
        rows.append(
            {
                "model": name,
                **{
                    key: result[key]
                    for key in (
                        "val_best_f1",
                        "test_acc",
                        "test_macro_f1",
                        "test_auc",
                        "test_label_accuracy",
                        "n_train",
                        "n_validation",
                        "n_test",
                    )
                },
                "parameters": sum(
                    parameter.numel()
                    for parameter in create_model(
                        name,
                        len(checkpoint["feature_cols"]),
                        len(checkpoint["class_names"]),
                        **checkpoint.get("model_params", {}),
                    ).parameters()
                ),
            }
        )
        print(rows[-1], flush=True)

    results = pd.DataFrame(rows)
    winner = results.loc[results["val_best_f1"].idxmax(), "model"]
    for name, checkpoint in checkpoints.items():
        save_checkpoint(checkpoint, model_dir / f"{name.lower()}_baseline.pt")
    save_checkpoint(checkpoints[winner], model_dir / "best_task_model.pt")
    results.to_csv(model_dir / "unified_benchmark_results.csv", index=False)
    return results


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        help="레이블이 포함된 활동 CSV (기본값: data/activity_log.csv)",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device")
    parser.add_argument("--half-life-days", type=float, default=14.0)
    parser.add_argument("--max-age-days", type=float)
    parser.add_argument(
        "--training-policy", choices=("stream", "episode", "hybrid"), default="hybrid"
    )
    parser.add_argument("--seq-len", type=int, default=6)
    args = parser.parse_args()
    print(
        run_benchmark(
            args.data,
            args.epochs,
            args.device,
            args.half_life_days,
            args.max_age_days,
            args.training_policy,
            args.seq_len,
        ).to_string(index=False)
    )
