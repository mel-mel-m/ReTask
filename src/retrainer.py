"""자료별 가중치를 적용해 새 분류기를 학습하거나 베이스라인을 개인화한다."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.activity_labels import label_activity
from src.data_pipeline import (
    MIN_DURATION_SEC,
    WindowDataset,
    build_windows,
    load_activity_log,
    personal_activity_path,
    project_root,
    model_inputs,
)
from src.inference import checkpoint_inputs, restore_model
from src.models import MODEL_REGISTRY, create_model
from src.labels import parse_labels, label_vocabulary
from src.recency import recency_weights, chronological_splits
from sklearn.preprocessing import MultiLabelBinarizer
from src.trainer import evaluate_epoch, make_data_loader, run_epoch, set_seed
from src.task_episodes import training_examples
from src.source_weights import SOURCE_WEIGHTS, source_weights


def save_checkpoint(checkpoint, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def baseline_path(model_dir, name):
    paths = [
        model_dir / f"{name.lower()}_baseline.pt",
        model_dir / "best_task_model.pt",
    ]
    for path in paths:
        if path.exists():
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint.get("model_name", checkpoint.get("model_type")) == name:
                return checkpoint
    raise ValueError(
        f"{name} 베이스라인이 없습니다. 비교 실험에서 베이스라인을 먼저 생성하세요."
    )


def expand_head(model, old_classes, new_classes):
    """기존 클래스 출력 행을 유지하고 새 클래스의 학습 가능한 행을 덧붙인다."""
    if len(new_classes) == len(old_classes):
        return
    name, old_head = [
        (name, layer)
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
    ][-1]
    head = nn.Linear(old_head.in_features, len(new_classes))
    with torch.no_grad():
        head.weight[: len(old_classes)].copy_(old_head.weight)
        head.bias[: len(old_classes)].copy_(old_head.bias)
    parent, _, attr = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, attr, head)


def fit_task_model(
    dataset,
    windows,
    model_name,
    window_minutes,
    seq_len,
    *,
    baseline=None,
    replay=None,
    benchmark=False,
    epochs=25,
    batch_size=64,
    lr=None,
    patience=6,
    progress_callback=None,
    cancel_check=None,
    device=None,
    seed=42,
    half_life_days=14.0,
    max_age_days=None,
    reference_time=None,
    training_policy=None,
    episode_fraction=None,
    evaluate_test=True,
    validation_start=None,
    test_start=None,
    _full_fit=False,
):
    """작업 구간을 학습하고 정답 경계 없이 과거 이력으로 만든 입력에서 검증한다."""
    if epochs < 1:
        raise ValueError("에포크는 1 이상이어야 합니다.")
    set_seed(seed)
    training_policy = training_policy or (baseline or {}).get("training", {}).get(
        "policy", "hybrid"
    )
    episode_fraction = float(
        episode_fraction
        if episode_fraction is not None
        else (baseline or {}).get("training", {}).get("episode_fraction", 0.5)
    )
    seq_len = int((baseline or {}).get("seq_len") or seq_len)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    labeled = windows["task_label"].ne("")
    indices = np.flatnonzero(labeled)
    if len(indices) < (7 if benchmark else 1):
        raise ValueError(
            "학습 레이블이 부족합니다. 활동을 더 수집하거나 작업 레이블을 지정하세요."
        )

    existing = list(baseline["class_names"]) if baseline is not None else []
    if _full_fit:
        train_idx = indices
        val_idx = test_idx = np.array([], dtype=int)
    elif benchmark:
        (train_idx, val_idx, test_idx), historical_reference = chronological_splits(
            windows, validation_start=validation_start, test_start=test_start
        )
        reference_time = (
            pd.Timestamp(reference_time)
            if reference_time is not None
            else historical_reference
        )
    elif windows.iloc[indices].window_start.nunique() >= 3:
        (train_idx, val_idx, test_idx), _ = chronological_splits(
            windows, validation_start=validation_start, test_start=test_start
        )
    else:
        # 개인 자료가 너무 적으면 별도 평가 구간을 확보할 수 없다.
        train_idx = indices
        val_idx = test_idx = np.array([], dtype=int)
    reference_time = (
        pd.Timestamp.now(tz="Asia/Seoul")
        if reference_time is None
        else pd.Timestamp(reference_time)
    )
    age_days, temporal_weights = recency_weights(
        windows["window_start"] + pd.Timedelta(minutes=window_minutes),
        reference_time,
        half_life_days,
        max_age_days,
    )
    n_excluded_old = int((temporal_weights[train_idx] == 0).sum())
    train_idx = train_idx[temporal_weights[train_idx] > 0]
    if not len(train_idx):
        raise ValueError(
            "설정한 기간 안에 학습 가능한 기록이 없습니다. 최대 학습 기간을 늘리세요."
        )
    provenance = source_weights(windows)
    train_weights = (temporal_weights * provenance)[train_idx]
    confirmed = windows["confirmed"].to_numpy()
    val_idx = val_idx[confirmed[val_idx]]
    test_idx = test_idx[confirmed[test_idx]]
    # 레이블 목록은 출력 열만 정의한다. 통계 계산과 최적화에는 훈련 행만 쓴다.
    class_names = existing + sorted(
        set(label_vocabulary(windows["task_label"])) - set(existing)
    )
    if len(class_names) < 2:
        raise ValueError("학습 구간에 작업 종류가 두 개 이상 필요합니다.")
    encoder = MultiLabelBinarizer(classes=class_names).fit([class_names])
    label_sets = windows["task_label"].map(parse_labels)
    targets = encoder.transform(label_sets).astype(np.float32)

    if baseline is None:
        features = [*dataset.usage_cols]
        # 사용 특징 목록과 표준화 통계는 훈련 기간에서만 구해 미래 정보 누수를 막는다.
        features = [
            name
            for name in features
            if name not in dataset.usage_cols
            or windows.iloc[train_idx][name].ne(0).any()
        ]
        scaler = StandardScaler().fit(
            windows.iloc[train_idx][features].to_numpy(dtype=np.float32),
            sample_weight=train_weights,
        )
        input_type = MODEL_REGISTRY[model_name]["input_type"]
        model_params = {}
        model = create_model(
            model_name, len(features), len(class_names), **model_params
        )
        checkpoint = {
            "feature_cols": features,
            "feature_mean": scaler.mean_.tolist(),
            "feature_scale": scaler.scale_.tolist(),
            "model_params": model_params,
            "input_type": input_type,
            "seq_len": seq_len if input_type != "window" else None,
            "window_minutes": window_minutes,
        }
    else:
        additional = [
            name
            for name in dataset.usage_cols
            if name not in baseline["feature_cols"]
            and windows.iloc[train_idx][name].ne(0).any()
        ]
        _, model = restore_model(baseline, extra_features=len(additional))
        expand_head(model, existing, class_names)
        checkpoint = {
            key: baseline[key]
            for key in (
                "feature_cols",
                "feature_mean",
                "feature_scale",
                "model_params",
                "seq_len",
                "hidden",
                "hidden_size",
                "num_layers",
                "kernel_size",
                "dropout",
            )
            if key in baseline
        }
        checkpoint["input_type"] = MODEL_REGISTRY[model_name]["input_type"]
        checkpoint["window_minutes"] = window_minutes
        if model_name == "TCN" and model.tcn[0].downsample is not None:
            checkpoint["model_params"] = {
                **checkpoint.get("model_params", {}),
                "project_input": True,
            }
        if additional:
            scaler = StandardScaler().fit(
                windows.iloc[train_idx][additional], sample_weight=train_weights
            )
            width = len(baseline["feature_cols"])
            checkpoint["feature_cols"] = [*baseline["feature_cols"], *additional]
            checkpoint["feature_mean"] = [
                *baseline.get("feature_mean", [0.0] * width),
                *scaler.mean_.tolist(),
            ]
            checkpoint["feature_scale"] = [
                *baseline.get("feature_scale", [1.0] * width),
                *scaler.scale_.tolist(),
            ]

    inputs = checkpoint_inputs(windows, checkpoint)
    values = model_inputs(
        windows,
        checkpoint["feature_cols"],
        "window",
        seq_len,
        window_minutes,
        checkpoint.get("feature_mean"),
        checkpoint.get("feature_scale"),
    )
    x_train, y_train, weights, episode_info = training_examples(
        windows,
        train_idx,
        values,
        inputs,
        targets,
        temporal_weights,
        checkpoint["input_type"],
        seq_len,
        window_minutes,
        training_policy,
        episode_fraction,
        source_multipliers=provenance,
    )
    n_replay = 0
    if baseline is not None and replay is not None:
        replay_sets = replay["task_label"].map(parse_labels)
        keep = replay_sets.map(
            lambda labels: bool(labels) and set(labels).issubset(class_names)
        ).to_numpy()
        _, replay_weights = recency_weights(
            replay["window_start"] + pd.Timedelta(minutes=window_minutes),
            reference_time,
            half_life_days,
            max_age_days,
        )
        keep = keep & (replay_weights > 0)
        if keep.any():
            replay_targets = encoder.transform(
                replay_sets.map(
                    lambda labels: [label for label in labels if label in class_names]
                )
            ).astype(np.float32)
            replay_values = model_inputs(
                replay,
                checkpoint["feature_cols"],
                "window",
                seq_len,
                window_minutes,
                checkpoint.get("feature_mean"),
                checkpoint.get("feature_scale"),
            )
            replay_x, replay_y, replay_w, _ = training_examples(
                replay,
                np.flatnonzero(keep),
                replay_values,
                checkpoint_inputs(replay, checkpoint),
                replay_targets,
                replay_weights,
                checkpoint["input_type"],
                seq_len,
                window_minutes,
                training_policy,
                episode_fraction,
                source_multipliers=source_weights(replay),
            )
            weights = np.concatenate([weights, replay_w])
            x_train = np.concatenate([x_train, replay_x])
            y_train = np.concatenate([y_train, replay_y])
            n_replay = len(replay_y)

    if progress_callback:
        message = (
            f"학습 {len(train_idx)}창 · 검증 {len(val_idx)}창 · 평가 {len(test_idx)}창"
        )
        message += f" · 작업 구간 {episode_info['n_episodes']}개 · 학습 방식 {episode_info['effective_policy']}"
        if n_replay:
            message += f" · 베이스라인 복습 {n_replay}예제"
        message += " · 출처 가중치 생성 1 / 수집용 2 / 사용자용 4"
        message += f" · 경과 일수 반감기 {half_life_days:g}일 · 오래된 기록 제외 {n_excluded_old}창"
        progress_callback(0, epochs, {}, message)

    train = make_data_loader(
        x_train, y_train, weights, batch_size=batch_size, shuffle=True
    )
    validation = (
        make_data_loader(inputs[val_idx], targets[val_idx], batch_size=batch_size)
        if len(val_idx)
        else None
    )
    model.to(device)
    normalized_weights = weights / weights.mean()
    positives = (y_train * normalized_weights[:, None]).sum(axis=0)
    pos_weight = np.clip(
        (normalized_weights.sum() - positives) / np.maximum(positives, 1), 0.25, 20
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device),
        reduction="none",
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr or (3e-4 if baseline is not None else 1e-3),
        weight_decay=1e-4,
    )
    best_state, best_f1, wait, best_epoch = None, -1.0, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        if cancel_check and cancel_check():
            raise RuntimeError("학습이 취소되었습니다.")
        trained = run_epoch(
            model, train, criterion, optimizer, weights is not None, device
        )
        val = (
            evaluate_epoch(model, validation, criterion, False, device)
            if validation is not None
            else None
        )
        metrics = {
            "epoch": epoch,
            "train_loss": trained["loss"],
            "train_acc": trained["acc"],
        }
        if val is not None:
            metrics.update(val_loss=val["loss"], val_acc=val["acc"], val_f1=val["f1"])
            if val["f1"] > best_f1:
                best_f1 = val["f1"]
                best_epoch = epoch
                best_state = {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in model.state_dict().items()
                }
                wait = 0
            else:
                wait += 1
        history.append(metrics)
        if progress_callback:
            progress_callback(epoch, epochs, metrics, f"에포크 {epoch}/{epochs}")
        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = None
    if len(test_idx) and evaluate_test:
        loader = make_data_loader(
            inputs[test_idx], targets[test_idx], batch_size=batch_size
        )
        test = evaluate_epoch(model, loader, criterion, False, device)
    checkpoint.update(
        model_name=model_name,
        class_names=class_names,
        task_type="multilabel",
        threshold=0.5,
        recency={
            "reference_time": reference_time.isoformat(),
            "half_life_days": float(half_life_days),
            "max_age_days": max_age_days,
        },
        state_dict={
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        training={
            "schema": "task-episodes-v1",
            "policy": training_policy,
            "source_weights": dict(SOURCE_WEIGHTS),
            "effective_policy": episode_info["effective_policy"],
            "episode_fraction": float(episode_fraction),
            "confirmed_episodes_only": True,
            "target": "full_current_multilabel",
            "inference": "boundary_free_causal_stream",
        },
    )
    result = {
        "model_mode": model_name,
        "source_weights": dict(SOURCE_WEIGHTS),
        "recency_reference": reference_time.isoformat(),
        "half_life_days": float(half_life_days),
        "max_age_days": max_age_days,
        "n_excluded_old": n_excluded_old,
        "age_days_min": float(age_days[train_idx].min()),
        "age_days_max": float(age_days[train_idx].max()),
        "weight_min": float(train_weights.min()),
        "weight_max": float(train_weights.max()),
        "val_best_f1": best_f1 if validation is not None else None,
        "test_acc": test["acc"] if test else None,
        "test_macro_f1": test["f1"] if test else None,
        "test_auc": test["auc"] if test else None,
        "test_label_accuracy": test["label_accuracy"] if test else None,
        "train_participants": sorted(
            windows.iloc[train_idx]["participant_id"].unique().tolist()
        )
        if "participant_id" in windows
        else [],
        "n_train": len(train_idx),
        "n_validation": len(val_idx),
        "n_test": len(test_idx),
        "n_replay": n_replay,
        "n_training_examples": len(y_train),
        **episode_info,
        "n_auto_train": int((~confirmed[train_idx]).sum()),
        "train_end": str(windows.iloc[train_idx]["window_start"].max()),
        "history": history,
    }
    # 시간순으로 평가한 뒤 배포 모델은 최신 평가 구간까지 포함해 다시 학습한다.
    eligible_count = int((labeled.to_numpy() & (temporal_weights > 0)).sum())
    if not benchmark and not _full_fit and len(train_idx) < eligible_count:

        def final_progress(epoch, total, metrics, message):
            if progress_callback:
                progress_callback(
                    epoch, total, metrics, "최신 기록 포함 전체 학습 · " + message
                )

        final_checkpoint, final_result = fit_task_model(
            dataset,
            windows,
            model_name,
            window_minutes,
            seq_len,
            baseline=baseline,
            replay=replay,
            epochs=best_epoch or len(history),
            batch_size=batch_size,
            lr=lr,
            patience=patience,
            progress_callback=final_progress,
            cancel_check=cancel_check,
            device=device,
            seed=seed,
            half_life_days=half_life_days,
            max_age_days=max_age_days,
            reference_time=reference_time,
            training_policy=training_policy,
            episode_fraction=episode_fraction,
            evaluate_test=evaluate_test,
            validation_start=validation_start,
            test_start=test_start,
            _full_fit=True,
        )
        evaluation_keys = (
            "val_best_f1",
            "test_acc",
            "test_macro_f1",
            "test_auc",
            "test_label_accuracy",
            "n_validation",
            "n_test",
        )
        evaluation = {key: result[key] for key in evaluation_keys}
        final_checkpoint["evaluation"] = {
            **evaluation,
            "scope": "chronological_before_full_fit",
        }
        final_result.update(
            evaluation, refit_all=True, n_evaluation_train=len(train_idx)
        )
        final_result["history"] = [
            {**row, "phase": "evaluation"} for row in history
        ] + [{**row, "phase": "full_fit"} for row in final_result["history"]]
        return final_checkpoint, final_result
    result["refit_all"] = False
    return checkpoint, result


def load_replay(root, baseline, minutes, personal_path):
    # 노트북은 여러 원본 파일을 합치므로, 당시 훈련 창의 스냅샷을 복습에 사용한다.
    snapshot = baseline.get("replay_windows_path")
    if snapshot:
        path = root / snapshot
        if not path.is_file():
            return None
        windows = pd.read_csv(path, parse_dates=["window_start"], keep_default_na=False)
        return windows.loc[
            windows.window_start.le(pd.Timestamp(baseline["replay_until"]))
        ]
    replay_path = baseline.get("replay_path")
    replay_until = baseline.get("replay_until")
    if not replay_path or not replay_until:
        return None
    path = root / replay_path
    if not path.is_file() or path.resolve() == personal_path.resolve():
        return None
    windows = build_windows(load_activity_log(path), minutes).windows
    people = baseline.get("replay_participants")
    eligible = windows["window_start"].le(pd.Timestamp(replay_until))
    if people and "participant_id" in windows:
        eligible &= windows["participant_id"].isin(people)
    return windows.loc[eligible]


def load_training_data(
    root,
    minutes,
    cutoff,
    *,
    include_synthetic=True,
    include_personal=True,
    confirmed_only=False,
):
    """파일별로 집계해 출처 간 이력과 교정을 분리한다.

    배포 모델 노트북은 include_personal=False로 개인화 기록을 제외하고
    confirmed_only=True로 사람이 확인하지 않은 자동 정답을 제외한다.
    레이블을 제외한 창도 보존해 추론 시 사용 가능한 과거 이력은 유지한다.
    """
    root = Path(root)
    sources = []
    common_path = root / "data" / "activity_log.csv"
    common = load_activity_log(common_path) if common_path.is_file() else None
    if common is not None:
        for origin, group in common.groupby("data_origin", sort=True):
            if origin == "synthetic":
                if include_synthetic:
                    sources.append((common_path, "synthetic", group, common_path))
            else:
                for person, events in group.groupby("participant_id", sort=True):
                    metadata = common_path
                    sources.append((common_path, "collection", events, metadata))
    personal = personal_activity_path(root)
    if include_personal and personal.is_file():
        sources.append((personal, "personal", load_activity_log(personal), personal))
    frames, usage_cols = [], set()
    for path, source, events, metadata in sources:
        events = events.loc[events["timestamp"].lt(cutoff)]
        if not events["duration_sec"].ge(MIN_DURATION_SEC).any():
            continue
        dataset = build_windows(events, minutes)
        windows = dataset.windows.loc[dataset.windows["window_start"].lt(cutoff)].copy()
        if source in ("synthetic", "collection"):
            windows["confirmed"] = windows["task_label"].ne("")
        else:
            windows = label_activity(windows, metadata, minutes)
        if confirmed_only:
            windows.loc[~windows["confirmed"], "task_label"] = ""
        windows["training_source"] = source
        people = windows.get(
            "participant_id", pd.Series("local", index=windows.index)
        ).astype(str)
        windows["participant_id"] = source + ":" + metadata.parent.name + ":" + people
        frames.append(windows)
        usage_cols.update(dataset.usage_cols)
    if not frames:
        raise ValueError("학습할 완료된 활동 기록이 없습니다.")
    features = sorted(usage_cols)
    windows = pd.concat(frames, ignore_index=True)
    windows[features] = windows[features].fillna(0)
    windows = windows.sort_values(
        ["participant_id", "window_start"], kind="stable"
    ).reset_index(drop=True)
    return WindowDataset(windows, features.copy(), features)


def run_retraining(
    model_mode="TCN",
    training_mode="scratch",
    epochs=25,
    batch_size=64,
    lr=None,
    patience=6,
    window_minutes=5,
    seq_len=6,
    progress_callback=None,
    cancel_check=None,
    device=None,
    seed=42,
    half_life_days=14.0,
    max_age_days=None,
):
    model_mode = model_mode.strip().upper()
    if model_mode not in MODEL_REGISTRY or training_mode not in ("scratch", "personal"):
        raise ValueError("지원하는 모델과 학습 방식을 선택하세요.")
    if epochs < 1:
        raise ValueError("에포크는 1 이상이어야 합니다.")

    root = project_root()
    model_dir = root / "models"
    baseline = (
        baseline_path(model_dir, model_mode) if training_mode == "personal" else None
    )
    if baseline is not None:
        window_minutes = baseline.get("window_minutes", window_minutes)
        seq_len = baseline.get("seq_len") or seq_len

    activity_path = personal_activity_path(root)
    # 진행 중인 창은 활동과 예측이 바뀔 수 있으므로 학습 대상에서 제외한다.
    cutoff = (
        pd.Timestamp.now(tz="Asia/Seoul")
        .tz_localize(None)
        .floor(f"{window_minutes}min")
    )
    dataset = load_training_data(
        root, window_minutes, cutoff, include_synthetic=baseline is None
    )
    windows = dataset.windows
    replay = (
        load_replay(root, baseline, window_minutes, activity_path)
        if baseline is not None
        else None
    )
    checkpoint, result = fit_task_model(
        dataset,
        windows,
        model_mode,
        window_minutes,
        seq_len,
        baseline=baseline,
        replay=replay,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        device=device,
        seed=seed,
        half_life_days=half_life_days,
        max_age_days=max_age_days,
        reference_time=pd.Timestamp.now(tz="Asia/Seoul"),
    )
    saved_path = model_dir / f"{model_mode.lower()}_{training_mode}.pt"
    save_checkpoint(checkpoint, saved_path)
    save_checkpoint(checkpoint, model_dir / "active_task_model.pt")
    result.update(saved_path=str(saved_path), training_mode=training_mode)
    return result
