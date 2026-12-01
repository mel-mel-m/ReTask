"""모델 학습, 평가, 벤치마크 모듈.

공통 학습·평가 루프와 개인화용 샘플 가중치를 제공한다.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from src.multilabel import evaluate_labels
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    """재현성을 위한 난수 시드 고정."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(
    y: np.ndarray,
    num_classes: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """클래스 불균형 완화를 위한 클래스별 역빈도 가중치를 계산한다."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_data_loader(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    batch_size: int = 64,
    shuffle: bool = False,
) -> DataLoader:
    """특징, 라벨, 가중치를 텐서 데이터셋으로 묶는다. 가중치는 전체 평균 1로 정규화한다.

    weights가 주어지지 않으면 1.0으로 채워진 동일 가중치 텐서를 생성하여
    항상 (xb, yb, wb) 3개 튜플을 반환하도록 보장한다.
    """
    x_t = torch.tensor(x, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32 if y.ndim == 2 else torch.long)
    if weights is None:
        w_t = torch.ones(len(x), dtype=torch.float32)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if (
            weights.shape != (len(x),)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError("샘플 가중치의 길이와 유한한 양수 합을 확인하세요.")
        w_t = torch.tensor(weights / weights.mean(), dtype=torch.float32)

    ds = TensorDataset(x_t, y_t, w_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    use_sample_weights: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """1 에포크 학습 또는 검증을 수행한다.

    use_sample_weights가 True이면 전체 평균이 1인 샘플 가중치로 손실을 계산한다.
    False이면 일반 표준 CrossEntropy(mean)로 계산한다.
    """
    train_mode = optimizer is not None
    model.train(train_mode)

    total_loss, n = 0.0, 0
    preds, trues = [], []

    for xb, yb, wb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        wb = wb.to(device)

        logits = model(xb)
        # sample-wise loss를 위해 reduction='none'으로 설정된 criterion 사용 권장
        raw_loss = criterion(logits, yb)

        if raw_loss.ndim == 2:
            raw_loss = raw_loss.mean(dim=1)
        if raw_loss.ndim > 0:
            if use_sample_weights:
                # 가중 평균 손실
                batch_loss = (raw_loss * wb).mean()
            else:
                batch_loss = raw_loss.mean()
        else:
            batch_loss = raw_loss

        if train_mode and optimizer is not None:
            optimizer.zero_grad()
            batch_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += batch_loss.item() * len(yb)
        n += len(yb)
        preds.append(
            (logits.sigmoid() if yb.ndim == 2 else logits.argmax(dim=1))
            .detach()
            .cpu()
            .numpy()
        )
        trues.append(yb.detach().cpu().numpy())

    y_true = np.concatenate(trues)
    y_pred = np.concatenate(preds)

    if y_true.ndim == 2:
        return {"loss": total_loss / max(n, 1), **evaluate_labels(y_true, y_pred)}
    return {
        "loss": total_loss / max(n, 1),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    use_sample_weights: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """검증 또는 테스트 데이터셋 평가."""
    return run_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        optimizer=None,
        use_sample_weights=use_sample_weights,
        device=device,
    )


def train_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    w_train: np.ndarray | None = None,
    w_val: np.ndarray | None = None,
    use_sample_weights: bool = True,
    lr: float = 1e-3,
    batch_size: int = 64,
    epochs: int = 40,
    patience: int = 8,
    weight_decay: float = 1e-4,
    num_classes: int | None = None,
    device: torch.device | str = "cpu",
    seed: int = 42,
    verbose: bool = True,
) -> tuple[nn.Module, pd.DataFrame]:
    """주어진 모델을 조기 종료(Early stopping)와 함께 학습한다."""
    set_seed(seed)
    model = model.to(device)

    if num_classes is None:
        num_classes = (
            y_train.shape[1]
            if y_train.ndim == 2
            else int(max(np.max(y_train), np.max(y_val)) + 1)
        )

    if y_train.ndim == 2:
        positives = y_train.sum(axis=0)
        pos_weight = np.clip(
            (len(y_train) - positives) / np.maximum(positives, 1), 0.25, 20
        )
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, device=device), reduction="none"
        )
    else:
        cls_w = compute_class_weights(y_train, num_classes, device=device)
        criterion = nn.CrossEntropyLoss(weight=cls_w, reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # w_train / w_val이 제공되었더라도 use_sample_weights=False이면 무시 가능하도록
    train_weights = w_train if use_sample_weights else None
    val_weights = w_val if use_sample_weights else None

    train_loader = make_data_loader(
        x_train, y_train, train_weights, batch_size=batch_size, shuffle=True
    )
    val_loader = make_data_loader(
        x_val, y_val, val_weights, batch_size=batch_size, shuffle=False
    )

    history = []
    best_f1 = -1.0
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):
        tr = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer=optimizer,
            use_sample_weights=use_sample_weights,
            device=device,
        )
        va = evaluate_epoch(
            model,
            val_loader,
            criterion,
            use_sample_weights=use_sample_weights,
            device=device,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr["loss"],
                "train_acc": tr["acc"],
                "train_f1": tr["f1"],
                "val_loss": va["loss"],
                "val_acc": va["acc"],
                "val_f1": va["f1"],
            }
        )

        if va["f1"] > best_f1:
            best_f1 = va["f1"]
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(
                        f"early stop @ epoch {epoch} (best val macro-F1={best_f1:.4f})"
                    )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)

    return model, pd.DataFrame(history)


def evaluate_split(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    class_names: list[str] | None = None,
    title: str = "Test Evaluation",
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    plot_cm: bool = True,
) -> dict[str, Any]:
    """평가 메트릭 계산, 분류 리포트 출력, 혼동 행렬 시각화."""
    model.eval()
    loader = make_data_loader(x, y, weights, batch_size=batch_size, shuffle=False)
    criterion = (
        nn.BCEWithLogitsLoss(reduction="none")
        if y.ndim == 2
        else nn.CrossEntropyLoss(reduction="none")
    )
    # 최종 테스트 평가는 공정한 표준 비교를 위해 unweighted 메트릭 산출
    out = evaluate_epoch(
        model, loader, criterion, use_sample_weights=False, device=device
    )

    print(f"=== {title} ===")
    print(f"Accuracy : {out['acc']:.4f}")
    print(f"Macro-F1 : {out['f1']:.4f}")

    if class_names is not None:
        labels = list(range(len(class_names)))
        print(
            classification_report(
                out["y_true"],
                out["y_pred"],
                labels=labels,
                target_names=class_names,
                zero_division=0,
            )
        )

        if plot_cm and y.ndim == 1:
            cm = confusion_matrix(out["y_true"], out["y_pred"], labels=labels)
            plt.figure(figsize=(6, 5))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
            )
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.title(title)
            plt.tight_layout()
            plt.show()

    return out


def plot_comparison_chart(
    df: pd.DataFrame,
    metric: str = "test_macro_f1",
    title: str = "Model Comparison",
) -> None:
    """실험 결과 데이터프레임을 받아 모델별 성능 비교 막대 그래프를 그린다."""
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(
        data=df,
        x="model",
        y=metric,
        color="#1976d2",
    )
    plt.title(title, fontsize=14, fontweight="bold")
    plt.ylabel(metric, fontsize=12)
    plt.xlabel("Model", fontsize=12)
    plt.ylim(0.0, 1.05)

    # 막대 위 수치 표시
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.3f}",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=10,
                xytext=(0, 3),
                textcoords="offset points",
            )

    plt.tight_layout()
    plt.show()
