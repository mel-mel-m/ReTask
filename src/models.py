"""ReTask 모델 정의 모듈.

현재 지원 모델: MLP, POOLED_MLP, GRU, TCN.
POOLED_MLP는 현재 사용량과 순서 없는 과거 평균을 함께 사용한다.

추후 다른 모델(LSTM, Transformer 등)을 쉽게 추가할 수 있도록
MODEL_REGISTRY 및 register_model 함수를 제공한다.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Type
import torch
from torch import nn


# ============================================================================
# 1. MLP (다층 퍼셉트론)
# ============================================================================
class TaskMLP(nn.Module):
    """단일 창 특징 벡터 -> 작업 클래스 로짓."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden: list[int] | None = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden is None:
            hidden = [128, 64]

        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, input_dim)
        return self.net(x)


# ============================================================================
# 2. GRU (순환신경망)
# ============================================================================
class TaskGRU(nn.Module):
    """시간 창 시퀀스 -> GRU -> 최종 타임스텝 작업 클래스 로짓."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, input_dim)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.head(last)


# ============================================================================
# 3. TCN (Temporal Convolutional Network)
# ============================================================================
class Chomp1d(nn.Module):
    """미래 정보 누수를 방지하기 위해 컨볼루션 출력 우측 패딩을 잘라내는 인과(Causal) 패딩 보정 레이어."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """확장 인과 합성곱(Dilated Causal Conv) + Residual Connection을 갖는 TCN 기본 블록."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
        project_residual: bool = False,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1,
            self.chomp1,
            self.relu1,
            self.dropout1,
            self.conv2,
            self.chomp2,
            self.relu2,
            self.dropout2,
        )

        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels or project_residual
            else None
        )
        self.final_relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return self.final_relu(out + residual)


class TaskTCN(nn.Module):
    """시간 창 시퀀스 -> TCN Residual Blocks -> 최종 시점 작업 클래스 로짓."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.2,
        project_input: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(num_layers):
            in_ch = input_dim if i == 0 else hidden_size
            dilation = 2**i
            layers.append(
                TemporalBlock(
                    in_channels=in_ch,
                    out_channels=hidden_size,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                    project_residual=project_input and i == 0,
                )
            )
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 입력 x: (batch_size, seq_len, input_dim)
        # Conv1d 입력 형태: (batch_size, channels, seq_len)
        x_trans = x.transpose(1, 2)
        out = self.tcn(x_trans)
        # 인과 합성곱이므로 마지막 타임스텝이 현재(최종) 창을 나타냄
        last = out[:, :, -1]
        return self.head(last)


# ============================================================================
# 4. 모델 레지스트리 및 확장 인터페이스
# ============================================================================
class TaskPooledMLP(TaskMLP):
    """현재 사용량 뒤에 실제 이전 창들의 평균 사용량을 이어 붙인다."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden: list[int] | None = None,
        dropout: float = 0.2,
    ):
        super().__init__(2 * input_dim, num_classes, hidden, dropout)


MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "MLP": {
        "class": TaskMLP,
        "input_type": "window",  # 2D 입력: (batch, n_features)
        "default_params": {"hidden": [128, 64], "dropout": 0.2},
    },
    "POOLED_MLP": {
        "class": TaskPooledMLP,
        "input_type": "pooled",
        "default_params": {"hidden": [128, 64], "dropout": 0.2},
    },
    "GRU": {
        "class": TaskGRU,
        "input_type": "sequence",  # 3D 입력: (batch, seq_len, n_features)
        "default_params": {"hidden_size": 64, "num_layers": 1, "dropout": 0.2},
    },
    "TCN": {
        "class": TaskTCN,
        "input_type": "sequence",  # 3D 입력: (batch, seq_len, n_features)
        "default_params": {
            "hidden_size": 64,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.2,
        },
    },
}


def register_model(
    name: str,
    model_cls: Type[nn.Module],
    input_type: str = "sequence",
    default_params: dict[str, Any] | None = None,
) -> None:
    """새로운 모델 아키텍처(예: LSTM, Transformer)를 레지스트리에 등록한다.

    Args:
        name: 모델 식별자 (예: 'LSTM', 'Transformer')
        model_cls: nn.Module 파생 클래스
        input_type: 'window', 'pooled' (현재+과거 요약 2D), 'sequence' (3D)
        default_params: 기본 하이퍼파라미터 딕셔너리
    """
    if input_type not in ("window", "pooled", "sequence"):
        raise ValueError(f"지원하지 않는 input_type입니다: {input_type}")
    MODEL_REGISTRY[name] = {
        "class": model_cls,
        "input_type": input_type,
        "default_params": default_params or {},
    }


def create_model(
    name: str,
    input_dim: int,
    num_classes: int,
    **kwargs: Any,
) -> nn.Module:
    """레지스트리에 등록된 모델을 인스턴스화한다."""
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"등록되지 않은 모델입니다: '{name}'. 사용 가능한 모델: {list(MODEL_REGISTRY.keys())}"
        )
    spec = MODEL_REGISTRY[name]
    params = spec["default_params"].copy()
    params.update(kwargs)
    return spec["class"](input_dim=input_dim, num_classes=num_classes, **params)
