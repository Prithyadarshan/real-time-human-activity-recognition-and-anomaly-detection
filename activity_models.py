"""LSTM model definitions and checkpoint helpers."""

from pathlib import Path
from typing import Any

import torch
from torch import nn

MODEL_FEATURES = 264


class ActivityLSTM(nn.Module):
    """Five-class action recognition model."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=MODEL_FEATURES,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])


class FallLSTM(nn.Module):
    """Binary normal-versus-fall model."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=MODEL_FEATURES,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
        )
        self.classifier = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """Load a checkpoint saved by the Colab training workflow."""
    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ValueError(f"Unsupported checkpoint file: {path}")

    if "class_names" not in checkpoint:
        raise ValueError(f"Checkpoint has no class_names metadata: {path}")

    return checkpoint