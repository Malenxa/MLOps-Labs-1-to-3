"""Model building utilities with ImageNet normalization and transfer learning."""

import random
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


def set_seed(seed: int = 42) -> None:
    """Fix seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ImageNetNormalization(nn.Module):
    """Normalize [0, 1] RGB tensors using ImageNet mean and standard deviation."""

    def __init__(
        self,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        mean_tensor = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_tensor = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean_tensor)
        self.register_buffer("std", std_tensor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply channel-wise normalization to input tensor."""
        return (x - self.mean) / self.std


def build_model(
    model_name: str = "mobilenet_v2",
    num_classes: int = 37,
    seed: int = 42,
) -> nn.Module:
    """Build a model with embedded normalization, frozen backbone, and new classifier head."""
    if num_classes <= 0:
        raise ValueError("num_classes must be a positive integer")

    set_seed(seed)

    normalized_name = model_name.lower()
    if normalized_name != "mobilenet_v2":
        raise ValueError(f"Unsupported model_name: {model_name}. Use 'mobilenet_v2'.")

    backbone = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)

    for param in backbone.parameters():
        param.requires_grad = False

    in_features = backbone.classifier[-1].in_features
    backbone.classifier[-1] = nn.Linear(in_features, num_classes)

    return nn.Sequential(
        ImageNetNormalization(),
        backbone,
    )