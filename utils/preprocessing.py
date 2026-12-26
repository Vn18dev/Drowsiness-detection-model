"""Image preprocessing and PyTorch tensor transforms for training and inference."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms


def get_train_transforms(input_size: Tuple[int, int] = (128, 128)) -> transforms.Compose:
    """Return data-augmented transforms for training image classifiers/regressors."""
    return transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_eval_transforms(input_size: Tuple[int, int] = (128, 128)) -> transforms.Compose:
    """Return deterministic transforms for validation and testing."""
    return transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def preprocess_bgr_crop(
    crop_bgr: np.ndarray,
    input_size: Tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """Convert a BGR numpy crop into a normalized NCHW float tensor."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, input_size, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)
