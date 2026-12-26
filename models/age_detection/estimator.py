"""PyTorch CNN age estimator with heuristic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from config.constants import AGE_INPUT_SIZE, MAX_AGE, MIN_AGE, PROJECT_ROOT


@dataclass
class AgePrediction:
    """Predicted age output."""

    age: int
    mode: str  # "cnn" or "heuristic_fallback"


class AgeEstimatorNet(nn.Module):
    """Lightweight CNN for continuous age regression."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.regressor(x).squeeze(1)


class AgeEstimator:
    """Estimates age in years from a face or person BGR crop."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        input_size: Tuple[int, int] = AGE_INPUT_SIZE,
        min_age: int = MIN_AGE,
        max_age: int = MAX_AGE,
        device: str = "auto",
    ) -> None:
        self.input_size = tuple(input_size)
        self.min_age = min_age
        self.max_age = max_age
        self.device = self._resolve_device(device)

        self.weights_path = (
            Path(weights_path)
            if weights_path
            else PROJECT_ROOT / "models" / "age_detection" / "weights" / "age_model.pth"
        )
        if not self.weights_path.is_absolute():
            self.weights_path = PROJECT_ROOT / self.weights_path

        self.model: Optional[AgeEstimatorNet] = None
        self.has_trained_weights = False
        self._load_weights()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_weights(self) -> None:
        if self.weights_path.exists():
            model = AgeEstimatorNet()
            state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.model = model
            self.has_trained_weights = True

    def _preprocess(self, crop_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor.unsqueeze(0).to(self.device)

    def predict(self, face_or_person_bgr: np.ndarray) -> AgePrediction:
        """Predict age in years for a face/person crop."""
        if face_or_person_bgr is None or face_or_person_bgr.size == 0:
            return AgePrediction(age=28, mode="heuristic_fallback")

        if self.has_trained_weights and self.model is not None:
            with torch.no_grad():
                pred = float(self.model(self._preprocess(face_or_person_bgr)).item())
            age = int(round(np.clip(pred, self.min_age, self.max_age)))
            return AgePrediction(age=age, mode="cnn")

        # Deterministic skin-texture / edge-density heuristic fallback
        gray = cv2.cvtColor(face_or_person_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(resized, 60, 150)
        edge_density = float(np.mean(edges > 0))
        lap_var = float(cv2.Laplacian(resized, cv2.CV_64F).var())

        estimated = 22.0 + edge_density * 140.0 + min(lap_var / 80.0, 18.0)
        age = int(round(np.clip(estimated, 18, 72)))
        return AgePrediction(age=age, mode="heuristic_fallback")
