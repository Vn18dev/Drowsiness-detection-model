"""Sleeping vs. Awake PyTorch classifier with CV eye-state fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from config.constants import (
    DEFAULT_SLEEP_THRESHOLD,
    DROWSINESS_INPUT_SIZE,
    LABEL_AWAKE,
    LABEL_SLEEPING,
    PROJECT_ROOT,
)


@dataclass
class DrowsinessResult:
    """Prediction output from the drowsiness classifier."""

    label: str                  # "Sleeping" or "Awake"
    is_sleeping: bool
    confidence: float           # Confidence in predicted label [0, 1]
    sleep_probability: float    # Probability of sleeping [0, 1]
    mode: str                   # "cnn" or "heuristic_fallback"


class DrowsinessCNN(nn.Module):
    """Lightweight CNN for binary Sleeping (1) vs. Awake (0) classification."""

    def __init__(self, num_classes: int = 2) -> None:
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
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class DrowsinessClassifier:
    """Classifies whether a person/face crop is Sleeping or Awake.

    Loads trained PyTorch weights if available; otherwise uses an
    eye-detection and eye-region contrast heuristic so the system remains
    functional before custom training.
    """

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        input_size: Tuple[int, int] = DROWSINESS_INPUT_SIZE,
        sleep_threshold: float = DEFAULT_SLEEP_THRESHOLD,
        device: str = "auto",
    ) -> None:
        self.input_size = tuple(input_size)
        self.sleep_threshold = sleep_threshold
        self.device = self._resolve_device(device)

        self.weights_path = (
            Path(weights_path)
            if weights_path
            else PROJECT_ROOT
            / "models"
            / "drowsiness_detection"
            / "weights"
            / "drowsiness_model.pth"
        )
        if not self.weights_path.is_absolute():
            self.weights_path = PROJECT_ROOT / self.weights_path

        self.model: Optional[DrowsinessCNN] = None
        self.has_trained_weights = False
        self._load_weights()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_weights(self) -> None:
        if self.weights_path.exists():
            model = DrowsinessCNN(num_classes=2)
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

    def predict(
        self,
        face_or_person_bgr: np.ndarray,
        eyes_detected_count: Optional[int] = None,
        eye_openness_score: Optional[float] = None,
    ) -> DrowsinessResult:
        """Predict Sleeping vs. Awake from a face or person BGR crop."""
        if face_or_person_bgr is None or face_or_person_bgr.size == 0:
            return DrowsinessResult(
                label=LABEL_AWAKE,
                is_sleeping=False,
                confidence=0.5,
                sleep_probability=0.0,
                mode="heuristic_fallback",
            )

        if self.has_trained_weights and self.model is not None:
            with torch.no_grad():
                logits = self.model(self._preprocess(face_or_person_bgr))
                probs = torch.softmax(logits, dim=1)[0]
                # Class 0 = Awake, Class 1 = Sleeping
                sleep_prob = float(probs[1].item())
            is_sleeping = sleep_prob >= self.sleep_threshold
            label = LABEL_SLEEPING if is_sleeping else LABEL_AWAKE
            confidence = sleep_prob if is_sleeping else (1.0 - sleep_prob)
            return DrowsinessResult(
                label=label,
                is_sleeping=is_sleeping,
                confidence=confidence,
                sleep_probability=sleep_prob,
                mode="cnn",
            )

        # Heuristic fallback using eye detection & upper-face contrast cues
        return self._predict_heuristic(
            face_or_person_bgr, eyes_detected_count, eye_openness_score
        )

    def _predict_heuristic(
        self,
        crop_bgr: np.ndarray,
        eyes_detected_count: Optional[int],
        eye_openness_score: Optional[float],
    ) -> DrowsinessResult:
        sleep_score = 0.25

        if eyes_detected_count is not None:
            if eyes_detected_count == 0:
                sleep_score += 0.45
            elif eyes_detected_count == 1:
                sleep_score += 0.20
            else:
                sleep_score -= 0.15

        if eye_openness_score is not None:
            # Lower openness score implies closed/drooping eyes
            if eye_openness_score < 0.35:
                sleep_score += 0.25
            elif eye_openness_score > 0.55:
                sleep_score -= 0.20
        else:
            # Analyze upper-half eye band variance/edge density as a proxy
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
            h, _ = gray.shape
            eye_band = gray[int(h * 0.22) : int(h * 0.50), :]
            if eye_band.size > 0:
                lap_var = float(cv2.Laplacian(eye_band, cv2.CV_64F).var())
                if lap_var < 60.0:
                    sleep_score += 0.15

        sleep_prob = float(np.clip(sleep_score, 0.05, 0.95))
        is_sleeping = sleep_prob >= self.sleep_threshold
        label = LABEL_SLEEPING if is_sleeping else LABEL_AWAKE
        confidence = sleep_prob if is_sleeping else (1.0 - sleep_prob)
        return DrowsinessResult(
            label=label,
            is_sleeping=is_sleeping,
            confidence=confidence,
            sleep_probability=sleep_prob,
            mode="heuristic_fallback",
        )
