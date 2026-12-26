"""Eye localization and eye-openness estimation within a face region."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class EyeAnalysis:
    """Result of eye localization and openness analysis."""

    eye_boxes: List[Tuple[int, int, int, int]]  # Frame coordinates (x1, y1, x2, y2)
    eyes_count: int
    openness_score: float  # [0.0, 1.0] higher means more likely open


class EyeDetector:
    """Detects eyes inside a face bounding box (Haar cascade if available) and estimates openness."""

    def __init__(self) -> None:
        self.eye_cascade = None
        self.glasses_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            eye_path = cv2.data.haarcascades + "haarcascade_eye.xml"
            glasses_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
            self.eye_cascade = cv2.CascadeClassifier(eye_path)
            self.glasses_cascade = cv2.CascadeClassifier(glasses_path)

    def analyze(
        self,
        frame: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
    ) -> EyeAnalysis:
        """Detect eyes inside `face_bbox` and compute an openness score."""
        fx1, fy1, fx2, fy2 = face_bbox
        face_roi = frame[max(0, fy1) : max(0, fy2), max(0, fx1) : max(0, fx2)]
        if face_roi.size == 0:
            return EyeAnalysis(eye_boxes=[], eyes_count=0, openness_score=0.25)

        fh, fw = face_roi.shape[:2]
        upper_face = face_roi[: max(1, int(fh * 0.62)), :]
        gray = cv2.cvtColor(upper_face, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        raw_eyes = []
        if self.eye_cascade is not None and not self.eye_cascade.empty():
            raw_eyes = list(
                self.eye_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=4, minSize=(12, 12)
                )
            )
        if not raw_eyes and self.glasses_cascade is not None and not self.glasses_cascade.empty():
            raw_eyes = list(
                self.glasses_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=4, minSize=(12, 12)
                )
            )

        eye_boxes: List[Tuple[int, int, int, int]] = []
        for (ex, ey, ew, eh) in raw_eyes[:2]:
            eye_boxes.append((fx1 + int(ex), fy1 + int(ey), fx1 + int(ex + ew), fy1 + int(ey + eh)))

        eyes_count = len(eye_boxes)
        eye_band = gray[int(gray.shape[0] * 0.25) : int(gray.shape[0] * 0.75), :]
        contrast = float(np.std(eye_band)) / 64.0 if eye_band.size > 0 else 0.3
        contrast = float(np.clip(contrast, 0.0, 1.0))

        base_score = 0.20 if eyes_count == 0 else (0.50 if eyes_count == 1 else 0.75)
        openness_score = float(np.clip(0.65 * base_score + 0.35 * contrast, 0.0, 1.0))

        return EyeAnalysis(
            eye_boxes=eye_boxes,
            eyes_count=eyes_count,
            openness_score=openness_score,
        )
