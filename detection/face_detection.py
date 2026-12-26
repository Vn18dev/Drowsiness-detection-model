"""Face localization within a detected person region or full frame."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


class FaceDetector:
    """Face localizer using Haar cascades (when available) with upper-body head-region fallback."""

    def __init__(self) -> None:
        self.frontal_cascade = None
        self.profile_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            frontal_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
            self.frontal_cascade = cv2.CascadeClassifier(frontal_path)
            self.profile_cascade = cv2.CascadeClassifier(profile_path)

    def detect_in_region(
        self,
        frame: np.ndarray,
        person_bbox: Tuple[int, int, int, int],
    ) -> Optional[Tuple[int, int, int, int]]:
        """Return the primary face bbox (x1, y1, x2, y2) in frame coordinates, or None."""
        x1, y1, x2, y2 = person_bbox
        roi = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
        if roi.size == 0:
            return None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces: List[Tuple[int, int, int, int]] = []
        if self.frontal_cascade is not None and not self.frontal_cascade.empty():
            detected = self.frontal_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24)
            )
            for (fx, fy, fw, fh) in detected:
                faces.append((x1 + int(fx), y1 + int(fy), x1 + int(fx + fw), y1 + int(fy + fh)))

        if not faces and self.profile_cascade is not None and not self.profile_cascade.empty():
            detected = self.profile_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24)
            )
            for (fx, fy, fw, fh) in detected:
                faces.append((x1 + int(fx), y1 + int(fy), x1 + int(fx + fw), y1 + int(fy + fh)))

        if faces:
            return max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

        # Fallback: estimate head/face region in the upper-center portion of the person bbox
        pw = x2 - x1
        ph = y2 - y1
        if pw >= 20 and ph >= 20:
            fx1 = x1 + int(pw * 0.20)
            fx2 = x1 + int(pw * 0.80)
            fy1 = y1 + int(ph * 0.05)
            fy2 = y1 + int(ph * 0.42)
            return (fx1, fy1, max(fx1 + 1, fx2), max(fy1 + 1, fy2))
        return None
