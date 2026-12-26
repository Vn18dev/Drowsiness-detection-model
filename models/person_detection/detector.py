"""YOLO-based multi-person detector with OpenCV HOG fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config.constants import DEFAULT_PERSON_CONF, PROJECT_ROOT


@dataclass
class PersonDetection:
    """Represents a single detected person in a frame."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    track_id: Optional[int] = None


class PersonDetector:
    """Detects multiple people in an image or video frame.

    Primary backend: Ultralytics YOLO (class 0 = person).
    Fallback backend: OpenCV HOGDescriptor + Haar fullbody/upperbody/face
    when YOLO weights cannot be loaded (e.g., offline environment).
    """

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        confidence_threshold: float = DEFAULT_PERSON_CONF,
        iou_threshold: float = 0.45,
        device: str = "auto",
        use_fallback_if_missing: bool = True,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.use_fallback_if_missing = use_fallback_if_missing

        self.weights_path = (
            Path(weights_path)
            if weights_path
            else PROJECT_ROOT / "models" / "person_detection" / "weights" / "yolov8n.pt"
        )
        if not self.weights_path.is_absolute():
            self.weights_path = PROJECT_ROOT / self.weights_path

        self._yolo_model = None
        self._hog = None
        self._face_cascade = None
        self.backend = "uninitialized"
        self._load_model()

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO

            model_target = (
                str(self.weights_path)
                if self.weights_path.exists()
                else "yolov8n.pt"
            )
            # Only attempt auto-download if weights exist locally or fallback is disabled
            if self.weights_path.exists() or not self.use_fallback_if_missing:
                self._yolo_model = YOLO(model_target)
                self.backend = "yolo"
                return
        except Exception:
            self._yolo_model = None

        if self.use_fallback_if_missing:
            self._init_opencv_fallback()
        else:
            raise FileNotFoundError(
                f"YOLO weights not found at {self.weights_path} and fallback is disabled."
            )

    def _init_opencv_fallback(self) -> None:
        if hasattr(cv2, "HOGDescriptor"):
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        else:
            self._hog = None

        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._face_cascade = cv2.CascadeClassifier(cascade_path)
        else:
            self._face_cascade = None
        self.backend = "opencv_fallback"

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        """Detect all people in a BGR image frame."""
        if frame is None or frame.size == 0:
            return []

        if self.backend == "yolo" and self._yolo_model is not None:
            return self._detect_yolo(frame)
        return self._detect_fallback(frame)

    def _detect_yolo(self, frame: np.ndarray) -> List[PersonDetection]:
        device = self._resolve_device()
        results = self._yolo_model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[self.PERSON_CLASS_ID],
            device=device,
            verbose=False,
        )
        detections: List[PersonDetection] = []
        h, w = frame.shape[:2]
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1 = max(0, min(int(xyxy[0]), w - 1))
                y1 = max(0, min(int(xyxy[1]), h - 1))
                x2 = max(x1 + 1, min(int(xyxy[2]), w))
                y2 = max(y1 + 1, min(int(xyxy[3]), h))
                conf = float(box.conf[0].cpu().item())
                detections.append(PersonDetection(bbox=(x1, y1, x2, y2), confidence=conf))
        return detections

    def _detect_fallback(self, frame: np.ndarray) -> List[PersonDetection]:
        """Fallback person detector combining HOG people detection and face-expanded regions."""
        h, w = frame.shape[:2]
        detections: List[PersonDetection] = []

        # 1. Face-based upper-body / seated-passenger estimation (works well inside vehicles)
        if self._face_cascade is not None and not self._face_cascade.empty():
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
            )
            for (fx, fy, fw, fh) in faces:
                px1 = max(0, int(fx - fw * 0.6))
                py1 = max(0, int(fy - fh * 0.35))
                px2 = min(w, int(fx + fw * 1.6))
                py2 = min(h, int(fy + fh * 2.8))
                detections.append(
                    PersonDetection(bbox=(px1, py1, px2, py2), confidence=0.75)
                )

        # 2. HOG pedestrian/person detector for full/upper bodies
        if self._hog is not None and w >= 64 and h >= 128:
            rects, weights = self._hog.detectMultiScale(
                frame, winStride=(8, 8), padding=(8, 8), scale=1.05
            )
            for (rx, ry, rw, rh), weight in zip(rects, weights):
                conf = float(min(0.99, max(0.35, float(weight) / 2.0)))
                if conf < self.confidence_threshold:
                    continue
                box = (
                    max(0, int(rx)),
                    max(0, int(ry)),
                    min(w, int(rx + rw)),
                    min(h, int(ry + rh)),
                )
                if not _overlaps_any(box, [d.bbox for d in detections], iou_thresh=0.35):
                    detections.append(PersonDetection(bbox=box, confidence=conf))

        return detections


def _overlaps_any(
    box: Tuple[int, int, int, int],
    others: List[Tuple[int, int, int, int]],
    iou_thresh: float = 0.35,
) -> bool:
    for other in others:
        if _compute_iou(box, other) >= iou_thresh:
            return True
    return False


def _compute_iou(
    a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)
