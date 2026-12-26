"""End-to-end vehicle drowsiness, multi-person, and age detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from config.constants import PROJECT_ROOT
from detection.eye_detection import EyeDetector
from detection.face_detection import FaceDetector
from detection.person_counter import PersonCounter
from detection.sleep_analyzer import SleepAnalyzer, SleepSummary
from models.age_detection.estimator import AgeEstimator
from models.drowsiness_detection.classifier import DrowsinessClassifier
from models.person_detection.detector import PersonDetector
from utils.drawing import draw_detections


@dataclass
class PersonAnalysis:
    """Complete analysis for one detected person."""

    person_id: int
    bbox: Tuple[int, int, int, int]
    person_confidence: float
    face_bbox: Optional[Tuple[int, int, int, int]]
    eye_boxes: List[Tuple[int, int, int, int]]
    is_sleeping: bool
    status_label: str               # "Sleeping" or "Awake"
    drowsiness_confidence: float
    predicted_age: Optional[int]    # Populated when sleeping (or always if requested)


@dataclass
class FrameAnalysisResult:
    """Complete pipeline output for a single frame or image."""

    annotated_frame: np.ndarray
    persons: List[PersonAnalysis] = field(default_factory=list)
    summary: SleepSummary = field(
        default_factory=lambda: SleepSummary(0, 0, 0, [])
    )


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config" / "config.yaml"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class DrowsinessPipeline:
    """Orchestrates person detection, face/eye localization, sleep classification, and age estimation."""

    def __init__(self, config_path: Optional[str | Path] = None) -> None:
        self.config = load_config(config_path)
        models_cfg = self.config.get("models", {})

        p_cfg = models_cfg.get("person_detection", {})
        self.person_detector = PersonDetector(
            weights_path=p_cfg.get("weights_path"),
            confidence_threshold=p_cfg.get("confidence_threshold", 0.40),
            iou_threshold=p_cfg.get("iou_threshold", 0.45),
            device=p_cfg.get("device", "auto"),
            use_fallback_if_missing=p_cfg.get("use_fallback_if_missing", True),
        )

        d_cfg = models_cfg.get("drowsiness_detection", {})
        self.drowsiness_classifier = DrowsinessClassifier(
            weights_path=d_cfg.get("weights_path"),
            input_size=tuple(d_cfg.get("input_size", [128, 128])),
            sleep_threshold=d_cfg.get("sleep_threshold", 0.50),
            device=d_cfg.get("device", "auto"),
        )

        a_cfg = models_cfg.get("age_detection", {})
        self.age_estimator = AgeEstimator(
            weights_path=a_cfg.get("weights_path"),
            input_size=tuple(a_cfg.get("input_size", [128, 128])),
            min_age=a_cfg.get("min_age", 1),
            max_age=a_cfg.get("max_age", 95),
            device=a_cfg.get("device", "auto"),
        )

        self.face_detector = FaceDetector()
        self.eye_detector = EyeDetector()
        self.person_counter = PersonCounter()
        self.sleep_analyzer = SleepAnalyzer()

    def process_frame(self, frame: np.ndarray) -> FrameAnalysisResult:
        """Run full detection pipeline on a BGR image/video frame."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        person_detections = self.person_detector.detect(frame)
        total_people = self.person_counter.count(person_detections)
        persons: List[PersonAnalysis] = []

        for idx, p_det in enumerate(person_detections, start=1):
            x1, y1, x2, y2 = p_det.bbox
            face_bbox = self.face_detector.detect_in_region(frame, p_det.bbox)

            if face_bbox is not None:
                fx1, fy1, fx2, fy2 = face_bbox
                crop = frame[max(0, fy1) : max(0, fy2), max(0, fx1) : max(0, fx2)]
                eye_analysis = self.eye_detector.analyze(frame, face_bbox)
                eye_boxes = eye_analysis.eye_boxes
                eyes_count = eye_analysis.eyes_count
                openness = eye_analysis.openness_score
            else:
                # Fallback to upper portion of person bounding box when face isn't localized
                head_y2 = y1 + max(1, int((y2 - y1) * 0.45))
                crop = frame[max(0, y1) : max(0, head_y2), max(0, x1) : max(0, x2)]
                eye_boxes = []
                eyes_count = 0
                openness = 0.30

            drowsiness_res = self.drowsiness_classifier.predict(
                crop,
                eyes_detected_count=eyes_count,
                eye_openness_score=openness,
            )

            predicted_age: Optional[int] = None
            if drowsiness_res.is_sleeping:
                age_res = self.age_estimator.predict(crop)
                predicted_age = age_res.age

            persons.append(
                PersonAnalysis(
                    person_id=idx,
                    bbox=p_det.bbox,
                    person_confidence=p_det.confidence,
                    face_bbox=face_bbox,
                    eye_boxes=eye_boxes,
                    is_sleeping=drowsiness_res.is_sleeping,
                    status_label=drowsiness_res.label,
                    drowsiness_confidence=drowsiness_res.confidence,
                    predicted_age=predicted_age,
                )
            )

        summary = self.sleep_analyzer.summarize(persons)
        # Ensure total_people aligns with PersonCounter
        summary.total_people = total_people
        annotated = draw_detections(frame, persons, summary)

        return FrameAnalysisResult(
            annotated_frame=annotated,
            persons=persons,
            summary=summary,
        )
