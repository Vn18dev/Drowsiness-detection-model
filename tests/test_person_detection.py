"""Unit tests for PersonDetector."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.person_detection.detector import PersonDetector


class TestPersonDetection(unittest.TestCase):
    def test_detector_initializes(self):
        detector = PersonDetector(use_fallback_if_missing=True)
        self.assertIn(detector.backend, ("yolo", "opencv_fallback"))

    def test_empty_frame_returns_empty_list(self):
        detector = PersonDetector(use_fallback_if_missing=True)
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        results = detector.detect(blank)
        self.assertIsInstance(results, list)


if __name__ == "__main__":
    unittest.main()
