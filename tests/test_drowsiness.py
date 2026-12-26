"""Unit tests for DrowsinessClassifier."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.constants import LABEL_AWAKE, LABEL_SLEEPING
from models.drowsiness_detection.classifier import DrowsinessClassifier


class TestDrowsinessClassifier(unittest.TestCase):
    def test_predict_returns_valid_result(self):
        clf = DrowsinessClassifier()
        crop = np.full((128, 128, 3), 120, dtype=np.uint8)
        res = clf.predict(crop, eyes_detected_count=0, eye_openness_score=0.2)
        self.assertIn(res.label, (LABEL_AWAKE, LABEL_SLEEPING))
        self.assertGreaterEqual(res.sleep_probability, 0.0)
        self.assertLessEqual(res.sleep_probability, 1.0)
        self.assertTrue(res.is_sleeping)

    def test_open_eyes_predicts_awake_in_heuristic(self):
        clf = DrowsinessClassifier()
        if not clf.has_trained_weights:
            crop = np.full((128, 128, 3), 180, dtype=np.uint8)
            res = clf.predict(crop, eyes_detected_count=2, eye_openness_score=0.8)
            self.assertFalse(res.is_sleeping)
            self.assertEqual(res.label, LABEL_AWAKE)


if __name__ == "__main__":
    unittest.main()
