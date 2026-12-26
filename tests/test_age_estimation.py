"""Unit tests for AgeEstimator and age_formatter."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.age_detection.estimator import AgeEstimator
from utils.age_formatter import format_age, format_sleeping_ages_summary


class TestAgeEstimation(unittest.TestCase):
    def test_age_prediction_in_range(self):
        estimator = AgeEstimator()
        crop = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        pred = estimator.predict(crop)
        self.assertGreaterEqual(pred.age, 1)
        self.assertLessEqual(pred.age, 95)

    def test_age_formatting(self):
        self.assertIn("25", format_age(25))
        self.assertEqual(format_sleeping_ages_summary([]), "None")


if __name__ == "__main__":
    unittest.main()
