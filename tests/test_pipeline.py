"""Integration tests for DrowsinessPipeline and alert formatting."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.pipeline import DrowsinessPipeline
from gui.alerts import build_alert_message


class TestPipeline(unittest.TestCase):
    def test_process_frame_output_shape(self):
        pipeline = DrowsinessPipeline()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        result = pipeline.process_frame(frame)
        self.assertEqual(result.annotated_frame.shape, frame.shape)
        self.assertEqual(result.summary.total_people, len(result.persons))
        self.assertEqual(
            result.summary.total_people,
            result.summary.sleeping_count + result.summary.awake_count,
        )

    def test_alert_message_contains_count_and_ages(self):
        msg = build_alert_message(sleeping_count=2, sleeping_ages=[24, 41], source="Image")
        self.assertIn("2 sleeping people", msg)
        self.assertIn("24", msg)
        self.assertIn("41", msg)


if __name__ == "__main__":
    unittest.main()
