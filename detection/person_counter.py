"""Total people counter utility."""

from __future__ import annotations

from typing import Sequence

from models.person_detection.detector import PersonDetection


class PersonCounter:
    """Counts total detected people in a frame."""

    @staticmethod
    def count(detections: Sequence[PersonDetection]) -> int:
        """Return the number of detected people."""
        return len(detections)
