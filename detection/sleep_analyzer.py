"""Sleeping people counter and summary analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence


@dataclass
class SleepSummary:
    """Aggregated sleep analysis for a frame or image."""

    total_people: int
    sleeping_count: int
    awake_count: int
    sleeping_ages: List[int]


class SleepAnalyzer:
    """Analyzes per-person detection records to summarize sleeping statistics."""

    @staticmethod
    def summarize(person_records: Sequence[object]) -> SleepSummary:
        """Compute total, sleeping, awake counts and list of sleeping people's ages."""
        total = len(person_records)
        sleeping_ages: List[int] = []
        for rec in person_records:
            if getattr(rec, "is_sleeping", False):
                age = getattr(rec, "predicted_age", None)
                if age is not None:
                    sleeping_ages.append(int(age))
        sleeping_count = len(sleeping_ages)
        awake_count = max(0, total - sleeping_count)
        return SleepSummary(
            total_people=total,
            sleeping_count=sleeping_count,
            awake_count=awake_count,
            sleeping_ages=sleeping_ages,
        )
