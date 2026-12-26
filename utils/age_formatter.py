"""Formatting helpers for predicted ages and age brackets."""

from __future__ import annotations

from typing import List

from config.constants import AGE_BRACKETS


def get_age_bracket(age: int) -> str:
    """Return human-readable bracket name for a given age."""
    for low, high, label in AGE_BRACKETS:
        if low <= age <= high:
            return label
    return "Adult"


def format_age(age: int, include_bracket: bool = True) -> str:
    """Format an integer age into a display string."""
    if include_bracket:
        return f"~{age} yrs ({get_age_bracket(age)})"
    return f"~{age} yrs"


def format_sleeping_ages_summary(ages: List[int]) -> str:
    """Format a list of sleeping people's ages for alerts and dashboards."""
    if not ages:
        return "None"
    return ", ".join(format_age(a, include_bracket=True) for a in ages)
