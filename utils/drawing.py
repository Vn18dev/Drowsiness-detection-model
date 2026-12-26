"""OpenCV drawing utilities for bounding boxes, age labels, and HUD overlays."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from config.constants import (
    COLOR_AWAKE_BGR,
    COLOR_EYE_BGR,
    COLOR_FACE_BGR,
    COLOR_SLEEPING_BGR,
    COLOR_TEXT_BG_DARK,
    COLOR_WHITE,
)
from utils.age_formatter import format_age


def draw_detections(
    frame: np.ndarray,
    persons: Sequence[Any],
    summary: Any,
    draw_faces: bool = True,
    draw_eyes: bool = True,
) -> np.ndarray:
    """Draw person bounding boxes (red if sleeping, green if awake), age labels, and summary HUD."""
    canvas = frame.copy()

    for person in persons:
        x1, y1, x2, y2 = person.bbox
        is_sleeping = bool(person.is_sleeping)
        color = COLOR_SLEEPING_BGR if is_sleeping else COLOR_AWAKE_BGR
        thickness = 3 if is_sleeping else 2

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        if draw_faces and getattr(person, "face_bbox", None) is not None:
            fx1, fy1, fx2, fy2 = person.face_bbox
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), COLOR_FACE_BGR, 1)

        if draw_eyes and getattr(person, "eye_boxes", None):
            for ex1, ey1, ex2, ey2 in person.eye_boxes:
                cv2.rectangle(canvas, (ex1, ey1), (ex2, ey2), COLOR_EYE_BGR, 1)

        if is_sleeping:
            age_text = (
                format_age(person.predicted_age, include_bracket=False)
                if person.predicted_age is not None
                else "N/A"
            )
            label = f"#{person.person_id} SLEEPING | Age: {age_text}"
        else:
            label = f"#{person.person_id} Awake ({person.drowsiness_confidence:.0%})"

        _draw_label_badge(canvas, label, x1, max(22, y1), bg_color=color)

    # Top-left summary HUD
    hud_lines = [
        f"Total People: {summary.total_people}",
        f"Sleeping: {summary.sleeping_count}  |  Awake: {summary.awake_count}",
    ]
    if summary.sleeping_ages:
        ages_str = ", ".join(str(a) for a in summary.sleeping_ages)
        hud_lines.append(f"Sleeping Ages: {ages_str}")

    _draw_hud(canvas, hud_lines, alert_active=summary.sleeping_count > 0)
    return canvas


def _draw_label_badge(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - th - baseline - 8)
    bottom = top + th + baseline + 8
    right = min(img.shape[1], x + tw + 10)

    cv2.rectangle(img, (x, top), (right, bottom), bg_color, -1)
    cv2.putText(
        img,
        text,
        (x + 5, bottom - baseline - 4),
        font,
        scale,
        COLOR_WHITE,
        thickness,
        cv2.LINE_AA,
    )


def _draw_hud(
    img: np.ndarray,
    lines: list[str],
    alert_active: bool = False,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.60
    thickness = 2
    pad = 10
    line_height = 24

    max_w = 0
    for line in lines:
        (tw, _), _ = cv2.getTextSize(line, font, scale, thickness)
        max_w = max(max_w, tw)

    box_w = max_w + pad * 2
    box_h = len(lines) * line_height + pad * 2

    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), COLOR_TEXT_BG_DARK, -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

    border_color = COLOR_SLEEPING_BGR if alert_active else COLOR_AWAKE_BGR
    cv2.rectangle(img, (10, 10), (10 + box_w, 10 + box_h), border_color, 2)

    for idx, line in enumerate(lines):
        y_pos = 10 + pad + (idx + 1) * line_height - 5
        text_color = COLOR_SLEEPING_BGR if (alert_active and idx == 1) else COLOR_WHITE
        cv2.putText(
            img,
            line,
            (10 + pad, y_pos),
            font,
            scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )
