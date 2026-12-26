"""Video I/O helpers for reading metadata and writing annotated videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2


@dataclass
class VideoMetadata:
    """Basic properties of a video file."""

    width: int
    height: int
    fps: float
    frame_count: int


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect video dimensions, FPS, and total frame count."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoMetadata(width=width, height=height, fps=fps, frame_count=frame_count)
    finally:
        cap.release()


def create_video_writer(
    output_path: str | Path,
    frame_size: Tuple[int, int],
    fps: float = 25.0,
) -> cv2.VideoWriter:
    """Create an MP4 VideoWriter."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise IOError(f"Could not open VideoWriter for: {out_path}")
    return writer
