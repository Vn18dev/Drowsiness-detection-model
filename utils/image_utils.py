"""Image I/O and Tkinter/PIL conversion helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image from disk as a BGR numpy array."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image from: {path}")
    return img


def save_image_bgr(path: str | Path, img_bgr: np.ndarray) -> Path:
    """Save a BGR numpy array to disk, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), img_bgr)
    if not ok:
        raise IOError(f"Failed to write image to: {out_path}")
    return out_path


def bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR image to a PIL RGB Image."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def resize_for_preview(
    img_bgr: np.ndarray,
    max_size: Tuple[int, int] = (520, 380),
) -> Image.Image:
    """Resize a BGR image preserving aspect ratio and return a PIL Image."""
    pil_img = bgr_to_pil(img_bgr)
    pil_img.thumbnail(max_size, Image.Resampling.LANCZOS)
    return pil_img
