"""Main application entry point for Vehicle Drowsiness & Age Detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Vehicle Drowsiness & Age Detection System")
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to run headless detection on a single image instead of launching the GUI.",
    )
    args = parser.parse_args()

    if args.image is not None:
        from detection.pipeline import DrowsinessPipeline
        from utils.image_utils import load_image_bgr, save_image_bgr

        pipeline = DrowsinessPipeline()
        img = load_image_bgr(args.image)
        res = pipeline.process_frame(img)
        out_path = PROJECT_ROOT / "outputs" / "images" / f"cli_{args.image.name}"
        save_image_bgr(out_path, res.annotated_frame)
        print(
            f"Total People: {res.summary.total_people} | "
            f"Sleeping: {res.summary.sleeping_count} | "
            f"Awake: {res.summary.awake_count} | "
            f"Sleeping Ages: {res.summary.sleeping_ages}"
        )
        print(f"Saved annotated image to: {out_path}")
        return

    from gui.main_window import MainWindow

    app = MainWindow()
    app.run()


if __name__ == "__main__":
    main()
