"""Image upload, preview, and drowsiness detection tab."""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import numpy as np
from PIL import ImageTk

from config.constants import PROJECT_ROOT
from detection.pipeline import DrowsinessPipeline, FrameAnalysisResult
from gui.alerts import show_drowsiness_alert
from gui.dashboard import DashboardPanel
from gui.styles import FONT_SMALL, FONT_SUBTITLE, GUI_BG_CARD, GUI_FG_MUTED
from utils.image_utils import load_image_bgr, resize_for_preview, save_image_bgr


class ImageTab(ttk.Frame):
    """GUI tab for uploading an image, previewing it, and running drowsiness detection."""

    def __init__(
        self,
        parent: tk.Misc,
        pipeline: DrowsinessPipeline,
        dashboard: DashboardPanel,
    ) -> None:
        super().__init__(parent, padding=12)
        self.pipeline = pipeline
        self.dashboard = dashboard

        self.current_image_path: Optional[Path] = None
        self.input_bgr: Optional[np.ndarray] = None
        self.last_result: Optional[FrameAnalysisResult] = None
        self._input_photo: Optional[ImageTk.PhotoImage] = None
        self._output_photo: Optional[ImageTk.PhotoImage] = None

        self._build_ui()

    def _build_ui(self) -> None:
        # Top control bar
        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(0, 10))

        ttk.Button(
            controls,
            text="Upload Image",
            style="Primary.TButton",
            command=self.browse_image,
        ).pack(side="left", padx=(0, 8))

        ttk.Button(
            controls,
            text="Load Sample Image",
            style="Secondary.TButton",
            command=self.load_sample_image,
        ).pack(side="left", padx=(0, 8))

        self.detect_btn = ttk.Button(
            controls,
            text="Run Detection",
            style="Primary.TButton",
            command=self.run_detection,
            state="disabled",
        )
        self.detect_btn.pack(side="left", padx=(0, 8))

        self.save_btn = ttk.Button(
            controls,
            text="Save Output",
            style="Secondary.TButton",
            command=self.save_output,
            state="disabled",
        )
        self.save_btn.pack(side="left")

        self.file_label = ttk.Label(controls, text="No image selected", style="Muted.TLabel")
        self.file_label.pack(side="right", padx=6)

        # Side-by-side preview panes
        previews = ttk.Frame(self)
        previews.pack(fill="both", expand=True)
        previews.columnconfigure(0, weight=1)
        previews.columnconfigure(1, weight=1)
        previews.rowconfigure(0, weight=1)

        self.input_canvas = self._create_preview_box(previews, "Input Image Preview", col=0)
        self.output_canvas = self._create_preview_box(previews, "Detection Output", col=1)

    def _create_preview_box(self, parent: tk.Misc, title: str, col: int) -> tk.Label:
        frame = tk.Frame(parent, bg=GUI_BG_CARD, padx=10, pady=10)
        frame.grid(row=0, column=col, sticky="nsew", padx=6)
        tk.Label(
            frame,
            text=title,
            bg=GUI_BG_CARD,
            fg="#F3F5F9",
            font=FONT_SUBTITLE,
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        display = tk.Label(
            frame,
            text="Preview will appear here",
            bg="#10131A",
            fg=GUI_FG_MUTED,
            font=FONT_SMALL,
            anchor="center",
        )
        display.pack(fill="both", expand=True)
        return display

    def browse_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Vehicle Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if file_path:
            self._load_image(Path(file_path))

    def load_sample_image(self) -> None:
        sample = PROJECT_ROOT / "assets" / "sample_media" / "sample.jpg"
        if not sample.exists():
            messagebox.showwarning("Sample Missing", f"Sample image not found:\n{sample}", parent=self)
            return
        self._load_image(sample)

    def _load_image(self, path: Path) -> None:
        try:
            self.input_bgr = load_image_bgr(path)
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc), parent=self)
            return

        self.current_image_path = path
        self.last_result = None
        self.file_label.config(text=path.name)
        self.detect_btn.config(state="normal")
        self.save_btn.config(state="disabled")

        pil_preview = resize_for_preview(self.input_bgr, max_size=(460, 420))
        self._input_photo = ImageTk.PhotoImage(pil_preview)
        self.input_canvas.config(image=self._input_photo, text="")
        self.output_canvas.config(image="", text="Click 'Run Detection' to analyze")

    def run_detection(self) -> None:
        if self.input_bgr is None:
            return
        result = self.pipeline.process_frame(self.input_bgr)
        self.last_result = result

        pil_out = resize_for_preview(result.annotated_frame, max_size=(460, 420))
        self._output_photo = ImageTk.PhotoImage(pil_out)
        self.output_canvas.config(image=self._output_photo, text="")
        self.save_btn.config(state="normal")

        s = result.summary
        self.dashboard.update_stats(
            total_people=s.total_people,
            sleeping_count=s.sleeping_count,
            awake_count=s.awake_count,
            sleeping_ages=s.sleeping_ages,
            source=f"Image ({self.current_image_path.name if self.current_image_path else 'input'})",
        )

        if s.sleeping_count > 0:
            show_drowsiness_alert(
                self,
                sleeping_count=s.sleeping_count,
                sleeping_ages=s.sleeping_ages,
                source="Image",
            )

    def save_output(self) -> None:
        if self.last_result is None:
            return
        out_dir = PROJECT_ROOT / "outputs" / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"detected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        out_path = save_image_bgr(out_dir / default_name, self.last_result.annotated_frame)
        messagebox.showinfo("Saved", f"Annotated image saved to:\n{out_path}", parent=self)
