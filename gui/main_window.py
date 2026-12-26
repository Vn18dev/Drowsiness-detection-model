"""Main Tkinter application window combining Image/Video tabs and Dashboard."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from detection.pipeline import DrowsinessPipeline
from gui.dashboard import DashboardPanel
from gui.image_tab import ImageTab
from gui.styles import FONT_SMALL, FONT_TITLE, GUI_BG_PANEL, apply_dark_theme
from gui.video_tab import VideoTab


class MainWindow:
    """Top-level desktop GUI for Vehicle Drowsiness Detection."""

    def __init__(self, pipeline: DrowsinessPipeline | None = None) -> None:
        self.root = tk.Tk()
        self.root.title("Vehicle Drowsiness & Age Detection System")
        self.root.geometry("1280x760")
        self.root.minsize(1024, 640)
        apply_dark_theme(self.root)

        self.pipeline = pipeline or DrowsinessPipeline()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self) -> None:
        # Header bar
        header = tk.Frame(self.root, bg=GUI_BG_PANEL, padx=16, pady=12)
        header.pack(fill="x")

        tk.Label(
            header,
            text="Vehicle Drowsiness & Age Detection",
            bg=GUI_BG_PANEL,
            fg="#F3F5F9",
            font=FONT_TITLE,
        ).pack(side="left")

        d_mode = "CNN" if self.pipeline.drowsiness_classifier.has_trained_weights else "Heuristic"
        a_mode = "CNN" if self.pipeline.age_estimator.has_trained_weights else "Heuristic"
        p_mode = self.pipeline.person_detector.backend.upper()
        status_txt = f"Backends  |  Person: {p_mode}  •  Drowsiness: {d_mode}  •  Age: {a_mode}"

        tk.Label(
            header,
            text=status_txt,
            bg=GUI_BG_PANEL,
            fg="#9AA4B8",
            font=FONT_SMALL,
        ).pack(side="right")

        # Main split area: Left = Notebook (Image/Video), Right = Dashboard
        content = ttk.Frame(self.root, padding=10)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=4)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        self.dashboard = DashboardPanel(content)
        self.dashboard.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        notebook = ttk.Notebook(content)
        notebook.grid(row=0, column=0, sticky="nsew")

        self.image_tab = ImageTab(notebook, self.pipeline, self.dashboard)
        self.video_tab = VideoTab(notebook, self.pipeline, self.dashboard)

        notebook.add(self.image_tab, text="  Image Detection  ")
        notebook.add(self.video_tab, text="  Video Detection  ")

    def _on_close(self) -> None:
        self.video_tab.stop_video()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
