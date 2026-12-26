"""Video upload, side-by-side preview, and drowsiness detection tab."""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
from PIL import ImageTk

from config.constants import DEFAULT_ALERT_COOLDOWN_SEC, PROJECT_ROOT
from detection.pipeline import DrowsinessPipeline, FrameAnalysisResult
from gui.alerts import AlertCooldown, show_drowsiness_alert
from gui.dashboard import DashboardPanel
from gui.styles import FONT_SMALL, FONT_SUBTITLE, GUI_BG_CARD, GUI_FG_MUTED
from utils.image_utils import resize_for_preview
from utils.video_utils import create_video_writer, get_video_metadata


class VideoTab(ttk.Frame):
    """GUI tab for uploading a video, previewing input & detection frames, and exporting."""

    def __init__(
        self,
        parent: tk.Misc,
        pipeline: DrowsinessPipeline,
        dashboard: DashboardPanel,
    ) -> None:
        super().__init__(parent, padding=12)
        self.pipeline = pipeline
        self.dashboard = dashboard

        self.video_path: Optional[Path] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.writer: Optional[cv2.VideoWriter] = None
        self.saved_video_path: Optional[Path] = None

        self.is_playing = False
        self.is_paused = False
        self.total_frames = 0
        self.current_frame_idx = 0
        self.fps = 25.0
        self.process_every_n = int(
            self.pipeline.config.get("detection", {}).get("process_every_n_frames", 2)
        )
        cooldown_sec = float(
            self.pipeline.config.get("detection", {}).get(
                "alert_cooldown_seconds", DEFAULT_ALERT_COOLDOWN_SEC
            )
        )
        self.alert_cooldown = AlertCooldown(cooldown_seconds=cooldown_sec)
        self.last_result: Optional[FrameAnalysisResult] = None

        self._input_photo: Optional[ImageTk.PhotoImage] = None
        self._output_photo: Optional[ImageTk.PhotoImage] = None
        self._after_id: Optional[str] = None

        self.save_video_var = tk.BooleanVar(value=False)
        self._build_ui()

    def _build_ui(self) -> None:
        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(0, 8))

        ttk.Button(
            controls,
            text="Upload Video",
            style="Primary.TButton",
            command=self.browse_video,
        ).pack(side="left", padx=(0, 8))

        ttk.Button(
            controls,
            text="Load Sample Video",
            style="Secondary.TButton",
            command=self.load_sample_video,
        ).pack(side="left", padx=(0, 8))

        self.play_btn = ttk.Button(
            controls,
            text="Play & Detect",
            style="Primary.TButton",
            command=self.start_or_resume,
            state="disabled",
        )
        self.play_btn.pack(side="left", padx=(0, 6))

        self.pause_btn = ttk.Button(
            controls,
            text="Pause",
            style="Secondary.TButton",
            command=self.pause_video,
            state="disabled",
        )
        self.pause_btn.pack(side="left", padx=(0, 6))

        self.stop_btn = ttk.Button(
            controls,
            text="Stop",
            style="Danger.TButton",
            command=self.stop_video,
            state="disabled",
        )
        self.stop_btn.pack(side="left", padx=(0, 10))

        ttk.Checkbutton(
            controls,
            text="Save Annotated Video",
            variable=self.save_video_var,
        ).pack(side="left")

        self.status_label = ttk.Label(controls, text="No video selected", style="Muted.TLabel")
        self.status_label.pack(side="right", padx=6)

        # Progress bar
        self.progress = ttk.Progressbar(self, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(0, 10))

        # Side-by-side preview panes
        previews = ttk.Frame(self)
        previews.pack(fill="both", expand=True)
        previews.columnconfigure(0, weight=1)
        previews.columnconfigure(1, weight=1)
        previews.rowconfigure(0, weight=1)

        self.input_canvas = self._create_preview_box(previews, "Input Video Preview", col=0)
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
            text="Video preview will appear here",
            bg="#10131A",
            fg=GUI_FG_MUTED,
            font=FONT_SMALL,
            anchor="center",
        )
        display.pack(fill="both", expand=True)
        return display

    def browse_video(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Vehicle Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if file_path:
            self._load_video(Path(file_path))

    def load_sample_video(self) -> None:
        sample = PROJECT_ROOT / "assets" / "sample_media" / "sample.mp4"
        if not sample.exists():
            messagebox.showwarning("Sample Missing", f"Sample video not found:\n{sample}", parent=self)
            return
        self._load_video(sample)

    def _load_video(self, path: Path) -> None:
        self.stop_video()
        try:
            meta = get_video_metadata(path)
        except Exception as exc:
            messagebox.showerror("Video Error", str(exc), parent=self)
            return

        self.video_path = path
        self.total_frames = max(1, meta.frame_count)
        self.fps = meta.fps
        self.current_frame_idx = 0
        self.progress["value"] = 0
        self.status_label.config(text=f"{path.name} ({meta.width}x{meta.height}, {meta.fps:.1f} FPS)")

        # Show first frame in Input Video Preview
        cap = cv2.VideoCapture(str(path))
        ok, first_frame = cap.read()
        cap.release()
        if ok and first_frame is not None:
            pil_in = resize_for_preview(first_frame, max_size=(460, 400))
            self._input_photo = ImageTk.PhotoImage(pil_in)
            self.input_canvas.config(image=self._input_photo, text="")
            self.output_canvas.config(image="", text="Click 'Play & Detect' to start")

        self.play_btn.config(state="normal")
        self.pause_btn.config(state="disabled")
        self.stop_btn.config(state="disabled")

    def start_or_resume(self) -> None:
        if self.video_path is None:
            return

        if self.is_paused and self.cap is not None:
            self.is_paused = False
            self.is_playing = True
            self.play_btn.config(state="disabled")
            self.pause_btn.config(state="normal")
            self._schedule_next_frame()
            return

        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open video file.", parent=self)
            return

        self.current_frame_idx = 0
        self.last_result = None
        self.alert_cooldown.reset()

        if self.save_video_var.get():
            meta = get_video_metadata(self.video_path)
            out_dir = PROJECT_ROOT / "outputs" / "videos"
            out_file = out_dir / f"detected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            self.saved_video_path = out_file
            self.writer = create_video_writer(out_file, (meta.width, meta.height), fps=meta.fps)
        else:
            self.writer = None
            self.saved_video_path = None

        self.is_playing = True
        self.is_paused = False
        self.play_btn.config(state="disabled")
        self.pause_btn.config(state="normal")
        self.stop_btn.config(state="normal")
        self._schedule_next_frame()

    def pause_video(self) -> None:
        self.is_paused = True
        self.is_playing = False
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None
        self.play_btn.config(state="normal")
        self.pause_btn.config(state="disabled")

    def stop_video(self) -> None:
        self.is_playing = False
        self.is_paused = False
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            if self.saved_video_path is not None:
                messagebox.showinfo(
                    "Video Saved",
                    f"Annotated video saved to:\n{self.saved_video_path}",
                    parent=self,
                )
                self.saved_video_path = None

        if self.video_path is not None:
            self.play_btn.config(state="normal")
        self.pause_btn.config(state="disabled")
        self.stop_btn.config(state="disabled")

    def _schedule_next_frame(self) -> None:
        if not self.is_playing:
            return
        delay_ms = max(10, int(1000.0 / max(1.0, self.fps)))
        self._after_id = self.after(delay_ms, self._process_next_frame)

    def _process_next_frame(self) -> None:
        if not self.is_playing or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.stop_video()
            self.progress["value"] = 100
            return

        self.current_frame_idx += 1
        pct = min(100.0, (self.current_frame_idx / max(1, self.total_frames)) * 100.0)
        self.progress["value"] = pct

        # Update input preview
        pil_in = resize_for_preview(frame, max_size=(460, 400))
        self._input_photo = ImageTk.PhotoImage(pil_in)
        self.input_canvas.config(image=self._input_photo, text="")

        # Run pipeline every N frames for smooth playback
        if self.last_result is None or (self.current_frame_idx % max(1, self.process_every_n) == 0):
            result = self.pipeline.process_frame(frame)
            self.last_result = result
            annotated = result.annotated_frame

            s = result.summary
            self.dashboard.update_stats(
                total_people=s.total_people,
                sleeping_count=s.sleeping_count,
                awake_count=s.awake_count,
                sleeping_ages=s.sleeping_ages,
                source=f"Video f{self.current_frame_idx}",
            )

            if s.sleeping_count > 0 and self.alert_cooldown.can_trigger():
                # Pause briefly while user acknowledges alert, or show non-blocking
                show_drowsiness_alert(
                    self,
                    sleeping_count=s.sleeping_count,
                    sleeping_ages=s.sleeping_ages,
                    source=f"Video Frame {self.current_frame_idx}",
                )
        else:
            annotated = self.last_result.annotated_frame

        if self.writer is not None:
            self.writer.write(annotated)

        pil_out = resize_for_preview(annotated, max_size=(460, 400))
        self._output_photo = ImageTk.PhotoImage(pil_out)
        self.output_canvas.config(image=self._output_photo, text="")

        self._schedule_next_frame()
