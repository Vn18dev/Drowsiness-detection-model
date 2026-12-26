"""Pop-up notification alerts for sleeping person detections."""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import messagebox
from typing import List

from gui.styles import (
    FONT_BODY,
    FONT_SUBTITLE,
    GUI_ACCENT_RED,
    GUI_BG_CARD,
    GUI_BG_DARK,
    GUI_FG_PRIMARY,
)
from utils.age_formatter import format_age


class AlertCooldown:
    """Prevents repeated pop-up alerts from firing too frequently during video playback."""

    def __init__(self, cooldown_seconds: float = 5.0) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_time: float = 0.0

    def can_trigger(self) -> bool:
        now = time.monotonic()
        if now - self._last_alert_time >= self.cooldown_seconds:
            self._last_alert_time = now
            return True
        return False

    def reset(self) -> None:
        self._last_alert_time = 0.0


def build_alert_message(sleeping_count: int, sleeping_ages: List[int], source: str = "Image") -> str:
    """Format a clear pop-up message containing sleeping count and predicted ages."""
    person_word = "person" if sleeping_count == 1 else "people"
    lines = [
        f"ALERT ({source}): {sleeping_count} sleeping {person_word} detected!",
        "",
        "Predicted Age(s) of Sleeping Individual(s):",
    ]
    if sleeping_ages:
        for idx, age in enumerate(sleeping_ages, start=1):
            lines.append(f"  • Person #{idx}: {format_age(age, include_bracket=True)}")
    else:
        lines.append("  • Age unavailable")
    return "\n".join(lines)


def show_drowsiness_alert(
    parent: tk.Misc,
    sleeping_count: int,
    sleeping_ages: List[int],
    source: str = "Image",
    use_custom_dialog: bool = True,
) -> None:
    """Display a pop-up alert window reporting sleeping count and predicted ages."""
    if sleeping_count <= 0:
        return

    msg = build_alert_message(sleeping_count, sleeping_ages, source=source)

    if not use_custom_dialog:
        messagebox.showwarning("Drowsiness Alert!", msg, parent=parent)
        return

    dialog = tk.Toplevel(parent)
    dialog.title("Drowsiness Alert!")
    dialog.configure(bg=GUI_BG_DARK)
    dialog.resizable(False, False)
    dialog.transient(parent.winfo_toplevel())
    dialog.grab_set()

    # Center relative to parent
    dialog.update_idletasks()
    w, h = 420, 240
    px = parent.winfo_rootx() + max(0, (parent.winfo_width() - w) // 2)
    py = parent.winfo_rooty() + max(0, (parent.winfo_height() - h) // 2)
    dialog.geometry(f"{w}x{h}+{px}+{py}")

    banner = tk.Frame(dialog, bg=GUI_ACCENT_RED, height=44)
    banner.pack(fill="x")
    banner.pack_propagate(False)
    tk.Label(
        banner,
        text="⚠  SLEEPING PERSON DETECTED",
        bg=GUI_ACCENT_RED,
        fg="#FFFFFF",
        font=FONT_SUBTITLE,
    ).pack(pady=10)

    body = tk.Frame(dialog, bg=GUI_BG_CARD, padx=18, pady=14)
    body.pack(fill="both", expand=True, padx=12, pady=12)

    tk.Label(
        body,
        text=msg,
        bg=GUI_BG_CARD,
        fg=GUI_FG_PRIMARY,
        font=FONT_BODY,
        justify="left",
        anchor="w",
    ).pack(fill="both", expand=True)

    btn = tk.Button(
        dialog,
        text="Acknowledge",
        command=dialog.destroy,
        bg=GUI_ACCENT_RED,
        fg="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        padx=18,
        pady=6,
        cursor="hand2",
    )
    btn.pack(pady=(0, 12))
    dialog.bind("<Return>", lambda _e: dialog.destroy())
    dialog.bind("<Escape>", lambda _e: dialog.destroy())
