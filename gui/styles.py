"""Tkinter & ttk styling configuration for the Drowsiness Detection GUI."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from config.constants import (
    GUI_ACCENT_AMBER,
    GUI_ACCENT_BLUE,
    GUI_ACCENT_GREEN,
    GUI_ACCENT_RED,
    GUI_BG_CARD,
    GUI_BG_DARK,
    GUI_BG_PANEL,
    GUI_BORDER,
    GUI_FG_MUTED,
    GUI_FG_PRIMARY,
)

FONT_TITLE = ("Segoe UI", 16, "bold")
FONT_SUBTITLE = ("Segoe UI", 11, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_STAT_VALUE = ("Segoe UI", 22, "bold")


def apply_dark_theme(root: tk.Tk) -> None:
    """Configure dark-mode ttk styles on the root window."""
    root.configure(bg=GUI_BG_DARK)
    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure(".", background=GUI_BG_DARK, foreground=GUI_FG_PRIMARY, font=FONT_BODY)
    style.configure("TFrame", background=GUI_BG_DARK)
    style.configure("Panel.TFrame", background=GUI_BG_PANEL)
    style.configure("Card.TFrame", background=GUI_BG_CARD, relief="flat")

    style.configure("TLabel", background=GUI_BG_DARK, foreground=GUI_FG_PRIMARY, font=FONT_BODY)
    style.configure("Panel.TLabel", background=GUI_BG_PANEL, foreground=GUI_FG_PRIMARY)
    style.configure("Card.TLabel", background=GUI_BG_CARD, foreground=GUI_FG_PRIMARY)
    style.configure("Muted.TLabel", background=GUI_BG_PANEL, foreground=GUI_FG_MUTED, font=FONT_SMALL)

    style.configure(
        "TNotebook",
        background=GUI_BG_DARK,
        borderwidth=0,
    )
    style.configure(
        "TNotebook.Tab",
        background=GUI_BG_PANEL,
        foreground=GUI_FG_MUTED,
        padding=(16, 8),
        font=("Segoe UI", 10, "bold"),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", GUI_BG_CARD)],
        foreground=[("selected", GUI_FG_PRIMARY)],
    )

    style.configure(
        "Primary.TButton",
        background=GUI_ACCENT_BLUE,
        foreground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        padding=(14, 7),
        borderwidth=0,
    )
    style.map("Primary.TButton", background=[("active", "#2563EB"), ("disabled", GUI_BORDER)])

    style.configure(
        "Secondary.TButton",
        background=GUI_BG_CARD,
        foreground=GUI_FG_PRIMARY,
        font=("Segoe UI", 10),
        padding=(12, 7),
        borderwidth=1,
    )
    style.map("Secondary.TButton", background=[("active", GUI_BORDER)])

    style.configure(
        "Danger.TButton",
        background=GUI_ACCENT_RED,
        foreground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        padding=(12, 7),
        borderwidth=0,
    )
    style.map("Danger.TButton", background=[("active", "#DC2626")])

    style.configure(
        "Horizontal.TProgressbar",
        troughcolor=GUI_BG_CARD,
        background=GUI_ACCENT_BLUE,
        thickness=10,
    )


__all__ = [
    "apply_dark_theme",
    "FONT_TITLE",
    "FONT_SUBTITLE",
    "FONT_BODY",
    "FONT_SMALL",
    "FONT_STAT_VALUE",
    "GUI_BG_DARK",
    "GUI_BG_PANEL",
    "GUI_BG_CARD",
    "GUI_FG_PRIMARY",
    "GUI_FG_MUTED",
    "GUI_ACCENT_BLUE",
    "GUI_ACCENT_RED",
    "GUI_ACCENT_GREEN",
    "GUI_ACCENT_AMBER",
    "GUI_BORDER",
]
