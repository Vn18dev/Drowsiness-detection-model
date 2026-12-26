"""Live detection statistics dashboard and report exporter."""

from __future__ import annotations

import json
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Dict, List

from config.constants import PROJECT_ROOT
from gui.styles import (
    FONT_SMALL,
    FONT_STAT_VALUE,
    FONT_SUBTITLE,
    GUI_ACCENT_GREEN,
    GUI_ACCENT_RED,
    GUI_BG_CARD,
    GUI_BG_PANEL,
    GUI_FG_MUTED,
    GUI_FG_PRIMARY,
)
from utils.age_formatter import format_sleeping_ages_summary


class DashboardPanel(ttk.Frame):
    """Right-hand statistics panel showing counts, sleeping ages, and event log."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, style="Panel.TFrame", padding=14)
        self.history: List[Dict[str, Any]] = []

        ttk.Label(self, text="Detection Dashboard", style="Panel.TLabel", font=FONT_SUBTITLE).pack(
            anchor="w", pady=(0, 10)
        )

        # Stat cards
        cards_frame = ttk.Frame(self, style="Panel.TFrame")
        cards_frame.pack(fill="x", pady=(0, 10))

        self.total_var = tk.StringVar(value="0")
        self.sleeping_var = tk.StringVar(value="0")
        self.awake_var = tk.StringVar(value="0")

        self._make_stat_card(cards_frame, "Total People", self.total_var, GUI_FG_PRIMARY).pack(
            fill="x", pady=4
        )
        self._make_stat_card(cards_frame, "Sleeping", self.sleeping_var, GUI_ACCENT_RED).pack(
            fill="x", pady=4
        )
        self._make_stat_card(cards_frame, "Awake", self.awake_var, GUI_ACCENT_GREEN).pack(
            fill="x", pady=4
        )

        # Sleeping ages card
        ages_card = tk.Frame(self, bg=GUI_BG_CARD, padx=12, pady=10)
        ages_card.pack(fill="x", pady=(6, 10))
        tk.Label(
            ages_card,
            text="Sleeping People Ages",
            bg=GUI_BG_CARD,
            fg=GUI_FG_MUTED,
            font=FONT_SMALL,
            anchor="w",
        ).pack(fill="x")
        self.ages_var = tk.StringVar(value="None")
        tk.Label(
            ages_card,
            textvariable=self.ages_var,
            bg=GUI_BG_CARD,
            fg=GUI_ACCENT_RED,
            font=("Segoe UI", 10, "bold"),
            wraplength=240,
            justify="left",
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        # Event log
        ttk.Label(self, text="Detection Log", style="Panel.TLabel", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", pady=(6, 4)
        )
        self.log_box = tk.Listbox(
            self,
            bg=GUI_BG_CARD,
            fg=GUI_FG_PRIMARY,
            font=FONT_SMALL,
            borderwidth=0,
            highlightthickness=0,
            height=12,
        )
        self.log_box.pack(fill="both", expand=True, pady=(0, 10))

        # Action buttons
        btn_row = ttk.Frame(self, style="Panel.TFrame")
        btn_row.pack(fill="x")
        ttk.Button(
            btn_row,
            text="Export Report",
            style="Primary.TButton",
            command=self.export_report,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(
            btn_row,
            text="Clear Log",
            style="Secondary.TButton",
            command=self.clear_log,
        ).pack(side="right", fill="x", expand=True, padx=(4, 0))

    def _make_stat_card(
        self,
        parent: tk.Misc,
        title: str,
        value_var: tk.StringVar,
        value_color: str,
    ) -> tk.Frame:
        card = tk.Frame(parent, bg=GUI_BG_CARD, padx=12, pady=8)
        tk.Label(
            card,
            text=title,
            bg=GUI_BG_CARD,
            fg=GUI_FG_MUTED,
            font=FONT_SMALL,
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            card,
            textvariable=value_var,
            bg=GUI_BG_CARD,
            fg=value_color,
            font=FONT_STAT_VALUE,
            anchor="w",
        ).pack(fill="x")
        return card

    def update_stats(
        self,
        total_people: int,
        sleeping_count: int,
        awake_count: int,
        sleeping_ages: List[int],
        source: str = "Image",
    ) -> None:
        """Update dashboard counters and append an entry to the detection log."""
        self.total_var.set(str(total_people))
        self.sleeping_var.set(str(sleeping_count))
        self.awake_var.set(str(awake_count))
        self.ages_var.set(format_sleeping_ages_summary(sleeping_ages))

        ts = datetime.now().strftime("%H:%M:%S")
        ages_str = ", ".join(str(a) for a in sleeping_ages) if sleeping_ages else "-"
        entry_text = f"[{ts}] {source}: Total={total_people}, Sleep={sleeping_count}, Ages=[{ages_str}]"
        self.log_box.insert(0, entry_text)
        if self.log_box.size() > 100:
            self.log_box.delete(100, tk.END)

        self.history.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "source": source,
                "total_people": total_people,
                "sleeping_count": sleeping_count,
                "awake_count": awake_count,
                "sleeping_ages": sleeping_ages,
            }
        )

    def clear_log(self) -> None:
        self.log_box.delete(0, tk.END)
        self.history.clear()

    def export_report(self) -> None:
        if not self.history:
            messagebox.showinfo("Export Report", "No detections recorded yet.", parent=self)
            return
        reports_dir = PROJECT_ROOT / "outputs" / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_file = reports_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        messagebox.showinfo("Export Complete", f"Report saved to:\n{out_file}", parent=self)
