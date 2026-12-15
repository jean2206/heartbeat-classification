"""Fenêtre de chronométrage pour la soutenance Streamlit."""

import math
import tkinter as tk
from tkinter import messagebox, ttk

from .clock import WARNING_SECONDS, Section, Stopwatch, load_schedule, pace_status, planned_section, section_elapsed
from .streamlit_state import ROOT, read_active_tab


BACKGROUND = "#101923"
PANEL = "#17232e"
CURRENT_ROW = "#203444"
LATE_ROW = "#342530"
BORDER = "#344754"
TEXT = "#e8f0f3"
MUTED = "#a9bdc9"
GREEN = "#6edbc3"
ORANGE = "#ffc075"
RED = "#ff8594"
COMPLETED = "#438978"
STATUS_COLORS = {"idle": MUTED, "on_time": GREEN, "warning": ORANGE, "late": RED}

FONT = "Segoe UI"
TIME_FONT = "Consolas"


def format_time(seconds: float) -> str:
    minutes, seconds_left = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds_left:02d}"


def label(parent, text="", *, size=14, color=TEXT, bold=False, background=PANEL, mono=False):
    family = TIME_FONT if mono else FONT
    return tk.Label(
        parent, text=text, fg=color, bg=background, borderwidth=0, anchor="w",
        font=(family, -size, "bold" if bold else "normal"),
    )


class ProgressBar(tk.Canvas):
    def __init__(self, parent, *, height=24):
        super().__init__(parent, width=120, height=height, bg=PANEL, highlightthickness=0, borderwidth=0)
        self.fraction = 0.0
        self.color = GREEN
        self.track = self.create_line(0, 0, 0, 0, width=7, capstyle="round", fill=BORDER)
        self.fill = self.create_line(0, 0, 0, 0, width=7, capstyle="round", state="hidden")
        self.bind("<Configure>", self.draw)

    def show(self, fraction: float, color: str, background: str):
        self.fraction = fraction
        self.color = color
        self.configure(bg=background)
        self.draw()

    def draw(self, _event=None):
        left, right = 6, max(6, self.winfo_width() - 6)
        center = self.winfo_height() / 2
        self.coords(self.track, left, center, right, center)
        self.coords(self.fill, left, center, left + (right - left) * self.fraction, center)
        self.itemconfigure(self.fill, fill=self.color, state="normal" if self.fraction else "hidden")


class TimerWindow:
    def __init__(self, root: tk.Tk, schedule: list[Section]):
        self.root = root
        self.schedule = schedule
        self.indexes = {section.title: index for index, section in enumerate(schedule) if section.tracks_tab}
        self.presentation_end = max(section.end for section in schedule if section.tracks_tab)
        self.total_duration = schedule[-1].end
        self.clock = Stopwatch()
        root.title("Chronomètre de soutenance")
        root.geometry("820x730")
        root.minsize(630, 680)
        root.configure(bg=BACKGROUND)

        styles = ttk.Style(root)
        styles.theme_use("clam")
        styles.configure(
            "Timer.TButton", font=(FONT, -14, "bold"), padding=(16, 8),
            foreground=TEXT, background=CURRENT_ROW, borderwidth=1, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, focuscolor=GREEN,
        )
        styles.map("Timer.TButton", foreground=[("disabled", MUTED)], background=[("active", BORDER)])
        styles.configure("Primary.Timer.TButton", foreground=BACKGROUND, background=GREEN)
        styles.map("Primary.Timer.TButton", background=[("disabled", CURRENT_ROW), ("active", "#98ecd9")])

        main = tk.Frame(root, bg=BACKGROUND, padx=22, pady=17)
        main.pack(fill="both", expand=True)
        header = tk.Frame(main, bg=BACKGROUND)
        header.pack(fill="x", pady=(0, 13))
        label(header, "Chronomètre de soutenance", size=24, bold=True, background=BACKGROUND).pack(side="left")
        self.status_text = label(header, size=14, bold=True, background=BACKGROUND)
        self.status_text.pack(side="right")
        lamp = tk.Canvas(header, width=16, height=16, bg=BACKGROUND, highlightthickness=0)
        lamp.pack(side="right", padx=(0, 5))
        self.lamp = lamp
        self.lamp_dot = lamp.create_oval(3, 3, 13, 13, fill=MUTED, outline="")

        summary = tk.Frame(main, bg=PANEL, padx=15, pady=12)
        summary.pack(fill="x", pady=(0, 12))
        _, self.elapsed = self.make_metric(summary, 0, "Temps écoulé", mono=True)
        self.remaining_caption, self.phase_remaining = self.make_metric(summary, 1, "Reste · Présentation", mono=True)
        _, self.planned_title = self.make_metric(summary, 2, "Partie prévue", size=20)
        self.part_remaining = label(summary, size=13, color=MUTED)
        self.part_remaining.grid(row=2, column=2, sticky="w")
        self.overall_progress = ProgressBar(summary, height=13)
        self.overall_progress.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        for column, weight in enumerate((2, 2, 3)):
            summary.columnconfigure(column, weight=weight, uniform="metric")

        controls = tk.Frame(main, bg=BACKGROUND)
        controls.pack(fill="x", pady=(0, 12))
        self.start_button = ttk.Button(controls, text="Démarrer", style="Primary.Timer.TButton", command=self.start)
        self.start_button.pack(side="left", padx=(0, 8))
        self.reset_button = ttk.Button(controls, text="Réinitialiser", style="Timer.TButton", command=self.reset)
        self.reset_button.pack(side="left")
        self.displayed_title = label(controls, size=13, color=MUTED, background=BACKGROUND)
        self.displayed_title.pack(side="right", padx=(8, 0))

        table = tk.Frame(main, bg=PANEL, padx=12, pady=4)
        table.pack(fill="both", expand=True)
        table.columnconfigure(0, minsize=155)
        table.columnconfigure(3, weight=1)
        for column, title in enumerate(("Partie", "Durée", "Fin prévue", "Progression", "Écoulé")):
            heading = label(table, title, size=12, bold=True, color=MUTED)
            heading.grid(row=0, column=column, sticky="nsew", ipady=5, ipadx=6)

        self.rows = []
        for row, section in enumerate(schedule, start=1):
            part = label(table, section.title, bold=True)
            budget = label(table, format_time(section.duration), color=MUTED, mono=True)
            deadline = label(table, format_time(section.end), color=MUTED, mono=True)
            progress = ProgressBar(table)
            spent = label(table, mono=True)
            widgets = (part, budget, deadline, progress, spent)
            for column, widget in enumerate(widgets):
                widget.grid(row=row, column=column, sticky="nsew", ipadx=6, pady=(0, 1))
            table.rowconfigure(row, weight=1, minsize=27)
            self.rows.append(widgets)

        self.tick()

    @staticmethod
    def make_metric(parent, column: int, title: str, *, size=32, mono=False):
        caption = label(parent, title, size=12, color=MUTED, bold=True)
        caption.grid(row=0, column=column, sticky="w", pady=(0, 3))
        value = label(parent, size=size, bold=True, mono=mono)
        value.grid(row=1, column=column, sticky="w")
        return caption, value

    def start(self):
        self.clock.start()
        self.refresh()

    def reset(self):
        self.clock.reset()
        self.refresh()

    def tick(self):
        self.refresh()
        self.root.after(200, self.tick)

    def refresh(self):
        elapsed = self.clock.elapsed
        planned = planned_section(self.schedule, elapsed)
        displayed_title = read_active_tab()
        displayed = self.indexes.get(displayed_title) if displayed_title is not None else None
        in_presentation = elapsed < self.presentation_end
        phase_end = self.presentation_end if in_presentation else self.total_duration
        phase_remaining = phase_end - elapsed
        active = self.schedule[planned] if planned is not None else None
        remaining = active.end - elapsed if active is not None else 0
        compared = displayed if in_presentation else planned
        status, tone = pace_status(planned, compared, self.clock.started, remaining)
        status_color = STATUS_COLORS[tone]
        self.status_text.configure(text=status, fg=status_color)
        self.lamp.itemconfigure(self.lamp_dot, fill=status_color)

        self.elapsed.configure(text=format_time(elapsed))
        if phase_remaining < 0:
            countdown = f"+{format_time(-phase_remaining)}"
        else:
            countdown = format_time(math.ceil(phase_remaining))
        self.remaining_caption.configure(text="Reste · Présentation" if in_presentation else "Reste · Questions")
        self.phase_remaining.configure(text=countdown, fg=RED if phase_remaining <= 0 else TEXT)
        self.overall_progress.show(min(elapsed / self.total_duration, 1), RED if planned is None else GREEN, PANEL)
        self.planned_title.configure(text=active.title if active is not None else "Fin du plan")
        self.part_remaining.configure(text=f"{format_time(math.ceil(remaining))} restantes" if active else "Temps prévu écoulé")
        self.displayed_title.configure(text=f"Onglet Streamlit   {displayed_title if displayed is not None else '—'}")
        self.start_button.configure(state="disabled" if self.clock.started else "normal")
        self.reset_button.configure(state="normal" if self.clock.started else "disabled")

        for index, (section, widgets) in enumerate(zip(self.schedule, self.rows, strict=True)):
            part, budget, deadline, progress, spent = widgets
            used = section_elapsed(section, elapsed)
            current = index == planned
            overdue = in_presentation and tone == "late" and index == displayed
            end_overrun = planned is None and index == len(self.schedule) - 1
            background = LATE_ROW if overdue else CURRENT_ROW if current else PANEL
            for item in (part, budget, deadline, spent):
                item.configure(bg=background)
            part.configure(fg=RED if overdue else TEXT)
            spent.configure(text=format_time(used) if elapsed >= section.start else "—")
            color = COMPLETED
            if overdue or end_overrun:
                color = RED
            elif current:
                color = ORANGE if remaining <= WARNING_SECONDS else GREEN
            progress.show(used / section.duration, color, background)


def main():
    root = tk.Tk()
    try:
        schedule = load_schedule(ROOT / "streamlit" / "speech.md")
    except (OSError, ValueError) as error:
        root.withdraw()
        messagebox.showerror("Chronomètre de soutenance", str(error), parent=root)
        root.destroy()
        return
    TimerWindow(root, schedule)
    root.mainloop()


if __name__ == "__main__":
    main()
