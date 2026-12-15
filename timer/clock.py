"""Planning et chronomètre de la soutenance."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


WARNING_SECONDS = 30
QUESTIONS_SECONDS = 10 * 60


@dataclass(frozen=True)
class Section:
    title: str
    start: int
    end: int
    tracks_tab: bool = True

    @property
    def duration(self) -> int:
        return self.end - self.start


def load_schedule(path: Path) -> list[Section]:
    """Lire les créneaux du tableau de minutage du discours."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(
        (index for index, line in enumerate(lines) if cells(line) == ["Onglet", "Début", "Fin", "Durée"]),
        None,
    )
    if header is None:
        raise ValueError(f"Tableau de minutage introuvable dans {path.name}.")

    schedule = []
    expected_start = 0
    for line in lines[header + 2:]:
        if not line.lstrip().startswith("|"):
            break
        columns = cells(line)
        if len(columns) != 4 or not columns[0]:
            raise ValueError(f"Ligne de minutage invalide dans {path.name}.")
        title, start, end, _ = columns
        section = Section(title, parse_time(start), parse_time(end))
        if section.start != expected_start or section.end <= section.start:
            raise ValueError(f"Vérifier la continuité et la durée du créneau « {title} ».")
        schedule.append(section)
        expected_start = section.end

    if not schedule or len({section.title for section in schedule}) != len(schedule):
        raise ValueError(f"Le tableau de {path.name} doit contenir des parties distinctes.")
    schedule.append(Section("Questions", expected_start, expected_start + QUESTIONS_SECONDS, tracks_tab=False))
    return schedule


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_time(value: str) -> int:
    match = re.fullmatch(r"(\d+):([0-5]\d)", value)
    if match is None:
        raise ValueError(f"Minutage invalide « {value} ». Utiliser le format MM:SS.")
    minutes, seconds = map(int, match.groups())
    return 60 * minutes + seconds


def planned_section(schedule: list[Section], elapsed: float) -> int | None:
    return next((index for index, section in enumerate(schedule) if elapsed < section.end), None)


def section_elapsed(section: Section, elapsed: float) -> float:
    return min(section.duration, max(0, elapsed - section.start))


def pace_status(
    planned: int | None, displayed: int | None, started: bool, remaining: float,
) -> tuple[str, str]:
    if not started:
        return "Prêt", "idle"
    if planned is None:
        return "Temps dépassé", "late"
    if displayed is None:
        return "En attente de Streamlit", "idle"
    if displayed < planned:
        return "En retard", "late"
    if displayed > planned:
        return "En avance", "on_time"
    if remaining <= WARNING_SECONDS:
        return "Fin de partie proche", "warning"
    return "Dans les temps", "on_time"


class Stopwatch:
    def __init__(self, now: Callable[[], float] = time.monotonic):
        self._now = now
        self._started_at: float | None = None

    def reset(self):
        self._started_at = None

    @property
    def started(self) -> bool:
        return self._started_at is not None

    @property
    def elapsed(self) -> float:
        if self._started_at is None:
            return 0.0
        return self._now() - self._started_at

    def start(self):
        if self._started_at is None:
            self._started_at = self._now()
