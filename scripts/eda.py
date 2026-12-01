"""Style, export des figures et formatage des résultats de l'analyse exploratoire."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .preprocessing import CLASS_CODES

# Associer chaque classe à la même couleur dans les figures de l'EDA.
CLASS_COLORS = dict(zip(CLASS_CODES, ["#2563eb", "#b45309", "#0f766e", "#a21caf", "#475569"]))
EDA_PLOT_STYLE = {
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.alpha": 0.22,
    "font.size": 11,
}
_SCHEMATIC_WAVES = [
    ("P", 0.16, 0.17, 0.027, (0.16, 0.39)),
    ("Q", 0.34, -0.15, 0.009, (0.31, -0.37)),
    ("R", 0.37, 1.04, 0.010, (0.37, 1.24)),
    ("S", 0.406, -0.29, 0.014, (0.445, -0.42)),
    ("T", 0.65, 0.32, 0.055, (0.65, 0.54)),
]


def schematic_ecg(time: np.ndarray) -> np.ndarray:
    """Évaluer la forme d'un battement théorique aux instants indiqués."""
    waveform = np.zeros_like(time, dtype=float)
    # Chaque onde est une bosse de largeur et d'amplitude adaptées au schéma.
    for _, center, amplitude, width, _ in _SCHEMATIC_WAVES:
        waveform += amplitude * np.exp(-0.5 * ((time - center) / width) ** 2)
    return waveform


def plot_ecg_components() -> Figure:
    """Illustrer les ondes P, Q, R, S et T sur un battement théorique."""
    time = np.linspace(0, 0.9, 901)
    waveform = schematic_ecg(time)
    figure, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    ax.axhline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axvspan(0.315, 0.455, color="#2563eb", alpha=0.07, linewidth=0)
    ax.plot(time, waveform, color="#2563eb", linewidth=2)
    for label, center, _, _, label_position in _SCHEMATIC_WAVES:
        ax.annotate(
            label,
            xy=(center, np.interp(center, time, waveform)),
            xytext=label_position,
            ha="center",
            va="center",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#475569", "linewidth": 0.9},
        )

    ax.text(0.385, -0.59, "QRS complex", ha="center", color="#1e40a5")
    ax.text(0.885, 0.04, "Baseline", ha="right", color="#475569")
    ax.set(
        xlim=(0, 0.9), ylim=(-0.7, 1.36), xticks=[], yticks=[],
        xlabel="Time", ylabel="Relative amplitude", title="Schematic ECG waveform",
    )
    ax.spines[["left", "bottom"]].set_visible(False)
    return figure


def export_figure(figure: Figure, path: Path, *, show: bool = True) -> None:
    """Enregistrer une figure en PNG, l'afficher si demandé puis la fermer.

    Créer le dossier parent du fichier si nécessaire.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(figure)


def format_count(value: int) -> str:
    """Formater un effectif entier avec une virgule comme séparateur des milliers."""
    return f"{value:,}"


def format_percent(value: float) -> str:
    """Afficher à deux décimales une valeur déjà exprimée en pourcentage."""
    return f"{value:.2f}%"
