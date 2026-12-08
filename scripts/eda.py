"""Style, export des figures et formatage des résultats de l'analyse exploratoire."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .preprocessing import CLASS_CODES

# Associer chaque classe à la même couleur dans les figures de l'EDA.
CLASS_COLORS = dict(zip(CLASS_CODES, ["#2563eb", "#b45309", "#0f766e", "#a21caf", "#475569"]))
PTB_CLASS_COLORS = {0: CLASS_COLORS[0], 1: CLASS_COLORS[1]}
EDA_PLOT_STYLE = {
    "figure.facecolor": "white",
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
    "text.color": "#0f172a",
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelcolor": "#334155",
    "axes.edgecolor": "#94a3b8",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "grid.color": "#cbd5e1",
    "grid.alpha": 0.55,
    "grid.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "legend.fontsize": 10,
    "legend.frameon": False,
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

    ax.text(0.385, -0.59, "Complexe QRS", ha="center", color="#1e40a5")
    ax.text(0.885, 0.04, "Ligne de base", ha="right", color="#475569")
    ax.set(
        xlim=(0, 0.9), ylim=(-0.7, 1.36), xticks=[], yticks=[],
        xlabel="Temps", ylabel="Amplitude relative", title="Schéma d’un battement ECG",
    )
    ax.spines[["left", "bottom"]].set_visible(False)
    return figure


def plot_class_profiles(
    time_ms: np.ndarray,
    signals: np.ndarray,
    labels: np.ndarray,
    class_codes: dict[int, str],
    colors: dict[int, str],
    *,
    seed: int,
) -> Figure:
    """Tracer des exemples et les profils moyens par classe, remplissage inclus."""
    rng = np.random.default_rng(seed)
    class_count = len(class_codes)
    figure, axes = plt.subplots(
        class_count, 2, figsize=(10, max(4.5, 1.9 * class_count)),
        sharex=True, squeeze=False, layout="constrained",
    )

    for (label, class_code), (example_ax, mean_ax) in zip(class_codes.items(), axes):
        class_signals = signals[labels == label]
        if not len(class_signals):
            raise ValueError(f"No signal found for class {class_code}.")
        color = colors[label]
        # Tirer jusqu’à trois battements distincts avec une graine reproductible.
        chosen = rng.choice(len(class_signals), size=min(3, len(class_signals)), replace=False)
        for index, opacity in zip(chosen, [0.95, 0.65, 0.40]):
            example_ax.plot(time_ms, class_signals[index], color=color, alpha=opacity, linewidth=1.1)

        # Les statistiques à chaque instant incluent les échantillons de remplissage.
        mean = class_signals.mean(axis=0)
        std = class_signals.std(axis=0)
        mean_ax.fill_between(time_ms, mean - std, mean + std, color=color, alpha=0.20)
        mean_ax.plot(time_ms, mean, color=color, linewidth=1.7)
        example_ax.set(ylabel=class_code, ylim=(-0.05, 1.05))
        mean_ax.set(ylim=(-0.15, 1.15))
        example_ax.grid(axis="y")
        mean_ax.grid(axis="y")

    axes[0, 0].set_title("Battements individuels")
    axes[0, 1].set_title("Moyenne ± 1 écart-type (zéros inclus)")
    for ax in axes[-1, :]:
        ax.set(xlabel="Temps depuis le premier échantillon (ms)", xlim=(0, time_ms[-1]))
    figure.supylabel("Amplitude normalisée")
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
    """Formater un effectif entier avec une espace insécable comme séparateur des milliers."""
    return f"{value:,}".replace(",", "\u202f")


def format_percent(value: float) -> str:
    """Afficher à deux décimales une valeur déjà exprimée en pourcentage."""
    return f"{value:.2f}\u202f%".replace(".", ",")
