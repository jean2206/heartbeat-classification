"""Style, export des figures et formatage des résultats de l'analyse exploratoire."""

from pathlib import Path

import matplotlib.pyplot as plt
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


def export_figure(figure: Figure, path: Path) -> None:
    """Enregistrer une figure en PNG, l'afficher dans le notebook puis la fermer.

    Créer le dossier parent du fichier si nécessaire.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(figure)


def format_count(value: int) -> str:
    """Formater un effectif entier avec une virgule comme séparateur des milliers."""
    return f"{value:,}"


def format_percent(value: float) -> str:
    """Afficher à deux décimales une valeur déjà exprimée en pourcentage."""
    return f"{value:.2f}%"
