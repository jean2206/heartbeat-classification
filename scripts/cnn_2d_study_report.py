"""Exporter les figures, les comparaisons appariées et les résultats du notebook 05."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd

from .cnn_1d_artifacts import TRAINING_SETTINGS, _save_record
from .cnn_2d_study import ARCHITECTURES, MODEL_NAME, RESIDUAL_NAME, publish
from .eda import EDA_PLOT_STYLE
from .evaluation import STRATEGIES
from .f2_notebooks import _format, _render_cell, update_notebooks
from .notebook_display import F1_LABEL, LABELS, confusion_figure
from .run_f2_experiment import load_training
from .selection import FALSE_ALERTS, MEAN_F2


DISPLAY_NAMES = {MODEL_NAME: "CNN 2D compact", RESIDUAL_NAME: "CNN 2D résiduel"}
MATCHED_ARCHITECTURES = {
    MODEL_NAME: "Compact", RESIDUAL_NAME: "Résiduel",
    "Compact CNN 1D": "Compact", "Residual CNN 1D": "Résiduel",
}


def learning_curves(first, models):
    """Tracer le premier pli interne pour les modèles demandés."""
    with plt.rc_context(EDA_PLOT_STYLE):
        figure, axes = plt.subplots(
            2 * len(models), len(STRATEGIES), figsize=(11, 4.2 * len(models)),
            sharex=True, sharey="row", layout="constrained",
        )
        for i, model in enumerate(models):
            loss_axes, score_axes = axes[2 * i:2 * i + 2]
            loss_axes[0].set_ylabel(f"{DISPLAY_NAMES[model]}\nEntropie croisée")
            score_axes[0].set_ylabel(F1_LABEL)
            score_axes[0].set_ylim(0, 1)
            for j, strategy in enumerate(STRATEGIES):
                history = first.at[(model, strategy), "Inner histories"][0]
                epochs = np.arange(1, len(history["loss"]) + 1)
                selected = int(np.argmax(history["val_f1_macro"])) + 1
                for axis, metric in ((loss_axes[j], "loss"), (score_axes[j], "f1_macro")):
                    axis.plot(epochs, history[metric], label="Apprentissage")
                    axis.plot(epochs, history[f"val_{metric}"], label="Validation")
                    axis.axvline(selected, color="#64748b", linestyle="--", linewidth=1)
        for j, strategy in enumerate(STRATEGIES):
            axes[0, j].set_title(LABELS[strategy])
            axes[-1, j].set_xlabel("Époque")
        max_epochs = TRAINING_SETTINGS["max_epochs"]
        axes[-1, 0].set_xlim(1, max_epochs)
        axes[-1, 0].set_xticks([1, *range(5, max_epochs + 1, 5)])
        axes[0, 0].legend()
    return figure


def _write_figures(run, labels, results):
    first = run.folds.loc[run.folds["Fold"].eq(1)].set_index(["Model", "Strategy"])
    models = list(first.index.unique(level="Model"))
    figures = {"cnn_2d_benchmark_learning_curves.png": models}
    if MODEL_NAME in models:
        figures["cnn_2d_compact_learning_curves.png"] = [MODEL_NAME]
    for filename, candidates in figures.items():
        figure = learning_curves(first, candidates)
        figure.savefig(results / filename, dpi=150, bbox_inches="tight")
        plt.close(figure)

    with plt.rc_context(EDA_PLOT_STYLE):
        predictions = {(DISPLAY_NAMES[name], strategy): values for (name, _, strategy), values in run.predictions.items()}
        matrices = confusion_figure(labels, predictions, partition="Validation externe")
        matrices.savefig(results / "cnn_2d_validation_confusions.png", dpi=150, bbox_inches="tight")
        plt.close(matrices)


def _write_comparison(results):
    columns = ["Model", "Strategy", "mean_f1", MEAN_F2, "Recall S", "Recall F", FALSE_ALERTS]
    one = pd.read_csv(results / "cnn_1d/cnn_1d_validation_selection.csv")[columns]
    two = pd.read_csv(results / "cnn_2d/cnn_2d_validation_selection.csv")[columns]
    keys = ["Architecture", "Strategy"]
    one["Architecture"] = one["Model"].map(MATCHED_ARCHITECTURES)
    two["Architecture"] = two["Model"].map(MATCHED_ARCHITECTURES)
    paired = one.merge(two, on=keys, suffixes=(" 1D", " 2D"), validate="one_to_one")
    paired.to_csv(results / "comparison/cnn_2d_vs_1d_strategies_validation.csv", index=False)
    return paired


def write_validation_predictions(run, labels, results):
    """Archiver les prédictions hors pli utilisées pour les matrices par zone."""
    np.savez_compressed(
        results / "cnn_2d_benchmark_predictions.npz",
        configurations=np.asarray(list(run.predictions)),
        predictions=np.stack(list(run.predictions.values())).astype(np.int8),
        labels=np.asarray(labels, dtype=np.int8),
    )


def write_study_outputs(root, run, labels):
    """Écrire les prédictions, les figures et le tableau apparié lus par le notebook."""
    results = root / "results"
    write_validation_predictions(run, labels, results / "cnn_2d")
    _write_figures(run, labels, results / "cnn_2d")
    return _write_comparison(results)


def update_notebook(root):
    path = root / "notebooks/05_CNN_2D.ipynb"
    raw = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in raw["cells"]}
    if "architecture-resnet18" in cells:
        return
    results = root / "results"
    report = pd.read_csv(results / "cnn_2d/cnn_2d_model_selection.csv")
    paired = pd.read_csv(results / "comparison/cnn_2d_vs_1d_strategies_validation.csv")
    for cell_id in (
        "courbes-entrainement", "cnn-2d-strategies-results", "cnn-2d-comparaison-appariee",
        "analyse-sensibilite-fbeta-2d",
    ):
        _render_cell(cells[cell_id], results)
    best_f1 = report.loc[report["mean_f1"].idxmax()]
    f1_label = f"{DISPLAY_NAMES[best_f1['Model']]} · {LABELS[best_f1['Strategy']]}"
    f1_pairs_1d = paired["mean_f1 1D"].gt(paired["mean_f1 2D"]).sum()
    f2_pairs_1d = paired[f"{MEAN_F2} 1D"].gt(paired[f"{MEAN_F2} 2D"]).sum()
    cells["cnn-2d-strategies-interpretation"]["source"] = [
        f"Les **{len(report)} configurations** ont été évaluées sur les mêmes cinq plis. "
        f"**{f1_label}** obtient le meilleur F1 macro (**{_format(best_f1['mean_f1'])}**). "
        f"Ses rappels atteignent **{_format(best_f1['Recall S'], 1, True)}** pour S et "
        f"**{_format(best_f1['Recall F'], 1, True)}** pour F, avec des précisions de "
        f"**{_format(best_f1['Precision S'], 1, True)}** et **{_format(best_f1['Precision F'], 1, True)}**. "
        "Le score global masque donc une part importante des battements S et F manqués."
    ]
    cells["cnn-2d-comparaison-lecture"]["source"] = [
        f"À type d’architecture et stratégie identiques, le 1D obtient un F1 macro supérieur "
        f"dans **{f1_pairs_1d} comparaisons sur {len(paired)}** et un F2 moyen sur S et F supérieur "
        f"dans **{f2_pairs_1d} sur {len(paired)}**. Ces comparaisons portent sur les chaînes complètes, "
        "de la représentation au classifieur. Le [notebook 06](06_Final_Comparison.ipynb) "
        "compare les candidats des trois familles après le réglage au F2 moyen sur S et F."
    ]
    tested = report.loc[report["Model"].eq(MODEL_NAME) & report["Strategy"].eq("Original")].iloc[0]
    cells["cnn-2d-models-interpretation"]["source"] = [
        f"Les **{len(report)} fichiers** ont été rechargés et vérifiés. "
        "Les courbes et le F1 macro hors pli décrivent le benchmark à cinq plis. "
        "Le compact sur données d’origine conserve le fichier évalué au test après "
        f"**{int(tested['Epochs'])} époques**. La reproduction de son réglage sur les trois plis "
        f"sélectionne **{int(tested['Epochs from tuning'])} époques**. Les autres fichiers proviennent "
        "du réglage et du réajustement sur l’apprentissage complet de ce benchmark."
    ]
    notebook = nbformat.from_dict(raw)
    nbformat.validate(notebook)
    _save_record(path, raw, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact-only", action="store_true", help="Comparer les trois stratégies du CNN compact.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    signals, labels = load_training(root)
    architectures = (MODEL_NAME,) if args.compact_only else tuple(ARCHITECTURES)
    run, _ = publish(root, signals, labels, architectures=architectures)
    write_study_outputs(root, run, labels)
    update_notebook(root)
    if (root / "results/cnn_2d/f2_cnn_2d_validation.csv").is_file():
        update_notebooks(root, groups=("cnn_2d",))


if __name__ == "__main__":
    main()
