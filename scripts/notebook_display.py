"""Libellés et formats communs aux notebooks de comparaison MIT-BIH."""

from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image
from sklearn.metrics import ConfusionMatrixDisplay

from .eda import EDA_PLOT_STYLE
from .evaluation import class_report, macro_f1, plot_confusion_matrices
from .preprocessing import CLASS_CODES
from .selection import FALSE_ALERTS, MEAN_F2, rare_class_scores


F1_LABEL = "F1(all)"
FBETA_LABEL = "Fβ(S,F)"
F2_LABEL = "F2(S,F)"
F3_LABEL = "F3(S,F)"


LABELS = {
    "Model": "Modèle",
    "Representation": "Représentation",
    "Strategy": "Stratégie",
    "Class": "Classe",
    "Fold": "Pli",
    "Samples": "Signal ECG",
    "Samples + PCA": "ACP",
    "CWT scalogram": "Scalogramme CWT",
    "Residual CNN 1D": "CNN 1D résiduel",
    "Compact CNN 1D": "CNN 1D compact",
    "CNN 2D": "CNN 2D compact",
    "Residual CNN 2D": "CNN 2D résiduel",
    "Logistic regression": "Régression logistique",
    "Random forest": "Forêt aléatoire",
    "RBF SVM approximation": "SVM RBF approché",
    "Original": "Données d’origine",
    "Weighted": "Pondération",
    "Class weighting": "Pondération",
    "uniform": "Augmentation",
    "Augmentation · uniform": "Augmentation",
    "Beats": "Battements",
    "Share (%)": "Part (%)",
    "Accuracy": "Exactitude",
    "mean_accuracy": "Exactitude moyenne",
    "F1 macro": F1_LABEL,
    "Outer F1 macro": f"{F1_LABEL} externe",
    "mean_f1": f"{F1_LABEL} moyen",
    "std_f1": f"Écart-type de {F1_LABEL}",
    "Recall min S/F": "Rappel minimal de S et F",
    "F2": F2_LABEL,
    "F3": F3_LABEL,
    "Fβ moyen sur S et F": FBETA_LABEL,
    "Mean F2 S/F": F2_LABEL,
    "F3 moyen sur S et F": F3_LABEL,
    "F2 (réglage F1 macro)": f"{F2_LABEL} après réglage au {F1_LABEL}",
    "F2 (réglage F2)": f"{F2_LABEL} après réglage ciblé",
    "Mean F2 S/F 1D": f"{F2_LABEL} · 1D",
    "Mean F2 S/F 2D": f"{F2_LABEL} · 2D",
    "mean_f1 1D": f"{F1_LABEL} · 1D",
    "mean_f1 2D": f"{F1_LABEL} · 2D",
    "Internal tuning F2": f"{F2_LABEL} de réglage interne",
    "False alerts per 1000 N": "Fausses alertes pour 1 000 N",
    "mean_fit_seconds": "Réentraînement moyen (s)",
    "mean_training_seconds": "Entraînement moyen par pli (s)",
    "median_epochs": "Époques (médiane)",
    "CV training (s)": "Entraînement sur les cinq plis (s)",
    "Train CWT (s)": "CWT de l’entraînement (s)",
    "CV training + CWT (s)": "Entraînement et CWT (s)",
    "CWT (s)": "CWT du test (s)",
    "Precision": "Précision",
    "Recall": "Rappel",
    "Support": "Effectif",
    "Trainable parameters": "Paramètres entraînables",
    "Embedding size": "Taille de la représentation",
    "Input shape": "Dimensions de l’entrée",
    "Output shape": "Dimensions de la sortie",
    "Epochs": "Époques",
    "Batch size": "Taille du lot",
    "Learning rate": "Taux d’apprentissage",
    "Optimal parameters": "Hyperparamètres retenus",
    "Tuning F1 macro": f"{F1_LABEL} de réglage",
    "Model file": "Fichier du modèle",
    "Device": "Périphérique",
    "Outer workers": "Plis traités en parallèle",
    "CPU threads": "Threads CPU par pli",
    "Elapsed (s)": "Durée (s)",
    "Mean CPU (%)": "CPU moyen (%)",
    "Mean GPU (%)": "GPU moyen (%)",
    "Min available RAM (GiB)": "RAM disponible minimale (Gio)",
    "Peak Python RAM (GiB)": "Pic de RAM Python (Gio)",
    "Peak RAM (GiB)": "Pic de RAM (Gio)",
    "Pilot time (s)": "Durée du pilote (s)",
    "Full train beats": "Battements d’entraînement",
    "Shared preparation (min/fold)": "Préparation commune (min/pli)",
    "Estimated minutes per outer fold": "Estimation par pli externe (min)",
    "Estimated sequential time (h)": "Estimation séquentielle (h)",
    "Estimated parallel time (h)": "Estimation en parallèle (h)",
    **{f"{metric} {label}": f"{translation} {label}"
       for metric, translation in (("Recall", "Rappel"), ("Precision", "Précision"))
       for label in "NSVFQ"},
}


def result_table(table: pd.DataFrame) -> pd.DataFrame:
    """Formater la copie affichée tout en conservant les valeurs des exports CSV."""
    shown = table.round(3)
    for column in table.columns:
        field = column[-1] if isinstance(column, tuple) else column
        if field in {"Model", "Representation", "Strategy", "Réglage", "Critère de sélection"}:
            shown[column] = shown[column].replace(LABELS)
        elif field.startswith(("Recall", "Precision")) or field in {"Accuracy", "mean_accuracy"}:
            shown[column] = table[column].map(lambda value: f"{100 * value:.1f} %".replace(".", ","))
        elif field.endswith(" (s)") or field in {"mean_fit_seconds", "mean_training_seconds", "False alerts per 1000 N"}:
            shown[column] = table[column].round(1)

    shown = shown.rename(index=LABELS, columns=LABELS)
    shown.index.names = [LABELS.get(name, name) for name in shown.index.names]
    shown.columns.names = [LABELS.get(name, name) for name in shown.columns.names]
    return shown


def f1_validation_table(summary: pd.DataFrame, *, with_times: bool = False) -> pd.DataFrame:
    """Afficher les cinq premiers CNN au F1 macro avec les mêmes colonnes de performance."""
    columns = ["Model", "Strategy", "mean_f1", "std_f1", "mean_accuracy", "Recall S", "Recall F"]
    if with_times:
        columns.extend(["mean_fit_seconds", "mean_training_seconds", "median_epochs"])
    ranked = summary.sort_values("mean_f1", ascending=False, kind="stable").head(5)
    ranked = ranked[columns].set_axis(pd.RangeIndex(1, len(ranked) + 1, name="Rang"))
    return result_table(ranked)


def validation_per_class(labels, predictions):
    """Regrouper les métriques par classe des prédictions hors pli de chaque configuration."""
    return pd.concat(
        {(model, strategy): class_report(labels, values) for (model, strategy), values in predictions.items()},
        names=["Model", "Strategy", "Class"],
    )


def confusion_figure(labels, predictions, *, partition: str, representation: str | None = None):
    """Légender la matrice normalisée commune selon la partition évaluée."""
    figure = plot_confusion_matrices(labels, predictions)
    for ax in figure.axes[:-1]:
        if ax.get_ylabel():
            model = ax.get_ylabel().split("\n", 1)[0]
            ax.set_ylabel(f"{LABELS.get(model, model)}\nClasse réelle")
        if ax.get_xlabel():
            ax.set_xlabel("Classe prédite")
        if title := ax.get_title(loc="left") or ax.get_title():
            ax.set_title(LABELS.get(title, title))
    suffix = f" · {LABELS.get(representation, representation)}" if representation else ""
    figure.suptitle(f"{partition}{suffix}")
    return figure


def test_comparison_outputs(candidates, labels, predictions):
    """Comparer au test les familles, sur une ligne par critère de sélection."""
    selection = "Critère de sélection"
    metrics = pd.DataFrame([
        {"F1 macro": macro_f1(labels, predicted), **rare_class_scores(labels, predicted)}
        for predicted in predictions
    ])
    columns = [
        "Model", "Representation", "Strategy", "F1 macro", MEAN_F2,
        "Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS,
    ]
    comparison = candidates.join(metrics).set_index(selection)
    criteria = candidates[selection].nunique()
    families = len(candidates) // criteria
    with plt.rc_context(EDA_PLOT_STYLE):
        figure, axes = plt.subplots(
            criteria, families, figsize=(8.6 + 3.1 * (families - 2), 3.4 * criteria),
            layout="constrained",
        )
        for axis, candidate, predicted in zip(axes.flat, candidates.to_dict("records"), predictions, strict=True):
            matrix = ConfusionMatrixDisplay.from_predictions(
                labels, predicted, labels=list(CLASS_CODES), display_labels=list(CLASS_CODES.values()),
                normalize="true", values_format=".0%", colorbar=False,
                cmap="Blues", im_kw={"vmin": 0, "vmax": 1}, ax=axis,
            )
            name = LABELS.get(candidate["Model"], candidate["Model"])
            criterion = LABELS.get(candidate[selection], candidate[selection])
            axis.set(
                title=f"{criterion} · {name}",
                xlabel="Classe prédite", ylabel="Classe réelle",
            )
        figure.colorbar(matrix.im_, ax=axes, fraction=0.035, format=lambda value, _: f"{value:.0%}")
        with BytesIO() as data:
            figure.savefig(data, format="png", dpi=150, bbox_inches="tight")
            rendered = Image(data=data.getvalue())
        plt.close(figure)
    return result_table(comparison[columns]), rendered
