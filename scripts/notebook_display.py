"""Libellés et formats communs aux notebooks de comparaison MIT-BIH."""

from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image
from sklearn.metrics import ConfusionMatrixDisplay

from .eda import EDA_PLOT_STYLE
from .evaluation import macro_f1, plot_confusion_matrices
from .preprocessing import CLASS_CODES
from .selection import FALSE_ALERTS, MEAN_F2, rare_class_scores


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
    "mean_f1": "F1 macro moyen",
    "std_f1": "Écart-type du F1 macro",
    "Recall min S/F": "Rappel minimal de S et F",
    "Mean F2 S/F": "F2 moyen sur S et F",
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
    "Tuning F1 macro": "F1 macro de réglage",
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
        if field in {"Model", "Representation", "Strategy"}:
            shown[column] = shown[column].replace(LABELS)
        elif field.startswith(("Recall", "Precision")) or field in {"Accuracy", "mean_accuracy"}:
            shown[column] = table[column].map(lambda value: f"{100 * value:.1f} %".replace(".", ","))
        elif field.endswith(" (s)") or field in {"mean_fit_seconds", "mean_training_seconds", "False alerts per 1000 N"}:
            shown[column] = table[column].round(1)

    shown = shown.rename(index=LABELS, columns=LABELS)
    shown.index.names = [LABELS.get(name, name) for name in shown.index.names]
    shown.columns.names = [LABELS.get(name, name) for name in shown.columns.names]
    return shown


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
            axis.set(
                title=f"{candidate[selection]} · {name}",
                xlabel="Classe prédite", ylabel="Classe réelle",
            )
        figure.colorbar(matrix.im_, ax=axes, fraction=0.035, format=lambda value, _: f"{value:.0%}")
        with BytesIO() as data:
            figure.savefig(data, format="png", dpi=150, bbox_inches="tight")
            rendered = Image(data=data.getvalue())
        plt.close(figure)
    return result_table(comparison[columns]), rendered
