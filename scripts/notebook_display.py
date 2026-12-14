"""Libellés et formats communs aux notebooks de comparaison MIT-BIH."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown
from sklearn.metrics import ConfusionMatrixDisplay

from .eda import EDA_PLOT_STYLE
from .evaluation import STRATEGIES, class_report, macro_f1, plot_confusion_matrices
from .fbeta_analysis import fbeta_curves, leading_zones, mean_fbeta
from .preprocessing import CLASS_CODES
from .selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2, rare_class_scores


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


def f1_history_frame(history):
    trace = pd.DataFrame(history).rename(columns={
        "loss": "Train loss", "val_loss": "Validation loss",
        "f1_macro": "Train F1", "val_f1_macro": "Validation F1",
    })
    trace["Epoch"] = np.arange(1, len(trace) + 1)
    trace["Selected"] = trace.index == trace["Validation F1"].idxmax()
    return trace[["Epoch", "Train loss", "Validation loss", "Train F1", "Validation F1", "Selected"]]


def f1_learning_figure(history, architectures):
    """Montrer le même pli interne pour les deux architectures et trois stratégies."""
    with plt.rc_context(EDA_PLOT_STYLE):
        figure, axes = plt.subplots(
            2 * len(architectures), len(STRATEGIES), figsize=(11, 9),
            sharex=True, sharey="row", layout="constrained",
        )
        for i, model in enumerate(architectures):
            loss_axes, score_axes = axes[2 * i:2 * i + 2]
            loss_axes[0].set_ylabel(f"{LABELS.get(model, model)}\nEntropie croisée")
            score_axes[0].set_ylabel(F1_LABEL)
            score_axes[0].set_ylim(0, 1)
            for j, strategy in enumerate(STRATEGIES):
                trace = history.loc[history["Model"].eq(model) & history["Strategy"].eq(strategy)]
                epoch = trace.loc[trace["Selected"], "Epoch"].item()
                for axis, metric in ((loss_axes[j], "loss"), (score_axes[j], "F1")):
                    axis.plot(trace["Epoch"], trace[f"Train {metric}"], linestyle="--", label="Entraînement")
                    axis.plot(trace["Epoch"], trace[f"Validation {metric}"], label="Validation interne")
                    axis.axvline(epoch, color="#64748b", linestyle=":", linewidth=1)
        for j, strategy in enumerate(STRATEGIES):
            axes[0, j].set_title(LABELS[strategy])
            axes[-1, j].set_xlabel("Époque")
        axes[-1, 0].set_xticks([1, 5, 10, 15, 20])
        axes[-1, 0].set_xlim(1, 20)
        axes[0, 0].legend(fontsize="small")
        return figure


def f1_epoch_table(folds, architectures):
    ordered = pd.MultiIndex.from_product([architectures, STRATEGIES], names=["Model", "Strategy"])
    table = folds.pivot(index="Fold", columns=["Model", "Strategy"], values="Epochs").reindex(columns=ordered)
    return result_table(table.astype(int))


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


def figure_image(figure):
    with BytesIO() as data:
        figure.savefig(data, format="png", dpi=150, bbox_inches="tight")
        rendered = Image(data=data.getvalue())
    plt.close(figure)
    return rendered


def f1_validation_outputs(summary, labels, predictions):
    with plt.rc_context(EDA_PLOT_STYLE):
        matrix = figure_image(confusion_figure(labels, predictions, partition="Validation externe"))
    return (
        f1_validation_table(summary), Markdown("#### Métriques par classe"),
        result_table(validation_per_class(labels, predictions)), Markdown("#### Matrices de confusion"), matrix,
    )


def fbeta_validation_outputs(scores, labels, predictions, *, architectures):
    """Comparer les CNN compacts et résiduels sur données d’origine et avec augmentation."""
    strategies = {"Original": "#2563eb", "uniform": "#0f766e"}
    selected = scores.loc[scores["Model"].isin(architectures) & scores["Strategy"].isin(strategies)]
    ordered, fractions = fbeta_curves(selected)
    edges, leaders = leading_zones(fractions)
    zones = ordered.loc[leaders, ["Model", "Strategy"]].reset_index(drop=True)
    zones.insert(0, "De (β)", np.sqrt(edges[:-1]))
    zones.insert(1, "À (β)", np.sqrt(edges[1:]))
    indices = ordered.reset_index().set_index(["Model", "Strategy"])["index"]
    beta_grid = np.linspace(1, 3, 161)
    curves = mean_fbeta(beta_grid**2, fractions)
    model_predictions = {}
    with plt.rc_context(EDA_PLOT_STYLE):
        figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for model, linestyle in zip(architectures, ("--", "-"), strict=True):
            for strategy, color in strategies.items():
                index = indices[model, strategy]
                key = tuple(ordered.loc[index, CONFIGURATION_COLUMNS])
                model_predictions[model, strategy] = predictions[key]
                axis.plot(beta_grid, curves[:, index], color=color, linestyle=linestyle,
                          label=f"{LABELS.get(model, model)} · {LABELS[strategy]}")
        for edge in edges[1:-1]:
            axis.axvline(np.sqrt(edge), color="#94a3b8", linestyle=":", linewidth=1)
        axis.axvline(2, color="#334155", linestyle=":", linewidth=1)
        axis.set(xlabel="β", ylabel=FBETA_LABEL, xlim=(1, 3), xticks=[1, 1.5, 2, 2.5, 3])
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
        outputs = [result_table(zones), figure_image(figure)]
        for zone, (low, high) in enumerate(zip(edges[:-1], edges[1:]), start=1):
            weight = next((value for value in (4, 1) if low < value < high or value == low == 1), (low + high) / 2)
            score = {1: "F1(S,F)", 4: F2_LABEL}.get(weight, FBETA_LABEL)
            beta_text = f"{np.sqrt(weight):.3f}".rstrip("0").rstrip(".").replace(".", ",")
            ranking = ordered.assign(**{score: mean_fbeta(weight, fractions)})
            ranking = ranking.sort_values([score, FALSE_ALERTS], ascending=[False, True], ignore_index=True)
            columns = ["Model", "Strategy", score, "Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS]
            ranking = ranking[columns].set_axis(pd.RangeIndex(1, len(ranking) + 1, name="Rang"))
            outputs.extend([Markdown(f"**Zone {zone} · Classement pour β = {beta_text}**"), result_table(ranking)])
        matrices = confusion_figure(labels, model_predictions, partition="Validation externe")
        outputs.extend([Markdown("#### Matrices de confusion des quatre configurations"), figure_image(matrices)])
    return outputs


def test_scores(candidates, labels, predictions):
    """Associer les métriques calculées sur le test aux configurations archivées."""
    metrics = pd.DataFrame([
        {"F1 macro": macro_f1(labels, predicted), **rare_class_scores(labels, predicted)}
        for predicted in predictions
    ])
    return candidates.reset_index(drop=True).join(metrics)


def ordered_confusion_panels(labels, predictions, titles, *, columns, heading=None):
    """Disposer les matrices normalisées dans l’ordre des lignes d’un tableau."""
    count = len(titles)
    rows = (count + columns - 1) // columns
    with plt.rc_context(EDA_PLOT_STYLE):
        figure, axes = plt.subplots(
            rows, columns, figsize=(2.4 + 3.1 * columns, 3.4 * rows), squeeze=False, layout="constrained",
        )
        panels = axes.ravel()[:count]
        for axis, title, predicted in zip(panels, titles, predictions, strict=True):
            matrix = ConfusionMatrixDisplay.from_predictions(
                labels, predicted, labels=list(CLASS_CODES), display_labels=list(CLASS_CODES.values()),
                normalize="true", values_format=".0%", colorbar=False,
                cmap="Blues", im_kw={"vmin": 0, "vmax": 1}, ax=axis,
            )
            axis.set(title=title, xlabel="Classe prédite", ylabel="Classe réelle")
        for axis in axes.ravel()[count:]:
            axis.set_visible(False)
        figure.colorbar(matrix.im_, ax=list(panels), fraction=0.035, format=lambda value, _: f"{value:.0%}")
        if heading:
            figure.suptitle(heading)
        return figure_image(figure)


def test_comparison_outputs(candidates, labels, predictions):
    """Afficher les métriques et les matrices de confusion des configurations retenues."""
    selection = "Critère de sélection"
    columns = [
        "Model", "Representation", "Strategy", "F1 macro", MEAN_F2,
        "Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS,
    ]
    comparison = test_scores(candidates, labels, predictions).set_index(selection)
    criteria = candidates[selection].nunique()
    families = len(candidates) // criteria
    titles = [f"{LABELS.get(criterion, criterion)} · {LABELS.get(model, model)}"
              for criterion, model in candidates[[selection, "Model"]].itertuples(index=False, name=None)]
    rendered = ordered_confusion_panels(labels, predictions, titles, columns=criteria if families == 1 else families)
    return result_table(comparison[columns]), rendered
