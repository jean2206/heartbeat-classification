"""Présenter les scores et les courbes du benchmark F2 dans les notebooks."""

import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
import nbformat
import pandas as pd
from IPython.core.interactiveshell import InteractiveShell
from IPython.display import Image

from .f2_protocol import MAX_EPOCHS
from .notebook_display import F2_LABEL, LABELS, result_table
from .selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2, rank_for_f2


NOTEBOOKS = {
    "classical": "03_Machine_Learning",
    "cnn_1d": "04_CNN_1D",
    "cnn_2d": "05_CNN_2D",
}
BASELINES = {
    "classical": "ml_validation_selection.csv",
    "cnn_1d": "cnn_1d_validation_selection.csv",
    "cnn_2d": "cnn_2d_validation_selection.csv",
}
CLASSICAL_F2_BEFORE = "F2 (réglage F1 macro)"
CLASSICAL_F2_AFTER = "F2 (réglage F2)"


def f2_comparison_tables(scores, epochs):
    columns = ["Strategy", "mean_f1", MEAN_F2, "Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS]
    by_setting = scores.set_index("Réglage").sort_index(kind="stable")
    epochs_by_fold = epochs.pivot(index="Fold", columns=["Strategy", "Réglage"], values="Epochs")
    return result_table(by_setting[columns]), result_table(epochs_by_fold.astype(int))


def f2_training_figure(history, selected):
    """Montrer les trajectoires des plis internes et les époques sélectionnées."""
    groups = list(history.query("Stage == 'Validation interne'").groupby("Strategy", sort=False))
    show_losses = {"Train loss", "Validation loss"}.issubset(history.columns)
    figure, axes = plt.subplots(len(groups), 2 if show_losses else 1, figsize=(10, 3.6 * len(groups)), squeeze=False)
    colors = plt.get_cmap("tab10")
    for row, (strategy, traces) in enumerate(groups):
        f2 = axes[row, -1]
        for fold, trace in traces.groupby("Fold", sort=True):
            trace = trace.sort_values("Epoch")
            color = colors(int(fold) - 1)
            if show_losses:
                losses = axes[row, 0]
                losses.plot(trace["Epoch"], trace["Train loss"], color=color, linestyle="--", alpha=0.75)
                losses.plot(trace["Epoch"], trace["Validation loss"], color=color, label=f"Pli {fold}")
            f2.plot(trace["Epoch"], trace[MEAN_F2], color=color, label=f"Pli {fold}")
            epoch = selected.loc[selected["Strategy"].eq(strategy) & selected["Fold"].eq(fold), "Epochs"].iloc[0]
            point = trace.loc[trace["Epoch"].eq(epoch), MEAN_F2].iloc[0]
            f2.scatter(epoch, point, color=color, zorder=3)
        name = LABELS.get(strategy, strategy)
        f2.set(title=f"{name} · époque retenue", xlabel="Époque", ylabel=F2_LABEL)
        if show_losses:
            axes[row, 0].set(title=f"{name} · entropie croisée", xlabel="Époque", ylabel="Perte")
        axes[row, 0].legend(ncol=3, fontsize="small")
        for ax in axes[row]:
            ax.grid(alpha=0.2)
    figure.tight_layout()
    with io.BytesIO() as data:
        figure.savefig(data, format="png", dpi=150, bbox_inches="tight")
        rendered = Image(data=data.getvalue())
    plt.close(figure)
    return rendered


def _format(value, digits=3, percent=False):
    return f"{100 * value if percent else value:.{digits}f}".replace(".", ",") + (" %" if percent else "")


def _label(row):
    values = [LABELS.get(row[column], row[column]) for column in CONFIGURATION_COLUMNS]
    return " · ".join(values)


def _set_text(cell, text):
    cell["source"] = text.strip().splitlines(keepends=True)


def _render_cell(cell, results, **variables):
    captured = []

    def capture(*values):
        captured.extend(values)

    scope = {"results_dir": results, "pd": pd, "result_table": result_table, "display": capture, **variables}
    exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
    formatter = InteractiveShell.instance().display_formatter
    cell["outputs"] = []
    for value in captured:
        data, metadata = formatter.format(value)
        cell["outputs"].append({"output_type": "display_data", "data": data, "metadata": metadata})


def _write_notebook(path, notebook):
    raw = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    nbformat.validate(nbformat.reads(raw, as_version=4))
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n", delete=False) as file:
        file.write(raw)
        pending = Path(file.name)
    pending.replace(path)


def classical_tuning_comparison(results):
    """Aligner les réglages des trois candidats classiques sur les mêmes plis."""
    directory = results / "classical"
    key = [*CONFIGURATION_COLUMNS, "Fold"]
    initial_folds = pd.read_csv(directory / "ml_benchmark_folds.csv", usecols=[*key, "Parameters"])
    retuned_folds = pd.read_csv(directory / "f2_classical_folds.csv", usecols=[*key, "Parameters"])
    paired = retuned_folds.merge(
        initial_folds, how="left", on=key, validate="one_to_one", suffixes=("_f2", "_f1"),
    )
    if paired["Parameters_f1"].isna().any():
        raise ValueError("Un pli du réglage au F2 est absent du benchmark initial.")
    counts = (
        paired.assign(same_parameters=paired["Parameters_f2"].eq(paired["Parameters_f1"]))
        .groupby(CONFIGURATION_COLUMNS, as_index=False)["same_parameters"]
        .agg(same="sum", folds="size")
    )

    columns = [*CONFIGURATION_COLUMNS, MEAN_F2]
    initial_scores = pd.read_csv(directory / BASELINES["classical"], usecols=columns)
    retuned_scores = pd.read_csv(directory / "f2_classical_validation.csv", usecols=columns)
    comparison = retuned_scores.rename(columns={MEAN_F2: CLASSICAL_F2_AFTER}).merge(
        initial_scores.rename(columns={MEAN_F2: CLASSICAL_F2_BEFORE}),
        how="left", on=CONFIGURATION_COLUMNS, validate="one_to_one",
    ).merge(counts, how="left", on=CONFIGURATION_COLUMNS, validate="one_to_one")
    if comparison[[CLASSICAL_F2_BEFORE, "folds"]].isna().any().any():
        raise ValueError("Les scores externes et les réglages par pli doivent couvrir les mêmes candidats.")
    return comparison.sort_values(CLASSICAL_F2_AFTER, ascending=False, ignore_index=True)


def update_notebooks(root, ranking=None, by_fold=None, final=None, *, groups=NOTEBOOKS):
    results = root / "results"
    for group in groups:
        group_results = results / group
        path = root / "notebooks" / f"{NOTEBOOKS[group]}.ipynb"
        notebook = json.loads(path.read_bytes())
        cells = {cell["id"]: cell for cell in notebook["cells"]}
        if group == "cnn_2d" and "architecture-resnet18" in cells:
            continue
        _render_cell(cells[f"f2-{group}-results"], results)
        if "test-final" in cells:
            _render_cell(cells["test-final"], results)
        if group == "classical":
            comparison = classical_tuning_comparison(results)
            same = int(comparison["same"].sum())
            total = int(comparison["folds"].sum())
            result = (
                f"Les deux critères ont retenu les mêmes hyperparamètres dans **{same} évaluations sur {total}**."
            )
            scores_match = comparison[CLASSICAL_F2_BEFORE].round(12).eq(comparison[CLASSICAL_F2_AFTER].round(12))
            if same == total and scores_match.all():
                result += (
                    " Les scores F2 moyens sur S et F coïncident en validation externe pour les trois candidats. "
                    "Avec ces grilles, reclasser les prédictions du benchmark initial selon ce critère "
                    "suffit à retrouver leur ordre."
                )
                trials_path = group_results / "f2_classical_tuning.csv"
                if trials_path.is_file():
                    trial_key = [*CONFIGURATION_COLUMNS, "Fold"]
                    trials = pd.read_csv(trials_path, usecols=[*trial_key, MEAN_F2])
                    trial_groups = trials.groupby(trial_key)[MEAN_F2]
                    counts = trial_groups.size()
                    if counts.nunique() == 1 and counts.iloc[0] >= 2:
                        margins = trial_groups.agg(lambda scores: scores.max() - scores.nlargest(2).iloc[-1])
                        result += (
                            f" La grille offre **{counts.iloc[0]} combinaisons par candidat**, ce qui limite "
                            "la possibilité que les deux critères retiennent des réglages différents. "
                            f"L’écart entre les deux meilleurs scores en validation interne va de **{_format(margins.min())} "
                            f"à {_format(margins.max())}** selon le pli."
                        )
        else:
            group_scores = pd.read_csv(group_results / f"f2_{group}_validation.csv")
            best = rank_for_f2(group_scores).iloc[0]
            baseline = pd.read_csv(group_results / BASELINES[group]).set_index(CONFIGURATION_COLUMNS)
            previous = baseline.loc[tuple(best[CONFIGURATION_COLUMNS])]
            folds = pd.read_csv(group_results / f"f2_{group}_folds.csv")
            key = [*CONFIGURATION_COLUMNS, "Fold"]
            if group == "cnn_1d":
                result = (
                    f"**{_label(best)}** obtient le meilleur F2 moyen sur S et F des deux candidats réévalués "
                    f"(**{_format(best[MEAN_F2])}**), avec des rappels de "
                    f"**{_format(best['Recall S'], 1, True)}** pour S et de **{_format(best['Recall F'], 1, True)}** pour F."
                )
            else:
                result = (
                    f"Le **CNN 2D compact sur données d’origine** atteint un F2 moyen sur S et F de "
                    f"**{_format(best[MEAN_F2])}**. Le rappel de S passe de "
                    f"**{_format(previous['Recall S'], 1, True)}** à **{_format(best['Recall S'], 1, True)}**, "
                    f"et celui de F de **{_format(previous['Recall F'], 1, True)}** "
                    f"à **{_format(best['Recall F'], 1, True)}**."
                )
            result += (
                f" À configuration identique, le réglage initial au F1 macro donnait pour ce score "
                f"**{_format(previous[MEAN_F2])}**. Le F1 macro externe passe de "
                f"**{_format(previous['mean_f1'])}** à **{_format(best['mean_f1'])}**, "
                f"et les fausses alertes de **{_format(previous[FALSE_ALERTS], 1)}** "
                f"à **{_format(best[FALSE_ALERTS], 1)} pour 1 000 N**."
            )
            history = pd.read_csv(group_results / f"f2_{group}_tuning.csv").query("Stage == 'Validation interne'")
            total = history.groupby(key)["Epoch"].max()
            capped = int(total.eq(MAX_EPOCHS).sum())
            at_best = history.merge(
                folds[[*key, "Epochs"]].rename(columns={"Epochs": "Epoch"}),
                on=[*key, "Epoch"], validate="one_to_one",
            )
            first_loss = history.loc[
                history["Strategy"].eq(best["Strategy"]) & history["Epoch"].eq(1), "Validation loss"
            ].median()
            best_loss = at_best.loc[at_best["Strategy"].eq(best["Strategy"]), "Validation loss"].median()
            result += (
                f"\n\nPour ce pipeline, la perte de validation interne médiane passe de "
                f"**{_format(first_loss)}** à la première époque à **{_format(best_loss)}** à l’époque retenue. "
                f"Sur l’ensemble du groupe, les époques retenues vont de **{int(folds.Epochs.min())} à {int(folds.Epochs.max())}**. "
                f"Le plafond de {MAX_EPOCHS} époques est atteint dans **{capped} réglages sur {len(total)}**. "
                "Les courbes renseignent la progression de l’apprentissage pendant la durée étudiée."
                " Le mode d’agrégation des plis internes et le budget d’époques ont aussi changé depuis le benchmark initial."
            )
            late = int(folds["Epochs"].ge(MAX_EPOCHS - 2).sum())
            if late:
                fold_word = "pli" if late == 1 else "plis"
                result += (
                    f" Dans **{late} {fold_word}**, le meilleur score apparaît durant les trois dernières époques autorisées. "
                    "Un budget plus long permettrait de mesurer l’évolution du score au-delà de cette limite."
                )
            if group == "cnn_1d":
                original = group_scores.loc[group_scores["Strategy"].eq("Original")].iloc[0]
                original_baseline = baseline.loc[tuple(original[CONFIGURATION_COLUMNS])]
                result += (
                    f"\n\nSur données d’origine, le changement de protocole fait passer le F2 moyen sur S et F de "
                    f"**{_format(original_baseline[MEAN_F2])}** à **{_format(original[MEAN_F2])}** "
                    f"et les fausses alertes de **{_format(original_baseline[FALSE_ALERTS], 1)}** "
                    f"à **{_format(original[FALSE_ALERTS], 1)} pour 1 000 N**."
                )
        _set_text(cells[f"f2-{group}-interpretation"], result)
        _write_notebook(path, notebook)

    if final is not None:
        _update_final_comparison(root, ranking, by_fold, final)


def _update_final_comparison(root, ranking, by_fold, final):
    path = root / "notebooks/06_Final_Comparison.ipynb"
    notebook = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    for cell_id in ("sensibilite-beta-finalistes", "f2-comparaison-results"):
        _render_cell(cells[cell_id], root / "results")

    mask = by_fold[CONFIGURATION_COLUMNS].eq(final[CONFIGURATION_COLUMNS].to_dict()).all(axis=1)
    fold_scores = by_fold.loc[mask, MEAN_F2]
    next_score = float(ranking.iloc[1][MEAN_F2])
    best_global = ranking.loc[ranking["mean_f1"].idxmax()]
    if best_global[CONFIGURATION_COLUMNS].eq(final[CONFIGURATION_COLUMNS]).all():
        global_comparison = "Ce pipeline obtient aussi le meilleur F1 macro des six configurations."
    else:
        global_comparison = (
            f"**{_label(best_global)}** obtient le meilleur F1 macro "
            f"(**{_format(best_global['mean_f1'])}**), avec un F2 moyen sur S et F de **{_format(best_global[MEAN_F2])}** "
            f"et **{_format(best_global[FALSE_ALERTS], 1)}** fausses alertes pour 1 000 N."
        )
    fitted_setting = (
        f"Le réajustement final a retenu **{int(final['Epochs'])} époques**."
        if pd.notna(final.get("Epochs"))
        else f"Le réglage final a retenu les hyperparamètres `{final['Parameters']}`."
    )
    _set_text(cells["f2-modele-retenu"], (
        "## 4. Pipeline retenu au F2 moyen sur S et F\n\n"
        f"**{_label(final)}** arrive en tête des six configurations avec un F2 moyen sur S et F de "
        f"**{_format(final[MEAN_F2])}**, contre **{_format(next_score)}** pour la seconde configuration. "
        f"Ce score varie de **{_format(fold_scores.min())} à {_format(fold_scores.max())}** selon le pli externe. "
        f"Le rappel est de **{_format(final['Recall S'], 1, True)}** pour S et de "
        f"**{_format(final['Recall F'], 1, True)}** pour F. "
        f"Le F1 macro moyen est de **{_format(final['mean_f1'])}** et le taux de fausses alertes de "
        f"**{_format(final[FALSE_ALERTS], 1)} pour 1 000 N**.\n\n"
        f"{global_comparison}\n\n"
        f"{fitted_setting} Le pipeline a été ajusté sur tout `mitbih_train.csv` puis rechargé pour vérification. "
        "Les scores ci-dessus proviennent des prédictions hors pli. "
        "[Pipeline et résultat de validation](../results/comparison/f2_final_selection.csv) · "
        "[Scores des cinq classes](../results/comparison/f2_validation_per_class.csv)\n\n"
        "Le [notebook 04](04_CNN_1D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques) "
        "présente l’évaluation au test des références classiques et 1D sélectionnées au F1 macro et au F2 moyen sur S et F. "
        "Le [notebook 05](05_CNN_2D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques-et-les-cnn-1d) "
        "étend cette comparaison aux références 2D sur le même jeu de test."
    ))
    _write_notebook(path, notebook)
    if "f3-selection-results" in cells:
        from .resnet18_report import update_selection_notebook

        update_selection_notebook(root)
