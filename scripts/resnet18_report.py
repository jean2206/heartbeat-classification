"""Vérifier et publier les deux stratégies ResNet-18 après les cinq plis."""

import json
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown
from sklearn.model_selection import StratifiedKFold

from .eda import EDA_PLOT_STYLE
from .evaluation import _load_checkpoint, macro_f1
from .f2_notebooks import _format, _label, _render_cell, _set_text, _write_notebook
from .f2_protocol import OUTER_SPLITS, SEED
from .fbeta_analysis import fbeta_curves, leading_zones, mean_fbeta
from .notebook_display import LABELS, confusion_figure, result_table
from .resnet18_study import CRITERIA, MODEL_NAME, SCORES_FILE
from .selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2, rare_class_scores


STRATEGIES = {"Original": ".resnet18_checkpoints", "uniform": ".resnet18_augmented_checkpoints"}
COMPACT = "CNN 2D compact"
SUMMARY = "resnet18_validation_summary.csv"
FOLDS = "resnet18_validation_folds.csv"
TUNING = "resnet18_validation_tuning.csv"
PREDICTIONS = "resnet18_validation_predictions.npz"
SELECTION = "Réglage"


def _read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return archive["labels"], dict(zip(
            map(tuple, archive["configurations"]), archive["predictions"], strict=True,
        ))


def _ready_checkpoints(path, partitions):
    for folder in sorted(path.iterdir(), key=lambda entry: entry.stat().st_mtime, reverse=True):
        if not folder.is_dir():
            continue
        checkpoints = {
            (criterion, fold): _load_checkpoint(folder / f"{criterion}-{fold}.json", len(indices))
            for fold, indices in enumerate(partitions, 1)
            for criterion in CRITERIA
        }
        if all(checkpoints.values()):
            return folder, checkpoints
    raise ValueError(f"Les cinq plis doivent être terminés dans {path}.")


def _compare(directory):
    labels, initial = _read_archive(directory / "cnn_2d_benchmark_predictions.npz")
    f2_labels, retuned = _read_archive(directory / "f2_cnn_2d_predictions.npz")
    np.testing.assert_array_equal(labels, f2_labels)
    outer = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    partitions = [valid for _, valid in outer.split(labels, labels)]
    fold_ids = np.zeros(len(labels), dtype=np.int8)
    for fold, valid in enumerate(partitions, 1):
        fold_ids[valid] = fold

    scores, by_fold, history, archived = [], [], [], {}
    for strategy, name in STRATEGIES.items():
        folder, checkpoints = _ready_checkpoints(directory / name, partitions)
        history.extend(pd.read_csv(folder / f"reglage-{fold}.csv").assign(Strategy=strategy, Fold=fold)
                       for fold in range(1, OUTER_SPLITS + 1))
        for criterion in CRITERIA:
            compact_reference = (initial if criterion == "F1 macro" else retuned).get(
                ("CNN 2D", "CWT scalogram", strategy),
            )
            resnet_prediction = np.empty(len(labels), dtype=np.int8)
            for fold, valid in enumerate(partitions, 1):
                _, predicted = checkpoints[criterion, fold]
                resnet_prediction[valid] = predicted
            comparisons = {MODEL_NAME: resnet_prediction}
            if compact_reference is not None:
                comparisons[COMPACT] = compact_reference
            for model, predicted in comparisons.items():
                identity = {"Model": model, "Representation": "CWT scalogram", "Strategy": strategy, SELECTION: criterion}
                fold_scores = []
                for fold, valid in enumerate(partitions, 1):
                    epoch = checkpoints[criterion, fold][0]["Epochs"] if model == MODEL_NAME else None
                    f1 = macro_f1(labels[valid], predicted[valid])
                    fold_scores.append(f1)
                    by_fold.append({
                        **identity, "Fold": fold, "Epochs": epoch, "F1 macro": f1,
                        **rare_class_scores(labels[valid], predicted[valid]),
                    })
                scores.append({
                    **identity, "mean_f1": np.mean(fold_scores), "std_f1": np.std(fold_scores, ddof=1),
                    **rare_class_scores(labels, predicted),
                })
                archived[tuple(identity.values())] = predicted

    folds = pd.DataFrame(by_fold)
    original = folds.loc[folds["Strategy"].eq("Original")].set_index(["Fold", SELECTION, "Model"])
    published = pd.read_csv(directory / SCORES_FILE).set_index(["Fold", SELECTION, "Model"])
    for column in ("F1 macro", MEAN_F2, "Recall S", "Recall F", FALSE_ALERTS):
        np.testing.assert_allclose(original.loc[published.index, column], published[column], atol=1e-12)
    return pd.DataFrame(scores), folds, pd.concat(history, ignore_index=True), labels, fold_ids, archived


def validation_figure(trace, folds):
    groups = trace.groupby("Strategy", sort=False)
    with plt.rc_context(EDA_PLOT_STYLE):
        figure, axes = plt.subplots(1, len(groups), figsize=(10, 3.6), layout="constrained")
        for axis, (strategy, values) in zip(np.atleast_1d(axes), groups, strict=True):
            selected = folds.loc[
                folds["Model"].eq(MODEL_NAME) & folds["Strategy"].eq(strategy) & folds[SELECTION].eq("F2")
            ].set_index("Fold")
            for fold, epochs in values.groupby("Fold", sort=True):
                chosen = int(selected.at[fold, "Epochs"])
                line, = axis.plot(epochs["Epoch"], epochs[MEAN_F2], label=f"Pli {fold}")
                score = epochs.loc[epochs["Epoch"].eq(chosen), MEAN_F2].item()
                axis.scatter(chosen, score, color=line.get_color(), zorder=3)
            axis.set(title=LABELS[strategy], xlabel="Époque", ylabel="F2 moyen sur S et F", ylim=(0, 1))
            axis.grid(alpha=0.25)
            axis.legend(ncol=3, fontsize="small")
        return _image(figure)


def _image(figure):
    with BytesIO() as data:
        figure.savefig(data, format="png", dpi=150, bbox_inches="tight")
        rendered = Image(data=data.getvalue())
    plt.close(figure)
    return rendered


METRIC_COLUMNS = ["mean_f1", MEAN_F2, "Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS]
MEAN_F3 = "F3 moyen sur S et F"


def _configuration_label(row):
    return f"{row['Model']} · {LABELS[row['Strategy']]}"


def f1_confusions(directory):
    labels, predictions = _read_archive(directory / PREDICTIONS)
    groups = {(model, strategy): predicted for (model, _, strategy, criterion), predicted in predictions.items()
              if criterion == "F1 macro"}
    with plt.rc_context(EDA_PLOT_STYLE):
        return _image(confusion_figure(labels, groups, partition="Validation externe"))


def fbeta_outputs(directory):
    scores = pd.read_csv(directory / SUMMARY)
    ordered, fractions = fbeta_curves(scores.loc[scores[SELECTION].eq("F1 macro")])
    labels, predictions = _read_archive(directory / PREDICTIONS)
    edges, leaders = leading_zones(fractions)
    weights = [
        next((weight for weight in (4, 1) if low < weight < high or weight == low == 1), (low + high) / 2)
        for low, high in zip(edges[:-1], edges[1:])
    ]
    zones = ordered.loc[leaders, ["Model", "Strategy"]].reset_index(drop=True)
    zones.insert(0, "De (β²)", edges[:-1])
    zones.insert(1, "À (β²)", edges[1:])
    zones["Poids du classement"] = weights
    with plt.rc_context(EDA_PLOT_STYLE):
        score = "Fβ moyen sur S et F"
        grid = np.linspace(1, 9, 161)
        curves = mean_fbeta(grid, fractions)
        figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for leader in dict.fromkeys(leaders):
            axis.plot(grid, curves[:, leader], label=_configuration_label(ordered.loc[leader]))
        for edge in edges[1:-1]:
            axis.axvline(edge, color="#64748b", linestyle=":", linewidth=1)
        axis.axvline(4, color="#64748b", linestyle="--", label="F2 (4:1)")
        axis.set(xlabel="Poids relatif d’un faux négatif (β²)", ylabel=score,
                 title="Configurations en tête selon le poids du rappel", xlim=(1, 9))
        axis.legend()
        outputs = [result_table(zones), _image(figure)]
        for index, weight in enumerate(weights, 1):
            ranking = ordered.assign(**{score: mean_fbeta(weight, fractions)})
            ranking = ranking.sort_values([score, FALSE_ALERTS], ascending=[False, True], ignore_index=True)
            winner = ranking.iloc[0]
            config = tuple(winner[column] for column in CONFIGURATION_COLUMNS)
            model, representation, strategy = config
            matrix = confusion_figure(
                labels, {(model, strategy): predictions[(*config, "F1 macro")]},
                partition="Validation externe", representation=representation,
            )
            matrix.set_size_inches(4.5, 3.6)
            columns = ["Model", "Strategy", score, "Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS]
            beta = f"β = {_format(np.sqrt(weight))}" if weight != 4 else "β = 2 (F2)"
            outputs.extend([
                Markdown(f"**Zone {index} · {beta}**"),
                result_table(ranking[columns].head(5)),
                _image(matrix),
                Markdown(
                    f"**{_configuration_label(winner)}** reconnaît **{_format(winner['Recall S'], 1, True)}** "
                    f"des S et **{_format(winner['Recall F'], 1, True)}** des F. "
                    f"Cette configuration produit **{_format(winner[FALSE_ALERTS], 1)} fausses alertes pour 1 000 N**."
                ),
            ])
    return outputs


def selection_ranking(results, scores=None):
    """Reclasser au F3 les candidats réglés au F2 et déjà évalués."""
    classes = [*CONFIGURATION_COLUMNS, *METRIC_COLUMNS]
    candidates = pd.read_csv(results / "comparison/f2_comparison.csv")[classes]
    archive = results / "cnn_2d" / SUMMARY
    if scores is None and archive.is_file():
        scores = pd.read_csv(archive)
    if scores is not None:
        additions = scores.loc[scores["Model"].eq(MODEL_NAME) & scores[SELECTION].eq("F2"), classes]
        candidates = pd.concat([candidates, additions], ignore_index=True)
    ranked, fractions = fbeta_curves(candidates)
    ranked[MEAN_F3] = mean_fbeta(9, fractions)
    return ranked.sort_values([MEAN_F3, FALSE_ALERTS], ascending=[False, True], ignore_index=True)


def _classified_as_n(results, configuration):
    for group in ("classical", "cnn_1d", "cnn_2d"):
        labels, predictions = _read_archive(results / group / f"f2_{group}_predictions.npz")
        if configuration in predictions:
            predicted = predictions[configuration]
            break
    else:
        labels, predictions = _read_archive(results / "cnn_2d" / PREDICTIONS)
        predicted = predictions[(*configuration, "F2")]
    return tuple((int(np.sum((labels == code) & (predicted == 0))), int(np.sum(labels == code)))
                 for code in (1, 3))


def _text_for_resnet(scores):
    resnet = scores.loc[scores["Model"].eq(MODEL_NAME)].set_index(["Strategy", SELECTION])
    paragraphs = []
    for strategy in STRATEGIES:
        before, after = (resnet.loc[strategy, criterion] for criterion in CRITERIA)
        paragraphs.append(
            f"**{LABELS[strategy]}.** Avec le réglage au F2, le score sur S et F passe de "
            f"**{_format(before[MEAN_F2])} à {_format(after[MEAN_F2])}**. Le F1 macro passe de "
            f"**{_format(before['mean_f1'])} à {_format(after['mean_f1'])}** et les fausses alertes de "
            f"**{_format(before[FALSE_ALERTS], 1)} à {_format(after[FALSE_ALERTS], 1)} pour 1 000 N**."
        )
    after = resnet.xs("F2", level=SELECTION)
    best = after[MEAN_F2].idxmax()
    compact = scores.loc[scores["Model"].eq(COMPACT) & scores[SELECTION].eq("F2")].iloc[0]
    paragraphs.append(
        f"**Comparaison.** Le meilleur F2 du ResNet-18 est de **{_format(after.at[best, MEAN_F2])}** "
        f"avec la stratégie **{LABELS[best]}**. Sur données d’origine, le ResNet-18 réglé au F2 obtient "
        f"**{_format(after.at['Original', MEAN_F2])}** et le compact réglé au F2 **{_format(compact[MEAN_F2])}**."
    )
    return "\n\n".join(paragraphs)


def _align_architecture_sections(notebook, cells):
    if "architecture-resnet18" in cells:
        return
    architecture = cells["architecture"]
    intro, models = "".join(architecture["source"]).split("### 3.1", 1)
    compact, resnet = models.split("### 3.2", 1)
    sections = [
        ("architecture-compact", "### 3.1" + compact),
        ("architecture-resnet18", "### 3.2" + resnet),
        ("architecture-reglages", """
### 3.3 Réglages communs

Les deux CNN utilisent Adam et minimisent l’entropie croisée sur les cinq classes. La tête applique
un dropout de 20 % à l’apprentissage, puis une couche linéaire qui donne un score par classe. La
prédiction correspond au score maximal. Le tableau suivant vérifie les dimensions sur quatre battements.
"""),
    ]
    _set_text(architecture, intro)
    index = notebook["cells"].index(architecture) + 1
    for cell_id, text in sections:
        cell = {"id": cell_id, "cell_type": "markdown", "metadata": {}}
        _set_text(cell, text)
        if cell_id == "architecture-compact" and "attachments" in architecture:
            cell["attachments"] = architecture.pop("attachments")
        notebook["cells"].insert(index, cell)
        index += 1


def _align_validation_sections(cells, scores):
    _set_text(cells["entrainement-protocole"], """
## 4. Entraînement et choix du nombre d’époques

Le benchmark croise **deux architectures et deux stratégies**. Dans chacun des cinq plis externes, trois entraînements
internes suivent le F1 macro de validation, avec un plafond de 20 époques et une patience de 4. La médiane
des trois meilleures époques fixe le réajustement sur l’apprentissage externe. Chaque battement est prédit
par le modèle ajusté en dehors de son pli. La section 5.3 présente le réglage complémentaire au F2.

Les calculs redémarrent à partir des états compatibles sauvegardés par pli.
[Entraînement sur données d’origine](../scripts/resnet18_study.py) ·
[Entraînement avec augmentation](../scripts/resnet18_augmented_study.py)
""")
    _set_text(cells["cnn-2d-strategies-run"], """
from scripts.resnet18_report import FOLDS, SUMMARY

study_directory = results_dir / "cnn_2d"
resnet_summary = pd.read_csv(study_directory / SUMMARY)
resnet_folds = pd.read_csv(study_directory / FOLDS)
""")
    _set_text(cells["chroniques"], """
### 4.1 Époques retenues

Le tableau indique le nombre d’époques retenu au F1 macro pour chaque architecture et chaque pli externe.
Les courbes du compact du benchmark initial et les trajectoires internes au F2 complètent cette lecture.
[Courbes du compact et du premier résiduel](../results/cnn_2d/cnn_2d_benchmark_learning_curves.png)
""")
    _set_text(cells["courbes-entrainement"], """
from scripts.resnet18_report import COMPACT, MODEL_NAME

compact_folds = pd.read_csv(study_directory / "cnn_2d_benchmark_folds.csv")
compact_folds = compact_folds.loc[
    compact_folds["Model"].eq("CNN 2D") & compact_folds["Strategy"].isin(["Original", "uniform"])
].assign(Model=COMPACT)
resnet_epochs = resnet_folds.loc[resnet_folds["Model"].eq(MODEL_NAME) & resnet_folds["Réglage"].eq("F1 macro")]
keys = ["Model", "Strategy", "Fold", "Epochs"]
epochs = pd.concat([compact_folds[keys], resnet_epochs[keys]], ignore_index=True)
display(result_table(epochs.pivot(index="Fold", columns=["Model", "Strategy"], values="Epochs")))
""")
    _set_text(cells["interpretation-courbes"], """
Pour le compact sur données d’origine, les durées retenues vont de 14 à 19 époques. La section 5.3
montre l’évolution du F2 interne et les époques retenues sur les deux stratégies du ResNet-18.
""")
    _set_text(cells["validation-resultats"], """
## 5. Comparaison en validation externe

### 5.1 Comparaison globale au F1 macro

Le classement repose sur la moyenne des cinq F1 macro externes, chacun calculé sur les cinq classes.
Les rappels et précisions de S et F sont calculés sur les prédictions hors pli réunies. Les matrices
sont normalisées par classe réelle.
""")
    _set_text(cells["cnn-2d-strategies-results"], """
from scripts.resnet18_report import METRIC_COLUMNS, f1_confusions

columns = ["Model", "Strategy", *METRIC_COLUMNS]
ranking_f1 = resnet_summary.loc[resnet_summary["Réglage"].eq("F1 macro")]
ranking_f1 = ranking_f1.sort_values("mean_f1", ascending=False, ignore_index=True)
ranking_f1.index = pd.RangeIndex(1, len(ranking_f1) + 1, name="Rang")
display(result_table(ranking_f1[columns].head(5)))
display(f1_confusions(study_directory))
""")
    best_f1 = scores.loc[scores[SELECTION].eq("F1 macro")].sort_values("mean_f1", ascending=False).iloc[0]
    _set_text(cells["cnn-2d-strategies-interpretation"], (
        f"**{_configuration_label(best_f1)}** arrive en tête avec un F1 macro de "
        f"**{_format(best_f1['mean_f1'])}**. Ses rappels atteignent "
        f"**{_format(best_f1['Recall S'], 1, True)}** pour S et "
        f"**{_format(best_f1['Recall F'], 1, True)}** pour F. Le classement suivant "
        "examine spécifiquement la détection de ces deux classes. "
        "[Benchmark initial par architecture et stratégie](../results/comparison/cnn_2d_vs_1d_strategies_validation.csv)"
    ))
    _set_text(cells["choix-fbeta-2d"], """
### 5.2 Classement orienté vers les classes S et F

Comme dans le [notebook 03](03_Machine_Learning.ipynb#53-classement-orienté-vers-les-classes-s-et-f),
on calcule le Fβ séparément pour les classes S et F, puis on moyenne ces deux valeurs.
Le F1 macro de la section 5.1 accorde un poids égal aux cinq classes. Le F2 sur S et F donne davantage
de poids à leur rappel, avec un poids de 4 pour un faux négatif dans le dénominateur, contre 1 pour un faux positif.

On fait varier le poids β² de **1:1 à 9:1** sur les mêmes prédictions du benchmark réglé au F1 macro.
Le graphique indique les configurations en tête sur cette plage. Chaque zone contient un classement,
la matrice de confusion de son premier modèle et une lecture des rappels et des fausses alertes.
""")
    _set_text(cells["analyse-sensibilite-fbeta-2d"], """
from scripts.resnet18_report import fbeta_outputs

display(*fbeta_outputs(study_directory))
""")


def _update_05(root, results, scores):
    path = root / "notebooks/05_CNN_2D.ipynb"
    notebook = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    _align_architecture_sections(notebook, cells)
    _align_validation_sections(cells, scores)
    archive_cells = {
        "cnn-2d-comparaison-intro", "cnn-2d-comparaison-appariee", "cnn-2d-comparaison-lecture",
        "f2-cnn_2d-protocol", "f2-cnn_2d-results", "f2-cnn_2d-lecture-figures", "f2-cnn_2d-interpretation",
    }
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] not in archive_cells]
    introduction = "".join(cells["titre"]["source"]).replace(
        "sur les mêmes scalogrammes et à stratégie d’apprentissage identique.",
        "sur les mêmes scalogrammes, avec les données d’origine et avec augmentation.",
    )
    _set_text(cells["titre"], introduction)
    data = "".join(cells["donnees-protocole"]["source"]).replace(
        "L’expérience ResNet-18 fixe la stratégie aux **données d’origine** pour comparer les\n"
        "architectures lors de ce premier essai.",
        "Le ResNet-18 est évalué sur **données d’origine** et avec **augmentation**.",
    )
    _set_text(cells["donnees-protocole"], data)
    _set_text(cells["resnet18-protocol"], """
### 5.3 Vérification du réglage au F2 sur le ResNet-18

On compare les réglages au **F1 macro** et au **F2 sur S et F** du ResNet-18, sur données d’origine et avec
augmentation, comme pour le CNN résiduel du notebook 04. Les deux stratégies utilisent les mêmes cinq plis
externes et trois plis internes. Pour chaque partition d’apprentissage, les battements augmentés sont générés
à partir des signaux de cette partition puis transformés par la même CWT. Les partitions de validation
conservent leurs battements d’origine.

| Protocole | Choix de l’époque | Plafond | Patience |
| --- | --- | ---: | ---: |
| F1 macro | Médiane des trois meilleures époques déterminées séparément dans les plis internes | 20 | 4 |
| F2 sur S et F | Époque au meilleur F2 moyen calculé sur les prédictions des trois plis internes réunies | 30 | 6 |

Les deux réglages du ResNet-18 partagent les trois trajectoires internes. Les époques retenues correspondent
aux états évalués sur le pli externe, après réajustement sur sa partition d’apprentissage. Adam et la précision
mixte bfloat16 sont utilisés sur la RTX. Les cartes augmentées restent en mémoire centrale et sont transférées
sur le GPU par lots de 256.

Le **F1 macro** est la moyenne des cinq scores externes. Le **F2 sur S et F**, les rappels, les précisions et
les fausses alertes sont calculés sur les prédictions hors pli réunies. Le compact fournit les repères issus
du benchmark initial et du réglage complémentaire sur données d’origine. Les points des courbes indiquent
l’époque retenue au F2 dans chaque pli externe.
[Scores par pli](../results/cnn_2d/resnet18_validation_folds.csv) ·
[Prédictions hors pli](../results/cnn_2d/resnet18_validation_predictions.npz) ·
[Réglage du compact au F2](../results/cnn_2d/f2_cnn_2d_tuning.csv)
""")
    _set_text(cells["resnet18-results"], """
from scripts.resnet18_report import FOLDS, METRIC_COLUMNS, MODEL_NAME, SUMMARY, TUNING, validation_figure

archive_dir = results_dir / "cnn_2d"
resnet = pd.read_csv(archive_dir / SUMMARY)
folds = pd.read_csv(archive_dir / FOLDS)
display(result_table(resnet[["Model", "Strategy", "Réglage", *METRIC_COLUMNS]]))
epochs = folds.loc[folds["Model"].eq(MODEL_NAME)]
display(result_table(epochs.pivot(index="Fold", columns=["Strategy", "Réglage"], values="Epochs")))
display(validation_figure(pd.read_csv(archive_dir / TUNING), folds))
""")
    _set_text(cells["resnet18-interpretation"], _text_for_resnet(scores))
    _set_text(cells["synthese"], """
## 8. Bilan et suite du projet

Le benchmark initial compare les performances sur les cinq classes au F1 macro. Le classement au Fβ rend
visible le compromis entre la détection de S et F et les fausses alertes. Le **ResNet-18** est comparé au
compact sur les cinq plis et selon les deux règles de sélection du nombre d’époques en section 5.3.
La section 7 présente l’évaluation au test des références du protocole initial. La séparation des patients
reste indéterminée dans l’export MIT-BIH.

Le [notebook 06](06_Final_Comparison.ipynb) compare les candidats classiques, 1D et 2D en validation et
présente l’extension du classement aux deux stratégies du ResNet-18.
""")
    for cell_id in ("cnn-2d-strategies-run", "resnet18-results"):
        _render_cell(cells[cell_id], results)
    for cell_id in ("courbes-entrainement", "cnn-2d-strategies-results", "analyse-sensibilite-fbeta-2d"):
        cell = cells[cell_id]
        source = cell["source"]
        cell["source"] = [*cells["cnn-2d-strategies-run"]["source"], "\n\n", *source]
        _render_cell(cell, results)
        cell["source"] = source
    _write_notebook(path, notebook)


def update_selection_notebook(root, scores=None):
    results = root / "results"
    path = root / "notebooks/06_Final_Comparison.ipynb"
    notebook = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    ranking = selection_ranking(results, scores)
    best = ranking.iloc[0]
    config = tuple(best[CONFIGURATION_COLUMNS])
    best_f2 = ranking.loc[ranking[MEAN_F2].idxmax()]
    missed_s, missed_f = _classified_as_n(results, config)
    completed = ranking["Model"].eq(MODEL_NAME).any()
    scope = (
        f"Les {len(ranking)} configurations comprennent les six références du protocole initial et les deux "
        "variantes du ResNet-18 réglées au F2, sur données d’origine et avec augmentation."
        if completed else
        "Les six configurations du protocole initial ont terminé leur validation. Le choix reste provisoire "
        "jusqu’à l’intégration des deux variantes du ResNet-18."
    )
    _set_text(cells["titre"], """
# Comparaison finale des modèles MIT-BIH

Les [modèles classiques](03_Machine_Learning.ipynb), les [CNN 1D](04_CNN_1D.ipynb) et les
[CNN 2D](05_CNN_2D.ipynb) sont évalués sur les mêmes plis MIT-BIH. Le projet part du **F1 macro**
pour comparer les cinq classes, utilise le **F2 sur S et F** pour orienter le réglage, puis retient le
**F3 sur S et F** pour départager en validation les modèles issus de ce réglage.
""")
    _set_text(cells["protocole-comparaison-f2"], """
## 1. Protocole commun

| Comparaison initiale | Configurations |
| --- | --- |
| Trois familles sur données d’origine | XGBoost avec MiniRocket, CNN 1D résiduel, CNN 2D compact sur scalogrammes |
| Variantes présélectionnées | XGBoost avec MiniRocket et pondération, CNN 1D résiduel augmenté, forêt aléatoire avec MiniRocket et augmentation |

Les **cinq plis externes**, les **trois plis internes** et la graine **42** sont communs. Le réglage ciblé
maximise le **F2 moyen sur S et F** des prédictions internes réunies pour sélectionner les hyperparamètres
classiques ou le nombre d’époques des CNN. L’entraînement des CNN minimise l’entropie croisée.
Les scores comparatifs sont calculés sur la validation externe. Le F1 macro est la moyenne des cinq plis.
Le F2 et le F3 sont calculés séparément sur S et F à partir des prédictions hors pli réunies, puis moyennés.
Les six premières références ont été présélectionnées à partir des benchmarks de validation.
[Protocole initial](../results/comparison/f2_protocol.json) ·
[Définition du Fβ](03_Machine_Learning.ipynb#53-classement-orienté-vers-les-classes-s-et-f)
""")
    _set_text(cells["justification-beta-f2"], """
## 2. Du F1 macro au F3

Le **F1 macro** donne le même poids aux cinq classes et sert de référence pour la qualité globale de la
classification. Les rappels par classe révèlent combien de battements S et F échappent à la reconnaissance.
Le **F2** a orienté le réglage vers ces classes en donnant un poids de **4 pour 1** aux faux négatifs
par rapport aux faux positifs dans le dénominateur.

Pour la **sélection finale**, on donne davantage de poids au rappel, avec **β = 3**, soit **9 pour 1**
dans la même formule. On applique le F3 aux prédictions de validation des modèles déjà réglés au F2.
Le critère de réglage reste donc le F2 et le critère de classement final est le F3. Ce reclassement
conserve les configurations évaluées et isole l’effet du changement de score sur le choix du modèle.
Le tableau final conserve les deux scores, les rappels, les précisions et le taux de fausses alertes.

L’expérimentation porte sur des **battements ECG**. Pour éclairer l’objectif de détection, on examine
aussi les battements S et F classés N, en complément du rappel de chacune des deux classes.
Le tableau ci-dessous montre d’abord la sensibilité à **β entre 1 et 3** pour les six références initiales,
avec leurs prédictions issues du réglage au F1 macro puis avec celles du réglage au F2.
""")
    _set_text(cells["f2-comparaison-protocole"], """
## 3. Comparaison au F2 sur les mêmes plis externes

Le premier tableau compare les trois références initiales sur données d’origine. Le second présente les
cinq premiers au F2. Les deux tableaux suivants détaillent, par pli et par classe, les résultats du premier
modèle de ce classement. Les fausses alertes comptent les battements N prédits S ou F pour 1 000 N.
[Classement au F2](../results/comparison/f2_comparison.csv) · [Scores par pli](../results/comparison/f2_outer_scores.csv)
""")

    explanation = {"cell_type": "markdown", "id": "f3-selection-protocol", "metadata": {}}
    table = {"cell_type": "code", "id": "f3-selection-results", "metadata": {},
             "execution_count": None, "outputs": []}
    _set_text(explanation, f"""
## 4. Sélection au F3 parmi les modèles réglés au F2

{scope} [Étude du ResNet-18](05_CNN_2D.ipynb#53-vérification-du-réglage-au-f2-sur-le-resnet-18)

Le tableau affiche les cinq premiers **triés au F3** et conserve le F2 pour comparer les deux critères.
Le reclassement réutilise les prédictions hors pli de la section 3 et celles du ResNet-18 lorsque ses
deux séries sont publiées.
""")
    _set_text(table, """
from scripts.resnet18_report import MEAN_F3, selection_ranking
from scripts.selection import MEAN_F2

top5 = selection_ranking(results_dir).head(5).copy()
score_index = top5.columns.get_loc(MEAN_F2) + 1
top5.insert(score_index, MEAN_F3, top5.pop(MEAN_F3))
top5.index = pd.RangeIndex(1, len(top5) + 1, name="Rang")
display(result_table(top5))
""")
    interpretation = {"cell_type": "markdown", "id": "f3-selection-interpretation", "metadata": {}}
    stability = (
        "Le même modèle arrive en tête au F2 et au F3."
        if config == tuple(best_f2[CONFIGURATION_COLUMNS]) else
        f"Au F2, **{_label(best_f2)}** arrive en tête avec **{_format(best_f2[MEAN_F2])}**."
    )
    _set_text(interpretation, f"""
**{_label(best)}** arrive en tête avec un **F3 de {_format(best[MEAN_F3])}** et un **F2 de {_format(best[MEAN_F2])}**.
{stability}

Ce modèle reconnaît **{_format(best['Recall S'], 1, True)}** des S et **{_format(best['Recall F'], 1, True)}** des F.
Parmi les battements S et F, il classe N **{missed_s[0]} S sur {missed_s[1]}** et **{missed_f[0]} F sur {missed_f[1]}**.
Il génère **{_format(best[FALSE_ALERTS], 1)} fausses alertes pour 1 000 N**. Le choix privilégie la détection
de S et F, avec cette charge d’alertes observée sur la validation.
""")
    regenerated_ids = {explanation["id"], table["id"], interpretation["id"],
                       "resnet18-extension-protocol", "resnet18-extension-results"}
    notebook["cells"] = [
        cell for cell in notebook["cells"] if cell["id"] not in regenerated_ids
    ]
    index = notebook["cells"].index(cells["f2-modele-retenu"])
    notebook["cells"][index:index] = [explanation, table, interpretation]
    saved = pd.read_csv(results / "comparison/f2_final_selection.csv").iloc[0]
    saved_setting = (
        f"Le réglage au F2 sur l’apprentissage complet a retenu **{int(saved['Epochs'])} époques**."
        if pd.notna(saved.get("Epochs")) else "Les hyperparamètres choisis au F2 figurent dans le rapport de réglage."
    )
    relation = (
        "Ce fichier correspond à la configuration en tête du classement au F3."
        if config == tuple(saved[CONFIGURATION_COLUMNS]) else
        f"Le premier modèle au F3 dans l’expérience étendue est **{_label(best)}**."
    )
    _set_text(cells["f2-modele-retenu"], f"""
## 5. Pipeline sauvegardé et évaluation au test

Le protocole initial a réajusté puis sauvegardé **{_label(saved)}** sur tout `mitbih_train.csv`.
{saved_setting} {relation}
[Pipeline sauvegardé et réglage interne](../results/comparison/f2_final_selection.csv)

Les notebooks [04](04_CNN_1D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques) et
[05](05_CNN_2D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques-et-les-cnn-1d) présentent les résultats
de test des configurations qu’ils identifient. Le classement F3 repose sur la validation.
""")
    _set_text(cells["limites-comparaison"], """
## 6. Généralisation à de nouveaux patients

Les plis de l’expérience sont construits à l’échelle des **battements**. Les identifiants des
enregistrements sources permettraient de définir des partitions disjointes par patient et d’évaluer
la généralisation à de nouveaux patients. Le poids des faux négatifs et la charge d’alertes acceptable
devraient être définis avec les utilisateurs pour une mise en œuvre clinique.
""")
    _render_cell(cells["f2-comparaison-results"], results)
    _render_cell(table, results)
    _write_notebook(path, notebook)


def publish(root):
    results = root / "results"
    directory = results / "cnn_2d"
    scores, folds, tuning, labels, fold_ids, predictions = _compare(directory)
    scores.to_csv(directory / SUMMARY, index=False)
    folds.to_csv(directory / FOLDS, index=False)
    tuning.to_csv(directory / TUNING, index=False)
    np.savez_compressed(
        directory / PREDICTIONS, configurations=np.asarray(list(predictions)),
        labels=labels, folds=fold_ids, predictions=np.stack(list(predictions.values())).astype(np.int8),
    )
    _update_05(root, results, scores)
    update_selection_notebook(root, scores)
    print(selection_ranking(results, scores).head(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    publish(Path(__file__).resolve().parents[1])
