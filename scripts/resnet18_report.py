"""Vérifier et publier les deux stratégies ResNet-18 après les cinq plis."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .cnn_1d_test_comparison import load_test_predictions
from .eda import EDA_PLOT_STYLE
from .evaluation import _load_checkpoint, class_report, macro_f1
from .f2_notebooks import _format, _label, _render_cell, _set_text, _write_notebook, f2_training_figure
from .f2_protocol import OUTER_SPLITS, SEED
from .fbeta_analysis import fbeta_curves, mean_fbeta
from .notebook_display import (
    LABELS, confusion_figure, fbeta_validation_outputs, figure_image, result_table, validation_per_class,
)
from .resnet18_f1_alignment import F1_MODELS, WEIGHTED_VALIDATION
from .resnet18_final import CRITERION, MODEL_SELECTION, PREDICTIONS_NAME as TEST_PREDICTIONS
from .resnet18_losses import LOSSES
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


def _benchmark_metrics(labels, predicted, partitions, identity, epochs):
    by_fold = []
    for fold, (epoch, valid) in enumerate(zip(epochs, partitions, strict=True), 1):
        by_fold.append({
            **identity, "Fold": fold, "Epochs": epoch,
            "F1 macro": macro_f1(labels[valid], predicted[valid]),
            **rare_class_scores(labels[valid], predicted[valid]),
        })
    f1 = [row["F1 macro"] for row in by_fold]
    score = {**identity, "mean_f1": np.mean(f1), "std_f1": np.std(f1, ddof=1),
             "mean_accuracy": np.mean([np.mean(labels[valid] == predicted[valid]) for valid in partitions]),
             **rare_class_scores(labels, predicted)}
    return score, by_fold


def _compare(directory):
    labels, initial = _read_archive(directory / "cnn_2d_benchmark_predictions.npz")
    f2_labels, retuned = _read_archive(directory / "f2_cnn_2d_predictions.npz")
    np.testing.assert_array_equal(labels, f2_labels)
    outer = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    partitions = [valid for _, valid in outer.split(labels, labels)]
    fold_ids = np.zeros(len(labels), dtype=np.int8)
    for fold, valid in enumerate(partitions, 1):
        fold_ids[valid] = fold

    compact_f1 = pd.read_csv(directory / "cnn_2d_benchmark_folds.csv").query("Model == 'CNN 2D'")
    compact_f1 = compact_f1.sort_values("Fold").set_index("Strategy")["Epochs"]
    compact_f2 = pd.read_csv(directory / "f2_cnn_2d_folds.csv").sort_values("Fold").set_index("Strategy")["Epochs"]
    scores, by_fold, history, archived = [], [], [], {}

    def collect(model, strategy, criterion, predicted, epochs):
        identity = {"Model": model, "Representation": "CWT scalogram", "Strategy": strategy, SELECTION: criterion}
        score, rows = _benchmark_metrics(labels, predicted, partitions, identity, epochs)
        scores.append(score)
        by_fold.extend(rows)
        archived[tuple(identity.values())] = predicted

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
            collect(MODEL_NAME, strategy, criterion, resnet_prediction,
                    [checkpoints[criterion, fold][0]["Epochs"] for fold in range(1, OUTER_SPLITS + 1)])
            if compact_reference is not None:
                compact_epochs = compact_f1 if criterion == "F1 macro" else compact_f2
                collect(COMPACT, strategy, criterion, compact_reference, compact_epochs.loc[strategy])

    weighted_path = directory / WEIGHTED_VALIDATION
    if weighted_path.is_file():
        with np.load(weighted_path, allow_pickle=False) as weighted:
            np.testing.assert_array_equal(weighted["labels"], labels)
            np.testing.assert_array_equal(weighted["folds"], fold_ids)
            predicted = weighted["predictions"]
            if predicted.shape != labels.shape or not np.isin(predicted, np.unique(labels)).all():
                raise ValueError("Prédictions pondérées du ResNet-18 invalides.")
            collect(MODEL_NAME, "Weighted", "F1 macro", predicted, weighted["epochs"])
        collect(COMPACT, "Weighted", "F1 macro", initial["CNN 2D", "CWT scalogram", "Weighted"],
                compact_f1.loc["Weighted"])

    folds = pd.DataFrame(by_fold)
    original = folds.loc[folds["Strategy"].eq("Original")].set_index(["Fold", SELECTION, "Model"])
    published = pd.read_csv(directory / SCORES_FILE).set_index(["Fold", SELECTION, "Model"])
    for column in ("F1 macro", MEAN_F2, "Recall S", "Recall F", FALSE_ALERTS):
        np.testing.assert_allclose(original.loc[published.index, column], published[column], atol=1e-12)
    return pd.DataFrame(scores), folds, pd.concat(history, ignore_index=True), labels, fold_ids, archived


def validation_figure(trace, folds):
    if "Selected" in trace:
        selected = trace.loc[trace["Selected"], ["Strategy", "Fold", "Epoch"]].rename(columns={"Epoch": "Epochs"})
    else:
        selected = folds.loc[folds["Model"].eq(MODEL_NAME) & folds[SELECTION].eq("F2")]
        trace = trace.assign(Stage="Validation interne")
    return f2_training_figure(trace, selected)


METRIC_COLUMNS = ["mean_f1", MEAN_F2, "Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS]
MEAN_F3 = "F3 moyen sur S et F"


def _configuration_label(row):
    return f"{row['Model']} · {LABELS[row['Strategy']]}"


def f1_validation_details(directory):
    labels, predictions = _read_archive(directory / PREDICTIONS)
    groups = {(model, strategy): predicted for (model, _, strategy, criterion), predicted in predictions.items()
              if criterion == "F1 macro"}
    by_class = result_table(validation_per_class(labels, groups))
    matrix_groups = {(model, strategy): groups[model, strategy]
                     for model in (COMPACT, MODEL_NAME) for strategy in STRATEGIES}
    with plt.rc_context(EDA_PLOT_STYLE):
        figure = figure_image(confusion_figure(labels, matrix_groups, partition="Validation externe"))
    return by_class, figure


def fbeta_outputs(directory):
    scores = pd.read_csv(directory / SUMMARY)
    scores = scores.loc[scores[SELECTION].eq("F1 macro") & scores["Strategy"].isin(STRATEGIES)]
    labels, predictions = _read_archive(directory / PREDICTIONS)
    benchmark_predictions = {key[:3]: predicted for key, predicted in predictions.items()
                             if key[3] == "F1 macro" and key[2] in STRATEGIES}
    return fbeta_validation_outputs(scores, labels, benchmark_predictions, architectures=(COMPACT, MODEL_NAME))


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


def _validation_predictions(results, configuration):
    for group in ("classical", "cnn_1d", "cnn_2d"):
        labels, predictions = _read_archive(results / group / f"f2_{group}_predictions.npz")
        if configuration in predictions:
            return labels, predictions[configuration]
    labels, predictions = _read_archive(results / "cnn_2d" / PREDICTIONS)
    return labels, predictions[(*configuration, "F2")]


def f2_validation_details(results, configuration):
    """Retrouver les scores par pli et par classe d’un candidat réglé au F2."""
    if configuration[0] == MODEL_NAME:
        folds = pd.read_csv(results / "cnn_2d" / FOLDS)
        folds = folds.loc[folds[SELECTION].eq("F2")]
    else:
        folds = pd.read_csv(results / "comparison/f2_outer_scores.csv")
    mask = folds[CONFIGURATION_COLUMNS].eq(dict(zip(CONFIGURATION_COLUMNS, configuration, strict=True))).all(axis=1)
    columns = ["Fold", "F1 macro", MEAN_F2, "Recall S", "Recall F", FALSE_ALERTS]
    labels, predicted = _validation_predictions(results, configuration)
    return folds.loc[mask, columns].set_index("Fold"), class_report(labels, predicted)


def _classified_as_n(results, configuration):
    labels, predicted = _validation_predictions(results, configuration)
    return tuple((int(np.sum((labels == code) & (predicted == 0))), int(np.sum(labels == code)))
                 for code in (1, 3))


def _text_for_resnet(scores, trace=None):
    resnet = scores.loc[scores["Model"].eq(MODEL_NAME)].set_index(["Strategy", SELECTION])
    after = resnet.xs("F2", level=SELECTION)
    strategy = after[MEAN_F2].idxmax()
    best = after.loc[strategy]
    baseline = resnet.loc[strategy, "F1 macro"]
    paragraphs = [
        f"**{MODEL_NAME} · {LABELS[strategy]}** obtient le meilleur F2(S,F) des deux candidats réévalués "
        f"(**{_format(best[MEAN_F2])}**), avec des rappels de **{_format(best['Recall S'], 1, True)}** pour S et de "
        f"**{_format(best['Recall F'], 1, True)}** pour F. À configuration identique, le réglage initial au F1 macro "
        f"donnait un F2(S,F) de **{_format(baseline[MEAN_F2])}**. Le F1 macro externe passe de "
        f"**{_format(baseline['mean_f1'])}** à **{_format(best['mean_f1'])}**, et les fausses alertes de "
        f"**{_format(baseline[FALSE_ALERTS], 1)}** à **{_format(best[FALSE_ALERTS], 1)} pour 1 000 N**."
    ]
    if trace is not None:
        candidate = trace.loc[trace["Strategy"].eq(strategy)]
        first_loss = candidate.loc[candidate["Epoch"].eq(1), "Validation loss"].median()
        selected_loss = candidate.loc[candidate["Selected"], "Validation loss"].median()
        paragraphs.append(
            f"Dans le rejeu, la perte de validation interne médiane de cette configuration passe de "
            f"**{_format(first_loss)}** à la première époque à **{_format(selected_loss)}** à l’époque retenue."
        )
    other, = after.index.drop(strategy)
    previous, current = (resnet.loc[other, criterion] for criterion in CRITERIA)
    paragraphs.append(
        f"**{LABELS[other]}.** Le changement de protocole fait passer le F2(S,F) de "
        f"**{_format(previous[MEAN_F2])}** à **{_format(current[MEAN_F2])}** et les fausses alertes de "
        f"**{_format(previous[FALSE_ALERTS], 1)}** à **{_format(current[FALSE_ALERTS], 1)} pour 1 000 N**."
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
par le modèle ajusté en dehors de son pli. La section 5.3 présente le réglage complémentaire
au F2 moyen sur S et F.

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
### 4.1 Courbes d’apprentissage et époques retenues

Les courbes illustrent les trois stratégies du CNN compact sur le premier pli interne du premier tour.
Le trait vertical marque l’époque du meilleur F1 macro de validation. Le tableau indique le nombre
d’époques retenu au F1 macro pour le compact et le ResNet-18 sur chaque pli externe, avec les données
d’origine et l’augmentation. La section 5.3 présente les trajectoires du F2 moyen sur S et F
en validation interne pour le ResNet-18.
""")
    _set_text(cells["courbes-entrainement"], """
from IPython.display import Image
from scripts.resnet18_report import COMPACT, MODEL_NAME

display(Image(filename=str(study_directory / "cnn_2d_compact_learning_curves.png")))

compact_folds = pd.read_csv(study_directory / "cnn_2d_benchmark_folds.csv")
compact_folds = compact_folds.loc[
    compact_folds["Model"].eq("CNN 2D") & compact_folds["Strategy"].isin(["Original", "uniform"])
].assign(Model=COMPACT)
resnet_epochs = resnet_folds.loc[resnet_folds["Model"].eq(MODEL_NAME) & resnet_folds["Réglage"].eq("F1 macro")]
keys = ["Model", "Strategy", "Fold", "Epochs"]
epochs = pd.concat([compact_folds[keys], resnet_epochs[keys]], ignore_index=True)
display(result_table(epochs.pivot(index="Fold", columns=["Model", "Strategy"], values="Epochs")))
""")
    _set_text(cells["validation-resultats"], """
## 5. Comparaison en validation externe

### 5.1 Comparaison globale au F1 macro

Le tableau classe les configurations par **F1 macro moyen** sur les cinq plis externes.
L’écart-type et l’exactitude moyenne décrivent ces mêmes plis. Les rappels de S et F et les
métriques par classe reposent sur les prédictions hors pli regroupées. Dans les matrices
normalisées par classe réelle, la diagonale indique le rappel de chaque classe.
Le CNN compact occupe la première ligne et le ResNet-18 la seconde. Chaque ligne présente les données
d’origine à gauche et l’augmentation à droite.
""")
    _set_text(cells["cnn-2d-strategies-results"], """
from IPython.display import Markdown
from scripts.notebook_display import f1_validation_table
from scripts.resnet18_report import f1_validation_details

ranking_f1 = resnet_summary.loc[resnet_summary["Réglage"].eq("F1 macro")]
by_class, figure = f1_validation_details(study_directory)
display(f1_validation_table(ranking_f1))
display(Markdown("#### Métriques par classe"), by_class)
display(Markdown("#### Matrices de confusion"), figure)
""")
    best_f1 = scores.loc[scores[SELECTION].eq("F1 macro")].sort_values("mean_f1", ascending=False).iloc[0]
    _set_text(cells["cnn-2d-strategies-interpretation"], (
        "#### Interprétation\n\n"
        f"**{_configuration_label(best_f1)}** arrive en tête avec un F1 macro de "
        f"**{_format(best_f1['mean_f1'])}**. Ses rappels atteignent "
        f"**{_format(best_f1['Recall S'], 1, True)}** pour S et "
        f"**{_format(best_f1['Recall F'], 1, True)}** pour F. Le classement suivant "
        "examine spécifiquement la détection de ces deux classes. "
        "[Détail des scores du compact et du ResNet-18](../results/cnn_2d/resnet18_validation_summary.csv)"
    ))
    _set_text(cells["choix-fbeta-2d"], r"""
### 5.2 Classement orienté vers les classes S et F

On compare quatre configurations réglées au **F1(all)** sur les mêmes cinq plis externes. Le CNN compact
et le ResNet-18 sont chacun entraînés sur données d’origine et avec augmentation.

Comme dans le [notebook 03](03_Machine_Learning.ipynb#53-classement-orienté-vers-les-classes-s-et-f),
le score $F_{\beta}(S,F)=[F_\beta(S)+F_\beta(F)]/2$ est calculé sur les prédictions hors pli regroupées.
À β = 1, le F1(S,F) donne le même poids au rappel et à la précision dans chaque classe. À β = 2,
le poids d’un faux négatif dans le dénominateur est quatre fois celui d’un faux positif.

Le graphique suit les quatre courbes pour **β de 1 à 3**. Chaque tableau classe les quatre configurations
à une valeur de β représentative de sa zone. Les matrices de confusion utilisent les mêmes prédictions que
les classements. Les fausses alertes comptent les N prédits S ou F pour 1 000 N.
[Scores de validation](../results/cnn_2d/resnet18_validation_summary.csv) ·
[Prédictions hors pli](../results/cnn_2d/resnet18_validation_predictions.npz)
""")
    _set_text(cells["analyse-sensibilite-fbeta-2d"], """
from IPython.display import Markdown
from scripts.resnet18_report import fbeta_outputs

display(*fbeta_outputs(study_directory))
display(Markdown("#### Interprétation"))
display(Markdown(
    "Le **ResNet-18 sur données d’origine** arrive en tête jusqu’à **β ≈ 1,870**. "
    "Au-delà, le **ResNet-18 augmenté** prend la première place. À β = 2, il atteint **0,781** contre **0,773**, "
    "avec des rappels de **90,1 % pour S** et de **76,6 % pour F** et **25,3 fausses alertes pour 1 000 N** "
    "contre **2,7** sur données d’origine. Pour le compact, l’augmentation devance les données d’origine "
    "à partir de **β ≈ 1,957**."
))
""")


def _test_interpretation(results, archive):
    candidates, labels, predictions = load_test_predictions(archive)
    metrics = pd.DataFrame([
        {"mean_f1": macro_f1(labels, predicted), **rare_class_scores(labels, predicted)}
        for predicted in predictions
    ])
    summary = candidates.join(metrics)
    comparisons = []
    for criterion, name, metric in (("F1 macro", "F1(all)", "mean_f1"), ("F2", "F2(S,F)", MEAN_F2)):
        classical, one, resnet = (row for _, row in summary.loc[summary[CRITERION].eq(criterion)].iterrows())
        comparisons.append(
            f"**Références au {name}.** Le ResNet-18 obtient **{_format(resnet[metric])}**, contre "
            f"**{_format(one[metric])}** pour le CNN 1D résiduel et **{_format(classical[metric])}** pour "
            f"{LABELS.get(classical['Model'], classical['Model'])} avec MiniRocket. Face au CNN 1D, le rappel de S "
            f"est de **{_format(resnet['Recall S'], 1, True)} contre {_format(one['Recall S'], 1, True)}** "
            f"et celui de F de **{_format(resnet['Recall F'], 1, True)} contre {_format(one['Recall F'], 1, True)}**. "
            f"Les deux réseaux produisent respectivement **{_format(resnet[FALSE_ALERTS], 1)}** et "
            f"**{_format(one[FALSE_ALERTS], 1)}** fausses alertes pour 1 000 N."
        )

    test_index = summary.index[summary["Model"].eq(MODEL_NAME) & summary[CRITERION].eq("F1 macro")].item()
    row = summary.loc[test_index]
    key = (*row[CONFIGURATION_COLUMNS], "F1 macro")
    training_labels, out_of_fold = _read_archive(results / "cnn_2d" / PREDICTIONS)
    validation_predictions = out_of_fold[key]
    validation_metrics = rare_class_scores(training_labels, validation_predictions)
    validation_missed_s = np.mean(validation_predictions[training_labels == 1] == 0)
    test_missed_s = np.mean(predictions[test_index][labels == 1] == 0)
    return "\n\n".join([
        "### 7.1 Lecture des résultats", *comparisons,
        "### 7.2 Rappel de S entre validation et test",
        f"Pour **{_configuration_label(row)}**, le rappel de S passe de "
        f"**{_format(validation_metrics['Recall S'], 1, True)} en validation** à **{_format(row['Recall S'], 1, True)} au test**. "
        f"La part des S classés N passe de **{_format(validation_missed_s, 1, True)}** à "
        f"**{_format(test_missed_s, 1, True)}**. La précision de S passe de "
        f"**{_format(validation_metrics['Precision S'], 1, True)}** à **{_format(row['Precision S'], 1, True)}**.",
        "La validation regroupe les prédictions de cinq modèles ajustés séparément. Le test utilise un seul réseau "
        "ajusté sur tout l’apprentissage. La distribution des morphologies et la présence éventuelle de battements "
        "du même patient dans plusieurs plis peuvent aussi influer sur l’écart. Une séparation par patient "
        "nécessiterait les identifiants des enregistrements sources.",
    ])


def _align_final_sections(cells, results):
    selection = results / "cnn_2d" / MODEL_SELECTION
    archive = results / "comparison" / TEST_PREDICTIONS
    _set_text(cells["cnn-2d-models-protocole"], """
## 6. Sauvegarde et rechargement du ResNet-18

Les deux configurations retenues en validation sont le **ResNet-18 sur données d’origine réglé au F1(all)**
et le **ResNet-18 avec augmentation réglé au F2(S,F)**. Chacune est réglée sur trois plis stratifiés de
`mitbih_train.csv`, puis réajustée sur l’ensemble de ce fichier.

La configuration augmentée arrive également en tête du [classement final au F3(S,F)](06_Final_Comparison.ipynb).

Pour la première, on retient la médiane des trois meilleures époques au F1 macro. Pour la seconde, on retient
l’époque qui maximise le F2(S,F) des prédictions internes réunies. Les plafonds et les patiences sont ceux de la
section 5.3. Les scalogrammes des variantes augmentées sont calculés dans la partition d’apprentissage correspondante.
[Scores par pli en validation](../results/cnn_2d/resnet18_validation_folds.csv) · [Calcul des modèles sauvegardés](../scripts/resnet18_final.py)
""")
    f1_strategy = LABELS["Original"]
    if selection.is_file():
        report = pd.read_csv(selection).set_index(CRITERION)
        original_epochs = int(report.at["F1 macro", "Epochs"])
        f1_strategy = LABELS[report.at["F1 macro", "Strategy"]]
        augmented_epochs = int(report.at["F2", "Epochs"])
        internal = _format(report.at["F2", "Internal tuning F2"])
        _set_text(cells["cnn-2d-models-interpretation"], f"""
Le ResNet-18 **{f1_strategy}** retenu au F1(all) est réajusté pendant **{original_epochs} époques**. Pour le ResNet-18 augmenté,
le réglage sur tout l’apprentissage retient **{augmented_epochs} époques**, avec un F2(S,F) interne de **{internal}**.
[Rapport de sélection des deux fichiers](../results/cnn_2d/{MODEL_SELECTION})
""")
    else:
        _set_text(cells["cnn-2d-models-interpretation"], """
Le réglage et le réajustement des deux configurations sont planifiés à la suite du rejeu de la section 5.3.
Le rapport de sélection indiquera les époques retenues et les chemins des modèles sauvegardés.
""")
    _set_text(cells["cnn-2d-rechargement-description"], """
La cellule suivante recharge les deux modèles ResNet-18 retenus et affiche le chemin de chaque fichier `.pt`
à partir de la racine du projet.
""")
    _set_text(cells["cnn-2d-rechargement"], """
from IPython.display import Markdown
from scripts.resnet18_final import MODEL_SELECTION, load_resnet18

artifact_report_path = results_dir / "cnn_2d" / MODEL_SELECTION
if artifact_report_path.is_file():
    for model_file in pd.read_csv(artifact_report_path)["Model file"]:
        reference_model, cwt_settings = load_resnet18(results_dir.parent / model_file)
        display(Markdown(f"Modèle rechargé · `{model_file}`"))
else:
    display(Markdown("Les fichiers ResNet-18 seront disponibles après leur réajustement."))
""")
    archive_link = f" · [Prédictions de test](../results/comparison/{TEST_PREDICTIONS})" if archive.is_file() else ""
    _set_text(cells["test-protocole"], f"""
## 7. Comparaison au test avec les modèles classiques et les CNN 1D

Les six configurations sont choisies en validation et comparées sur les **21 892 mêmes battements** de
`mitbih_test.csv`. On compare les trois familles pour chacun des critères de sélection.

- **F1(all)** — XGBoost avec MiniRocket et CNN 1D résiduel sur données d’origine, ainsi que ResNet-18 · {f1_strategy}.
- **F2(S,F)** — forêt aléatoire avec MiniRocket, CNN 1D résiduel et ResNet-18, tous trois avec augmentation.
  Les deux CNN sont réglés au F2(S,F). La forêt conserve le réglage de son pipeline sauvegardé au F1 macro.

Le tableau donne les deux scores au test pour chaque configuration. Les fausses alertes comptent les N prédits S ou F
pour 1 000 N. Les matrices de confusion présentent les trois familles en colonnes, avec une ligne par critère de sélection.
Les pourcentages sont calculés par classe réelle et l’échelle de couleur est commune aux six matrices.
[Comparaison classique et 1D](04_CNN_1D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques) ·
[Classement commun en validation](06_Final_Comparison.ipynb){archive_link}
""")
    _set_text(cells["test-final"], """
from IPython.display import Markdown
from scripts.cnn_1d_test_comparison import load_test_predictions
from scripts.notebook_display import test_comparison_outputs
from scripts.resnet18_final import PREDICTIONS_NAME

archive = results_dir / "comparison" / PREDICTIONS_NAME
if archive.is_file():
    candidates, test_labels, predictions = load_test_predictions(archive)
    display(*test_comparison_outputs(candidates, test_labels, predictions))
else:
    display(Markdown("Le tableau et les matrices seront affichés après l’évaluation des deux références ResNet-18."))
""")
    interpretation = _test_interpretation(results, archive) if archive.is_file() else """
### 7.1 Lecture des résultats

La comparaison avec les références classiques et 1D sera renseignée à partir des prédictions de test du ResNet-18.

### 7.2 Rappel de S entre validation et test

Le rappel de S du ResNet-18 sur données d’origine sera comparé à celui obtenu en validation externe.
"""
    _set_text(cells["interpretation-test"], interpretation)


def _update_05(root, results, scores):
    from .cnn_alignment_notebooks import update_2d_cells

    path = root / "notebooks/05_CNN_2D.ipynb"
    notebook = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    _align_architecture_sections(notebook, cells)
    _align_validation_sections(cells, scores)
    _align_final_sections(cells, results)
    archive_cells = {
        "cnn-2d-comparaison-intro", "cnn-2d-comparaison-appariee", "cnn-2d-comparaison-lecture",
        "f2-cnn_2d-protocol", "f2-cnn_2d-results", "f2-cnn_2d-lecture-figures", "f2-cnn_2d-interpretation",
        "cnn-2d-modele-f2-protocole",
    }
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] not in archive_cells]
    _set_text(cells["resnet18-protocol"], r"""
### 5.3 Réglage ciblé du ResNet-18

La section 5.2 change le critère de classement sur des prédictions fixes. On examine maintenant l’effet d’un
**réglage interne au F2(S,F)** pour les deux configurations présélectionnées du ResNet-18, **données d’origine
et augmentation**. Les cinq plis externes et trois plis internes reprennent les mêmes partitions que le benchmark initial.

| Protocole | Choix de l’époque | Plafond | Patience |
| --- | --- | ---: | ---: |
| Benchmark au F1(all) | Médiane des trois meilleures époques déterminées séparément dans les plis internes | 20 | 4 |
| Réglage au F2(S,F) | Époque au meilleur F2(S,F), calculé sur les prédictions internes réunies | 30 | 6 |

Les époques retenues servent à réajuster le réseau sur la partie apprentissage du pli externe. Les deux protocoles
diffèrent par le score, l’agrégation des plis internes et le budget d’apprentissage. Les écarts observés portent donc sur
le **protocole complet** de réglage. Pour le ResNet-18, les deux critères partagent les mêmes trajectoires internes.
Les scalogrammes des battements augmentés sont calculés dans la partition d’apprentissage de chaque pli.

[Protocole commun](06_Final_Comparison.ipynb) ·
[Scores par pli](../results/cnn_2d/resnet18_validation_folds.csv) ·
[Prédictions hors pli](../results/cnn_2d/resnet18_validation_predictions.npz)
""")
    _set_text(cells["resnet18-results"], """
from scripts.f2_notebooks import f2_comparison_tables
from scripts.resnet18_report import FOLDS, LOSSES, MODEL_NAME, SUMMARY, TUNING, validation_figure

archive_dir = results_dir / "cnn_2d"
scores = pd.read_csv(archive_dir / SUMMARY)
folds = pd.read_csv(archive_dir / FOLDS)
strategies = ("Original", "uniform")
comparison = scores.loc[scores["Model"].eq(MODEL_NAME) & scores["Strategy"].isin(strategies)]
epochs = folds.loc[folds["Model"].eq(MODEL_NAME) & folds["Strategy"].isin(strategies)]
display(*f2_comparison_tables(comparison, epochs))

loss_file = archive_dir / LOSSES
history = pd.read_csv(loss_file if loss_file.is_file() else archive_dir / TUNING)
display(validation_figure(history, epochs))
""")
    reading_id = "resnet18-lecture-figures"
    reading = cells.get(reading_id)
    if reading is None:
        reading = {"cell_type": "markdown", "id": reading_id, "metadata": {}}
        notebook["cells"].insert(notebook["cells"].index(cells["resnet18-results"]) + 1, reading)
    loss_file = results / "cnn_2d" / LOSSES
    losses = pd.read_csv(loss_file) if loss_file.is_file() else None
    if losses is None:
        _set_text(reading, """
Les courbes montrent le **F2(S,F) en validation interne**. Chaque couleur correspond à un pli externe
et chaque point marque l’époque retenue. La collecte des pertes d’apprentissage et de validation est en cours
sur le rejeu des réglages internes.
""")
    else:
        verified = losses.groupby(["Strategy", "Fold"])["Matches archive"].all()
        _set_text(reading, f"""
Les graphiques de gauche montrent l’**entropie croisée** sur l’**entraînement** en tirets et sur la
**validation interne** en traits pleins. La perte d’entraînement guide la mise à jour des poids. La perte
de validation est calculée avec les poids fixés. Chaque couleur correspond à un pli externe et chaque courbe
agrège les pertes de ses trois plis internes.

À droite, les courbes montrent le **F2(S,F)** en validation interne. Chaque point marque l’époque retenue.
Les courbes proviennent du rejeu des réglages internes. La trajectoire du F2(S,F) et les époques retenues
concordent avec l’archive dans **{int(verified.sum())} plis sur {len(verified)}**. Les tableaux proviennent
des résultats de validation externe archivés.
[Pertes et F2(S,F) par époque](../results/cnn_2d/{LOSSES})
""")
    _set_text(cells["resnet18-interpretation"], _text_for_resnet(scores, losses))
    best_f1 = scores.loc[scores[SELECTION].eq("F1 macro")].sort_values("mean_f1", ascending=False).iloc[0]
    test_summary = (
        "La section 7 compare les deux références ResNet-18 aux modèles classiques et 1D sur le même test."
        if (results / "comparison" / TEST_PREDICTIONS).is_file() else
        "La section 7 définit la comparaison au test des deux références ResNet-18 après leur réajustement."
    )
    _set_text(cells["synthese"], f"""
## 8. Bilan et suite du projet

Le modèle **{_configuration_label(best_f1)}** arrive en tête au F1(all) dans le benchmark réglé selon ce critère.
À réglage commun au F1 macro, le ResNet-18 augmenté prend la tête en section 5.2 à partir de β ≈ 1,870.
Le réglage ciblé de la section 5.3 porte son F2(S,F) à 0,865, le meilleur score 2D dans l’étude.
Le [notebook 06](06_Final_Comparison.ipynb) départage les candidats des trois familles en validation au F3(S,F).

{test_summary}
La séparation des patients reste indéterminée dans l’export MIT-BIH.
""")
    update_2d_cells(cells, results, scores)
    for cell_id in ("cnn-2d-strategies-run", "resnet18-results", "cnn-2d-rechargement", "test-final"):
        _render_cell(cells[cell_id], results)
    for cell_id in ("courbes-entrainement", "cnn-2d-strategies-results", "analyse-sensibilite-fbeta-2d"):
        cell = cells[cell_id]
        source = cell["source"]
        cell["source"] = [*cells["cnn-2d-strategies-run"]["source"], "\n\n", *source]
        _render_cell(cell, results)
        cell["source"] = source
    _write_notebook(path, notebook)


def update_selection_notebook(root, scores=None):
    from .cnn_alignment_notebooks import update_final_cells

    results = root / "results"
    path = root / "notebooks/06_Final_Comparison.ipynb"
    notebook = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    ranking = selection_ranking(results, scores)
    best = ranking.iloc[0]
    config = tuple(best[CONFIGURATION_COLUMNS])
    best_f2 = ranking.loc[ranking[MEAN_F2].idxmax()]
    missed_s, missed_f = _classified_as_n(results, config)
    support_s, support_f = (f"{support:,}".replace(",", " ") for _, support in (missed_s, missed_f))
    second = ranking.iloc[1]
    second_s, second_f = _classified_as_n(results, tuple(second[CONFIGURATION_COLUMNS]))
    completed = ranking["Model"].eq(MODEL_NAME).any()
    scope = (
        f"Les {len(ranking)} configurations comprennent les six références du protocole initial et les deux "
        "variantes du ResNet-18 réglées au F2 moyen sur S et F, sur données d’origine et avec augmentation."
        if completed else
        "Les six configurations du protocole initial ont terminé leur validation. Le choix reste provisoire "
        "jusqu’à l’intégration des deux variantes du ResNet-18."
    )
    _set_text(cells["titre"], """
# Comparaison finale des modèles MIT-BIH

Les [modèles classiques](03_Machine_Learning.ipynb), les [CNN 1D](04_CNN_1D.ipynb) et les
[CNN 2D](05_CNN_2D.ipynb) sont évalués sur les mêmes plis MIT-BIH. Le projet part du **F1 macro**
pour comparer les cinq classes, utilise le **F2 moyen sur S et F** pour orienter le réglage, puis retient le
**F3 moyen sur S et F** pour départager en validation les modèles issus de ce réglage.
""")
    _set_text(cells["protocole-comparaison-f2"], r"""
## 1. Protocole commun

| Comparaison initiale | Configurations |
| --- | --- |
| Trois familles sur données d’origine | XGBoost avec MiniRocket, CNN 1D résiduel, CNN 2D compact sur scalogrammes |
| Variantes présélectionnées | XGBoost avec MiniRocket et pondération, CNN 1D résiduel augmenté, forêt aléatoire avec MiniRocket et augmentation |

Les **cinq plis externes**, les **trois plis internes** et la graine **42** sont communs. Le réglage ciblé
maximise le **F2 moyen sur S et F** des prédictions internes réunies pour sélectionner les hyperparamètres
classiques ou le nombre d’époques des CNN. L’entraînement des CNN minimise l’entropie croisée.
Les scores comparatifs sont calculés sur la validation externe. Le F1 macro est la moyenne des cinq plis.
Les scores par classe sont calculés sur les prédictions hors pli réunies. La moyenne des deux classes vaut

$$
F_{\beta}(S,F)=\frac{F_\beta(S)+F_\beta(F)}{2}.
$$

Dans les tableaux et figures, **F1(all)** désigne le F1 macro sur N, S, V, F et Q.
**F2(S,F)** désigne la moyenne sur S et F pour le réglage ciblé et **F3(S,F)** la moyenne pour le classement final.
Les six premières références ont été présélectionnées à partir des benchmarks de validation.
[Protocole initial](../results/comparison/f2_protocol.json) ·
[Définition du Fβ](03_Machine_Learning.ipynb#53-classement-orienté-vers-les-classes-s-et-f)
""")
    _set_text(cells["f2-comparaison-protocole"], """
## 3. Comparaison au F2 moyen sur S et F

Le premier tableau compare les candidats sur données d’origine. Le second présente les cinq premiers
au F2(S,F), toutes stratégies confondues. Les deux tableaux suivants détaillent les résultats du premier,
par pli puis par classe. Les fausses alertes comptent les battements N prédits S ou F pour 1 000 N.
[Références initiales](../results/comparison/f2_comparison.csv) · [Validation du ResNet-18](../results/cnn_2d/resnet18_validation_summary.csv)
""")
    _set_text(cells["f2-comparaison-results"], """
from scripts.resnet18_report import METRIC_COLUMNS, f2_validation_details, selection_ranking
from scripts.selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2

ranking = selection_ranking(results_dir).sort_values([MEAN_F2, FALSE_ALERTS], ascending=[False, True])
columns = [*CONFIGURATION_COLUMNS, *METRIC_COLUMNS]
display(result_table(ranking.loc[ranking["Strategy"].eq("Original"), columns].reset_index(drop=True)))
display(result_table(ranking[columns].head(5).reset_index(drop=True)))
configuration = tuple(ranking.iloc[0][CONFIGURATION_COLUMNS])
folds, per_class = f2_validation_details(results_dir, configuration)
display(result_table(folds), result_table(per_class))
""")

    explanation = {"cell_type": "markdown", "id": "f3-selection-protocol", "metadata": {}}
    table = {"cell_type": "code", "id": "f3-selection-results", "metadata": {},
             "execution_count": None, "outputs": []}
    _set_text(explanation, f"""
## 4. Sélection au F3 moyen sur S et F

{scope} [Étude du ResNet-18](05_CNN_2D.ipynb#53-réglage-ciblé-du-resnet-18)

Le tableau affiche les cinq premiers au **F3(S,F)** et leur **F2(S,F)**. Le reclassement réutilise les prédictions hors pli de la section 3.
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
        "Le même modèle arrive en tête selon les deux critères."
        if config == tuple(best_f2[CONFIGURATION_COLUMNS]) else
        f"Au F2 moyen sur S et F, **{_label(best_f2)}** arrive en tête avec **{_format(best_f2[MEAN_F2])}**."
    )
    _set_text(interpretation, f"""
**{_label(best)}** arrive en tête avec un **F3 moyen sur S et F de {_format(best[MEAN_F3])}** et un **F2 moyen sur S et F de {_format(best[MEAN_F2])}**.
{stability}

Ce modèle reconnaît **{_format(best['Recall S'], 1, True)}** des S et **{_format(best['Recall F'], 1, True)}** des F.
Il classe N **{missed_s[0]} S sur {support_s}** et **{missed_f[0]} F sur {support_f}**,
avec **{_format(best[FALSE_ALERTS], 1)} fausses alertes pour 1 000 N**.
Le deuxième, **{_label(second)}**, classe N **{second_s[0]} S** et **{second_f[0]} F**,
avec **{_format(second[FALSE_ALERTS], 1)} fausses alertes pour 1 000 N**.
""")
    regenerated_ids = {explanation["id"], table["id"], interpretation["id"],
                       "resnet18-extension-protocol", "resnet18-extension-results"}
    notebook["cells"] = [
        cell for cell in notebook["cells"] if cell["id"] not in regenerated_ids
    ]
    index = notebook["cells"].index(cells["f2-modele-retenu"])
    notebook["cells"][index:index] = [explanation, table, interpretation]
    final_report = results / "cnn_2d" / MODEL_SELECTION
    final_test = results / "comparison" / TEST_PREDICTIONS
    saved = pd.read_csv(results / "comparison/f2_final_selection.csv").iloc[0]
    saved_setting = (
        f"Sur l’apprentissage complet, le réglage au F2 moyen sur S et F a retenu **{int(saved['Epochs'])} époques**."
        if pd.notna(saved.get("Epochs")) else "Le rapport présente les hyperparamètres choisis au F2 moyen sur S et F."
    )
    relation = (
        "Ce fichier correspond à la configuration en tête du classement au F3 moyen sur S et F."
        if config == tuple(saved[CONFIGURATION_COLUMNS]) else
        f"**{_label(best)}**, premier au F3(S,F), est évalué ici sur les cinq plis de validation."
    )
    if config[0] == MODEL_NAME and final_report.is_file() and final_test.is_file():
        report = pd.read_csv(final_report)
        final = report.loc[report[CONFIGURATION_COLUMNS].eq(best[CONFIGURATION_COLUMNS].to_dict()).all(axis=1)].iloc[0]
        candidates, labels, predictions = load_test_predictions(final_test)
        candidate = candidates.index[candidates[CONFIGURATION_COLUMNS].eq(best[CONFIGURATION_COLUMNS].to_dict()).all(axis=1)].item()
        test = rare_class_scores(labels, predictions[candidate])
        f1_reference = candidates.index[
            candidates[CRITERION].eq("F1 macro") & candidates["Model"].eq(MODEL_NAME)
        ].item()
        test_f1 = macro_f1(labels, predictions[f1_reference])
        _set_text(cells["f2-modele-retenu"], f"""
## 5. Pipeline sauvegardé et évaluation au test

Le **{_label(best)}**, retenu au F3(S,F) en validation, a été réajusté sur tout `mitbih_train.csv`
pendant **{int(final['Epochs'])} époques** selon le réglage interne au F2(S,F). Sur les 21 892 battements de test,
il obtient un **F2(S,F) de {_format(test[MEAN_F2])}**, rappelle **{_format(test['Recall S'], 1, True)}** des S et
**{_format(test['Recall F'], 1, True)}** des F et produit **{_format(test[FALSE_ALERTS], 1)}** fausses alertes pour 1 000 N.
La référence **{_configuration_label(candidates.loc[f1_reference])}**, retenue au F1(all), atteint **{_format(test_f1)}** à ce score.
[Comparaison des trois familles au test](05_CNN_2D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques-et-les-cnn-1d)
[Modèles sauvegardés et réglage interne](../results/cnn_2d/{MODEL_SELECTION}) · [Prédictions de test](../results/comparison/{TEST_PREDICTIONS})
""")
    else:
        _set_text(cells["f2-modele-retenu"], f"""
## 5. Pipeline sauvegardé et évaluation au test

Le protocole initial a réajusté puis sauvegardé **{_label(saved)}** sur tout `mitbih_train.csv`.
{saved_setting} {relation}
[Pipeline sauvegardé et réglage interne](../results/comparison/f2_final_selection.csv)

Les notebooks [04](04_CNN_1D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques) et
[05](05_CNN_2D.ipynb#7-comparaison-au-test-avec-les-modèles-classiques-et-les-cnn-1d) présentent les résultats
de test des configurations qu’ils identifient. Le classement au F3 moyen sur S et F repose sur la validation.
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
    update_final_cells(notebook, cells, results)
    _write_notebook(path, notebook)


def publish(root):
    from .cnn_alignment_notebooks import update_1d, update_f1_test_reference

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
    if (directory / F1_MODELS).is_file():
        update_f1_test_reference(root, scores)
        update_1d(root)
    _update_05(root, results, scores)
    update_selection_notebook(root, scores)
    print(selection_ranking(results, scores).head(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-05", action="store_true", help="Actualiser le notebook 05 à partir des archives existantes.")
    root = Path(__file__).resolve().parents[1]
    if parser.parse_args().refresh_05:
        results = root / "results"
        _update_05(root, results, pd.read_csv(results / "cnn_2d" / SUMMARY))
    else:
        publish(root)


if __name__ == "__main__":
    main()
