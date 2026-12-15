"""Accès aux données et aux résultats archivés des notebooks 01 à 06."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from scripts.preprocessing import CLASS_CODES, LABEL_COLUMN, SAMPLE_COLUMNS, load_heartbeat_csv
from scripts.selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPO = "https://github.com/jean2206/heartbeat-classification"
MEAN_F3 = "F3 moyen sur S et F"
STRATEGIES = {"Original": "Origine", "Weighted": "Pondération", "uniform": "Augmentation"}
NAMES = {
    **STRATEGIES,
    "Samples": "Signal ECG",
    "Samples + PCA": "ACP",
    "CWT scalogram": "Scalogramme CWT",
    "Logistic regression": "Régression logistique",
    "Random forest": "Forêt aléatoire",
    "RBF SVM approximation": "SVM RBF approché",
    "Residual CNN 1D": "CNN 1D résiduel",
    "Compact CNN 1D": "CNN 1D compact",
    "CNN 2D compact": "CNN 2D compact",
    "ResNet-18 ECG": "ResNet-18",
}
CLASSES = {
    0: "N · Normal et assimilés",
    1: "S · Supraventriculaire",
    2: "V · Ventriculaire",
    3: "F · Fusion de battements",
    4: "Q · Autres ou indéterminés",
}
SCORE_COLUMNS = [MEAN_F3, "mean_f1", MEAN_F2, "Recall S", "Recall F", FALSE_ALERTS]


@st.cache_data(show_spinner=False)
def beats(split):
    frame = load_heartbeat_csv(ROOT / "datasets" / f"mitbih_{split}.csv")
    return frame[SAMPLE_COLUMNS].to_numpy(dtype=np.float32), frame[LABEL_COLUMN].to_numpy(dtype=np.int8)


@st.cache_data(show_spinner=False)
def benchmark(family):
    if family == "classical":
        initial = pd.read_csv(RESULTS / "classical/ml_validation_selection.csv")
        targeted = pd.read_csv(RESULTS / "classical/f2_classical_validation.csv")
    elif family == "cnn_1d":
        initial = pd.read_csv(RESULTS / "cnn_1d/cnn_1d_validation_selection.csv")
        targeted = pd.read_csv(RESULTS / "cnn_1d/f2_cnn_1d_validation.csv")
    else:
        summary = pd.read_csv(RESULTS / "cnn_2d/resnet18_validation_summary.csv")
        initial = summary.loc[summary["Réglage"].eq("F1 macro")]
        targeted = summary.loc[summary["Réglage"].eq("F2") & summary["Model"].eq("ResNet-18 ECG")]
    return initial, targeted


@st.cache_data(show_spinner=False)
def validation_predictions(family, targeted):
    if family == "classical":
        filename = "f2_classical_predictions.npz" if targeted else "ml_f1_validation_predictions.npz"
    elif family == "cnn_1d":
        filename = "f2_cnn_1d_predictions.npz" if targeted else "cnn_1d_f1_validation_predictions.npz"
    else:
        filename = "resnet18_validation_predictions.npz"
    with np.load(RESULTS / family / filename, allow_pickle=False) as archive:
        labels = archive["labels"]
        keys = archive["configurations"]
        predictions = archive["predictions"]
    tuning = "F2" if targeted else "F1 macro"
    return labels, {tuple(key[:3]): predicted for key, predicted in zip(keys, predictions, strict=True)
                    if len(key) == 3 or key[3] == tuning}


@st.cache_data(show_spinner=False)
def validation_finalists():
    from scripts.cnn_alignment_notebooks import initial_candidate_ranking
    from scripts.resnet18_report import selection_ranking

    return initial_candidate_ranking(RESULTS), selection_ranking(RESULTS)


@st.cache_data(show_spinner=False)
def finalist_validation_predictions():
    from scripts.comparison_confusions import _validation_archive

    _, ranking = validation_finalists()
    labels, archive = _validation_archive(RESULTS, "F2")
    keys = ranking.head(5)[CONFIGURATION_COLUMNS].itertuples(index=False, name=None)
    return labels, np.stack([archive[key] for key in keys])


@st.cache_data(show_spinner=False)
def test_finalists():
    from scripts.resnet18_report import final_test_ranking

    ranking, labels, predictions = final_test_ranking(RESULTS)
    test_signals, test_labels = beats("test")
    np.testing.assert_array_equal(labels, test_labels)
    return ranking, test_signals, labels, predictions


@st.cache_data(show_spinner=False)
def conclusion_test_comparison():
    from scripts.cnn_1d_test_comparison import load_test_predictions
    from scripts.fbeta_analysis import fbeta_curves, mean_fbeta
    from scripts.notebook_display import test_scores

    ranking, _, labels, finalist_predictions = test_finalists()
    selected_index = np.flatnonzero(ranking["Rang en validation"].eq(1)).item()
    baseline, baseline_labels, baseline_predictions = load_test_predictions(
        RESULTS / "comparison/logistic_baseline_test_predictions.npz"
    )
    np.testing.assert_array_equal(baseline_labels, labels)
    baseline_scores, fractions = fbeta_curves(test_scores(baseline, labels, baseline_predictions))
    baseline_scores[MEAN_F3] = mean_fbeta(9, fractions)
    scores = pd.concat([baseline_scores, ranking.iloc[[selected_index]]], ignore_index=True)
    predictions = np.stack([baseline_predictions[0], finalist_predictions[selected_index]])
    return scores, labels, predictions


def name(value):
    return NAMES.get(value, value)


def model_label(row):
    representation = f" · {name(row['Representation'])}" if row["Representation"] == "MiniRocket" else ""
    return f"{name(row['Model'])}{representation} · {name(row['Strategy'])}"


def ranked_table(scores, columns, *, index_label="Rang"):
    titles = {
        "Model": "Modèle", "Representation": "Représentation", "Strategy": "Stratégie",
        "mean_f1": "F1(all)", "F1 macro": "F1(all)", MEAN_F2: "F2(S,F)", MEAN_F3: "F3(S,F)",
        "F2 initial": "F2 initial", "Recall S": "Rappel S", "Recall F": "Rappel F",
        "Precision S": "Précision S", "Precision F": "Précision F", FALSE_ALERTS: "Fausses alertes / 1 000 N",
    }
    displayed = scores[columns].copy()
    for column in displayed:
        if column in CONFIGURATION_COLUMNS:
            displayed[column] = displayed[column].map(name)
        elif column.startswith(("Recall", "Precision")):
            displayed[column] = displayed[column].map(pct)
        elif column in ("mean_f1", "F1 macro", MEAN_F2, MEAN_F3, "F2 initial"):
            displayed[column] = displayed[column].map(decimal)
        elif column == FALSE_ALERTS:
            displayed[column] = displayed[column].map(lambda value: decimal(value, 1))
    displayed.insert(0, index_label, np.arange(1, len(displayed) + 1))
    return displayed.rename(columns=titles)


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return f"{decimal(100 * value, 1)} %"


def count(value):
    return f"{value:,}".replace(",", " ")
