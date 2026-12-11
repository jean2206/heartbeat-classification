"""Comparer les configurations MIT-BIH à partir de leurs prédictions hors pli."""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from .preprocessing import CLASS_CODES


CONFIGURATION_COLUMNS = ["Model", "Representation", "Strategy"]
MIN_RECALL = "Recall min S/F"
MEAN_F2 = "Mean F2 S/F"
FALSE_ALERTS = "False alerts per 1000 N"
SELECTION_COLUMNS = [
    *CONFIGURATION_COLUMNS, "mean_f1", "Recall S", "Precision S", "Recall F", "Precision F",
    MIN_RECALL, MEAN_F2, FALSE_ALERTS,
]


def rare_class_scores(labels, predicted):
    """Mesurer le rappel, la précision et la charge d’alertes pour S et F."""
    codes = {label: code for code, label in CLASS_CODES.items()}
    reference_n = np.asarray(labels) == codes["N"]
    n_reference = reference_n.sum()
    if not n_reference:
        raise ValueError("Le taux de fausses alertes exige des battements de référence N.")
    alert_codes = [codes["S"], codes["F"]]
    precision, recall, f2, _ = precision_recall_fscore_support(
        labels, predicted, labels=alert_codes, beta=2, zero_division=0,
    )
    false_alerts = np.count_nonzero(reference_n & np.isin(predicted, alert_codes))
    return {
        "Recall S": recall[0], "Precision S": precision[0],
        "Recall F": recall[1], "Precision F": precision[1],
        MIN_RECALL: recall.min(), MEAN_F2: f2.mean(),
        FALSE_ALERTS: 1_000 * false_alerts / n_reference,
    }


def selection_metrics(summary, labels, predictions):
    """Associer le F1 macro moyen des plis aux métriques S et F hors pli."""
    rows = []
    for (model, representation, strategy), predicted in predictions.items():
        rows.append({
            "Model": model, "Representation": representation, "Strategy": strategy,
            **rare_class_scores(labels, predicted),
        })

    scores = summary[[*CONFIGURATION_COLUMNS, "mean_f1"]].merge(
        pd.DataFrame(rows), on=CONFIGURATION_COLUMNS, validate="one_to_one",
    )
    if len(scores) != len(summary) or len(scores) != len(rows):
        raise ValueError("Les configurations du résumé et des prédictions doivent correspondre.")
    return scores[SELECTION_COLUMNS]


def rank_for_recall(scores):
    """Privilégier la classe la moins détectée parmi S et F."""
    return scores.sort_values([MIN_RECALL, FALSE_ALERTS, MEAN_F2], ascending=[False, True, False])


def rank_for_f2(scores):
    """Combiner rappel et précision en donnant davantage de poids au rappel."""
    return scores.sort_values([MEAN_F2, MIN_RECALL, FALSE_ALERTS], ascending=[False, False, True])


def recall_frontier(scores):
    """Lister les gains de rappel minimal accessibles quand le plafond d’alertes augmente."""
    ordered = scores.sort_values([FALSE_ALERTS, MIN_RECALL, MEAN_F2], ascending=[True, False, False])
    previous_best = ordered[MIN_RECALL].cummax().shift(fill_value=-1)
    return ordered.loc[ordered[MIN_RECALL].gt(previous_best)]
