"""Règle et exports communs du benchmark ciblé au F2."""

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2, MIN_RECALL, selection_metrics


SEED = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3
MAX_EPOCHS = 30
PATIENCE = 6
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
CPU_THREADS = 6

CONFIGURATIONS = {
    "classical": (
        ("XGBoost", "MiniRocket", "Original"),
        ("XGBoost", "MiniRocket", "Weighted"),
        ("Random forest", "MiniRocket", "uniform"),
    ),
    "cnn_1d": (
        ("Residual CNN 1D", "Samples", "Original"),
        ("Residual CNN 1D", "Samples", "uniform"),
    ),
    "cnn_2d": (("CNN 2D", "CWT scalogram", "Original"),),
}


def f2_priority(scores):
    """Maximiser le F2 moyen, puis le rappel minimal, puis réduire les alertes."""
    return scores[MEAN_F2], scores[MIN_RECALL], -scores[FALSE_ALERTS]


def export_f2_group(results, group, run, labels, diagnostics):
    summary = run.folds.groupby(CONFIGURATION_COLUMNS, sort=False, as_index=False).agg(
        mean_f1=("Outer F1 macro", "mean"),
    )
    scores = selection_metrics(summary, labels, run.predictions)
    if len(run.folds) != OUTER_SPLITS * len(CONFIGURATIONS[group]):
        raise ValueError(f"Plis manquants pour {group}.")
    configs = tuple(run.predictions)
    predictions = np.stack([run.predictions[config] for config in configs])
    if (predictions < 0).any():
        raise ValueError(f"Prédictions manquantes pour {group}.")
    fold_ids = np.empty(len(labels), dtype=np.int8)
    outer = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(outer.split(labels, labels), 1):
        fold_ids[valid] = fold

    scores.to_csv(results / f"f2_{group}_validation.csv", index=False)
    run.folds.to_csv(results / f"f2_{group}_folds.csv", index=False)
    diagnostics.to_csv(results / f"f2_{group}_tuning.csv", index=False)
    np.savez_compressed(
        results / f"f2_{group}_predictions.npz",
        configurations=np.asarray(configs), predictions=predictions.astype(np.int8),
        labels=np.asarray(labels, dtype=np.int8), folds=fold_ids,
    )
    return scores
