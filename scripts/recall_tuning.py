"""Pilote de réglage des modèles classiques sur le rappel de S et F."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import hash as joblib_hash
from sklearn.model_selection import StratifiedKFold

from .evaluation import (
    BenchmarkResult,
    ModelChoice,
    _checkpoint_directory,
    _fit,
    _inner_data,
    _load_checkpoint,
    _save_checkpoint,
    _shared_transformer,
    _training_data,
    _transform_partition,
    macro_f1,
)
from .models import MODEL_GRIDS
from .selection import FALSE_ALERTS, MEAN_F2, MIN_RECALL, rare_class_scores


def _select_parameters(model, representation, grid, inner_data, *, precomputed, **fit_options):
    """Classer les réglages sur les prédictions de validation interne réunies."""
    labels = np.concatenate([targets for _, _, targets in inner_data])
    candidates = []
    for parameters in grid:
        candidate = ModelChoice(representation, parameters, 0.0)
        predictions = np.concatenate([
            _fit(model, candidate, training, precomputed=precomputed, **fit_options).predict(validation)
            for training, validation, _ in inner_data
        ])
        scores = rare_class_scores(labels, predictions)
        priority = (scores[MIN_RECALL], -scores[FALSE_ALERTS], scores[MEAN_F2])
        candidates.append((priority, parameters, scores))

    _, parameters, scores = max(candidates, key=lambda candidate: candidate[0])
    return ModelChoice(representation, parameters, float(scores[MIN_RECALL])), scores


def run_recall_pilot(
    signals, labels, configurations, *, outer_splits=5, inner_splits=3, seed=42,
    n_jobs=4, xgb_device="cpu", grids=None, checkpoint_dir=None,
):
    """Régler les configurations du pilote au rappel minimal dans chaque pli externe."""
    configurations = tuple(configurations)
    available_grids = MODEL_GRIDS if grids is None else grids
    grids = {model: available_grids[model] for model, _, _ in configurations}
    if checkpoint_dir is not None:
        protocol = joblib_hash((
            configurations, xgb_device, Path(__file__).read_bytes(),
            Path(__file__).with_name("selection.py").read_bytes(),
        ))
        checkpoint_dir = _checkpoint_directory(
            Path(checkpoint_dir) / protocol, signals, labels,
            outer_splits=outer_splits, inner_splits=inner_splits, seed=seed, n_jobs=n_jobs, grids=grids,
        )

    rows = []
    predictions = {configuration: np.full(len(labels), -1, dtype=int) for configuration in configurations}
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    for fold, (learn, valid) in enumerate(outer.split(signals, labels), start=1):
        fold_seed = seed + fold
        train_signals, train_labels = signals[learn], labels[learn]
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=fold_seed)
        splits = list(inner.split(train_signals, train_labels))
        fit_options = {"seed": fold_seed, "n_jobs": n_jobs, "xgb_device": xgb_device}

        for index, configuration in enumerate(configurations):
            checkpoint = checkpoint_dir / f"{fold}-{index}.json" if checkpoint_dir is not None else None
            restored = _load_checkpoint(checkpoint, len(valid)) if checkpoint is not None else None
            if restored is not None:
                row, predicted = restored
            else:
                model, representation, strategy = configuration
                print(f"Pli {fold}/{outer_splits} · {model} · {strategy}", flush=True)
                grid = grids[model]
                transformer = _shared_transformer(representation, [grid], seed=fold_seed)
                precomputed = transformer is not None
                inner_data = [
                    (*_transform_partition(transformer, training, validation), targets)
                    for training, validation, targets in _inner_data(train_signals, train_labels, splits, strategy, fold_seed)
                ]
                choice, scores = _select_parameters(
                    model, representation, grid, inner_data, precomputed=precomputed, **fit_options,
                )
                del inner_data
                training, validation = _transform_partition(
                    transformer, _training_data(train_signals, train_labels, strategy, fold_seed), signals[valid],
                )
                fitted = _fit(model, choice, training, precomputed=precomputed, **fit_options)
                predicted = fitted.predict(validation)
                del fitted, training, validation
                row = {
                    "Fold": fold, "Model": model, "Representation": representation, "Strategy": strategy,
                    "Parameters": json.dumps(choice.parameters, sort_keys=True),
                    "Inner recall min S/F": choice.validation_score,
                    "Inner false alerts per 1000 N": float(scores[FALSE_ALERTS]),
                    "Inner mean F2 S/F": float(scores[MEAN_F2]),
                    "Outer F1 macro": macro_f1(labels[valid], predicted),
                }
                if checkpoint is not None:
                    _save_checkpoint(checkpoint, row, predicted)

            rows.append(row)
            predictions[configuration][valid] = predicted

    return BenchmarkResult(pd.DataFrame(rows), predictions)
