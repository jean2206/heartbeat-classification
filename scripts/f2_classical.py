"""Validation imbriquée des trois configurations classiques réglées au F2."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import hash as joblib_hash
from sklearn.model_selection import StratifiedKFold

from .evaluation import (
    BenchmarkResult, ModelChoice, _checkpoint_directory, _fit, _inner_data, _load_checkpoint,
    _save_checkpoint, _shared_transformer, _training_data, _transform_partition, macro_f1,
)
from .f2_protocol import CONFIGURATIONS, CPU_THREADS, INNER_SPLITS, OUTER_SPLITS, SEED, f2_priority
from .models import MODEL_GRIDS
from .selection import MEAN_F2, rare_class_scores


def _select_parameters(model, representation, grid, partitions, *, precomputed, **options):
    labels = np.concatenate([targets for _, _, targets in partitions])
    trials = []
    for parameters in grid:
        candidate = ModelChoice(representation, parameters, 0.0)
        predicted = np.concatenate([
            _fit(model, candidate, training, precomputed=precomputed, **options).predict(validation)
            for training, validation, _ in partitions
        ])
        trials.append((parameters, rare_class_scores(labels, predicted)))
    parameters, scores = max(trials, key=lambda trial: f2_priority(trial[1]))
    return ModelChoice(representation, parameters, scores[MEAN_F2]), trials


def _tune(signals, labels, configuration, *, inner_splits, seed, n_jobs, xgb_device, grid):
    model, representation, strategy = configuration
    transformer = _shared_transformer(representation, [grid], seed=seed)
    inner = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
    partitions = [
        (*_transform_partition(transformer, train, valid), targets)
        for train, valid, targets in _inner_data(signals, labels, list(inner.split(signals, labels)), strategy, seed)
    ]
    choice, trials = _select_parameters(
        model, representation, grid, partitions, precomputed=transformer is not None,
        seed=seed, n_jobs=n_jobs, xgb_device=xgb_device,
    )
    return choice, transformer, trials


def run_f2_classical(
    signals, labels, *, checkpoint_root=None, xgb_device="cuda", configurations=CONFIGURATIONS["classical"],
    outer_splits=OUTER_SPLITS, inner_splits=INNER_SPLITS, seed=SEED, n_jobs=CPU_THREADS, grids=None,
):
    configs = tuple(configurations)
    source = MODEL_GRIDS if grids is None else grids
    grids = {model: source[model] for model, _, _ in configs}
    if checkpoint_root is not None:
        folder = Path(__file__).parent
        fingerprint = joblib_hash((
            configs, xgb_device, *(folder.joinpath(name).read_bytes()
            for name in ("f2_classical.py", "f2_protocol.py", "selection.py")),
        ))
        checkpoint_root = _checkpoint_directory(
            Path(checkpoint_root) / fingerprint, signals, labels, outer_splits=outer_splits,
            inner_splits=inner_splits, seed=seed, n_jobs=n_jobs, grids=grids,
        )
    rows, tuning = [], []
    predictions = {config: np.full(len(labels), -1, dtype=int) for config in configs}
    outer = StratifiedKFold(outer_splits, shuffle=True, random_state=seed)
    partitions = list(outer.split(signals, labels))
    for index, config in enumerate(configs):
        model, representation, strategy = config
        for fold, (learn, valid) in enumerate(partitions, 1):
            cache = checkpoint_root / f"{index}-{fold}.json" if checkpoint_root is not None else None
            restored = _load_checkpoint(cache, len(valid)) if cache is not None else None
            if restored is None:
                print(f"{model} · {strategy} · pli {fold}/{outer_splits}", flush=True)
                options = dict(seed=seed + fold, n_jobs=n_jobs, xgb_device=xgb_device)
                signals_learn, labels_learn = signals[learn], labels[learn]
                choice, transformer, trials = _tune(
                    signals_learn, labels_learn, config, inner_splits=inner_splits, grid=grids[model], **options,
                )
                training, validation = _transform_partition(
                    transformer, _training_data(signals_learn, labels_learn, strategy, seed + fold), signals[valid],
                )
                fitted = _fit(model, choice, training, precomputed=transformer is not None, **options)
                predicted = fitted.predict(validation)
                del fitted, training, validation
                row = {
                    "Model": model, "Representation": representation, "Strategy": strategy, "Fold": fold,
                    "Parameters": json.dumps(choice.parameters, sort_keys=True),
                    "Inner mean F2 S/F": float(choice.validation_score),
                    "Outer F1 macro": macro_f1(labels[valid], predicted),
                    "Trials": [
                        {"Parameters": json.dumps(p, sort_keys=True), **{k:float(v) for k,v in s.items()}}
                        for p, s in trials
                    ],
                }
                if cache is not None:
                    _save_checkpoint(cache, row, predicted)
            else:
                row, predicted = restored
            row = row.copy()
            for trial in row.pop("Trials"):
                tuning.append({"Model":model, "Representation":representation, "Strategy":strategy, "Fold":fold, **trial})
            rows.append(row)
            predictions[config][valid] = predicted
    return BenchmarkResult(pd.DataFrame(rows), predictions), pd.DataFrame(tuning)


def fit_final_f2_classical(signals, labels, config, *, xgb_device="cuda", n_jobs=CPU_THREADS):
    model, _, strategy = config
    options = dict(seed=SEED, n_jobs=n_jobs, xgb_device=xgb_device)
    choice, _, _ = _tune(signals, labels, config, inner_splits=INNER_SPLITS, grid=MODEL_GRIDS[model], **options)
    training = _training_data(signals, labels, strategy, SEED)
    return _fit(model, choice, training, **options), choice
