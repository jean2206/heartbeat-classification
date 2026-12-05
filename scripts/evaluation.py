"""Calcul des métriques et des matrices de confusion."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from threading import Lock
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from .models import MODEL_GRIDS, SIGNAL_REPRESENTATIONS, classical_pipeline
from .preprocessing import CLASS_CODES, augment_time_scale

STRATEGIES = {
    "Original": "Original",
    "Weighted": "Class weighting",
    "nearest": "Augmentation · nearest",
    "uniform": "Augmentation · uniform",
}


@dataclass(frozen=True)
class TrainingData:
    """Partition d’entraînement préparée pour une seule stratégie."""

    signals: np.ndarray
    labels: np.ndarray
    weights: np.ndarray | None = None


@dataclass(frozen=True)
class ModelChoice:
    """Configuration retenue et score moyen de sa validation interne."""

    representation: str
    parameters: dict
    validation_score: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Résultats des plis externes et prédictions hors pli alignées sur le CSV."""

    folds: pd.DataFrame
    predictions: dict[tuple[str, str, str], np.ndarray]


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Donner le même poids aux cinq classes, même si certaines sont omises en prédiction."""
    return f1_score(labels, predictions, labels=list(CLASS_CODES), average="macro", zero_division=0)


def _training_data(signals: np.ndarray, labels: np.ndarray, strategy: str, seed: int) -> TrainingData:
    """Calculer la pondération ou l’augmentation à partir de la partition fournie."""
    if strategy == "Original":
        return TrainingData(signals, labels)
    if strategy == "Weighted":
        weights = compute_sample_weight(class_weight="balanced", y=labels)
        return TrainingData(signals, labels, weights)

    classes, counts = np.unique(labels, return_counts=True)
    targets = {int(label): int(counts.max() - count) for label, count in zip(classes, counts)}
    variants, variant_labels, _ = augment_time_scale(signals, labels, targets, seed=seed, donor_order=strategy)
    return TrainingData(np.concatenate((signals, variants)), np.concatenate((labels, variant_labels)))


def _fit(model, choice, training, *, seed, n_jobs, xgb_device) -> Pipeline:
    """Ajuster le pipeline avec les paramètres choisis pour le pli courant."""
    pipeline = classical_pipeline(model, choice.representation, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device)
    pipeline.set_params(**choice.parameters)
    fit_params = {"model__sample_weight": training.weights} if training.weights is not None else {}
    return pipeline.fit(training.signals, training.labels, **fit_params)


def _inner_data(signals, labels, splits, strategy, seed):
    """Préparer une fois chaque partie apprentissage et conserver sa validation originale."""
    return [
        (_training_data(signals[learn], labels[learn], strategy, seed + fold), signals[valid], labels[valid])
        for fold, (learn, valid) in enumerate(splits)
    ]


def _search(model, representation, grid, inner_data, *, seed, n_jobs, xgb_device) -> ModelChoice:
    """Retenir le meilleur réglage d’une configuration sur les seuls plis internes."""
    candidates = []
    for parameters in grid:
        trial = ModelChoice(representation, parameters, 0.0)
        scores = [
            macro_f1(
                labels, _fit(model, trial, training, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device).predict(signals),
            )
            for training, signals, labels in inner_data
        ]
        candidates.append(ModelChoice(representation, parameters, float(np.mean(scores))))
    return max(candidates, key=lambda choice: choice.validation_score)


def _evaluate_fold(signals, labels, indexed_split, *, outer_splits, inner_splits, seed, n_jobs, xgb_device, grids, advance):
    """Évaluer les 36 configurations et prédire uniquement sur la validation externe."""
    fold, (learn, valid) = indexed_split
    x_train, y_train = signals[learn], labels[learn]
    x_valid, y_valid = signals[valid], labels[valid]
    fold_seed = seed + fold
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=fold_seed)
    splits = list(inner.split(x_train, y_train))
    rows, predictions = [], {}

    for strategy in STRATEGIES:
        # Écrire le message et son saut de ligne ensemble entre les plis parallèles.
        print(f"Outer fold {fold}/{outer_splits} | {STRATEGIES[strategy]}\n", end="", flush=True)
        inner_sets = _inner_data(x_train, y_train, splits, strategy, fold_seed)
        prepared = _training_data(x_train, y_train, strategy, fold_seed)
        for model, grid in grids.items():
            for representation in SIGNAL_REPRESENTATIONS:
                choice = _search(
                    model, representation, grid, inner_sets, seed=fold_seed, n_jobs=n_jobs, xgb_device=xgb_device,
                )
                start = perf_counter()
                fitted = _fit(model, choice, prepared, seed=fold_seed, n_jobs=n_jobs, xgb_device=xgb_device)
                fit_seconds = perf_counter() - start
                predicted = fitted.predict(x_valid)
                predictions[model, representation, strategy] = predicted
                rows.append(_score_row(fold, model, strategy, choice, y_valid, predicted, fit_seconds))
                if advance is not None:
                    advance()
        del inner_sets, prepared
    return valid, rows, predictions


def run_nested_benchmark(
    signals: np.ndarray,
    labels: np.ndarray,
    *,
    outer_splits: int = 5,
    inner_splits: int = 3,
    seed: int = 42,
    n_jobs: int = 4,
    outer_workers: int = 1,
    xgb_device: str = "cpu",
    grids: dict | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> BenchmarkResult:
    """Comparer les modèles et signaler le nombre de configurations évaluées."""
    grids = MODEL_GRIDS if grids is None else grids
    predictions = {
        (model, representation, strategy): np.full(len(labels), -1, dtype=int)
        for model in grids
        for representation in SIGNAL_REPRESENTATIONS
        for strategy in STRATEGIES
    }
    fold_rows = []
    completed = 0
    progress_lock = Lock()

    def advance_progress():
        """Sérialiser les mises à jour affichées par les plis externes concurrents."""
        nonlocal completed
        with progress_lock:
            completed += 1
            on_progress(completed)

    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    evaluate = partial(
        _evaluate_fold, signals, labels, outer_splits=outer_splits, inner_splits=inner_splits,
        seed=seed, n_jobs=n_jobs, xgb_device=xgb_device,
        grids=grids, advance=advance_progress if on_progress is not None else None,
    )
    with ThreadPoolExecutor(max_workers=outer_workers) as pool:
        for valid, rows, fold_predictions in pool.map(evaluate, enumerate(outer.split(signals, labels), start=1)):
            fold_rows.extend(rows)
            for configuration, predicted in fold_predictions.items():
                predictions[configuration][valid] = predicted

    if any((predicted < 0).any() for predicted in predictions.values()):
        raise RuntimeError("The benchmark did not produce one prediction per beat and configuration.")
    return BenchmarkResult(pd.DataFrame(fold_rows), predictions)


def _score_row(fold, model, strategy, choice, labels, predicted, fit_seconds):
    """Tracer le réglage choisi et sa performance sur un pli externe."""
    return {
        "Fold": fold, "Model": model, "Strategy": strategy, "Representation": choice.representation,
        "Parameters": json.dumps(choice.parameters, sort_keys=True),
        "Inner F1 macro": choice.validation_score, "Outer F1 macro": macro_f1(labels, predicted),
        "Outer accuracy": accuracy_score(labels, predicted), "Fit (s)": fit_seconds,
    }


def fit_final_model(
    signals: np.ndarray, labels: np.ndarray, model: str, representation: str, strategy: str,
    *, inner_splits: int = 3, seed: int = 42, n_jobs: int = 4, xgb_device: str = "cpu",
    grid: list[dict] | None = None,
) -> tuple[Pipeline, ModelChoice]:
    """Régler puis réentraîner la configuration choisie avant l’évaluation finale."""
    grid = MODEL_GRIDS[model] if grid is None else grid
    folds = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    splits = list(folds.split(signals, labels))
    inner_sets = _inner_data(signals, labels, splits, strategy, seed)
    choice = _search(model, representation, grid, inner_sets, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device)
    del inner_sets
    training = _training_data(signals, labels, strategy, seed)
    return _fit(model, choice, training, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device), choice


def class_report(labels: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    """Donner les scores et les effectifs pour chaque classe MIT-BIH."""
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=list(CLASS_CODES), zero_division=0,
    )
    return pd.DataFrame(
        {"Precision": precision, "Recall": recall, "F1": f1, "Support": support},
        index=pd.Index(CLASS_CODES.values(), name="Class"),
    )


def plot_confusion_matrices(
    labels: np.ndarray, predictions: dict[tuple[str, str], np.ndarray],
) -> Figure:
    """Afficher les matrices avec la même échelle de rappel par classe réelle."""
    models = list(dict.fromkeys(model for model, _ in predictions))
    strategies = list(dict.fromkeys(strategy for _, strategy in predictions))
    figure, axes = plt.subplots(
        len(models), len(strategies), squeeze=False,
        figsize=(3.45 * len(strategies), 3.1 * len(models)), layout="constrained",
    )
    for row, model in enumerate(models):
        for column, strategy in enumerate(strategies):
            ax = axes[row, column]
            matrix = ConfusionMatrixDisplay.from_predictions(
                labels, predictions[model, strategy],
                labels=list(CLASS_CODES), display_labels=list(CLASS_CODES.values()),
                normalize="true", values_format=".0%", colorbar=False,
                cmap="Blues", im_kw={"vmin": 0, "vmax": 1}, ax=ax,
            )
            ax.set_title(STRATEGIES[strategy] if row == 0 else "")
            ax.set_ylabel(f"{model}\nTrue class" if column == 0 else "")
            ax.set_xlabel("Predicted class" if row == len(models) - 1 else "")
    figure.colorbar(matrix.im_, ax=axes, fraction=0.025, format=lambda x, _: f"{x:.0%}")
    return figure
