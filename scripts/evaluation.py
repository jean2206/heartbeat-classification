"""Calcul des métriques et des matrices de confusion."""

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from time import perf_counter, process_time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from .models import MODEL_GRIDS, SIGNAL_REPRESENTATIONS, classical_pipeline, representation_steps
from .preprocessing import CLASS_CODES, augment_time_scale

STRATEGIES = {
    "Original": "Original",
    "Weighted": "Class weighting",
    "uniform": "Augmentation · uniform",
}
_LIBLINEAR_LOCK = Lock()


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


def _shared_transformer(representation, grids, *, seed) -> Pipeline | None:
    """Partager les seules étapes dont les réglages sont communs aux candidats."""
    steps = representation_steps(representation, seed=seed)
    step_names = {name for name, _ in steps}
    if not steps or any(
        parameter.split("__", 1)[0] in step_names for grid in grids for candidate in grid for parameter in candidate
    ):
        return None
    return Pipeline(steps)


def _transform_partition(transformer, training, validation):
    """Ajuster l’ACP ou MiniRocket sur l’apprentissage et transformer la validation."""
    if transformer is None:
        return training, validation
    transformer = clone(transformer)
    transformed = transformer.fit_transform(training.signals, training.labels)
    return TrainingData(transformed, training.labels, training.weights), transformer.transform(validation)


def _fit(model, choice, training, *, seed, n_jobs, xgb_device, precomputed=False) -> Pipeline:
    """Ajuster le pipeline avec les paramètres choisis pour le pli courant."""
    pipeline = classical_pipeline(
        model, choice.representation, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device, precomputed=precomputed,
    )
    pipeline.set_params(**choice.parameters)
    fit_params = {"model__sample_weight": training.weights} if training.weights is not None else {}
    if model == "RBF SVM approximation":
        # Sérialiser liblinear après les violations d’accès observées en multithread sous Windows.
        with _LIBLINEAR_LOCK:
            return pipeline.fit(training.signals, training.labels, **fit_params)
    return pipeline.fit(training.signals, training.labels, **fit_params)


def _inner_data(signals, labels, splits, strategy, seed):
    """Préparer une fois chaque partie apprentissage et conserver sa validation originale."""
    return [
        (_training_data(signals[learn], labels[learn], strategy, seed + fold), signals[valid], labels[valid])
        for fold, (learn, valid) in enumerate(splits)
    ]


def _search(model, representation, grid, inner_data, *, seed, n_jobs, xgb_device, precomputed=False) -> ModelChoice:
    """Retenir le meilleur réglage d’une configuration sur les seuls plis internes."""
    candidates = []
    for parameters in grid:
        trial = ModelChoice(representation, parameters, 0.0)
        scores = [
            macro_f1(
                labels, _fit(
                    model, trial, training, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device, precomputed=precomputed,
                ).predict(signals),
            )
            for training, signals, labels in inner_data
        ]
        candidates.append(ModelChoice(representation, parameters, float(np.mean(scores))))
    return max(candidates, key=lambda choice: choice.validation_score)


@contextmanager
def _sample_gpu_utilization(device):
    """Relever l’occupation du GPU NVIDIA à intervalles réguliers pendant le pilote."""
    samples = []
    executable = shutil.which("nvidia-smi")
    if executable is None:
        yield samples
        return

    _, _, ordinal = device.partition(":")
    command = [executable, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", ordinal or "0", "-lms", "200"]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        def collect():
            for line in process.stdout:
                try:
                    samples.append((perf_counter(), float(line.strip())))
                except ValueError:
                    continue

        reader = Thread(target=collect, name="gpu-utilization-sampler")
        reader.start()
        try:
            yield samples
        finally:
            if process.poll() is None:
                process.terminate()
            reader.join()


@contextmanager
def sample_memory(interval: float = 0.1):
    """Relever la RAM résidente de Python et la mémoire disponible sur la machine."""
    gib = 1024**3
    process = psutil.Process()
    samples = []
    finished = Event()

    def record():
        samples.append((perf_counter(), process.memory_info().rss / gib, psutil.virtual_memory().available / gib))

    def collect():
        while not finished.wait(interval):
            record()

    record()
    sampler = Thread(target=collect, name="ram-utilization-sampler")
    sampler.start()
    try:
        yield samples
    finally:
        finished.set()
        sampler.join()
        record()


@contextmanager
def keep_system_awake():
    """Suspendre la mise en veille automatique de Windows pendant le calcul."""
    if os.name != "nt":
        yield
        return

    from ctypes import WinDLL, c_uint

    execution_state = WinDLL("kernel32").SetThreadExecutionState
    execution_state.argtypes = [c_uint]
    execution_state.restype = c_uint
    continuous, system_required = 0x80000000, 0x00000001
    previous = execution_state(continuous | system_required)
    if not previous:
        print("Windows could not register the request to stay awake.", flush=True)
    try:
        yield
    finally:
        if previous:
            execution_state(continuous | previous)


def _warmup_pipelines(training, validation, grids, *, seed, n_jobs, xgb_device):
    """Initialiser MiniRocket et CUDA avant les mesures."""
    warmups = [(next(iter(grids)), "MiniRocket")]
    if xgb_device.startswith("cuda") and "XGBoost" in grids:
        warmups.append(("XGBoost", "Samples"))
    for model, representation in warmups:
        choice = ModelChoice(representation, grids[model][0], 0.0)
        _fit(model, choice, training, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device).predict(validation)


def _sample_training_beats(signals, labels, *, sample_size, seed):
    """Prélever l’échantillon stratifié commun aux essais pilotes."""
    sample, _ = train_test_split(np.arange(len(labels)), train_size=sample_size, stratify=labels, random_state=seed)
    return signals[sample], labels[sample]


def profile_benchmark_parallelism(
    signals: np.ndarray,
    labels: np.ndarray,
    *,
    settings: tuple[tuple[int, int], ...],
    sample_size: int,
    outer_splits: int,
    inner_splits: int,
    seed: int = 42,
    xgb_device: str = "cpu",
    grids: dict | None = None,
    fold_limit: int | None = None,
) -> pd.DataFrame:
    """Comparer des réglages sur les mêmes plis augmentés et mesurer leurs ressources."""
    grids = MODEL_GRIDS if grids is None else grids
    pilot_grids = {model: [grid[len(grid) // 2]] for model, grid in grids.items()}
    signals, labels = _sample_training_beats(signals, labels, sample_size=sample_size, seed=seed)
    outer = StratifiedKFold(outer_splits, shuffle=True, random_state=seed)
    splits = list(enumerate(outer.split(signals, labels), start=1))[:fold_limit]
    with threadpool_limits(limits=1):
        _warmup_pipelines(
            TrainingData(signals, labels), signals[:1], pilot_grids, seed=seed, n_jobs=1, xgb_device=xgb_device,
        )

    rows = []
    with _sample_gpu_utilization(xgb_device) as gpu_samples:
        for workers, threads in settings:
            print(f"Parallel pilot | {workers} workers x {threads} threads", flush=True)
            evaluate = partial(
                _evaluate_fold, signals, labels, outer_splits=outer_splits, inner_splits=inner_splits,
                seed=seed, n_jobs=threads, xgb_device=xgb_device, grids=pilot_grids, advance=None,
                strategies=("uniform",), verbose=False,
            )
            with sample_memory() as memory, threadpool_limits(limits=threads):
                start, cpu = perf_counter(), process_time()
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for _ in pool.map(evaluate, splits):
                        pass
                end, cpu = perf_counter(), process_time() - cpu

            elapsed = end - start
            measured_gpu = [value for timestamp, value in gpu_samples if start <= timestamp <= end]
            rows.append({
                "Outer workers": workers, "CPU threads": threads, "Elapsed (s)": elapsed,
                "Mean CPU (%)": 100 * cpu / (elapsed * (os.cpu_count() or 1)),
                "Mean GPU (%)": np.mean(measured_gpu) if measured_gpu else np.nan,
                "Peak Python RAM (GiB)": max(rss for _, rss, _ in memory),
                "Min available RAM (GiB)": min(available for _, _, available in memory),
            })
    return pd.DataFrame(rows).sort_values("Elapsed (s)", ignore_index=True)


def estimate_benchmark_runtime(
    signals: np.ndarray,
    labels: np.ndarray,
    *,
    outer_splits: int,
    inner_splits: int,
    sample_size: int,
    seed: int = 42,
    n_jobs: int = 4,
    xgb_device: str = "cpu",
    grids: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Chronométrer les modèles sur le pilote d’origine et extrapoler aux trois stratégies."""
    grids = MODEL_GRIDS if grids is None else grids
    fold_seed = seed + 1

    def first_partitions(targets):
        """Reproduire le premier découpage externe et le premier découpage interne."""
        outer = StratifiedKFold(outer_splits, shuffle=True, random_state=seed)
        outer_train, outer_valid = next(outer.split(targets, targets))
        inner = StratifiedKFold(inner_splits, shuffle=True, random_state=fold_seed)
        learn, valid = next(inner.split(outer_train, targets[outer_train]))
        return outer_train, outer_valid, outer_train[learn], outer_train[valid]

    def training_size(targets, strategy):
        """Déduire l’effectif après préparation sans construire les variantes."""
        if strategy == "uniform":
            _, counts = np.unique(targets, return_counts=True)
            return int(counts.max() * len(counts))
        return len(targets)

    pilot_signals, pilot_labels = _sample_training_beats(signals, labels, sample_size=sample_size, seed=seed)
    outer_train, outer_valid, inner_train, inner_valid = first_partitions(labels)
    _, _, train_rows, valid_rows = first_partitions(pilot_labels)
    pilot_train, pilot_targets = pilot_signals[train_rows], pilot_labels[train_rows]
    validation = pilot_signals[valid_rows]
    original = TrainingData(pilot_train, pilot_targets)
    pilot_train_size, pilot_valid_size = len(pilot_targets), len(validation)
    full_sizes = {
        strategy: (training_size(labels[inner_train], strategy), training_size(labels[outer_train], strategy))
        for strategy in STRATEGIES
    }
    preparation = {}
    for strategy, (full_inner_size, full_outer_size) in full_sizes.items():
        start = perf_counter()
        prepared = _training_data(pilot_train, pilot_targets, strategy, fold_seed)
        elapsed = perf_counter() - start
        preparation[strategy] = elapsed * (inner_splits * full_inner_size + full_outer_size) / len(prepared.labels)
        del prepared

    _warmup_pipelines(
        original, validation, grids, seed=fold_seed, n_jobs=n_jobs, xgb_device=xgb_device,
    )

    measurements, estimates, intervals = [], [], []
    transformation_seconds = 0.0
    inner_predict_scale = len(inner_valid) / pilot_valid_size
    outer_predict_scale = len(outer_valid) / pilot_valid_size
    logical_cpus = os.cpu_count() or 1
    process = psutil.Process()
    print(f"Timing pilot | {STRATEGIES['Original']}", flush=True)
    with _sample_gpu_utilization(xgb_device) as gpu_samples, sample_memory() as memory_samples:
        for representation in SIGNAL_REPRESENTATIONS:
            transformer = _shared_transformer(representation, grids.values(), seed=fold_seed)
            start = perf_counter()
            represented_train, represented_valid = _transform_partition(transformer, original, validation)
            if transformer is not None:
                transformation_seconds += perf_counter() - start
            for model, grid in grids.items():
                choice = ModelChoice(representation, grid[len(grid) // 2], 0.0)
                initial_rss = process.memory_info().rss
                cpu_start = process_time()
                start = perf_counter()
                fitted = _fit(
                    model, choice, represented_train, seed=fold_seed, n_jobs=n_jobs, xgb_device=xgb_device,
                    precomputed=transformer is not None,
                )
                trained = perf_counter()
                fitted.predict(represented_valid)
                end, cpu = perf_counter(), process_time() - cpu_start
                fit_seconds, predict_seconds = trained - start, end - trained
                measurements.append({
                    "Model": model, "Representation": representation,
                    "Pilot train size": pilot_train_size, "Pilot validation size": pilot_valid_size,
                    "Pilot evaluation (s)": end - start,
                    "Mean CPU (%)": 100 * cpu / ((end - start) * logical_cpus),
                })
                # Les mesures aux bornes couvrent aussi les essais plus courts que la période de sondage.
                boundary_ram = max(initial_rss, process.memory_info().rss) / 1024**3
                intervals.append((start, end, boundary_ram))
                for strategy, (full_inner_size, full_outer_size) in full_sizes.items():
                    inner_seconds = fit_seconds * full_inner_size / pilot_train_size + predict_seconds * inner_predict_scale
                    outer_seconds = fit_seconds * full_outer_size / pilot_train_size + predict_seconds * outer_predict_scale
                    estimates.append({
                        "Model": model, "Representation": representation, "Strategy": strategy,
                        "Estimated minutes per outer fold": (inner_splits * len(grid) * inner_seconds + outer_seconds) / 60,
                    })
            del represented_train, represented_valid, fitted

    for strategy, (full_inner_size, full_outer_size) in full_sizes.items():
        # L’ACP et MiniRocket sont ajustés une fois par partition et réutilisés pour tous les modèles.
        full_rows = inner_splits * (full_inner_size + len(inner_valid)) + full_outer_size + len(outer_valid)
        preparation[strategy] += transformation_seconds * full_rows / (pilot_train_size + pilot_valid_size)

    for row, (start, end, boundary_ram) in zip(measurements, intervals, strict=True):
        gpu_percentages = [value for timestamp, value in gpu_samples if start <= timestamp <= end]
        memory = [rss for timestamp, rss, _ in memory_samples if start <= timestamp <= end]
        row["Mean GPU (%)"] = np.mean(gpu_percentages) if gpu_percentages else np.nan
        row["Peak Python RAM (GiB)"] = max(boundary_ram, max(memory, default=0.0))
    return pd.DataFrame(measurements), pd.DataFrame(estimates), pd.Series(preparation, name="Shared prep (min/fold)") / 60


def _checkpoint_directory(root, signals, labels, *, outer_splits, inner_splits, seed, n_jobs, grids):
    """Séparer les études par données, protocole, code et versions des bibliothèques."""
    settings = {
        "folds": [outer_splits, inner_splits], "seed": seed, "n_jobs": n_jobs,
        "grids": list(grids.items()), "representations": SIGNAL_REPRESENTATIONS, "strategies": list(STRATEGIES),
        "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "aeon", "xgboost")},
    }
    digest = sha256(json.dumps(settings, sort_keys=True).encode("utf-8"))
    for array in (signals, labels):
        digest.update(repr((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    for filename in ("evaluation.py", "models.py", "preprocessing.py"):
        digest.update(Path(__file__).with_name(filename).read_bytes())
    directory = Path(root) / digest.hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _load_checkpoint(path, validation_size):
    """Relire une évaluation complète et recalculer une sauvegarde incomplète."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        row = result["row"]
        predicted = np.asarray(result["predictions"], dtype=int)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(row, dict) or predicted.shape != (validation_size,) or not np.isin(predicted, list(CLASS_CODES)).all():
        return None
    return row, predicted


def _save_checkpoint(path, row, predicted):
    """Publier ensemble les scores et les prédictions d’une configuration."""
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"row": row, "predictions": predicted.tolist()}, stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _evaluate_fold(
    signals, labels, indexed_split, *, outer_splits, inner_splits, seed, n_jobs, xgb_device, grids, advance,
    strategies=tuple(STRATEGIES), verbose=True, checkpoint_dir=None,
):
    """Évaluer chaque configuration et prédire uniquement sur la validation externe."""
    fold, (learn, valid) = indexed_split
    x_train, y_train = signals[learn], labels[learn]
    x_valid, y_valid = signals[valid], labels[valid]
    fold_seed = seed + fold
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=fold_seed)
    splits = list(inner.split(x_train, y_train))
    rows, predictions = [], {}

    for strategy in strategies:
        strategy_rows, checkpoints = {}, {}
        if checkpoint_dir is not None:
            for model_index, model in enumerate(grids):
                backend = xgb_device.replace(":", "-") if model == "XGBoost" else "cpu"
                for rep_index, representation in enumerate(SIGNAL_REPRESENTATIONS):
                    key = (model, representation)
                    checkpoint = checkpoint_dir / f"{fold}-{strategy}-{model_index}-{rep_index}-{backend}.json"
                    checkpoints[key] = checkpoint
                    restored = _load_checkpoint(checkpoint, len(valid))
                    if restored is not None:
                        strategy_rows[key], predictions[model, representation, strategy] = restored
                        if advance is not None:
                            advance()

        remaining_representations = [
            representation for representation in SIGNAL_REPRESENTATIONS
            if any((model, representation) not in strategy_rows for model in grids)
        ]
        if not remaining_representations:
            rows.extend(strategy_rows.values())
            continue
        # Écrire le message et son saut de ligne ensemble entre les plis parallèles.
        if verbose:
            restored_status = f" | Restored: {len(strategy_rows)}" if strategy_rows else ""
            print(f"Outer fold {fold}/{outer_splits} | {STRATEGIES[strategy]}{restored_status}\n", end="", flush=True)
        inner_sets = _inner_data(x_train, y_train, splits, strategy, fold_seed)
        prepared = _training_data(x_train, y_train, strategy, fold_seed)
        for representation in remaining_representations:
            transformer = _shared_transformer(representation, grids.values(), seed=fold_seed)
            inner_representation = [
                (*_transform_partition(transformer, training, validation), labels)
                for training, validation, labels in inner_sets
            ]
            outer_training, outer_validation = _transform_partition(transformer, prepared, x_valid)
            if representation == remaining_representations[-1]:
                del inner_sets, prepared
            for model, grid in grids.items():
                key = (model, representation)
                if key in strategy_rows:
                    continue
                choice = _search(
                    model, representation, grid, inner_representation, seed=fold_seed, n_jobs=n_jobs,
                    xgb_device=xgb_device, precomputed=transformer is not None,
                )
                start = perf_counter()
                fitted = _fit(
                    model, choice, outer_training, seed=fold_seed, n_jobs=n_jobs, xgb_device=xgb_device,
                    precomputed=transformer is not None,
                )
                fit_seconds = perf_counter() - start
                predicted = fitted.predict(outer_validation)
                row = _score_row(fold, model, strategy, choice, y_valid, predicted, fit_seconds)
                if key in checkpoints:
                    _save_checkpoint(checkpoints[key], row, predicted)
                predictions[model, representation, strategy] = predicted
                strategy_rows[key] = row
                if advance is not None:
                    advance()
            del inner_representation, outer_training, outer_validation, fitted
        rows.extend(strategy_rows[model, representation] for model in grids for representation in SIGNAL_REPRESENTATIONS)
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
    checkpoint_dir: Path | None = None,
) -> BenchmarkResult:
    """Comparer les modèles et reprendre les évaluations enregistrées sur disque."""
    grids = MODEL_GRIDS if grids is None else grids
    if checkpoint_dir is not None:
        checkpoint_dir = _checkpoint_directory(
            checkpoint_dir, signals, labels, outer_splits=outer_splits, inner_splits=inner_splits,
            seed=seed, n_jobs=n_jobs, grids=grids,
        )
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
        grids=grids, advance=advance_progress if on_progress is not None else None, checkpoint_dir=checkpoint_dir,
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
    transformer = _shared_transformer(representation, [grid], seed=seed)
    inner_sets = [
        (*_transform_partition(transformer, training, validation), y_valid)
        for training, validation, y_valid in inner_sets
    ]
    choice = _search(
        model, representation, grid, inner_sets, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device,
        precomputed=transformer is not None,
    )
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
