"""Réglage final et sauvegarde des pipelines du benchmark classique."""

from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from re import sub
from tempfile import NamedTemporaryFile

import numpy as np
from joblib import dump, hash as joblib_hash, load
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .evaluation import (
    STRATEGIES,
    ModelChoice,
    TrainingData,
    _fit,
    _inner_data,
    _search,
    _shared_transformer,
    _training_data,
    _transform_partition,
)
from .models import MODEL_GRIDS, SIGNAL_REPRESENTATIONS


def _artifact_directory(root, signals, labels, *, inner_splits, seed, n_jobs, xgb_device, grids):
    """Isoler les modèles d’après les données, le réglage, le code et les bibliothèques."""
    libraries = ("numpy", "scipy", "scikit-learn", "joblib", "aeon", "xgboost")
    sources = ("model_artifacts.py", "evaluation.py", "models.py", "preprocessing.py")
    fingerprint = joblib_hash(
        (
            signals, labels, inner_splits, seed, n_jobs, xgb_device,
            list(grids.items()), list(STRATEGIES), SIGNAL_REPRESENTATIONS,
            tuple(version(library) for library in libraries),
            tuple(Path(__file__).with_name(source).read_bytes() for source in sources),
        ),
        hash_name="sha1",
    )
    directory = Path(root) / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _save_pipeline(path, pipeline, choice):
    """Publier le pipeline et son réglage ensemble après une écriture complète."""
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            dump(
                {"pipeline": pipeline, "parameters": choice.parameters, "validation_score": choice.validation_score},
                stream, compress=3,
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_final_models(
    signals: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    *,
    inner_splits: int = 3,
    seed: int = 42,
    n_jobs: int = 4,
    xgb_device: str = "cpu",
    grids: dict | None = None,
) -> Iterator[tuple[tuple[str, str, str], Path, ModelChoice]]:
    """Régler chaque configuration, l'ajuster sur tout l'entraînement et sauvegarder le pipeline."""
    grids = MODEL_GRIDS if grids is None else grids
    directory = _artifact_directory(
        output_dir, signals, labels, inner_splits=inner_splits, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device, grids=grids,
    )
    folds = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    splits = list(folds.split(signals, labels))

    for strategy in STRATEGIES:
        pending = {}
        for representation in SIGNAL_REPRESENTATIONS:
            for model in grids:
                configuration = (model, representation, strategy)
                name = "__".join(sub(r"[^a-z0-9]+", "_", part.lower()).strip("_") for part in configuration)
                path = directory / f"{name}.joblib"
                if path.is_file():
                    saved = load(path)
                    choice = ModelChoice(representation, saved["parameters"], saved["validation_score"])
                    del saved
                    yield configuration, path, choice
                else:
                    pending.setdefault(representation, {})[model] = path
        if not pending:
            continue

        # Réutiliser les partitions et les transformations entre classifieurs.
        inner_sets = _inner_data(signals, labels, splits, strategy, seed)
        training = _training_data(signals, labels, strategy, seed)
        for representation, paths in pending.items():
            transformer = _shared_transformer(representation, grids.values(), seed=seed)
            precomputed = transformer is not None
            represented_folds = [
                (*_transform_partition(transformer, train, valid), targets)
                for train, valid, targets in inner_sets
            ]
            choices = {
                model: _search(
                    model, representation, grids[model], represented_folds, seed=seed,
                    n_jobs=n_jobs, xgb_device=xgb_device, precomputed=precomputed,
                )
                for model in paths
            }
            del represented_folds

            final_training = training
            if precomputed:
                final_training = TrainingData(
                    transformer.fit_transform(training.signals, training.labels), training.labels, training.weights,
                )
            for model, path in paths.items():
                choice = choices[model]
                pipeline = _fit(
                    model, choice, final_training, seed=seed, n_jobs=n_jobs, xgb_device=xgb_device, precomputed=precomputed,
                )
                if precomputed:
                    pipeline = Pipeline([*transformer.steps, *pipeline.steps])
                _save_pipeline(path, pipeline, choice)
                del pipeline
                yield (model, representation, strategy), path, choice
            del final_training
        del inner_sets, training
