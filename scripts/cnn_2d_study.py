"""Comparer les stratégies d’apprentissage des CNN sur scalogrammes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pywt
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

from .cnn import _cnn_checkpoint_directory, _fit
from .cnn_1d_artifacts import STRATEGY_NAMES, TRAINING_SETTINGS, _file_hash, _save_record, _tuning_record
from .cnn_2d import (
    CNN2D, CWT_SETTINGS, MODEL_NAME, REPRESENTATION, load_cnn_2d, predict_cnn_2d,
    run_cnn_2d_benchmark, to_scalograms,
)
from .evaluation import (
    STRATEGIES, BenchmarkResult, TrainingData, _load_checkpoint, _save_checkpoint,
    _training_data, class_report, keep_system_awake, macro_f1,
)
from .selection import CONFIGURATION_COLUMNS, selection_metrics


RESIDUAL_NAME = "Residual CNN 2D"
ARCHITECTURE_NAMES = {MODEL_NAME: "cwt", RESIDUAL_NAME: "residual_cwt"}


class ResidualBlock2D(nn.Module):
    """Projeter l’entrée avant de l’ajouter à la réponse convolutive."""

    def __init__(self, source_channels, target_channels):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv2d(source_channels, target_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(target_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(source_channels, target_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(target_channels),
        )
        self.activation = nn.ReLU()

    def forward(self, inputs):
        return self.activation(self.convolution(inputs) + self.shortcut(inputs))


class ResidualCNN2D(CNN2D):
    """Reprendre les dimensions du CNN compact avec deux raccourcis projetés."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ResidualBlock2D(8, 16),
            nn.MaxPool2d(2),
            ResidualBlock2D(16, 32),
        )


ARCHITECTURES = {MODEL_NAME: CNN2D, RESIDUAL_NAME: ResidualCNN2D}


def load_model(path, device="cpu"):
    """Recharger les nouveaux fichiers et le compact déjà évalué au test."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    architecture = data.get("architecture", MODEL_NAME)
    model = ARCHITECTURES[architecture]()
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval(), data["cwt"]


def _save_model(path, name, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        torch.save({"architecture": name, "state_dict": model.state_dict(), "cwt": CWT_SETTINGS}, pending)
        pending.replace(path)


def _training_maps(signals, maps, labels, index, strategy, seed):
    training = _training_data(signals[index], labels[index], strategy, seed)
    if strategy == "uniform":
        # Les donneurs et variantes proviennent uniquement du sous-ensemble d’apprentissage.
        inputs = to_scalograms(training.signals, **CWT_SETTINGS)
    else:
        inputs = maps[index]
    return TrainingData(inputs, training.labels, training.weights)


def _select_epochs(signals, maps, labels, config, *, folder, seed, device, settings):
    name, _, strategy = config
    splitter = StratifiedKFold(settings["inner_splits"], shuffle=True, random_state=seed)
    histories, elapsed = [], 0.0
    for fold, (train, valid) in enumerate(splitter.split(signals, labels), 1):
        record = folder / f"inner-{fold}.json"
        if record.is_file():
            saved = json.loads(record.read_text(encoding="utf-8"))
        else:
            fold_seed = seed + fold - 1
            training = _training_maps(signals, maps, labels, train, strategy, fold_seed)
            start = perf_counter()
            model, history = _fit(
                ARCHITECTURES[name], training, epochs=settings["max_epochs"], patience=settings["patience"],
                batch_size=settings["batch_size"], learning_rate=settings["learning_rate"],
                seed=fold_seed, device=device, validation=(maps[valid], labels[valid]),
            )
            saved = {"History": history, "Training (s)": perf_counter() - start}
            _save_record(record, saved)
            del model, training
        histories.append(saved["History"])
        elapsed += saved["Training (s)"]
        epoch = int(np.argmax(saved["History"]["val_f1_macro"])) + 1
        print(f"  {name} · {strategy} · pli interne {fold} · époque {epoch}", flush=True)
    epochs = [int(np.argmax(history["val_f1_macro"])) + 1 for history in histories]
    return int(np.median(epochs)), histories, elapsed


def _refit(signals, maps, labels, indices, config, *, epochs, seed, device, settings):
    name, _, strategy = config
    training = _training_maps(signals, maps, labels, indices, strategy, seed)
    start = perf_counter()
    model, _ = _fit(
        ARCHITECTURES[name], training, epochs=epochs, batch_size=settings["batch_size"],
        learning_rate=settings["learning_rate"], seed=seed, device=device,
    )
    return model, perf_counter() - start


def run_benchmark(
    signals, maps, labels, *, results, architectures=tuple(ARCHITECTURES), outer_splits=5,
    seed=42, device="cuda", **training_settings,
):
    """Évaluer chaque configuration par validation imbriquée et sauvegarder chaque pli."""
    device = torch.device(device)
    settings = {**TRAINING_SETTINGS, **training_settings}
    baseline = run_cnn_2d_benchmark(
        maps, labels, outer_splits=outer_splits, seed=seed, device=device,
        checkpoint_dir=results / ".cnn_2d_checkpoints", **settings,
    )
    identity = (tuple(ARCHITECTURES), outer_splits, seed, settings, CWT_SETTINGS, pywt.__version__, Path(__file__).read_bytes())
    checkpoints = _cnn_checkpoint_directory(results / ".cnn_2d_study_checkpoints", signals, labels, identity, device)
    outer = list(StratifiedKFold(outer_splits, shuffle=True, random_state=seed).split(signals, labels))
    rows = baseline.folds.to_dict("records")
    predictions = baseline.predictions.copy()

    for name in architectures:
        for strategy in STRATEGIES:
            config = (name, REPRESENTATION, strategy)
            if config in predictions:
                continue
            predictions[config] = np.full(len(labels), -1, dtype=int)
            for fold, (train, valid) in enumerate(outer, 1):
                folder = checkpoints / name.lower().replace(" ", "-") / strategy / str(fold)
                folder.mkdir(parents=True, exist_ok=True)
                checkpoint = folder / "outer.json"
                restored = _load_checkpoint(checkpoint, len(valid))
                if restored is None:
                    fold_seed = seed + fold
                    print(f"{name} · {strategy} · pli externe {fold}/{outer_splits}", flush=True)
                    train_signals, train_maps, train_labels = signals[train], maps[train], labels[train]
                    epochs, histories, inner_seconds = _select_epochs(
                        train_signals, train_maps, train_labels, config, folder=folder,
                        seed=fold_seed, device=device, settings=settings,
                    )
                    fitted, fit_seconds = _refit(
                        signals, maps, labels, train, config,
                        epochs=epochs, seed=fold_seed, device=device, settings=settings,
                    )
                    predicted = predict_cnn_2d(fitted, maps[valid], batch_size=settings["batch_size"])
                    del fitted, train_signals, train_maps
                    row = {
                        **dict(zip(CONFIGURATION_COLUMNS, config, strict=True)), "Fold": fold, "Epochs": epochs,
                        "Outer F1 macro": macro_f1(labels[valid], predicted),
                        "Outer accuracy": accuracy_score(labels[valid], predicted), "Fit (s)": fit_seconds,
                        "Training (s)": inner_seconds + fit_seconds, "Inner histories": histories,
                        "Best internal epochs": _tuning_record(epochs, histories)["Inner best epochs"],
                    }
                    _save_checkpoint(checkpoint, row, predicted)
                else:
                    row, predicted = restored
                    print(f"{name} · {strategy} · pli {fold} restauré", flush=True)
                rows.append(row)
                predictions[config][valid] = predicted
    if any((predicted < 0).any() for predicted in predictions.values()):
        raise ValueError("Prédictions hors pli manquantes.")
    return BenchmarkResult(pd.DataFrame(rows), predictions)


def validation_tables(run, labels):
    summary = run.folds.groupby(CONFIGURATION_COLUMNS, sort=False, as_index=False).agg(
        mean_f1=("Outer F1 macro", "mean"), std_f1=("Outer F1 macro", "std"),
        mean_accuracy=("Outer accuracy", "mean"), mean_fit_seconds=("Fit (s)", "mean"),
        mean_training_seconds=("Training (s)", "mean"), median_epochs=("Epochs", "median"),
    ).sort_values("mean_f1", ascending=False, ignore_index=True)
    scores = selection_metrics(summary, labels, run.predictions)
    per_class = pd.concat(
        {config: class_report(labels, predicted) for config, predicted in run.predictions.items()},
        names=[*CONFIGURATION_COLUMNS, "Class"],
    ).reset_index()
    summary = summary.merge(scores[[*CONFIGURATION_COLUMNS, "Recall S", "Recall F"]],
                            on=CONFIGURATION_COLUMNS, validate="one_to_one")
    return summary, scores, per_class


def save_f1_models(root, signals, maps, labels, scores, *, seed=42, device="cuda", **training_settings):
    """Régler puis enregistrer un modèle par configuration sur tout l’apprentissage."""
    settings = {**TRAINING_SETTINGS, **training_settings}
    device = torch.device(device)
    results = root / "results/cnn_2d"
    identity = (tuple(ARCHITECTURES), seed, settings, CWT_SETTINGS, pywt.__version__, Path(__file__).read_bytes())
    checkpoints = _cnn_checkpoint_directory(results / ".cnn_2d_artifact_checkpoints", signals, labels, identity, device)
    tested = pd.read_csv(results / "cnn_2d_test_summary.csv").iloc[0]
    original_model = root / tested["Model file"]
    indices = np.arange(len(labels))
    rows = []
    for config in scores[CONFIGURATION_COLUMNS].itertuples(index=False, name=None):
        name, _, strategy = config
        stem = f"cnn_2d_{ARCHITECTURE_NAMES[name]}_{STRATEGY_NAMES[strategy]}"
        folder = checkpoints / stem
        folder.mkdir(parents=True, exist_ok=True)
        record = folder / "model.json"
        data = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        if not data:
            epochs, histories, _ = _select_epochs(
                signals, maps, labels, config, folder=folder, seed=seed, device=device, settings=settings,
            )
            data.update(_tuning_record(epochs, histories))
            _save_record(record, data)
        reused = name == MODEL_NAME and strategy == "Original"
        path = original_model if reused else root / "models/f1_macro/cnn_2d" / f"{stem}.pt"
        epochs = int(tested["Epochs"]) if reused else data["Epochs from tuning"]
        if not reused and (not path.is_file() or data.get("Model digest") != _file_hash(path)):
            print(f"Réajustement complet · {name} · {strategy} · {epochs} époques", flush=True)
            model, _ = _refit(signals, maps, labels, indices, config, epochs=epochs, seed=seed, device=device, settings=settings)
            _save_model(path, name, model)
            del model
        model, cwt = load_model(path)
        if type(model) is not ARCHITECTURES[name] or cwt != CWT_SETTINGS:
            raise ValueError(f"Modèle ou transformée incompatibles : {path}")
        predicted = predict_cnn_2d(model, maps[:4])
        if len(predicted) != 4 or not np.isin(predicted, range(5)).all():
            raise ValueError(f"Prédictions invalides : {path}")
        data["Model digest"] = _file_hash(path)
        _save_record(record, data)
        rows.append({
            **dict(zip(CONFIGURATION_COLUMNS, config, strict=True)),
            "Epochs": epochs, "Epochs from tuning": data["Epochs from tuning"],
            "Inner best epochs": ", ".join(map(str, data["Inner best epochs"])),
            "Tuning F1 macro": data["Tuning F1 macro"],
            "Model source": "Données d’origine, modèle évalué au test" if reused else "Réajusté au F1 macro",
            "Model file": path.relative_to(root).as_posix(),
        })
    return scores.merge(pd.DataFrame(rows), on=CONFIGURATION_COLUMNS, validate="one_to_one")


def publish(root, signals, labels, *, architectures=tuple(ARCHITECTURES)):
    """Publier les validations et les modèles dans les dossiers de la famille."""
    results = root / "results/cnn_2d"
    with keep_system_awake():
        maps = to_scalograms(signals, **CWT_SETTINGS)
        run = run_benchmark(signals, maps, labels, results=results, architectures=architectures)
        summary, scores, per_class = validation_tables(run, labels)
        summary.to_csv(results / "cnn_2d_benchmark_summary.csv", index=False)
        run.folds.drop(columns="Inner histories").to_csv(results / "cnn_2d_benchmark_folds.csv", index=False)
        scores.to_csv(results / "cnn_2d_validation_selection.csv", index=False)
        per_class.to_csv(results / "cnn_2d_validation_per_class.csv", index=False)
        report = save_f1_models(root, signals, maps, labels, scores)
        report.to_csv(results / "cnn_2d_model_selection.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    return run, report


if __name__ == "__main__":
    import argparse

    from .run_f2_experiment import load_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact-only", action="store_true", help="Comparer les trois stratégies du CNN compact.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    architectures = (MODEL_NAME,) if args.compact_only else tuple(ARCHITECTURES)
    publish(root, *load_training(root), architectures=architectures)
