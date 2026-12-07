"""Modèles convolutifs 1D et validation imbriquée sur les battements MIT-BIH."""

from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from joblib import hash as joblib_hash
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .evaluation import (
    STRATEGIES,
    BenchmarkResult,
    _load_checkpoint,
    _save_checkpoint,
    _training_data,
    macro_f1,
)
from .preprocessing import CLASS_CODES

class _ECGClassifier(nn.Module):
    """Résumer les réponses convolutives et prédire les cinq classes."""

    def __init__(self, features: nn.Module, channels: int):
        super().__init__()
        self.features = features
        self.embedding = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(start_dim=1))
        self.classifier = nn.Sequential(nn.Dropout(0.20), nn.Linear(channels, len(CLASS_CODES)))

    def encode(self, signals: torch.Tensor) -> torch.Tensor:
        """Retourner les variables apprises avant la classification."""
        return self.embedding(self.features(signals))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Calculer un score par classe pour chaque battement du lot."""
        return self.classifier(self.encode(signals))


class CNN1D(_ECGClassifier):
    """Extraire les motifs temporels avec trois blocs convolutifs."""

    architecture = "Compact CNN 1D"

    def __init__(self):
        features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        super().__init__(features, channels=64)


class _ResidualBlock(nn.Module):
    """Ajouter une transformation à l’entrée du bloc avant de réduire le signal."""

    def __init__(self, channels: int):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.ReLU()
        self.pool = nn.MaxPool1d(2)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Combiner le raccourci et la branche convolutive à longueur égale."""
        return self.pool(self.activation(signals + self.convolutions(signals)))


class ResidualCNN1D(_ECGClassifier):
    """Combiner cinq blocs résiduels inspirés de Kachuee et al."""

    architecture = "Residual CNN 1D"

    def __init__(self):
        features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=1, bias=False),
            *(_ResidualBlock(32) for _ in range(5)),
        )
        super().__init__(features, channels=32)


CNN_ARCHITECTURES = {model.architecture: model for model in (CNN1D, ResidualCNN1D)}


def _batches(signals, batch_size, device, *, labels=None, weights=None, shuffle_seed=None):
    """Former les lots au format (battements, canal, temps) attendu par Conv1d."""
    inputs = torch.from_numpy(np.ascontiguousarray(signals, dtype=np.float32)).unsqueeze(1)
    tensors = (inputs,)
    if labels is not None:
        targets = torch.as_tensor(labels, dtype=torch.int64)
        sample_weights = torch.ones(len(labels)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
        tensors = (*tensors, targets, sample_weights)
    generator = torch.Generator().manual_seed(shuffle_seed) if shuffle_seed is not None else None
    return DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle_seed is not None, generator=generator,
        pin_memory=device.type == "cuda",
    )


def _run_epoch(model, batches, device, *, optimizer=None):
    """Mesurer la perte et les métriques sur l’ensemble des battements d’une époque."""
    training = optimizer is not None
    model.train(training)
    n_classes = len(CLASS_CODES)
    loss_total = torch.zeros((), device=device)
    counts = torch.zeros(n_classes**2, dtype=torch.int64, device=device)

    with torch.set_grad_enabled(training):
        for signals, labels, weights in batches:
            signals = signals.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(signals)
            errors = nn.functional.cross_entropy(logits, labels, reduction="none")
            loss = (errors * weights).mean()
            if training:
                loss.backward()
                optimizer.step()

            # Accumuler les prédictions sur le périphérique avant le calcul des scores.
            loss_total += loss.detach() * len(labels)
            predicted = logits.detach().argmax(dim=1)
            counts += torch.bincount(n_classes * labels + predicted, minlength=n_classes**2)

    matrix = counts.reshape(n_classes, n_classes).cpu().numpy()
    correct = matrix.diagonal()
    denominator = np.maximum(1, matrix.sum(axis=0) + matrix.sum(axis=1))
    mean_loss = loss_total.item() / len(batches.dataset)
    if not np.isfinite(mean_loss):
        raise RuntimeError("CNN training stopped because the loss was not finite.")
    return {
        "loss": mean_loss,
        "accuracy": float(correct.sum() / matrix.sum()),
        "f1_macro": float(np.mean(2 * correct / denominator)),
    }


def _fit(model_class, training, *, epochs, batch_size, learning_rate, seed, device, validation=None, patience=4):
    """Ajuster un nouveau CNN et conserver ses courbes pour la sélection des époques."""
    torch.manual_seed(seed)
    model = model_class().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_data = _batches(
        training.signals, batch_size, device, labels=training.labels, weights=training.weights, shuffle_seed=seed,
    )
    validation_data = None
    history = {metric: [] for metric in ("loss", "accuracy", "f1_macro")}
    if validation is not None:
        validation_signals, validation_labels = validation
        validation_data = _batches(validation_signals, batch_size, device, labels=validation_labels)
        history.update({f"val_{metric}": [] for metric in ("loss", "accuracy", "f1_macro")})

    best_score = -np.inf
    epochs_without_improvement = 0
    for _ in range(epochs):
        metrics = _run_epoch(model, train_data, device, optimizer=optimizer)
        for metric, score in metrics.items():
            history[metric].append(score)
        if validation_data is not None:
            validation_metrics = _run_epoch(model, validation_data, device)
            for metric, score in validation_metrics.items():
                history[f"val_{metric}"].append(score)
            if validation_metrics["f1_macro"] > best_score:
                best_score = validation_metrics["f1_macro"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break
    return model, history


def _select_epochs(
    signals, labels, strategy, architectures, *, inner_splits, max_epochs, patience, batch_size, learning_rate,
    seed, device,
):
    """Retenir la médiane des meilleures époques sur les plis internes."""
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    histories = {name: [] for name in architectures}
    best_epochs = {name: [] for name in architectures}
    elapsed = dict.fromkeys(architectures, 0.0)
    for index, (learn, valid) in enumerate(inner.split(signals, labels)):
        fold_seed = seed + index
        # Réutiliser exactement la même partition, variantes comprises, pour les deux CNN.
        training = _training_data(signals[learn], labels[learn], strategy, fold_seed)
        validation = signals[valid], labels[valid]
        for name in architectures:
            start = perf_counter()
            model, history = _fit(
                CNN_ARCHITECTURES[name], training, epochs=max_epochs, patience=patience, batch_size=batch_size,
                learning_rate=learning_rate, seed=fold_seed, device=device, validation=validation,
            )
            elapsed[name] += perf_counter() - start
            del model
            histories[name].append(history)
            best_epoch = int(np.argmax(history["val_f1_macro"])) + 1
            best_epochs[name].append(best_epoch)
            print(f"  {name} | Inner fold {index + 1}/{inner_splits} | Best epoch: {best_epoch}", flush=True)
        del training
    return {name: (int(np.median(best_epochs[name])), histories[name], elapsed[name]) for name in architectures}


def predict_cnn_1d(model: _ECGClassifier, signals: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
    """Prédire les classes MIT-BIH à partir des 187 amplitudes de chaque battement."""
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        predictions = [
            model(batch.to(device, non_blocking=True)).argmax(dim=1)
            for (batch,) in _batches(signals, batch_size, device)
        ]
    return torch.cat(predictions).cpu().numpy()


def _cnn_checkpoint_directory(root, signals, labels, settings, device):
    """Identifier les sauvegardes compatibles avec les données, le code et l’environnement."""
    sources = tuple(
        Path(__file__).with_name(filename).read_bytes()
        for filename in ("cnn.py", "evaluation.py", "preprocessing.py")
    )
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    versions = (str(torch.__version__), torch.version.cuda, np.__version__, version("scikit-learn"), hardware)
    digest = joblib_hash((signals, labels, settings, sources, versions), hash_name="sha1")
    directory = Path(root) / digest
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def run_cnn_benchmark(
    signals: np.ndarray, labels: np.ndarray, *, outer_splits: int = 5, inner_splits: int = 3,
    seed: int = 42, batch_size: int = 256, learning_rate: float = 1e-3, max_epochs: int = 20,
    patience: int = 4, device: torch.device | str = "cuda", checkpoint_dir: Path | None = None, on_progress=None,
) -> BenchmarkResult:
    """Comparer les six configurations avec les mêmes plis que le notebook 03."""
    device = torch.device(device)
    fit_settings = {
        "inner_splits": inner_splits, "batch_size": batch_size, "learning_rate": learning_rate,
        "max_epochs": max_epochs, "patience": patience,
    }
    if checkpoint_dir is not None:
        checkpoint_dir = _cnn_checkpoint_directory(
            checkpoint_dir, signals, labels,
            (outer_splits, seed, tuple(CNN_ARCHITECTURES), tuple(STRATEGIES), fit_settings), device,
        )
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    rows = []
    predictions = {
        (name, "Samples", strategy): np.full(len(labels), -1, dtype=int)
        for name in CNN_ARCHITECTURES
        for strategy in STRATEGIES
    }
    for fold, (learn, valid) in enumerate(outer.split(signals, labels), start=1):
        learning_signals, learning_labels = signals[learn], labels[learn]
        validation_signals, validation_labels = signals[valid], labels[valid]
        fold_seed = seed + fold
        for strategy in STRATEGIES:
            paths = {
                name: checkpoint_dir / f"{fold}-{strategy}-{name.lower().replace(' ', '-')}.json"
                for name in CNN_ARCHITECTURES
            } if checkpoint_dir is not None else {}
            restored = {
                name: _load_checkpoint(paths[name], len(valid)) if name in paths else None
                for name in CNN_ARCHITECTURES
            }
            pending = [name for name, result in restored.items() if result is None]
            print(f"Outer fold {fold}/{outer_splits} | {STRATEGIES[strategy]}", flush=True)
            epoch_selection = {}
            training = None
            if pending:
                epoch_selection = _select_epochs(
                    learning_signals, learning_labels, strategy, pending, seed=fold_seed, device=device, **fit_settings,
                )
                training = _training_data(learning_signals, learning_labels, strategy, fold_seed)
            for name, model_class in CNN_ARCHITECTURES.items():
                if restored[name] is not None:
                    row, predicted = restored[name]
                    print(f"  {name} | Restored", flush=True)
                else:
                    epochs, histories, inner_seconds = epoch_selection[name]
                    start = perf_counter()
                    model, _ = _fit(
                        model_class, training, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                        seed=fold_seed, device=device,
                    )
                    fit_seconds = perf_counter() - start
                    predicted = predict_cnn_1d(model, validation_signals, batch_size=batch_size)
                    del model
                    row = {
                        "Fold": fold, "Model": name, "Representation": "Samples", "Strategy": strategy,
                        "Epochs": epochs, "Outer F1 macro": macro_f1(validation_labels, predicted),
                        "Outer accuracy": accuracy_score(validation_labels, predicted),
                        "Fit (s)": fit_seconds, "Training (s)": inner_seconds + fit_seconds,
                        "Inner histories": histories,
                    }
                    if name in paths:
                        _save_checkpoint(paths[name], row, predicted)
                    print(f"  {name} | Macro F1: {row['Outer F1 macro']:.4f}", flush=True)
                rows.append(row)
                predictions[name, "Samples", strategy][valid] = predicted
                if on_progress is not None:
                    on_progress(len(rows))
            del training
    return BenchmarkResult(pd.DataFrame(rows), predictions)


def fit_final_cnn_1d(
    signals: np.ndarray, labels: np.ndarray, strategy: str, *, architecture: str = CNN1D.architecture,
    inner_splits: int = 3, seed: int = 42,
    batch_size: int = 256, learning_rate: float = 1e-3, max_epochs: int = 20, patience: int = 4,
    device: torch.device | str = "cuda",
) -> tuple[_ECGClassifier, int]:
    """Régler les époques sur l’entraînement puis ajuster le modèle final."""
    device = torch.device(device)
    selection = _select_epochs(
        signals, labels, strategy, (architecture,), inner_splits=inner_splits, seed=seed, max_epochs=max_epochs,
        patience=patience, batch_size=batch_size, learning_rate=learning_rate, device=device,
    )
    epochs, _, _ = selection[architecture]
    training = _training_data(signals, labels, strategy, seed)
    model, _ = _fit(
        CNN_ARCHITECTURES[architecture], training, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
        seed=seed, device=device,
    )
    return model, epochs


def save_cnn_1d(model: _ECGClassifier, path: Path) -> None:
    """Enregistrer l’architecture et les poids dans un fichier PyTorch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        temporary = Path(temp) / path.name
        torch.save({"architecture": model.architecture, "state_dict": model.state_dict()}, temporary)
        temporary.replace(path)


def load_cnn_1d(path: Path, device: torch.device | str = "cpu") -> _ECGClassifier:
    """Recréer le réseau, charger ses poids et le placer sur le périphérique demandé."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in saved:
        model = CNN_ARCHITECTURES[saved["architecture"]]()
        model.load_state_dict(saved["state_dict"])
    else:
        # Le premier format ne contenait que les poids du CNN compact.
        model = CNN1D()
        model.load_state_dict(saved)
    return model.to(device).eval()
