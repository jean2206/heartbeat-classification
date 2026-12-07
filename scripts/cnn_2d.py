"""Scalogrammes ECG, CNN 2D et évaluation sur les partitions du notebook 04."""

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

from .cnn import _cnn_checkpoint_directory, _fit, predict_cnn_1d
from .evaluation import BenchmarkResult, TrainingData, _load_checkpoint, _save_checkpoint, macro_f1
from .preprocessing import CLASS_CODES, SAMPLING_RATE_HZ

MODEL_NAME = "CNN 2D"
REPRESENTATION = "CWT scalogram"
CWT_SETTINGS = {
    "wavelet": "mexh",
    "frequencies_hz": tuple(np.geomspace(3, 15, 16).tolist()),
    "sampling_rate_hz": SAMPLING_RATE_HZ,
}


def to_scalograms(
    signals: np.ndarray, *, wavelet: str, frequencies_hz: tuple[float, ...],
    sampling_rate_hz: float, chunk_size: int = 512,
) -> np.ndarray:
    """Calculer log(1 + |CWT|²) par battement, avec les axes fréquence et temps."""
    signals = np.ascontiguousarray(signals, dtype=np.float32)
    if signals.ndim != 2 or chunk_size < 1:
        raise ValueError("Expected a beat-by-time array and a positive chunk size.")
    frequencies = np.asarray(frequencies_hz, dtype=float)
    scales = pywt.frequency2scale(wavelet, frequencies / sampling_rate_hz, precision=12)
    maps = np.empty((len(signals), len(scales), signals.shape[1]), dtype=np.float32)

    # La CWT traite chaque ligne indépendamment. Les lots bornent la mémoire temporaire.
    for start in range(0, len(signals), chunk_size):
        stop = min(start + chunk_size, len(signals))
        coefficients, _ = pywt.cwt(
            signals[start:stop], scales, wavelet, sampling_period=1 / sampling_rate_hz,
            method="fft", axis=-1, precision=12,
        )
        power = np.abs(coefficients)
        np.square(power, out=power)
        np.log1p(power, out=power)
        maps[start:stop] = np.moveaxis(power, 0, 1)
    return maps


class CNN2D(nn.Module):
    """Apprendre des motifs locaux et conserver deux bandes de fréquence en sortie."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.embedding = nn.Sequential(nn.AdaptiveAvgPool2d((2, 1)), nn.Flatten(start_dim=1))
        self.classifier = nn.Sequential(nn.Dropout(0.20), nn.Linear(64, len(CLASS_CODES)))

    def encode(self, maps: torch.Tensor) -> torch.Tensor:
        """Retourner les 64 variables apprises avant la classification."""
        return self.embedding(self.features(maps))

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        """Produire cinq logits pour chaque battement."""
        return self.classifier(self.encode(maps))


def _select_epochs(maps, labels, *, inner_splits, max_epochs, patience, batch_size, learning_rate, seed, device):
    """Retenir la médiane des meilleures époques des plis internes."""
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    best_epochs = []
    histories = []
    elapsed = 0.0
    for index, (learn, valid) in enumerate(inner.split(maps, labels)):
        training = TrainingData(maps[learn], labels[learn])
        validation = maps[valid], labels[valid]
        start = perf_counter()
        model, history = _fit(
            CNN2D, training, epochs=max_epochs, patience=patience, batch_size=batch_size,
            learning_rate=learning_rate, seed=seed + index, device=device, validation=validation,
        )
        elapsed += perf_counter() - start
        del model, training, validation
        histories.append(history)
        best_epoch = 1 + int(np.argmax(history["val_f1_macro"]))
        best_epochs.append(best_epoch)
        print(f"  Inner fold {index + 1}/{inner_splits} | Best epoch: {best_epoch}", flush=True)
    return int(np.median(best_epochs)), histories, elapsed


def predict_cnn_2d(model: CNN2D, maps: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
    """Prédire les classes à partir des matrices temps-fréquence."""
    # La boucle partagée ajoute le canal avant d'envoyer les lots au modèle.
    return predict_cnn_1d(model, maps, batch_size=batch_size)


def run_cnn_2d_benchmark(
    maps: np.ndarray, labels: np.ndarray, *, outer_splits: int = 5, inner_splits: int = 3,
    seed: int = 42, batch_size: int = 256, learning_rate: float = 1e-3, max_epochs: int = 20,
    patience: int = 4, device: torch.device | str = "cuda", checkpoint_dir: Path | None = None, on_progress=None,
) -> BenchmarkResult:
    """Évaluer le CNN 2D sur les données d’origine avec les plis du CNN 1D."""
    device = torch.device(device)
    fit_settings = {
        "inner_splits": inner_splits, "batch_size": batch_size, "learning_rate": learning_rate,
        "max_epochs": max_epochs, "patience": patience,
    }
    if checkpoint_dir is not None:
        settings = (outer_splits, seed, fit_settings, pywt.__version__, Path(__file__).read_bytes())
        checkpoint_dir = _cnn_checkpoint_directory(checkpoint_dir, maps, labels, settings, device)
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    rows = []
    predictions = np.full(len(labels), -1, dtype=int)
    for fold, (learn, valid) in enumerate(outer.split(maps, labels), start=1):
        path = checkpoint_dir / f"{fold}.json" if checkpoint_dir is not None else None
        restored = _load_checkpoint(path, len(valid)) if path is not None else None
        if restored is not None:
            row, predicted = restored
            print(f"Outer fold {fold}/{outer_splits} | Restored", flush=True)
        else:
            print(f"Outer fold {fold}/{outer_splits} | {MODEL_NAME}", flush=True)
            fold_seed = seed + fold
            training = TrainingData(maps[learn], labels[learn])
            epochs, histories, inner_seconds = _select_epochs(
                training.signals, training.labels, seed=fold_seed, device=device, **fit_settings,
            )
            start = perf_counter()
            model, _ = _fit(
                CNN2D, training, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
                seed=fold_seed, device=device,
            )
            fit_seconds = perf_counter() - start
            predicted = predict_cnn_2d(model, maps[valid], batch_size=batch_size)
            del model, training
            row = {
                "Fold": fold, "Model": MODEL_NAME, "Representation": REPRESENTATION, "Strategy": "Original",
                "Epochs": epochs, "Outer F1 macro": macro_f1(labels[valid], predicted),
                "Outer accuracy": accuracy_score(labels[valid], predicted),
                "Fit (s)": fit_seconds, "Training (s)": inner_seconds + fit_seconds, "Inner histories": histories,
                "Best internal epochs": [1 + int(np.argmax(h["val_f1_macro"])) for h in histories],
            }
            if path is not None:
                _save_checkpoint(path, row, predicted)
            print(f"  Macro F1: {row['Outer F1 macro']:.4f}", flush=True)
        rows.append(row)
        predictions[valid] = predicted
        if on_progress is not None:
            on_progress(len(rows))
    return BenchmarkResult(pd.DataFrame(rows), {(MODEL_NAME, REPRESENTATION, "Original"): predictions})


def fit_final_cnn_2d(
    maps: np.ndarray, labels: np.ndarray, *, inner_splits: int = 3, seed: int = 42,
    batch_size: int = 256, learning_rate: float = 1e-3, max_epochs: int = 20, patience: int = 4,
    device: torch.device | str = "cuda",
) -> tuple[CNN2D, int]:
    """Régler les époques sur le train complet puis entraîner le modèle final."""
    device = torch.device(device)
    epochs, _, _ = _select_epochs(
        maps, labels, inner_splits=inner_splits, seed=seed, max_epochs=max_epochs, patience=patience,
        batch_size=batch_size, learning_rate=learning_rate, device=device,
    )
    model, _ = _fit(
        CNN2D, TrainingData(maps, labels), epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed, device=device,
    )
    return model, epochs


def save_cnn_2d(model: CNN2D, path: Path, transform_settings: dict) -> None:
    """Sauvegarder les poids et la transformation requise pour relire le modèle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        temporary = Path(temp) / path.name
        torch.save({"state_dict": model.state_dict(), "cwt": transform_settings}, temporary)
        temporary.replace(path)


def load_cnn_2d(path: Path, device: torch.device | str = "cpu") -> tuple[CNN2D, dict]:
    """Restaurer le réseau en mode évaluation et ses paramètres de CWT."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = CNN2D()
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved["cwt"]
