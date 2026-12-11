"""Régler le nombre d’époques d’un CNN 1D sur le rappel de S et F."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from .cnn import CNN_ARCHITECTURES, _batches, _cnn_checkpoint_directory, _fit, _run_epoch, predict_cnn_1d
from .evaluation import BenchmarkResult, _load_checkpoint, _save_checkpoint, _training_data, macro_f1
from .selection import FALSE_ALERTS, MEAN_F2, MIN_RECALL, rare_class_scores


class _DeviceBatches:
    """Conserver les tenseurs sur le GPU et réutiliser l’échantillonnage du DataLoader."""

    def __init__(self, batches, device):
        self.dataset = batches.dataset
        self.sampler = batches.batch_sampler
        self.generator = batches.generator
        self.tensors = tuple(tensor.to(device) for tensor in self.dataset.tensors)
        self.device = device

    def __iter__(self):
        # Le DataLoader tire une graine de base avant de parcourir son échantillonneur.
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        for indices in self.sampler:
            indices = torch.as_tensor(indices, dtype=torch.int64, device=self.device)
            yield tuple(tensor.index_select(0, indices) for tensor in self.tensors)


@dataclass
class _InnerFold:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    batches: object
    validation: np.ndarray | torch.Tensor
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor | None


def _validation_predictions(model, validation, batch_size):
    if isinstance(validation, np.ndarray):
        return predict_cnn_1d(model, validation, batch_size=batch_size)
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch).argmax(dim=1) for batch in validation.split(batch_size)]).cpu().numpy()


def _choose_epochs(
    signals, labels, architecture, strategy, *, inner_splits, max_epochs, patience,
    batch_size, learning_rate, seed, device,
):
    """Comparer chaque époque sur les prédictions réunies des plis internes."""
    if max_epochs < 1 or patience < 1:
        raise ValueError("Le nombre maximal d’époques et la patience doivent être positifs.")
    use_cuda = device.type == "cuda"
    inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    states = []
    targets = []
    for index, (learn, valid) in enumerate(inner.split(signals, labels)):
        fold_seed = seed + index
        training = _training_data(signals[learn], labels[learn], strategy, fold_seed)
        torch.manual_seed(fold_seed)
        model = CNN_ARCHITECTURES[architecture]().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        batches = _batches(
            training.signals, batch_size, device, labels=training.labels,
            weights=training.weights, shuffle_seed=fold_seed,
        )
        validation = signals[valid]
        if use_cuda:
            batches = _DeviceBatches(batches, device)
            validation = torch.as_tensor(validation, dtype=torch.float32, device=device).unsqueeze(1)
        states.append(_InnerFold(
            model, optimizer, batches, validation, torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if use_cuda else None,
        ))
        targets.append(labels[valid])
    pooled_labels = np.concatenate(targets)

    best_key = (-np.inf, -np.inf, -np.inf)
    for epoch in range(1, max_epochs + 1):
        pooled_predictions = []
        for state in states:
            torch.set_rng_state(state.cpu_rng)
            if use_cuda:
                torch.cuda.set_rng_state(state.cuda_rng, device)
            _run_epoch(state.model, state.batches, device, optimizer=state.optimizer)
            pooled_predictions.append(_validation_predictions(state.model, state.validation, batch_size))
            state.cpu_rng = torch.get_rng_state()
            if use_cuda:
                state.cuda_rng = torch.cuda.get_rng_state(device)
        scores = rare_class_scores(pooled_labels, np.concatenate(pooled_predictions))
        key = (scores[MIN_RECALL], -scores[FALSE_ALERTS], scores[MEAN_F2])
        if key > best_key:
            best_key, best_epoch, best_scores = key, epoch, scores
        print(
            f"  Époque {epoch}/{max_epochs} · rappel minimal {scores[MIN_RECALL]:.4f}"
            f" · alertes pour 1 000 N {scores[FALSE_ALERTS]:.1f}",
            flush=True,
        )
        if epoch - best_epoch >= patience:
            break
    return best_epoch, best_scores


def run_cnn_recall_benchmark(
    signals, labels, *, architecture="Residual CNN 1D", strategy="uniform", outer_splits=5,
    inner_splits=3, seed=42, batch_size=256, learning_rate=1e-3, max_epochs=20,
    patience=4, device="cuda", checkpoint_dir=None,
):
    """Sélectionner les époques dans chaque apprentissage externe puis évaluer sur le pli réservé."""
    device = torch.device(device)
    settings = dict(
        inner_splits=inner_splits, max_epochs=max_epochs, patience=patience,
        batch_size=batch_size, learning_rate=learning_rate,
    )
    if checkpoint_dir is not None:
        fingerprint = (
            architecture, strategy, outer_splits, seed, settings, Path(__file__).read_bytes(),
            Path(__file__).with_name("selection.py").read_bytes(),
        )
        checkpoint_dir = _cnn_checkpoint_directory(checkpoint_dir, signals, labels, fingerprint, device)

    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    rows = []
    predictions = np.full(len(labels), -1, dtype=int)
    for fold, (learn, valid) in enumerate(outer.split(signals, labels), start=1):
        checkpoint = checkpoint_dir / f"{fold}.json" if checkpoint_dir is not None else None
        restored = _load_checkpoint(checkpoint, len(valid)) if checkpoint is not None else None
        if restored is not None:
            row, predicted = restored
        else:
            print(f"Pli externe {fold}/{outer_splits} · {architecture} · {strategy}", flush=True)
            fold_seed = seed + fold
            train_signals, train_labels = signals[learn], labels[learn]
            epochs, scores = _choose_epochs(
                train_signals, train_labels, architecture, strategy, seed=fold_seed, device=device, **settings,
            )
            print(f"  Réajustement sur le pli d’apprentissage · {epochs} époques", flush=True)
            training = _training_data(train_signals, train_labels, strategy, fold_seed)
            model, _ = _fit(
                CNN_ARCHITECTURES[architecture], training, epochs=epochs, batch_size=batch_size,
                learning_rate=learning_rate, seed=fold_seed, device=device,
            )
            predicted = predict_cnn_1d(model, signals[valid], batch_size=batch_size)
            del model, training
            row = {
                "Fold": fold, "Model": architecture, "Representation": "Samples", "Strategy": strategy,
                "Epochs": epochs, "Inner recall min S/F": float(scores[MIN_RECALL]),
                "Inner false alerts per 1000 N": float(scores[FALSE_ALERTS]),
                "Inner mean F2 S/F": float(scores[MEAN_F2]),
                "Outer F1 macro": macro_f1(labels[valid], predicted),
            }
            if checkpoint is not None:
                _save_checkpoint(checkpoint, row, predicted)
        predictions[valid] = predicted
        rows.append(row)

    return BenchmarkResult(pd.DataFrame(rows), {(architecture, "Samples", strategy): predictions})


def fit_final_cnn_recall(
    signals, labels, *, architecture="Residual CNN 1D", strategy="uniform", inner_splits=3, seed=42,
    batch_size=256, learning_rate=1e-3, max_epochs=20, patience=4, device="cuda",
):
    """Choisir les époques sur le train complet puis entraîner le CNN retenu."""
    device = torch.device(device)
    epochs, scores = _choose_epochs(
        signals, labels, architecture, strategy, inner_splits=inner_splits, max_epochs=max_epochs,
        patience=patience, batch_size=batch_size, learning_rate=learning_rate, seed=seed, device=device,
    )
    print(f"Réentraînement final du CNN · {epochs} époques", flush=True)
    training = _training_data(signals, labels, strategy, seed)
    model, _ = _fit(
        CNN_ARCHITECTURES[architecture], training, epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, seed=seed, device=device,
    )
    return model, epochs, scores
