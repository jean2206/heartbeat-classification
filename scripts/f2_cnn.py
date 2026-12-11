"""Sélectionner les époques des CNN sur le F2 moyen des classes S et F."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn

from .cnn import ResidualCNN1D, _cnn_checkpoint_directory
from .cnn_2d import CNN2D, CWT_SETTINGS, to_scalograms
from .evaluation import BenchmarkResult, _load_checkpoint, _save_checkpoint, _training_data, macro_f1
from .f2_protocol import (
    BATCH_SIZE, CONFIGURATIONS, INNER_SPLITS, LEARNING_RATE, MAX_EPOCHS, OUTER_SPLITS, PATIENCE, SEED, f2_priority,
)
from .selection import MEAN_F2, rare_class_scores


MODEL_CLASSES = {"Residual CNN 1D": ResidualCNN1D, "CNN 2D": CNN2D}


@dataclass
class _TrainingState:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    inputs: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor | None
    generator: torch.Generator
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor | None


def _inputs(signals, device):
    return torch.as_tensor(np.ascontiguousarray(signals), dtype=torch.float32, device=device).unsqueeze(1)


def _start_training(signals, labels, config, *, seed, device, learning_rate):
    model_name, _, strategy = config
    training = _training_data(signals, labels, strategy, seed)
    torch.manual_seed(seed)
    model = MODEL_CLASSES[model_name]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    return _TrainingState(
        model, optimizer, _inputs(training.signals, device),
        torch.as_tensor(training.labels, dtype=torch.int64, device=device),
        None if training.weights is None else torch.as_tensor(training.weights, dtype=torch.float32, device=device),
        torch.Generator().manual_seed(seed), torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def _train_epoch(state, batch_size):
    device = state.inputs.device
    torch.set_rng_state(state.cpu_rng)
    if state.cuda_rng is not None:
        torch.cuda.set_rng_state(state.cuda_rng, device)
    order = torch.randperm(len(state.labels), generator=state.generator).to(device)
    loss_sum = torch.zeros((), device=device)
    state.model.train()
    for indices in order.split(batch_size):
        state.optimizer.zero_grad(set_to_none=True)
        logits = state.model(state.inputs.index_select(0, indices))
        target = state.labels.index_select(0, indices)
        if state.weights is None:
            loss = nn.functional.cross_entropy(logits, target)
        else:
            individual = nn.functional.cross_entropy(logits, target, reduction="none")
            loss = (individual * state.weights.index_select(0, indices)).mean()
        loss.backward()
        state.optimizer.step()
        loss_sum += loss.detach() * len(indices)
    state.cpu_rng = torch.get_rng_state()
    if state.cuda_rng is not None:
        state.cuda_rng = torch.cuda.get_rng_state(device)
    average = loss_sum.item() / len(state.labels)
    if not np.isfinite(average):
        raise RuntimeError("Perte d’apprentissage non finie.")
    return average


@torch.inference_mode()
def _evaluate(model, validation, targets, batch_size):
    model.eval()
    loss_sum = torch.zeros((), device=validation.device)
    predictions = []
    for start in range(0, len(targets), batch_size):
        stop = start + batch_size
        logits = model(validation[start:stop])
        loss_sum += nn.functional.cross_entropy(logits, targets[start:stop], reduction="sum")
        predictions.append(logits.argmax(dim=1))
    return torch.cat(predictions).cpu().numpy(), loss_sum.item() / len(targets)


def _select_epochs(
    signals, labels, config, *, seed, device, inner_splits, batch_size, learning_rate, max_epochs, patience,
):
    inner = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
    folds = []
    targets = []
    for i, (learn, valid) in enumerate(inner.split(signals, labels)):
        state = _start_training(
            signals[learn], labels[learn], config, seed=seed + i, device=device, learning_rate=learning_rate,
        )
        folds.append((state, _inputs(signals[valid], device), torch.as_tensor(labels[valid], dtype=torch.int64, device=device)))
        targets.append(labels[valid])
    pooled_labels = np.concatenate(targets)
    train_sizes = [len(state.labels) for state, _, _ in folds]
    valid_sizes = [len(y) for y in targets]
    best_key = (-np.inf, -np.inf, -np.inf)
    history = []
    for epoch in range(1, max_epochs + 1):
        predictions, train_losses, valid_losses = [], [], []
        for state, validation, target in folds:
            train_losses.append(_train_epoch(state, batch_size))
            prediction, loss = _evaluate(state.model, validation, target, batch_size)
            predictions.append(prediction)
            valid_losses.append(loss)
        scores = rare_class_scores(pooled_labels, np.concatenate(predictions))
        history.append({
            "Epoch": epoch, "Stage": "Validation interne",
            "Train loss": float(np.average(train_losses, weights=train_sizes)),
            "Validation loss": float(np.average(valid_losses, weights=valid_sizes)),
            **{name: float(value) for name, value in scores.items()},
        })
        key = f2_priority(scores)
        if key > best_key:
            best_epoch, best_key = epoch, key
        print(f"  Époque {epoch}/{max_epochs} · F2 {scores[MEAN_F2]:.4f}", flush=True)
        if epoch - best_epoch >= patience:
            break
    return best_epoch, history


def _refit(signals, labels, config, *, epochs, seed, device, learning_rate, batch_size):
    state = _start_training(signals, labels, config, seed=seed, device=device, learning_rate=learning_rate)
    history = [
        {"Epoch": epoch, "Stage": "Réajustement", "Train loss": _train_epoch(state, batch_size)}
        for epoch in range(1, epochs + 1)
    ]
    return state.model, history


def _prepare(signals, group):
    if group == "cnn_2d":
        print("Calcul de la CWT par battement", flush=True)
        return to_scalograms(signals, **CWT_SETTINGS)
    return signals


def run_f2_cnn(
    signals, labels, *, group, checkpoint_root=None, device="cuda", outer_splits=OUTER_SPLITS,
    inner_splits=INNER_SPLITS, seed=SEED, max_epochs=MAX_EPOCHS, patience=PATIENCE,
    batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, configurations=None,
):
    device = torch.device(device)
    configs = CONFIGURATIONS[group] if configurations is None else tuple(configurations)
    settings = dict(
        inner_splits=inner_splits, max_epochs=max_epochs, patience=patience,
        batch_size=batch_size, learning_rate=learning_rate,
    )
    if checkpoint_root is not None:
        folder = Path(__file__).parent
        fingerprint = (
            group, configs, outer_splits, seed, settings, CWT_SETTINGS,
            *(folder.joinpath(name).read_bytes() for name in ("f2_cnn.py", "cnn_2d.py", "selection.py", "f2_protocol.py")),
        )
        checkpoint_root = _cnn_checkpoint_directory(checkpoint_root, signals, labels, fingerprint, device)

    inputs = None
    outer = StratifiedKFold(outer_splits, shuffle=True, random_state=seed)
    partitions = list(outer.split(signals, labels))
    rows, tuning = [], []
    predictions = {config: np.full(len(labels), -1, dtype=int) for config in configs}
    for index, config in enumerate(configs):
        model, representation, strategy = config
        for fold, (learn, valid) in enumerate(partitions, 1):
            cache = checkpoint_root / f"{index}-{fold}.json" if checkpoint_root is not None else None
            restored = _load_checkpoint(cache, len(valid)) if cache is not None else None
            if restored is None:
                if inputs is None:
                    inputs = _prepare(signals, group)
                print(f"{model} · {strategy} · pli {fold}/{outer_splits}", flush=True)
                train_signals, train_labels = inputs[learn], labels[learn]
                epochs, history = _select_epochs(
                    train_signals, train_labels, config, seed=seed + fold, device=device, **settings,
                )
                print(f"  Réajustement externe · {epochs} époques", flush=True)
                fitted, refit_history = _refit(
                    train_signals, train_labels, config, epochs=epochs, seed=seed + fold,
                    device=device, learning_rate=learning_rate, batch_size=batch_size,
                )
                predicted, _ = _evaluate(
                    fitted, _inputs(inputs[valid], device),
                    torch.as_tensor(labels[valid], dtype=torch.int64, device=device), batch_size,
                )
                del fitted, train_signals
                row = {
                    "Model": model, "Representation": representation, "Strategy": strategy, "Fold": fold,
                    "Epochs": epochs, "Inner mean F2 S/F": history[epochs - 1][MEAN_F2],
                    "Outer F1 macro": macro_f1(labels[valid], predicted),
                    "History": history + refit_history,
                }
                if cache is not None:
                    _save_checkpoint(cache, row, predicted)
            else:
                row, predicted = restored
            row = row.copy()
            for entry in row.pop("History"):
                tuning.append({"Model":model, "Representation":representation, "Strategy":strategy, "Fold":fold, **entry})
            rows.append(row)
            predictions[config][valid] = predicted
    return BenchmarkResult(pd.DataFrame(rows), predictions), pd.DataFrame(tuning)


def fit_final_f2_cnn(signals, labels, config, *, group, device="cuda"):
    device = torch.device(device)
    inputs = _prepare(signals, group)
    epochs, history = _select_epochs(
        inputs, labels, config, seed=SEED, device=device, inner_splits=INNER_SPLITS,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
    )
    model, refit = _refit(
        inputs, labels, config, epochs=epochs, seed=SEED, device=device,
        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
    )
    return model, epochs, history + refit
