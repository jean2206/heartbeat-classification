"""Comparer le ResNet-18 et le compact sur les mêmes plis MIT-BIH."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .cnn import _cnn_checkpoint_directory
from .cnn_2d import CWT_SETTINGS, to_scalograms
from .cnn_resnet18 import ECGResNet18
from .evaluation import _load_checkpoint, _save_checkpoint, keep_system_awake, macro_f1
from .f2_cnn import _TrainingState, _evaluate, _inputs, _train_epoch
from .f2_protocol import (
    BATCH_SIZE, CPU_THREADS, INNER_SPLITS, LEARNING_RATE, MAX_EPOCHS, OUTER_SPLITS, PATIENCE, SEED, f2_priority,
)
from .run_f2_experiment import load_training
from .selection import MEAN_F2, rare_class_scores


MODEL_NAME = "ResNet-18 ECG"
CRITERIA = ("F1 macro", "F2")
F1_EPOCHS = 20
F1_PATIENCE = 4
SCORES_FILE = "resnet18_comparison_folds.csv"


def _training_state(maps, labels, seed, device):
    torch.manual_seed(seed)
    model = ECGResNet18().to(device=device, memory_format=torch.channels_last)
    return _TrainingState(
        model, torch.optim.Adam(model.parameters(), lr=LEARNING_RATE),
        _inputs(maps, device), torch.as_tensor(labels, dtype=torch.int64, device=device),
        None, torch.Generator().manual_seed(seed), torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def _tune(maps, labels, seed, device, use_bfloat16):
    splitter = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed)
    splits = list(splitter.split(maps, labels))
    states = [_training_state(maps[learn], labels[learn], seed + i, device)
              for i, (learn, _) in enumerate(splits)]
    inputs = [_inputs(maps[valid], device) for _, valid in splits]
    inner_labels = [labels[valid] for _, valid in splits]
    targets = [torch.as_tensor(y, dtype=torch.int64, device=device) for y in inner_labels]
    return _tune_partitions(states, inputs, inner_labels, targets, device, use_bfloat16, _train_epoch)


def _tune_partitions(states, inputs, inner_labels, targets, device, use_bfloat16, train_epoch):
    """Appliquer les deux sélections d’époque aux mêmes trajectoires internes."""
    pooled_labels = np.concatenate(inner_labels)
    f1_best = np.full(INNER_SPLITS, -np.inf)
    f1_epochs = np.zeros(INNER_SPLITS, dtype=int)
    f1_active = np.ones(INNER_SPLITS, dtype=bool)
    f2_best, f2_epoch = (-np.inf, -np.inf, -np.inf), 0
    f2_active = True
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        prediction = []
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16, cache_enabled=False):
            for i, (state, validation, target) in enumerate(zip(states, inputs, targets, strict=True)):
                if f2_active or f1_active[i]:
                    train_epoch(state, BATCH_SIZE)
                    pred, _ = _evaluate(state.model, validation, target, BATCH_SIZE)
                    prediction.append(pred)
                    if f1_active[i]:
                        f1 = macro_f1(inner_labels[i], pred)
                        if f1 > f1_best[i]:
                            f1_best[i], f1_epochs[i] = f1, epoch
                        f1_active[i] = epoch < F1_EPOCHS and epoch - f1_epochs[i] < F1_PATIENCE
        if f2_active:
            scores = rare_class_scores(pooled_labels, np.concatenate(prediction))
            key = f2_priority(scores)
            if key > f2_best:
                f2_best, f2_epoch = key, epoch
            f2_active = epoch - f2_epoch < PATIENCE
            history.append({"Epoch": epoch, MEAN_F2: float(scores[MEAN_F2])})
            print(f"  Époque {epoch}/{MAX_EPOCHS} · F2 interne {scores[MEAN_F2]:.4f}", flush=True)
        if not (f2_active or f1_active.any()):
            break
    return (int(np.median(f1_epochs)), f2_epoch), history


def _compact_predictions(results, labels):
    paths = ("cnn_2d_benchmark_predictions.npz", "f2_cnn_2d_predictions.npz")
    predictions = {}
    for criterion, filename in zip(CRITERIA, paths, strict=True):
        with np.load(results / filename, allow_pickle=False) as archive:
            np.testing.assert_array_equal(labels, archive["labels"])
            configurations = list(map(tuple, archive["configurations"]))
            index = configurations.index(("CNN 2D", "CWT scalogram", "Original"))
            predictions[criterion] = archive["predictions"][index]
    return predictions


def _export(results, cache, labels, partitions, compact):
    rows = []
    for fold, (_, valid) in enumerate(partitions, 1):
        restored = [_load_checkpoint(cache / f"{criterion}-{fold}.json", len(valid)) for criterion in CRITERIA]
        if any(record is None for record in restored):
            continue
        for criterion, (record, predicted) in zip(CRITERIA, restored, strict=True):
            for model, predictions, details in (
                ("CNN 2D compact", compact[criterion][valid], {}),
                (MODEL_NAME, predicted, record),
            ):
                rows.append({
                    "Fold": fold, "Réglage": criterion, "Model": model,
                    "F1 macro": macro_f1(labels[valid], predictions),
                    **rare_class_scores(labels[valid], predictions), **details,
                })
    pd.DataFrame(rows).to_csv(results / SCORES_FILE, index=False)


def run(root, selected_fold=None):
    signals, labels = load_training(root)
    results = root / "results/cnn_2d"
    compact = _compact_predictions(results, labels)
    device = torch.device("cuda")
    use_bfloat16 = torch.cuda.is_bf16_supported()
    partitions = list(StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED).split(signals, labels))
    source_files = ("resnet18_study.py", "cnn_resnet18.py", "f2_cnn.py", "cnn_2d.py", "f2_protocol.py", "selection.py")
    settings = (CWT_SETTINGS, use_bfloat16, *(Path(__file__).with_name(name).read_bytes() for name in source_files))
    cache = _cnn_checkpoint_directory(results / ".resnet18_checkpoints", signals, labels, settings, device)

    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        maps = None
        for fold, (learn, valid) in enumerate(partitions, 1):
            if selected_fold is not None and fold != selected_fold:
                continue
            checkpoints = [cache / f"{criterion}-{fold}.json" for criterion in CRITERIA]
            if all(_load_checkpoint(path, len(valid)) is not None for path in checkpoints):
                continue
            if maps is None:
                maps = to_scalograms(signals, **CWT_SETTINGS)
            start = perf_counter()
            print(f"{MODEL_NAME} · pli {fold}/{OUTER_SPLITS} · {'bfloat16' if use_bfloat16 else 'float32'}", flush=True)
            epochs, history = _tune(maps[learn], labels[learn], SEED + fold, device, use_bfloat16)
            pd.DataFrame(history).to_csv(cache / f"reglage-{fold}.csv", index=False)
            for budget in dict.fromkeys(epochs):
                print(f"  Réajustement · {budget} époques", flush=True)
                state = _training_state(maps[learn], labels[learn], SEED + fold, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16, cache_enabled=False):
                    for _ in range(budget):
                        _train_epoch(state, BATCH_SIZE)
                    predicted, _ = _evaluate(
                        state.model, _inputs(maps[valid], device),
                        torch.as_tensor(labels[valid], dtype=torch.int64, device=device), BATCH_SIZE,
                    )
                del state
                for path, epoch in zip(checkpoints, epochs, strict=True):
                    if epoch == budget:
                        _save_checkpoint(path, {"Epochs": epoch, "Temps cumulé (s)": perf_counter() - start}, predicted)
            _export(results, cache, labels, partitions, compact)
        _export(results, cache, labels, partitions, compact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, OUTER_SPLITS + 1), help="Exécuter un seul pli externe.")
    run(Path(__file__).resolve().parents[1], parser.parse_args().fold)


if __name__ == "__main__":
    main()
