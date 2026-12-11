"""Vérifier le réglage du ResNet-18 avec augmentation dans les plis d’apprentissage."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .cnn import _batches, _cnn_checkpoint_directory, _run_epoch
from .cnn_1d_artifacts import _save_record
from .cnn_2d import CWT_SETTINGS, to_scalograms
from .cnn_resnet18 import ECGResNet18
from .evaluation import _load_checkpoint, _save_checkpoint, _training_data, keep_system_awake
from .f2_cnn import _evaluate, _inputs
from .f2_protocol import BATCH_SIZE, CPU_THREADS, INNER_SPLITS, LEARNING_RATE, OUTER_SPLITS, SEED
from .resnet18_study import CRITERIA, _tune_partitions
from .run_f2_experiment import load_training


STRATEGY = "uniform"


@dataclass
class _AugmentedState:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    batches: torch.utils.data.DataLoader
    device: torch.device
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor


def _augmented_state(signals, maps, labels, learn, seed, device):
    training = _training_data(signals[learn], labels[learn], STRATEGY, seed)
    original_size = len(learn)
    training_maps = np.empty((len(training.labels), *maps.shape[1:]), dtype=maps.dtype)
    training_maps[:original_size] = maps[learn]
    for start in range(original_size, len(training.labels), 8192):
        stop = min(start + 8192, len(training.labels))
        training_maps[start:stop] = to_scalograms(training.signals[start:stop], **CWT_SETTINGS)

    torch.manual_seed(seed)
    model = ECGResNet18().to(device=device, memory_format=torch.channels_last)
    return _AugmentedState(
        model, torch.optim.Adam(model.parameters(), lr=LEARNING_RATE),
        _batches(training_maps, BATCH_SIZE, device, labels=training.labels, shuffle_seed=seed),
        device, torch.get_rng_state(), torch.cuda.get_rng_state(device),
    )


def _train_epoch_streamed(state, batch_size):
    """Garder les cartes augmentées en RAM et transférer un lot à la fois."""
    torch.set_rng_state(state.cpu_rng)
    torch.cuda.set_rng_state(state.cuda_rng, state.device)
    metrics = _run_epoch(state.model, state.batches, state.device, optimizer=state.optimizer)
    state.cpu_rng = torch.get_rng_state()
    state.cuda_rng = torch.cuda.get_rng_state(state.device)
    return metrics["loss"]


def _tune(signals, maps, labels, outer_learn, seed, device, use_bfloat16):
    inner = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed)
    splits = [(outer_learn[learn], outer_learn[valid]) for learn, valid in inner.split(outer_learn, labels[outer_learn])]
    states = [
        _augmented_state(signals, maps, labels, learn, seed + fold, device)
        for fold, (learn, _) in enumerate(splits)
    ]
    inputs = [_inputs(maps[valid], device) for _, valid in splits]
    inner_labels = [labels[valid] for _, valid in splits]
    targets = [torch.as_tensor(y, dtype=torch.int64, device=device) for y in inner_labels]
    return _tune_partitions(states, inputs, inner_labels, targets, device, use_bfloat16, _train_epoch_streamed)


def run(root, selected_fold=None):
    signals, labels = load_training(root)
    device = torch.device("cuda")
    use_bfloat16 = torch.cuda.is_bf16_supported()
    partitions = list(StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED).split(signals, labels))
    sources = (
        "resnet18_augmented_study.py", "resnet18_study.py", "cnn_resnet18.py",
        "f2_cnn.py", "cnn_2d.py", "f2_protocol.py", "selection.py",
    )
    settings = (
        STRATEGY, CWT_SETTINGS, use_bfloat16,
        *(Path(__file__).with_name(name).read_bytes() for name in sources),
    )
    results = root / "results/cnn_2d"
    cache = _cnn_checkpoint_directory(results / ".resnet18_augmented_checkpoints", signals, labels, settings, device)
    print(f"Augmentation · sauvegardes dans {cache.name}", flush=True)

    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        maps = None
        for fold, (learn, valid) in enumerate(partitions, 1):
            if selected_fold is not None and fold != selected_fold:
                continue
            checkpoints = [cache / f"{criterion}-{fold}.json" for criterion in CRITERIA]
            remaining = [_load_checkpoint(path, len(valid)) is None for path in checkpoints]
            if not any(remaining):
                continue
            if maps is None:
                maps = to_scalograms(signals, **CWT_SETTINGS)
            print(f"ResNet-18 ECG · augmentation · pli {fold}/{OUTER_SPLITS}", flush=True)
            start = perf_counter()
            tuning_file = cache / f"reglage-{fold}.json"
            fold_seed = SEED + fold
            if tuning_file.is_file():
                tuning = json.loads(tuning_file.read_text(encoding="utf-8"))
            else:
                epochs, history = _tune(signals, maps, labels, learn, fold_seed, device, use_bfloat16)
                tuning = {"epochs": epochs, "history": history}
                _save_record(tuning_file, tuning)
            pd.DataFrame(tuning["history"]).to_csv(cache / f"reglage-{fold}.csv", index=False)
            budgets = dict(zip(checkpoints, tuning["epochs"], strict=True))
            state = _augmented_state(signals, maps, labels, learn, fold_seed, device)
            valid_maps = _inputs(maps[valid], device)
            targets = torch.as_tensor(labels[valid], dtype=torch.int64, device=device)
            print(f"  Réajustement · époques retenues {tuning['epochs']}", flush=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16, cache_enabled=False):
                for epoch in range(1, max(budgets.values()) + 1):
                    _train_epoch_streamed(state, BATCH_SIZE)
                    for path, budget in budgets.items():
                        if budget == epoch:
                            predicted, _ = _evaluate(state.model, valid_maps, targets, BATCH_SIZE)
                            _save_checkpoint(path, {"Epochs": epoch, "Temps cumulé (s)": perf_counter() - start}, predicted)
            del state, valid_maps, targets
            print(f"  Pli augmenté {fold}/{OUTER_SPLITS} terminé", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, OUTER_SPLITS + 1), help="Exécuter un seul pli externe.")
    run(Path(__file__).resolve().parents[1], parser.parse_args().fold)


if __name__ == "__main__":
    main()
