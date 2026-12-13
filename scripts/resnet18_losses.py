"""Rejouer les réglages internes du ResNet-18 et enregistrer leurs pertes."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from . import resnet18_augmented_study as augmented
from . import resnet18_study as original
from .cnn import _cnn_checkpoint_directory
from .cnn_1d_artifacts import _save_record
from .cnn_2d import CWT_SETTINGS, to_scalograms
from .evaluation import keep_system_awake
from .f2_protocol import CPU_THREADS, OUTER_SPLITS, SEED
from .run_f2_experiment import load_training
from .selection import MEAN_F2


LOSSES = "resnet18_validation_losses.csv"
STRATEGIES = {"Original": original, "uniform": augmented}


def _record_partition_losses(states, inputs, inner_labels, targets, device, use_bfloat16, train_epoch, *, tuner):
    train_losses, valid_losses = [], []
    evaluate = original._evaluate

    def train_and_record(state, batch_size):
        loss = train_epoch(state, batch_size)
        train_losses.append(loss)
        return loss

    def evaluate_and_record(*args):
        predictions, loss = evaluate(*args)
        valid_losses.append(loss)
        return predictions, loss

    with patch.object(original, "_evaluate", new=evaluate_and_record):
        epochs, history = tuner(
            states, inputs, inner_labels, targets, device, use_bfloat16, train_and_record,
        )

    count = len(history) * len(states)
    train_sizes = [len(state.batches.dataset) if hasattr(state, "batches") else len(state.labels) for state in states]
    train = np.average(np.asarray(train_losses[:count]).reshape(len(history), len(states)), axis=1, weights=train_sizes)
    valid = np.average(np.asarray(valid_losses[:count]).reshape(len(history), len(states)),
                       axis=1, weights=[len(target) for target in targets])
    for row, train_loss, valid_loss in zip(history, train.tolist(), valid.tolist(), strict=True):
        row.update({"Train loss": train_loss, "Validation loss": valid_loss})
    return epochs, history


def _replay_fold(module, signals, maps, labels, learn, seed, device, use_bfloat16):
    # Les fonctions de réglage restent identiques à celles du benchmark archivé.
    tuner = original._tune_partitions

    def record(*args):
        return _record_partition_losses(*args, tuner=tuner)

    with patch.object(module, "_tune_partitions", new=record):
        if module is original:
            return original._tune(maps[learn], labels[learn], seed, device, use_bfloat16)
        return augmented._tune(signals, maps, labels, learn, seed, device, use_bfloat16)


def run(root):
    directory = root / "results/cnn_2d"
    baseline = pd.read_csv(directory / "resnet18_validation_tuning.csv")
    folds = pd.read_csv(directory / "resnet18_validation_folds.csv")
    folds = folds.loc[folds["Model"].eq(original.MODEL_NAME)]
    device = torch.device("cuda")
    use_bfloat16 = torch.cuda.is_bf16_supported()
    signals, labels = load_training(root)
    splits = list(StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED).split(signals, labels))
    source_files = (
        "resnet18_losses.py", "resnet18_study.py", "resnet18_augmented_study.py", "cnn_resnet18.py",
        "f2_cnn.py", "cnn_2d.py", "f2_protocol.py", "selection.py",
    )
    settings = (CWT_SETTINGS, use_bfloat16, *(Path(__file__).with_name(name).read_bytes() for name in source_files))
    cache = _cnn_checkpoint_directory(directory / ".resnet18_loss_checkpoints", signals, labels, settings, device)
    print(f"Rejeu des réglages internes · {torch.cuda.get_device_name(device)} · sauvegardes {cache.name}", flush=True)

    histories = []
    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        maps = None
        for strategy, module in STRATEGIES.items():
            for fold, (learn, _) in enumerate(splits, 1):
                path = cache / f"{strategy}-{fold}.json"
                if path.is_file():
                    record = json.loads(path.read_bytes())
                else:
                    if maps is None:
                        maps = to_scalograms(signals, **CWT_SETTINGS)
                    print(f"{strategy} · pli {fold}/{OUTER_SPLITS}", flush=True)
                    epochs, history = _replay_fold(module, signals, maps, labels, learn, SEED + fold, device, use_bfloat16)
                    record = {"epochs": epochs, "history": history}
                    _save_record(path, record)

                trace = pd.DataFrame(record["history"])
                expected = baseline.loc[baseline["Strategy"].eq(strategy) & baseline["Fold"].eq(fold)]
                choices = folds.loc[folds["Strategy"].eq(strategy) & folds["Fold"].eq(fold)].set_index("Réglage")
                same = (
                    np.array_equal(trace["Epoch"], expected["Epoch"])
                    and np.allclose(trace[MEAN_F2], expected[MEAN_F2], rtol=0, atol=1e-12)
                    and list(record["epochs"]) == choices.loc[list(original.CRITERIA), "Epochs"].astype(int).tolist()
                )
                histories.append(trace.assign(**{
                    "Stage": "Validation interne", "Strategy": strategy, "Fold": fold,
                    "Selected": trace["Epoch"].eq(record["epochs"][1]), "Matches archive": same,
                }))
                print(f"{strategy} · pli {fold}/{OUTER_SPLITS} sauvegardé · F2 et époques identiques : {same}", flush=True)

    path = directory / LOSSES
    partial = path.with_suffix(".tmp")
    pd.concat(histories, ignore_index=True).to_csv(partial, index=False)
    partial.replace(path)
    print(f"Pertes archivées dans {path.relative_to(root)}", flush=True)


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1])
