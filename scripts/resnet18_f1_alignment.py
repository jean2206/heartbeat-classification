"""Compléter le benchmark du ResNet-18 au F1 macro avec les mêmes stratégies qu’en 1D."""

import json
from pathlib import Path
from time import perf_counter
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
from .evaluation import _training_data, keep_system_awake, macro_f1
from .f2_protocol import BATCH_SIZE, CPU_THREADS, INNER_SPLITS, OUTER_SPLITS, SEED
from .resnet18_final import CRITERION, REFERENCES, _refit
from .run_f2_experiment import load_training


WEIGHTED_VALIDATION = "resnet18_weighted_validation.npz"
F1_CURVES = "resnet18_f1_learning_curves.csv"
F1_MODELS = "resnet18_f1_additional_models.csv"
STRATEGIES = ("Original", "Weighted", "uniform")
ADDITIONAL_MODELS = {
    "Weighted": "models/f1_macro/cnn_2d/resnet18_cwt_weighted.pt",
    "uniform": "models/f1_macro/cnn_2d/resnet18_cwt_augmented_uniform.pt",
}


def _start(signals, maps, labels, indices, strategy, seed, device):
    if strategy == "uniform":
        return augmented._augmented_state(signals, maps, labels, indices, seed, device)
    state = original._training_state(maps[indices], labels[indices], seed, device)
    if strategy == "Weighted":
        weights = _training_data(maps[indices], labels[indices], strategy, seed).weights
        state.weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    return state


def _training_metrics(state, strategy):
    if strategy == "uniform":
        run_epoch = augmented._run_epoch
        metrics = {}

        def capture(*args, **kwargs):
            metrics.update(run_epoch(*args, **kwargs))
            return metrics

        with patch.object(augmented, "_run_epoch", new=capture):
            augmented._train_epoch_streamed(state, BATCH_SIZE)
        return metrics["loss"], metrics["f1_macro"]

    generator = torch.Generator().set_state(state.generator.get_state())
    order = torch.randperm(len(state.labels), generator=generator).to(state.inputs.device)
    predictions = []

    def record(_, inputs, logits):
        predictions.append(logits.detach().argmax(dim=1))

    with state.model.register_forward_hook(record):
        loss = original._train_epoch(state, BATCH_SIZE)
    score = macro_f1(state.labels[order].cpu().numpy(), torch.cat(predictions).cpu().numpy())
    return loss, score


def _tune_fold(signals, maps, labels, learn, valid, *, strategy, seed, device, use_bfloat16, record):
    state = _start(signals, maps, labels, learn, strategy, seed, device)
    inputs = original._inputs(maps[valid], device)
    targets = torch.as_tensor(labels[valid], dtype=torch.int64, device=device)
    best_score, selected = -np.inf, 0
    history = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16, cache_enabled=False):
        for epoch in range(1, original.F1_EPOCHS + 1):
            if record:
                loss, train_f1 = _training_metrics(state, strategy)
            else:
                original._train_epoch(state, BATCH_SIZE)
            predicted, valid_loss = original._evaluate(state.model, inputs, targets, BATCH_SIZE)
            score = macro_f1(labels[valid], predicted)
            if record:
                history.append({"Epoch": epoch, "Train loss": loss, "Validation loss": valid_loss,
                                "Train F1": train_f1, "Validation F1": score})
            if score > best_score:
                best_score, selected = score, epoch
            if epoch - selected >= original.F1_PATIENCE:
                break
    return {"Epochs": selected, "Best F1": best_score, "History": history}


def _tune(signals, maps, labels, indices, strategy, seed, device, use_bfloat16, cache, *, trace_first=False):
    inner = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed)
    records = []
    for i, (learn, valid) in enumerate(inner.split(indices, labels[indices])):
        path = cache / f"{strategy}-{seed}-inner-{i}.json"
        if path.is_file():
            result = json.loads(path.read_bytes())
        else:
            result = _tune_fold(signals, maps, labels, indices[learn], indices[valid], strategy=strategy,
                                seed=seed + i, device=device, use_bfloat16=use_bfloat16, record=trace_first and i == 0)
            _save_record(path, result)
        records.append(result)
        print(f"{strategy} · graine externe {seed} · pli interne {i + 1}/{INNER_SPLITS} · "
              f"{result['Epochs']} époques · F1 {result['Best F1']:.4f}", flush=True)
    return records


def _weighted_validation(signals, maps, labels, splits, device, use_bfloat16, cache, directory):
    fold_ids = np.zeros(len(labels), dtype=np.int8)
    predictions = np.empty(len(labels), dtype=np.int8)
    epochs, times = [], []
    for fold, (learn, valid) in enumerate(splits, 1):
        output = cache / f"weighted-outer-{fold}.json"
        seed = SEED + fold
        if output.is_file():
            result = json.loads(output.read_bytes())
        else:
            started = perf_counter()
            inner = _tune(signals, maps, labels, learn, "Weighted", seed, device, use_bfloat16,
                          cache, trace_first=fold == 1)
            budget = int(np.median([row["Epochs"] for row in inner]))
            state = _start(signals, maps, labels, learn, "Weighted", seed, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16, cache_enabled=False):
                for _ in range(budget):
                    original._train_epoch(state, BATCH_SIZE)
                predicted, _ = original._evaluate(
                    state.model, original._inputs(maps[valid], device),
                    torch.as_tensor(labels[valid], dtype=torch.int64, device=device), BATCH_SIZE,
                )
            result = {"Epochs": budget, "Predictions": predicted.tolist(), "Seconds": perf_counter() - started}
            _save_record(output, result)
        predictions[valid] = result["Predictions"]
        fold_ids[valid] = fold
        epochs.append(result["Epochs"])
        times.append(result["Seconds"])
        print(f"Pondération · pli externe {fold}/{OUTER_SPLITS} · F1 {macro_f1(labels[valid], predictions[valid]):.4f}",
              flush=True)
    path = directory / WEIGHTED_VALIDATION
    partial = path.with_suffix(".tmp.npz")
    np.savez_compressed(partial, labels=labels, predictions=predictions, folds=fold_ids, epochs=epochs, seconds=times)
    partial.replace(path)


def _write_curves(signals, maps, labels, learn, device, use_bfloat16, cache, directory):
    seed = SEED + 1
    inner = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed)
    train, validation = next(inner.split(learn, labels[learn]))
    frames = []
    for strategy in STRATEGIES:
        path = cache / f"{strategy}-{seed}-inner-0.json"
        if path.is_file():
            result = json.loads(path.read_bytes())
        else:
            result = _tune_fold(signals, maps, labels, learn[train], learn[validation], strategy=strategy,
                                seed=seed, device=device, use_bfloat16=use_bfloat16, record=True)
            _save_record(path, result)
        frame = pd.DataFrame(result["History"])
        frames.append(frame.assign(Strategy=strategy, Fold=1, **{"Inner fold": 1,
                            "Selected": frame["Epoch"].eq(result["Epochs"])}))
        print(f"Courbes du premier pli interne · {strategy} · {len(frame)} époques", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(directory / F1_CURVES, index=False)


def _save_additional_models(root, signals, maps, labels, device, use_bfloat16, cache, directory):
    indices = np.arange(len(labels))
    f2_reference = torch.load(root / REFERENCES["F2"][1], map_location="cpu", weights_only=True)
    tuning_path = directory / ".resnet18_final_checkpoints" / f2_reference["signature"] / "uniform.json"
    augmented_tuning = json.loads(tuning_path.read_bytes())
    if augmented_tuning["epochs"][1] != f2_reference["reference"]["Epochs"]:
        raise ValueError("Le réglage archivé ne correspond pas au modèle augmenté sauvegardé.")
    del f2_reference
    artifacts = []
    for strategy, filename in ADDITIONAL_MODELS.items():
        if strategy == "Weighted":
            inner = _tune(signals, maps, labels, indices, strategy, SEED, device, use_bfloat16, cache)
            inner_epochs = [row["Epochs"] for row in inner]
            epochs = int(np.median(inner_epochs))
            internal_f1 = float(np.mean([row["Best F1"] for row in inner]))
        else:
            epochs = augmented_tuning["epochs"][0]
            inner_epochs = internal_f1 = None
        row = {"Model": original.MODEL_NAME, "Representation": "CWT scalogram", "Strategy": strategy,
               CRITERION: "F1 macro", "Epochs": epochs, "Inner best epochs": inner_epochs,
               "Tuning F1 macro": internal_f1, "Model file": filename}
        artifact = root / filename
        if artifact.is_file():
            saved = torch.load(artifact, map_location="cpu", weights_only=True)
            if saved["reference"] != row or saved["signature"] != cache.name:
                raise ValueError(f"Le modèle {filename} ne correspond pas au réglage courant.")
        else:
            state = _start(signals, maps, labels, indices, strategy, SEED, device)
            train_epoch = augmented._train_epoch_streamed if strategy == "uniform" else original._train_epoch
            print(f"Réajustement sur tout l’apprentissage · {strategy} · {epochs} époques", flush=True)
            _refit(artifact, cache.name, row, epochs, state, train_epoch, device, use_bfloat16)
            del state
        artifacts.append(row)
    pd.DataFrame(artifacts).to_csv(directory / F1_MODELS, index=False)


def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / "results/cnn_2d"
    signals, labels = load_training(root)
    device = torch.device("cuda")
    use_bfloat16 = torch.cuda.is_bf16_supported()
    splits = list(StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED).split(signals, labels))
    files = (Path(__file__), Path(original.__file__), Path(augmented.__file__))
    settings = (CWT_SETTINGS, use_bfloat16, *(path.read_bytes() for path in files))
    cache = _cnn_checkpoint_directory(directory / ".resnet18_f1_alignment_checkpoints", signals, labels, settings, device)
    print(f"ResNet-18 · {torch.cuda.get_device_name(device)} · sauvegardes {cache.name}", flush=True)
    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        maps = to_scalograms(signals, **CWT_SETTINGS)
        _weighted_validation(signals, maps, labels, splits, device, use_bfloat16, cache, directory)
        _write_curves(signals, maps, labels, splits[0][0], device, use_bfloat16, cache, directory)
        _save_additional_models(root, signals, maps, labels, device, use_bfloat16, cache, directory)
    print("Archives F1(all) complètes.", flush=True)


if __name__ == "__main__":
    main()
