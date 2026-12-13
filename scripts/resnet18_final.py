"""Réajuster les deux références ResNet-18 et archiver leurs prédictions de test."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import resnet18_augmented_study as augmented
from . import resnet18_study as original
from .cnn import _cnn_checkpoint_directory
from .cnn_1d_artifacts import _save_record
from .cnn_1d_test_comparison import PREDICTIONS_NAME as BASE_ARCHIVE, load_test_predictions, save_test_predictions
from .cnn_2d import CWT_SETTINGS, predict_cnn_2d, to_scalograms
from .cnn_resnet18 import ECGResNet18
from .evaluation import keep_system_awake
from .f2_protocol import BATCH_SIZE, CPU_THREADS, SEED
from .preprocessing import CLASS_CODES, LABEL_COLUMN, SAMPLE_COLUMNS, load_heartbeat_csv
from .run_f2_experiment import load_training
from .selection import MEAN_F2


MODEL_SELECTION = "resnet18_model_selection.csv"
PREDICTIONS_NAME = "resnet18_vs_1d_classical_test_predictions.npz"
CRITERION = "Critère de sélection"
REFERENCES = {
    "F1 macro": ("Original", "models/f1_macro/cnn_2d/resnet18_cwt_original.pt"),
    "F2": ("uniform", "models/f2_s_f/resnet18_cwt_augmented_uniform.pt"),
}


def load_resnet18(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["architecture"] != original.MODEL_NAME:
        raise ValueError(f"Architecture inattendue dans {path}.")
    model = ECGResNet18().to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved["cwt"]


def _reference_scores(results):
    validation = pd.read_csv(results / "cnn_2d/resnet18_validation_summary.csv")
    rows = []
    for (criterion, (strategy, path)), metric in zip(REFERENCES.items(), ("mean_f1", MEAN_F2), strict=True):
        candidates = validation.loc[validation["Réglage"].eq(criterion)]
        best = candidates.loc[candidates[metric].idxmax()]
        if (best["Model"], best["Strategy"]) != (original.MODEL_NAME, strategy):
            raise ValueError(f"La référence prévue pour {criterion} ne correspond plus au meilleur score de validation.")
        rows.append(best.drop(labels="Réglage").to_dict() | {CRITERION: criterion, "Model file": path})
    return rows


def _refit(path, signature, row, epochs, state, train_epoch, device, use_bfloat16):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16, cache_enabled=False):
        for epoch in range(1, epochs + 1):
            loss = train_epoch(state, BATCH_SIZE)
            print(f"  Réajustement {epoch}/{epochs} · entropie croisée {loss:.4f}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        torch.save({
            "architecture": original.MODEL_NAME, "cwt": CWT_SETTINGS, "state_dict": state.model.state_dict(),
            "signature": signature, "reference": row,
        }, pending)
        pending.replace(path)


def fit_references(root):
    results = root / "results"
    references = _reference_scores(results)
    device = torch.device("cuda")
    use_bfloat16 = torch.cuda.is_bf16_supported()
    signals, labels = load_training(root)
    files = ("resnet18_final.py", "resnet18_study.py", "resnet18_augmented_study.py", "cnn_resnet18.py",
             "cnn_2d.py", "f2_cnn.py", "f2_protocol.py", "selection.py")
    settings = (CWT_SETTINGS, use_bfloat16, *(Path(__file__).with_name(name).read_bytes() for name in files))
    cache = _cnn_checkpoint_directory(results / "cnn_2d/.resnet18_final_checkpoints", signals, labels, settings, device)
    maps = None
    rows = []
    for reference in references:
        criterion, strategy = reference[CRITERION], reference["Strategy"]
        path = root / reference["Model file"]
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            ready = saved.get("signature") == cache.name and saved.get("reference", {}).get(CRITERION) == criterion
            if not ready:
                raise ValueError(f"Le fichier {path} correspond à un autre réglage.")
            rows.append(reference | {"Epochs": saved["reference"]["Epochs"], "Internal tuning F2": saved["reference"]["Internal tuning F2"]})
            print(f"Modèle rechargé · {path.name}", flush=True)
            del saved
            continue
        if maps is None:
            maps = to_scalograms(signals, **CWT_SETTINGS)
        indices = np.arange(len(labels))
        tuning_path = cache / f"{strategy}.json"
        print(f"ResNet-18 · {strategy} · {criterion} · trois plis internes sur l’apprentissage complet", flush=True)
        if tuning_path.is_file():
            tuning = json.loads(tuning_path.read_bytes())
        else:
            if strategy == "Original":
                epochs, history = original._tune(maps, labels, SEED, device, use_bfloat16)
            else:
                epochs, history = augmented._tune(signals, maps, labels, indices, SEED, device, use_bfloat16)
            tuning = {"epochs": epochs, "history": history}
            _save_record(tuning_path, tuning)
        epochs = tuning["epochs"][original.CRITERIA.index(criterion)]
        internal_f2 = tuning["history"][epochs - 1][MEAN_F2] if criterion == "F2" else None
        row = reference | {"Epochs": epochs, "Internal tuning F2": internal_f2}
        if strategy == "Original":
            state = original._training_state(maps, labels, SEED, device)
            train_epoch = original._train_epoch
        else:
            state = augmented._augmented_state(signals, maps, labels, indices, SEED, device)
            train_epoch = augmented._train_epoch_streamed
        _refit(path, cache.name, row, epochs, state, train_epoch, device, use_bfloat16)
        del state
        rows.append(row)
        print(f"Modèle sauvegardé · {path.name}", flush=True)

    report = pd.DataFrame(rows)
    destination = results / "cnn_2d" / MODEL_SELECTION
    pending = destination.with_suffix(".tmp")
    report.to_csv(pending, index=False)
    pending.replace(destination)
    return report


def evaluate_references(root, references):
    comparison = root / "results/comparison"
    destination = comparison / PREDICTIONS_NAME
    baseline, base_labels, base_predictions = load_test_predictions(comparison / BASE_ARCHIVE)
    candidate_rows = []
    for _, reference in references.iterrows():
        mask = baseline[CRITERION].eq(reference[CRITERION])
        candidate_rows.extend(baseline.loc[mask].to_dict("records"))
        candidate_rows.append(reference.to_dict())
    candidates = pd.DataFrame(candidate_rows)
    if destination.is_file():
        saved, labels, _ = load_test_predictions(destination)
        pd.testing.assert_frame_equal(saved, candidates[saved.columns].astype(str))
        np.testing.assert_array_equal(labels, base_labels)
        return

    test = load_heartbeat_csv(root / "datasets/mitbih_test.csv")
    signals = test[SAMPLE_COLUMNS].to_numpy(dtype=np.float32)
    labels = test[LABEL_COLUMN].to_numpy(dtype=np.int8)
    np.testing.assert_array_equal(labels, base_labels)
    device = torch.device("cuda")
    use_bfloat16 = torch.cuda.is_bf16_supported()
    predictions = []
    maps = to_scalograms(signals, **CWT_SETTINGS)
    for _, reference in references.iterrows():
        model, cwt = load_resnet18(root / reference["Model file"], device=device)
        if cwt != CWT_SETTINGS:
            raise ValueError("La CWT sauvegardée diffère de celle du protocole de test.")
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            predicted = predict_cnn_2d(model, maps, batch_size=BATCH_SIZE)
        if predicted.shape != labels.shape or not np.isin(predicted, list(CLASS_CODES)).all():
            raise ValueError("Prédictions de test ResNet-18 invalides.")
        predictions.extend(base_predictions[baseline[CRITERION].eq(reference[CRITERION])])
        predictions.append(predicted.astype(np.int8))
        del model
    save_test_predictions(destination, candidates, labels, predictions)
    print(f"Prédictions de test archivées · {destination.name}", flush=True)


def main():
    root = Path(__file__).resolve().parents[1]
    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        evaluate_references(root, fit_references(root))


if __name__ == "__main__":
    main()
