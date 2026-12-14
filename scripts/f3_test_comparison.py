"""Évaluer sur le test commun les cinq finalistes sélectionnés en validation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import load
from threadpoolctl import threadpool_limits

from . import resnet18_study as resnet
from .cnn import _cnn_checkpoint_directory
from .cnn_1d_test_comparison import load_test_predictions, save_test_predictions
from .cnn_2d import CWT_SETTINGS, predict_cnn_2d, to_scalograms
from .evaluation import keep_system_awake
from .f2_protocol import BATCH_SIZE, CPU_THREADS, SEED
from .preprocessing import CLASS_CODES, LABEL_COLUMN, SAMPLE_COLUMNS, load_heartbeat_csv
from .resnet18_final import CRITERION, PREDICTIONS_NAME as REFERENCE_TEST, REFERENCES, _refit, load_resnet18
from .run_f2_experiment import load_training
from .selection import CONFIGURATION_COLUMNS, MEAN_F2


PREDICTIONS_NAME = "f3_finalists_test_predictions.npz"
FINAL_MODEL_FILES = {
    (resnet.MODEL_NAME, "CWT scalogram", "Original"): "models/f2_s_f/resnet18_cwt_original.pt",
    (resnet.MODEL_NAME, "CWT scalogram", "uniform"): REFERENCES["F2"][1],
    ("Residual CNN 1D", "Samples", "uniform"): "models/f2_s_f/cnn_1d_residual_augmented_uniform.pt",
    ("XGBoost", "MiniRocket", "Weighted"): "models/f2_s_f/classical/xgboost__minirocket__weighted.joblib",
    ("Random forest", "MiniRocket", "uniform"): "models/f2_s_f/classical/random_forest__minirocket__uniform.joblib",
}


def _fit_original_resnet(root, path, candidate, device, use_bfloat16):
    signals, labels = load_training(root)
    # Reprendre la clé qui identifie le réglage commun au F1 et au F2 dans resnet18_final.
    files = ("resnet18_final.py", "resnet18_study.py", "resnet18_augmented_study.py", "cnn_resnet18.py",
             "cnn_2d.py", "f2_cnn.py", "f2_protocol.py", "selection.py")
    settings = (CWT_SETTINGS, use_bfloat16, *(Path(__file__).with_name(name).read_bytes() for name in files))
    cache = _cnn_checkpoint_directory(root / "results/cnn_2d/.resnet18_final_checkpoints",
                                      signals, labels, settings, device)
    tuning_path = cache / "Original.json"
    if not tuning_path.is_file():
        raise FileNotFoundError(f"Le réglage interne du ResNet-18 sur données d’origine manque dans {tuning_path}.")
    tuning = json.loads(tuning_path.read_bytes())
    epochs = tuning["epochs"][resnet.CRITERIA.index("F2")]
    reference = candidate | {"Epochs": epochs, "Internal tuning F2": tuning["history"][epochs - 1][MEAN_F2]}
    print(f"Réajustement du ResNet-18 sur données d’origine · {epochs} époques", flush=True)
    maps = to_scalograms(signals, **CWT_SETTINGS)
    state = resnet._training_state(maps, labels, SEED, device)
    _refit(path, cache.name, reference, epochs, state, resnet._train_epoch, device, use_bfloat16)


def evaluate_finalists(root):
    from .resnet18_report import selection_ranking

    results = root / "results"
    candidates = selection_ranking(results).head(5)[CONFIGURATION_COLUMNS].copy()
    candidates[CRITERION] = "F2"
    keys = candidates[CONFIGURATION_COLUMNS].itertuples(index=False, name=None)
    candidates["Model file"] = [FINAL_MODEL_FILES[key] for key in keys]
    comparison = results / "comparison"
    destination = comparison / PREDICTIONS_NAME
    references, reference_labels, reference_predictions = load_test_predictions(comparison / REFERENCE_TEST)
    saved_predictions = dict(zip(references["Model file"], reference_predictions, strict=True))
    if destination.is_file():
        saved, labels, _ = load_test_predictions(destination)
        pd.testing.assert_frame_equal(saved, candidates[saved.columns].astype(str))
        np.testing.assert_array_equal(labels, reference_labels)
        return

    device = torch.device("cuda")
    use_bfloat16 = torch.cuda.is_bf16_supported()
    for candidate in candidates.to_dict("records"):
        path = root / candidate["Model file"]
        if not path.is_file() and (candidate["Model"], candidate["Strategy"]) == (resnet.MODEL_NAME, "Original"):
            _fit_original_resnet(root, path, candidate, device, use_bfloat16)

    test = load_heartbeat_csv(root / "datasets/mitbih_test.csv")
    signals = test[SAMPLE_COLUMNS].to_numpy(dtype=np.float32)
    labels = test[LABEL_COLUMN].to_numpy(dtype=np.int8)
    np.testing.assert_array_equal(labels, reference_labels)
    predictions = []
    for model_file in candidates["Model file"]:
        path = root / model_file
        print(f"Test · {path.name}", flush=True)
        if model_file in saved_predictions:
            predicted = saved_predictions[model_file]
        elif path.suffix == ".joblib":
            predicted = load(path)["pipeline"].predict(signals)
        else:
            model, settings = load_resnet18(path, device=device)
            maps = to_scalograms(signals, **settings)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                predicted = predict_cnn_2d(model, maps, batch_size=BATCH_SIZE)
        if predicted.shape != labels.shape or not np.isin(predicted, list(CLASS_CODES)).all():
            raise ValueError(f"Prédictions de test invalides pour {path.name}.")
        predictions.append(predicted.astype(np.int8))
    save_test_predictions(destination, candidates, labels, predictions)


if __name__ == "__main__":
    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        evaluate_finalists(Path(__file__).resolve().parents[1])
