"""Ajouter les références 2D aux prédictions de test classiques et 1D."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .cnn_1d_test_comparison import PREDICTIONS_NAME as BASE_ARCHIVE, load_test_predictions, save_test_predictions
from .cnn_2d import CWT_SETTINGS, load_cnn_2d, predict_cnn_2d, save_cnn_2d, to_scalograms
from .evaluation import keep_system_awake
from .f2_cnn import fit_final_f2_cnn
from .f2_protocol import CONFIGURATIONS, CPU_THREADS
from .preprocessing import CLASS_CODES, LABEL_COLUMN, SAMPLE_COLUMNS, load_heartbeat_csv
from .run_f2_experiment import load_training
from .selection import CONFIGURATION_COLUMNS, MEAN_F2


PREDICTIONS_NAME = "cnn_2d_vs_1d_classical_test_predictions.npz"


def _f2_reference(root):
    directory = root / "results/cnn_2d"
    model_path = root / "models/f2_s_f/cnn_2d_cwt_original.pt"
    report_path = directory / "f2_cnn_2d_model_selection.csv"
    history_path = directory / "f2_cnn_2d_final_training.csv"
    (config,) = CONFIGURATIONS["cnn_2d"]
    scores = pd.read_csv(directory / "f2_cnn_2d_validation.csv").set_index(CONFIGURATION_COLUMNS)
    files = [model_path, report_path, history_path]
    if all(path.is_file() for path in files):
        return pd.read_csv(report_path).iloc[0]

    signals, labels = load_training(root)
    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        model, epochs, history = fit_final_f2_cnn(signals, labels, config, group="cnn_2d")
        save_cnn_2d(model, model_path, CWT_SETTINGS)

    row = scores.loc[config].to_dict()
    row.update(dict(zip(CONFIGURATION_COLUMNS, config, strict=True)))
    row.update({
        "Epochs": epochs, "Internal tuning F2": history[epochs - 1][MEAN_F2],
        "Model file": model_path.relative_to(root).as_posix(),
    })
    pd.DataFrame(history).to_csv(history_path, index=False)
    report = pd.DataFrame([row])
    report.to_csv(report_path, index=False)
    return report.iloc[0]


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    baseline, base_labels, base_predictions = load_test_predictions(results / "comparison" / BASE_ARCHIVE)

    report = pd.read_csv(results / "cnn_2d/cnn_2d_model_selection.csv")
    references = {
        "F1 macro": report.loc[report["mean_f1"].idxmax()],
        "F2": _f2_reference(root),
    }

    test = load_heartbeat_csv(root / "datasets/mitbih_test.csv")
    signals = test[SAMPLE_COLUMNS].to_numpy(dtype=np.float32)
    labels = test[LABEL_COLUMN].to_numpy(dtype=np.int8)
    np.testing.assert_array_equal(labels, base_labels)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    candidates, predictions = [], []
    maps = {}
    for criterion, reference in references.items():
        path = root / reference["Model file"]
        print(f"Test · {criterion} · {path.name}", flush=True)
        model, settings = load_cnn_2d(path, device=device)
        key = tuple(settings.items())
        if key not in maps:
            maps[key] = to_scalograms(signals, **settings)
        predicted = predict_cnn_2d(model, maps[key])
        if predicted.shape != labels.shape or not np.isin(predicted, list(CLASS_CODES)).all():
            raise ValueError(f"Prédictions de test invalides pour {path.name}.")

        mask = baseline["Critère de sélection"].eq(criterion)
        candidates.extend(baseline.loc[mask].to_dict("records"))
        candidates.append(reference.to_dict() | {"Critère de sélection": criterion})
        predictions.extend(base_predictions[mask])
        predictions.append(predicted.astype(np.int8))

    save_test_predictions(
        results / "comparison" / PREDICTIONS_NAME, pd.DataFrame(candidates), labels, predictions,
    )


if __name__ == "__main__":
    main()
