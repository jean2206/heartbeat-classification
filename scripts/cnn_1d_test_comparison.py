"""Archiver les prédictions de test des références sélectionnées en validation."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from joblib import load
from threadpoolctl import threadpool_limits

from .cnn import load_cnn_1d, predict_cnn_1d
from .preprocessing import CLASS_CODES, LABEL_COLUMN, SAMPLE_COLUMNS, load_heartbeat_csv
from .selection import CONFIGURATION_COLUMNS, MEAN_F2


PREDICTIONS_NAME = "cnn_1d_vs_classical_test_predictions.npz"
CANDIDATE_COLUMNS = ["Critère de sélection", *CONFIGURATION_COLUMNS, "Model file"]


def _selected_models(results):
    classical = pd.read_csv(results / "classical/ml_model_selection.csv")
    cnn = pd.read_csv(results / "cnn_1d/cnn_1d_model_selection.csv")
    classical_f2 = pd.read_csv(results / "classical/f2_classical_validation.csv")
    best_key = tuple(classical_f2.loc[classical_f2[MEAN_F2].idxmax(), CONFIGURATION_COLUMNS])
    final = pd.read_csv(results / "comparison/f2_final_selection.csv").iloc[0]
    if final["Model"] not in set(cnn["Model"]):
        raise ValueError("Le fichier de sélection finale doit identifier un CNN 1D.")

    return pd.DataFrame([
        classical.loc[classical["mean_f1"].idxmax()],
        cnn.loc[cnn["mean_f1"].idxmax()],
        classical.set_index(CONFIGURATION_COLUMNS, drop=False).loc[best_key],
        final,
    ])[CONFIGURATION_COLUMNS + ["Model file"]].assign(**{
        "Critère de sélection": ["F1 macro", "F1 macro", "F2", "F2"],
    })[CANDIDATE_COLUMNS]


def save_test_predictions(destination, candidates, labels, predictions):
    """Conserver les prédictions par candidat dans le même ordre de test."""
    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        np.savez_compressed(
            pending, candidates=candidates[CANDIDATE_COLUMNS].to_numpy(dtype=str),
            labels=labels, predictions=np.stack(predictions),
        )
        pending.replace(destination)


def load_test_predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        candidates = pd.DataFrame(archive["candidates"], columns=CANDIDATE_COLUMNS)
        return candidates, archive["labels"], archive["predictions"]


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    candidates = _selected_models(results)
    test = load_heartbeat_csv(root / "datasets/mitbih_test.csv")
    signals = test[SAMPLE_COLUMNS].to_numpy(dtype=np.float32)
    labels = test[LABEL_COLUMN].to_numpy(dtype=np.int8)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    predictions = []
    with threadpool_limits(limits=4):
        for path in candidates["Model file"]:
            model_path = root / path
            print(f"Test · {model_path.name}", flush=True)
            if model_path.suffix == ".joblib":
                predicted = load(model_path)["pipeline"].predict(signals)
            else:
                predicted = predict_cnn_1d(load_cnn_1d(model_path, device=device), signals)
            if predicted.shape != labels.shape or not np.isin(predicted, list(CLASS_CODES)).all():
                raise ValueError(f"Prédictions de test invalides pour {model_path.name}.")
            predictions.append(predicted.astype(np.int8))

    save_test_predictions(results / "comparison" / PREDICTIONS_NAME, candidates, labels, predictions)


if __name__ == "__main__":
    main()
