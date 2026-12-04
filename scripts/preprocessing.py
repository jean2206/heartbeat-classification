"""Chargement des CSV et préparation des jeux d'entraînement et d'évaluation."""

from pathlib import Path

import numpy as np
import pandas as pd

# Les colonnes 0 à 186 contiennent le signal. La dernière contient l'étiquette.
N_SAMPLES = 187
SAMPLE_COLUMNS = list(range(N_SAMPLES))
LABEL_COLUMN = "class"
CLASS_CODES = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}
PTB_CLASS_CODES = {0: "Normal", 1: "Abnormal"}
SAMPLING_RATE_HZ = 125


def effective_signal_lengths(signals: np.ndarray) -> np.ndarray:
    """Compter les échantillons jusqu'au dernier point non nul de chaque signal."""
    nonzero = signals != 0
    # En parcourant chaque ligne à rebours, le premier point non nul suit les zéros terminaux.
    return np.where(
        nonzero.any(axis=1),
        signals.shape[1] - nonzero[:, ::-1].argmax(axis=1),
        0,
    )


def load_heartbeat_csv(path: Path) -> pd.DataFrame:
    """Charger un CSV ECG sans en-tête de l’export MIT-BIH ou PTB.

    Le DataFrame renvoyé contient un battement par ligne, les colonnes
    d'échantillons ECG de 0 à 186 et une dernière colonne pour la classe.
    Un fichier absent déclenche FileNotFoundError. Un pointeur Git LFS
    ou un nombre de colonnes invalide déclenche ValueError.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} is missing. Run git lfs pull from the repository root.")
    # Vérifier le contenu avant de confier le fichier à pandas.
    with path.open("rb") as stream:
        if stream.read(8) == b"version ":
            raise ValueError(f"{path.name} is a Git LFS pointer. Run git lfs pull.")
    frame = pd.read_csv(path, header=None, dtype="float64")
    if len(frame.columns) != N_SAMPLES + 1:
        raise ValueError(f"{path.name} must contain {N_SAMPLES + 1} columns.")
    frame.columns = [*SAMPLE_COLUMNS, LABEL_COLUMN]
    return frame


load_mitbih = load_heartbeat_csv
