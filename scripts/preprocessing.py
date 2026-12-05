"""Chargement des CSV et préparation des jeux d'entraînement et d'évaluation."""

import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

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


def augment_time_scale(
    signals: np.ndarray,
    labels: np.ndarray,
    counts_by_class: dict[int, int],
    *,
    seed: int = 42,
    donor_order: Literal["nearest", "uniform"] = "nearest",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Générer des variantes MIT-BIH par compression ou étirement temporel.

    Les quotas par longueur reproduisent l’histogramme de chaque classe
    à l’arrondi près. Pour chaque cible, les donneurs de même classe
    ayant une longueur différente sont parcourus par écart croissant
    en échantillons avec `nearest`, ou dans un ordre aléatoire avec
    `uniform`. Les ex æquo de `nearest` sont départagés au hasard.
    Chaque passage utilise les donneurs sans remise. Un nouveau
    passage complète le quota si nécessaire. Avec une seule longueur
    observée, les variantes sont des copies. La portion avant le
    remplissage est interpolée uniformément entre ses extrémités, puis
    complétée par des zéros. Le facteur compare les durées en
    intervalles d’échantillonnage.

    Les indices de provenance se rapportent aux tableaux passés en entrée.
    Pour une validation croisée, fournir les originaux de l’entraînement
    du pli courant. Les tableaux de sortie contiennent les variantes.
    """
    signals, labels = np.asarray(signals), np.asarray(labels)
    if signals.ndim != 2 or signals.shape[1] != N_SAMPLES or labels.shape != (len(signals),):
        raise ValueError(f"Expected {N_SAMPLES} samples and one label per beat.")
    if not np.issubdtype(signals.dtype, np.floating) or not np.isfinite(signals).all():
        raise ValueError("Signals must contain finite floating-point values.")
    if not np.isin(labels, list(CLASS_CODES)).all() or any(label not in CLASS_CODES for label in counts_by_class):
        raise ValueError("Expected MIT-BIH labels between 0 and 4.")
    if any(not isinstance(count, (int, np.integer)) or count < 0 for count in counts_by_class.values()):
        raise ValueError("Target counts must be non-negative integers.")
    if donor_order not in ("nearest", "uniform"):
        raise ValueError("Donor order must be 'nearest' or 'uniform'.")

    rng = np.random.default_rng(seed)
    lengths = effective_signal_lengths(signals)
    total = sum(counts_by_class.values())
    source_rows = np.empty(total, dtype=int)
    target_samples = np.empty(total, dtype=int)
    offset = 0

    for label, count in counts_by_class.items():
        if not count:
            continue
        class_rows = np.flatnonzero(labels == label)
        class_lengths = lengths[class_rows]
        if not len(class_rows) or np.any(class_lengths < 2):
            raise ValueError(f"Class {CLASS_CODES[label]} needs beats with at least two active samples.")
        observed, frequencies = np.unique(class_lengths, return_counts=True)

        # Répartir les variantes selon l’histogramme, en distribuant les plus grands restes.
        quotas, remainders = np.divmod(frequencies * count, frequencies.sum())
        remaining = count - quotas.sum()
        quotas[np.argsort(-remainders, kind="stable")[:remaining]] += 1
        chosen = np.repeat(np.arange(len(observed)), quotas)
        rng.shuffle(chosen)
        target_samples[offset:offset + count] = observed[chosen]

        for target in np.unique(chosen):
            positions = offset + np.flatnonzero(chosen == target)
            target_length = observed[target]
            donors = class_rows[class_lengths != target_length] if len(observed) > 1 else class_rows

            # Épuiser les donneurs admissibles avant de recommencer un passage.
            for start in range(0, len(positions), len(donors)):
                batch = positions[start:start + len(donors)]
                ordered_donors = rng.permutation(donors)
                if donor_order == "nearest":
                    # Le tri stable préserve l’ordre aléatoire des donneurs à égale distance.
                    gaps = np.abs(lengths[ordered_donors] - target_length)
                    ordered_donors = ordered_donors[np.argsort(gaps, kind="stable")]
                source_rows[batch] = ordered_donors[:len(batch)]
        offset += count

    source_samples = lengths[source_rows]
    variants = np.zeros((total, N_SAMPLES), dtype=signals.dtype)
    for variant, row, source_count, target_count in zip(variants, source_rows, source_samples, target_samples):
        positions = np.linspace(0, source_count - 1, num=target_count)
        variant[:target_count] = np.interp(positions, np.arange(source_count), signals[row, :source_count])

    provenance = pd.DataFrame(
        {
            "source_row": source_rows,
            "source_samples": source_samples,
            "target_samples": target_samples,
            "scale": (target_samples - 1) / (source_samples - 1),
        }
    )
    return variants, labels[source_rows], provenance


def write_augmented_csv(
    source: Path, destination: Path, variants: np.ndarray, labels: np.ndarray,
) -> None:
    """Copier le CSV source et ajouter les variantes au même format sans en-tête."""
    if source.resolve() == destination.resolve():
        raise ValueError("The augmented file must have a different path from its source.")
    if variants.shape != (len(labels), N_SAMPLES) or labels.ndim != 1:
        raise ValueError(f"Expected {N_SAMPLES} samples and one label per beat.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        # Conserver les lignes d’origine telles qu’elles figurent dans le CSV.
        with source.open("rb") as original, temporary.open("wb") as output:
            shutil.copyfileobj(original, output)
            if original.tell():
                original.seek(-1, 2)
                if original.read() != b"\n":
                    output.write(b"\n")
        # Limiter la mémoire nécessaire au formatage des grands fichiers rééquilibrés.
        with temporary.open("a", encoding="ascii", newline="") as output:
            for start in range(0, len(labels), 10_000):
                stop = start + 10_000
                rows = pd.DataFrame(np.column_stack((variants[start:stop], labels[start:stop])))
                rows.to_csv(output, header=False, index=False, float_format="%.18e", lineterminator="\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
