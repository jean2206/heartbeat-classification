"""Matrices de validation des classements du notebook 06."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .evaluation import _load_checkpoint, macro_f1
from .f2_protocol import OUTER_SPLITS, SEED
from .models import MODEL_GRIDS, SIGNAL_REPRESENTATIONS
from .notebook_display import LABELS, ordered_confusion_panels
from .selection import CONFIGURATION_COLUMNS, rare_class_scores


F1_VALIDATION = "f1_comparison_validation_predictions.npz"


def _classical_f1_predictions(directory, key, labels, folds, expected):
    model, representation, strategy = key
    model_index = tuple(MODEL_GRIDS).index(model)
    rep_index = SIGNAL_REPRESENTATIONS.index(representation)
    checkpoints = directory / ".ml_benchmark_checkpoints"
    predicted = np.empty(len(labels), dtype=np.int8)
    for fold in range(1, OUTER_SPLITS + 1):
        indices = np.flatnonzero(folds == fold)
        row = expected.loc[(*key, fold)]
        pattern = f"*/{fold}-{strategy}-{model_index}-{rep_index}-*.json"
        for path in sorted(checkpoints.glob(pattern)):
            record = _load_checkpoint(path, len(indices))
            if record is None:
                continue
            data, prediction = record
            if tuple(data[field] for field in CONFIGURATION_COLUMNS) != key:
                continue
            if json.loads(data["Parameters"]) != json.loads(row["Parameters"]):
                continue
            metrics = [macro_f1(labels[indices], prediction), np.mean(labels[indices] == prediction)]
            if np.allclose(metrics, row[["Outer F1 macro", "Outer accuracy"]].astype(float), rtol=0, atol=1e-12):
                predicted[indices] = prediction
                break
        else:
            raise ValueError(f"Sauvegarde F1(all) introuvable pour {key}, pli {fold}.")
    return predicted


def prepare_f1_validation_archive(results):
    """Publier les prédictions utiles du benchmark F1(all) à partir des plis sauvegardés."""
    from .cnn_alignment_notebooks import _read_1d_checkpoints, f1_benchmark_ranking, initial_candidate_ranking
    from .resnet18_report import PREDICTIONS

    path = results / "comparison" / F1_VALIDATION
    candidates = pd.concat([f1_benchmark_ranking(results).head(5), initial_candidate_ranking(results)])
    candidates = candidates.loc[candidates["Representation"].ne("CWT scalogram")]
    keys = list(candidates[CONFIGURATION_COLUMNS].drop_duplicates().itertuples(index=False, name=None))
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            if set(keys).issubset(map(tuple, archive["configurations"])):
                return

    with np.load(results / "cnn_2d" / PREDICTIONS, allow_pickle=False) as archive:
        labels, folds = archive["labels"], archive["folds"]
    splitter = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, indices) in enumerate(splitter.split(labels, labels), 1):
        np.testing.assert_array_equal(np.flatnonzero(folds == fold), indices)

    classical = results / "classical"
    one = results / "cnn_1d"
    fold_scores = pd.read_csv(classical / "ml_benchmark_folds.csv").set_index([*CONFIGURATION_COLUMNS, "Fold"])
    predictions_1d = _read_1d_checkpoints(one, labels).predictions
    scores = pd.concat([pd.read_csv(classical / "ml_validation_selection.csv"),
                        pd.read_csv(one / "cnn_1d_validation_selection.csv")]).set_index(CONFIGURATION_COLUMNS)
    predictions = []
    for key in keys:
        predicted = (predictions_1d[key] if key in predictions_1d else
                     _classical_f1_predictions(classical, key, labels, folds, fold_scores))
        metrics = rare_class_scores(labels, predicted)
        np.testing.assert_allclose(list(metrics.values()), scores.loc[key, list(metrics)].astype(float),
                                   rtol=0, atol=1e-12, err_msg=str(key))
        predictions.append(predicted)
    pending = path.with_suffix(".tmp.npz")
    np.savez_compressed(pending, configurations=np.asarray(keys), predictions=np.stack(predictions),
                        labels=labels, folds=folds)
    pending.replace(path)


def _validation_archive(results, tuning):
    from .resnet18_report import PREDICTIONS

    with np.load(results / "cnn_2d" / PREDICTIONS, allow_pickle=False) as archive:
        labels, folds = archive["labels"], archive["folds"]
        predictions = {tuple(key[:3]): predicted
                       for key, predicted in zip(archive["configurations"], archive["predictions"], strict=True)
                       if key[3] == tuning}
    paths = ([results / "comparison" / F1_VALIDATION] if tuning == "F1 macro" else
             [results / family / f"f2_{family}_predictions.npz" for family in ("classical", "cnn_1d", "cnn_2d")])
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["labels"], labels)
            np.testing.assert_array_equal(archive["folds"], folds)
            predictions.update(zip(map(tuple, archive["configurations"]), archive["predictions"], strict=True))
    return labels, predictions


def validation_ranking_figure(results, ranking, *, tuning=None):
    """Afficher une matrice par ligne, avec le réglage qui a produit les prédictions."""
    settings = list(ranking.index) if tuning is None else [tuning] * len(ranking)
    archives = {setting: _validation_archive(results, setting) for setting in dict.fromkeys(settings)}
    labels = next(iter(archives.values()))[0]
    predictions, titles = [], []
    keys = ranking[CONFIGURATION_COLUMNS].itertuples(index=False, name=None)
    for position, (key, setting) in enumerate(zip(keys, settings, strict=True), 1):
        model, _, strategy = key
        predictions.append(archives[setting][1][key])
        titles.append(f"{position}. {LABELS.get(model, model)}\n{LABELS[strategy]} · réglage {LABELS[setting]}")
    return ordered_confusion_panels(labels, predictions, titles, columns=min(3, len(titles)),
                                    heading="Validation externe · prédictions hors pli réunies")
