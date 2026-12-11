"""Vérifier les six évaluations, publier le classement et ajuster son premier pipeline."""

import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from joblib import load
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .evaluation import class_report, keep_system_awake, macro_f1
from .f2_protocol import (
    BATCH_SIZE, CONFIGURATIONS, CPU_THREADS, INNER_SPLITS, LEARNING_RATE, MAX_EPOCHS, OUTER_SPLITS, PATIENCE, SEED,
)
from .selection import CONFIGURATION_COLUMNS, MEAN_F2, rare_class_scores, rank_for_f2


def _read_validation(results, training_labels):
    reports, by_fold, per_class = [], [], []
    expected_folds = np.empty(len(training_labels), dtype=np.int8)
    outer = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(outer.split(training_labels, training_labels), 1):
        expected_folds[valid] = fold
    for group, configs in CONFIGURATIONS.items():
        group_results = results / group
        scores = pd.read_csv(group_results / f"f2_{group}_validation.csv").set_index(CONFIGURATION_COLUMNS)
        if set(scores.index) != set(configs) or not scores.index.is_unique:
            raise ValueError(f"Configurations inattendues pour {group}.")
        with np.load(group_results / f"f2_{group}_predictions.npz", allow_pickle=False) as archive:
            labels, folds = archive["labels"], archive["folds"]
            np.testing.assert_array_equal(training_labels, labels)
            np.testing.assert_array_equal(expected_folds, folds)
            identities = [tuple(row) for row in archive["configurations"]]
            predictions = archive["predictions"]
            if (
                len(identities) != len(configs) or set(identities) != set(configs)
                or predictions.shape != (len(configs), len(labels)) or not np.isin(predictions, range(5)).all()
            ):
                raise ValueError(f"Prédictions incomplètes ou configurations inattendues pour {group}.")
            for key, predicted in zip(identities, predictions, strict=True):
                identity = dict(zip(CONFIGURATION_COLUMNS, key, strict=True))
                summary = rare_class_scores(labels, predicted)
                fold_f1 = []
                for fold in range(1, OUTER_SPLITS + 1):
                    mask = folds == fold
                    fold_f1.append(macro_f1(labels[mask], predicted[mask]))
                    by_fold.append({
                        **identity, "Fold": fold, "F1 macro": fold_f1[-1],
                        **rare_class_scores(labels[mask], predicted[mask]),
                    })
                np.testing.assert_allclose(scores.loc[key, list(summary)].astype(float), list(summary.values()))
                np.testing.assert_allclose(scores.at[key, "mean_f1"], np.mean(fold_f1))
                per_class.append(class_report(labels, predicted).reset_index().assign(**identity))
        reports.append(scores.reset_index())
    return rank_for_f2(pd.concat(reports, ignore_index=True)), pd.DataFrame(by_fold), pd.concat(per_class)


def _fit_selected(root, results, winner, digest, signals, labels):
    config = tuple(winner[column] for column in CONFIGURATION_COLUMNS)
    group = next(group for group, configs in CONFIGURATIONS.items() if config in configs)
    final_report = results / "f2_final_selection.csv"
    if final_report.is_file():
        previous = pd.read_csv(final_report)
        if previous.at[0, "Validation digest"] == digest and (root / previous.at[0, "Model file"]).is_file():
            return previous

    print(f"Réajustement final sur {len(labels):,} battements · {config}", flush=True)
    model_name, representation, strategy = config
    strategy_name = {"Original": "original", "Weighted": "weighted", "uniform": "augmented_uniform"}[strategy]
    output_dir = root / "models" / "f2_s_f"
    metadata = {}
    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        if group == "classical":
            from .f2_classical import fit_final_f2_classical
            from .model_artifacts import _save_pipeline

            pipeline_name = "__".join((model_name.lower().replace(" ", "_"), representation.lower(), strategy_name))
            path = output_dir / "classical" / f"{pipeline_name}.joblib"
            path.parent.mkdir(parents=True, exist_ok=True)
            fitted, choice = fit_final_f2_classical(signals, labels, config)
            _save_pipeline(path, fitted, choice)
            predicted = load(path)["pipeline"].predict(signals[:4])
            metadata["Parameters"] = json.dumps(choice.parameters, sort_keys=True)
            metadata["Internal tuning F2"] = choice.validation_score
        else:
            from .cnn import load_cnn_1d, predict_cnn_1d, save_cnn_1d
            from .cnn_2d import CWT_SETTINGS, load_cnn_2d, predict_cnn_2d, save_cnn_2d, to_scalograms
            from .f2_cnn import fit_final_f2_cnn

            architecture = {"cnn_1d": "cnn_1d_residual", "cnn_2d": "cnn_2d_cwt"}[group]
            path = output_dir / f"{architecture}_{strategy_name}.pt"
            fitted, epochs, history = fit_final_f2_cnn(signals, labels, config, group=group)
            if group == "cnn_1d":
                save_cnn_1d(fitted, path)
                predicted = predict_cnn_1d(load_cnn_1d(path), signals[:4])
            else:
                save_cnn_2d(fitted, path, CWT_SETTINGS)
                model, settings = load_cnn_2d(path)
                predicted = predict_cnn_2d(model, to_scalograms(signals[:4], **settings))
            pd.DataFrame(history).to_csv(results / "f2_final_training.csv", index=False)
            metadata["Epochs"] = epochs
            metadata["Internal tuning F2"] = history[epochs - 1][MEAN_F2]
    if len(predicted) != 4 or not np.isin(predicted, range(5)).all():
        raise ValueError("Le pipeline final rechargé n’a pas produit quatre classes MIT-BIH valides.")
    report = pd.DataFrame([{**winner, **metadata, "Model file": path.relative_to(root).as_posix(), "Validation digest": digest}])
    report.to_csv(final_report, index=False)
    return report


def finalize(root):
    import torch

    from .f2_notebooks import update_notebooks
    from .run_f2_experiment import load_training

    results = root / "results"
    signals, labels = load_training(root)
    ranking, by_fold, per_class = _read_validation(results, labels)
    settings = {
        "configurations": CONFIGURATIONS, "seed": SEED, "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "cpu_threads": CPU_THREADS,
        "device": torch.cuda.get_device_name(), "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "aeon", "xgboost", "torch", "PyWavelets")},
    }
    data_digest = hashlib.sha256(memoryview(np.ascontiguousarray(signals)))
    data_digest.update(memoryview(np.ascontiguousarray(labels)))
    settings["train_data_digest"] = data_digest.hexdigest()
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8"))
    for group in CONFIGURATIONS:
        fingerprint.update((results / group / f"f2_{group}_predictions.npz").read_bytes())
    for module in ("f2_protocol", "f2_cnn", "f2_classical", "models", "cnn", "cnn_2d", "evaluation", "selection", "preprocessing"):
        fingerprint.update((root / "scripts" / f"{module}.py").read_bytes())
    stamp = fingerprint.hexdigest()
    comparison = results / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    final = _fit_selected(root, comparison, ranking.iloc[0].to_dict(), stamp, signals, labels)
    ranking.to_csv(comparison / "f2_comparison.csv", index=False)
    by_fold.to_csv(comparison / "f2_outer_scores.csv", index=False)
    per_class.to_csv(comparison / "f2_validation_per_class.csv", index=False)
    (comparison / "f2_protocol.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    update_notebooks(root, ranking, by_fold, final.iloc[0])
    print(ranking.to_string(index=False), flush=True)
    print(f"Pipeline final · {final.at[0, 'Model file']}", flush=True)
