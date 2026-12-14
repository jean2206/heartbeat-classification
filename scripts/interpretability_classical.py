"""Ajuster les deux références classiques au F2 pour le notebook 07."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from xgboost import DMatrix

from .f2_classical import fit_final_f2_classical
from .f2_protocol import CONFIGURATIONS
from .model_artifacts import _save_pipeline
from .run_f2_experiment import load_training
from .selection import CONFIGURATION_COLUMNS


def classical_path(root, configuration):
    filename = "__".join(part.lower().replace(" ", "_") for part in configuration)
    return root / "models/f2_s_f/classical" / f"{filename}.joblib"


def tree_shap(pipeline, signals):
    """Calculer les contributions par battement, variable et classe et vérifier leur somme."""
    features = pipeline[:-1].transform(signals)
    estimator = pipeline[-1]
    with threadpool_limits(limits=2):
        if isinstance(estimator, RandomForestClassifier):
            from shap import TreeExplainer

            explainer = TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
            shap_values = explainer.shap_values(features)
            expected = explainer.expected_value
            scores = estimator.predict_proba(features)
            units = "probabilité de la forêt"
        else:
            matrix = DMatrix(features, nthread=2)
            booster = estimator.get_booster()
            contribution = booster.predict(matrix, pred_contribs=True, strict_shape=True)
            shap_values = contribution[:, :, :-1].transpose(0, 2, 1)
            expected = contribution[:, :, -1]
            scores = booster.predict(matrix, output_margin=True, strict_shape=True)
            units = "marge brute de XGBoost"

    shape = (*features.shape, len(estimator.classes_))
    if shap_values.shape != shape:
        raise ValueError(f"Dimensions TreeSHAP inattendues : {shap_values.shape}, attendu {shape}.")
    np.testing.assert_allclose(shap_values.sum(axis=1) + expected, scores, atol=1e-4, rtol=1e-4)
    return features, shap_values, units


def minirocket_columns(transformer, sampling_rate_hz):
    """Retrouver les paramètres selon l’ordre des colonnes de MiniRocket univarié (aeon)."""
    _, _, dilations, per_dilation, biases = transformer.parameters
    rows = []
    for level, (dilation, size) in enumerate(zip(dilations, per_dilation, strict=True)):
        for kernel, positives in enumerate(transformer._indices):
            for _ in range(size):
                feature = len(rows)
                rows.append({
                    "Variable": feature, "Filtre": kernel, "Dilatation": int(dilation),
                    "Positions +2": tuple(int(position) for position in positives),
                    "Étendue (ms)": 1_000 * 8 * dilation / sampling_rate_hz,
                    "Bords inclus": (level + kernel) % 2 == 0,
                    "Seuil": float(biases[feature]),
                })
    if len(rows) != len(biases):
        raise ValueError("Nombre de colonnes incompatible avec les seuils MiniRocket.")
    return pd.DataFrame(rows).set_index("Variable")


def minirocket_response(signal, feature, ppv):
    """Rejouer le filtre et contrôler sa PPV par rapport au pipeline chargé."""
    dilation = feature["Dilatation"]
    radius = 4 * dilation
    padded = np.pad(signal, radius)
    taps = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)[:, ::dilation]
    response = -taps[:, 4].copy()
    for position in (0, 1, 2, 3, 5, 6, 7, 8):
        response -= taps[:, position]
    for position in feature["Positions +2"]:
        response += 3 * taps[:, position]
    if not feature["Bords inclus"]:
        response[:radius] = np.nan
        response[-radius:] = np.nan

    valid = response[np.isfinite(response)]
    threshold = feature["Seuil"]
    # Une réassociation des sommes flottantes par Numba peut modifier les valeurs au seuil.
    tolerance = 2e-6
    lower = np.mean(valid > threshold + tolerance)
    upper = np.mean(valid > threshold - tolerance)
    if not lower - 1e-6 <= ppv <= upper + 1e-6:
        raise ValueError(f"PPV incohérente pour la variable {feature.name} : valeur {ppv}, intervalle {lower, upper}.")
    return response


def prepare_classical(root):
    from .resnet18_report import selection_ranking

    finalists = selection_ranking(root / "results").head(5)
    references = finalists.loc[finalists["Model"].isin(["XGBoost", "Random forest"]), CONFIGURATION_COLUMNS]
    pending = [
        configuration for configuration in references.itertuples(index=False, name=None)
        if not classical_path(root, configuration).is_file()
    ]
    if not pending:
        return
    with threadpool_limits(limits=2):
        signals, labels = load_training(root)
        for config in pending:
            if config not in CONFIGURATIONS["classical"]:
                raise ValueError(f"Configuration absente du protocole classique au F2 : {config}.")
            path = classical_path(root, config)
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Réglage interne au F2 et réajustement · {config}", flush=True)
            pipeline, choice = fit_final_f2_classical(signals, labels, config, xgb_device="cpu", n_jobs=2)
            _save_pipeline(path, pipeline, choice)
            del pipeline
            print(f"{path.name} · F2 interne {choice.validation_score:.4f}", flush=True)


if __name__ == "__main__":
    prepare_classical(Path(__file__).resolve().parents[1])
