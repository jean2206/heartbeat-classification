"""Régler au F1 macro et sauvegarder les six configurations du CNN 1D."""

import json
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from .cnn import (
    CNN_ARCHITECTURES,
    _cnn_checkpoint_directory,
    _fit,
    _select_epochs,
    load_cnn_1d,
    predict_cnn_1d,
    save_cnn_1d,
)
from .evaluation import STRATEGIES, _training_data, keep_system_awake


TRAINING_SETTINGS = {
    "inner_splits": 3,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "max_epochs": 20,
    "patience": 4,
}
ARCHITECTURE_NAMES = {"Compact CNN 1D": "compact", "Residual CNN 1D": "residual"}
STRATEGY_NAMES = {"Original": "original", "Weighted": "weighted", "uniform": "augmented_uniform"}
REFERENCE = ("Residual CNN 1D", "Original")


def _file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _save_record(path, data, *, indent=None):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=indent)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _tuning_record(epochs, histories):
    scores = [history["val_f1_macro"] for history in histories]
    best = [int(np.argmax(values)) for values in scores]
    return {
        "Epochs from tuning": epochs,
        "Inner best epochs": [epoch + 1 for epoch in best],
        "Tuning F1 macro": float(np.mean([values[epoch] for values, epoch in zip(scores, best, strict=True)])),
    }


def save_f1_models(root, signals, labels, *, seed=42, device="cuda", **training_settings):
    """Réajuster les modèles manquants et produire le rapport des six fichiers."""
    settings = {**TRAINING_SETTINGS, **training_settings}
    device = torch.device(device)
    cnn_results = root / "results" / "cnn_1d"
    fingerprint = ("cnn_1d_f1_artifacts", tuple(CNN_ARCHITECTURES), tuple(STRATEGIES), seed, settings)
    checkpoints = _cnn_checkpoint_directory(cnn_results / ".cnn_1d_artifact_checkpoints", signals, labels, fingerprint, device)
    historical = pd.read_csv(cnn_results / "cnn_1d_test_summary.csv").iloc[0]
    if tuple(historical[field] for field in ("Model", "Strategy")) != REFERENCE:
        raise ValueError("Le rapport du test ne désigne pas le résiduel sur données d’origine.")
    archived_model = root / historical["Model file"]
    if not archived_model.is_file():
        raise FileNotFoundError(archived_model)
    scores = pd.read_csv(cnn_results / "cnn_1d_validation_selection.csv")
    output = root / "models" / "f1_macro" / "cnn_1d"
    rows = []

    with keep_system_awake():
        for strategy in STRATEGIES:
            print(f"Réglage au F1 macro · {strategy}", flush=True)
            records = {}
            for name in CNN_ARCHITECTURES:
                stem = f"cnn_1d_{ARCHITECTURE_NAMES[name]}_{STRATEGY_NAMES[strategy]}"
                checkpoint = checkpoints / f"{stem}.json"
                path = archived_model if (name, strategy) == REFERENCE else output / f"{stem}.pt"
                data = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.is_file() else {}
                records[name] = (path, checkpoint, data)

            pending = [name for name, (_, _, data) in records.items() if not data]
            if pending:
                selected = _select_epochs(signals, labels, strategy, pending, seed=seed, device=device, **settings)
                for name, (epochs, histories, _) in selected.items():
                    _, checkpoint, data = records[name]
                    data.update(_tuning_record(epochs, histories))
                    _save_record(checkpoint, data)

            training = None
            for name, (path, checkpoint, data) in records.items():
                archived = (name, strategy) == REFERENCE
                epochs = int(historical["Epochs"]) if archived else data["Epochs from tuning"]
                restored = path.is_file() and data.get("Model digest") == _file_hash(path)
                if not archived and not restored:
                    if training is None:
                        training = _training_data(signals, labels, strategy, seed)
                    print(f"Réajustement · {name} · {strategy} · {epochs} époques", flush=True)
                    model, _ = _fit(
                        CNN_ARCHITECTURES[name], training, epochs=epochs, batch_size=settings["batch_size"],
                        learning_rate=settings["learning_rate"], seed=seed, device=device,
                    )
                    save_cnn_1d(model, path)
                    del model
                elif archived:
                    print(f"Résiduel sur données d’origine évalué au test · {epochs} époques", flush=True)
                model = load_cnn_1d(path)
                predicted = predict_cnn_1d(model, signals[:4])
                if model.architecture != name or len(predicted) != 4 or not np.isin(predicted, range(5)).all():
                    raise ValueError(f"CNN incompatible après rechargement : {path}")
                data["Model digest"] = _file_hash(path)
                _save_record(checkpoint, data)
                rows.append({
                    "Model": name,
                    "Strategy": strategy,
                    "Epochs": epochs,
                    "Epochs from tuning": data["Epochs from tuning"],
                    "Inner best epochs": ", ".join(map(str, data["Inner best epochs"])),
                    "Tuning F1 macro": data["Tuning F1 macro"],
                    "Model source": "Données d’origine, modèle évalué au test" if archived else "Réajusté au F1 macro",
                    "Model file": path.relative_to(root).as_posix(),
                })
            del training

    report = scores.merge(pd.DataFrame(rows), on=["Model", "Strategy"], how="outer", validate="one_to_one")
    if len(report) != len(CNN_ARCHITECTURES) * len(STRATEGIES) or report[["mean_f1", "Model file"]].isna().any().any():
        raise ValueError("Le rapport doit réunir les scores et les fichiers des six configurations.")
    return report.sort_values("mean_f1", ascending=False, ignore_index=True)


def update_f1_notebook(root):
    """Insérer les résultats de la sauvegarde dans le notebook 04."""
    import nbformat

    from .f2_notebooks import _render_cell

    results = root / "results"
    report = pd.read_csv(results / "cnn_1d" / "cnn_1d_model_selection.csv")
    path = root / "notebooks" / "04_CNN_1D.ipynb"
    notebook = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    _render_cell(cells["sauvegarde-cnn-1d-resultats"], results)
    indexed = report.set_index(["Model", "Strategy"])
    compact, residual = (int(indexed.at[name, "Epochs"]) for name in [
        ("Compact CNN 1D", "uniform"), ("Residual CNN 1D", "uniform"),
    ])
    original = indexed.loc[REFERENCE]
    paragraph = (
        f"Les **six configurations** disposent d’un fichier. "
        f"Pour les modèles augmentés, le réglage sur tout l’apprentissage retient "
        f"**{compact} époques** pour le compact et **{residual} époques** pour le résiduel. "
        f"Le résiduel sur données d’origine évalué au test a été entraîné pendant **{int(original['Epochs'])} époques**."
    )
    if original["Epochs"] != original["Epochs from tuning"]:
        paragraph += (
            f" La reproduction du réglage sur les trois plis retient "
            f"**{int(original['Epochs from tuning'])} époques** pour cette configuration. "
            "La colonne « Époques du modèle » indique la durée utilisée pour le fichier sauvegardé."
        )
    cells["sauvegarde-cnn-1d-bilan"]["source"] = [paragraph]
    nbformat.validate(nbformat.from_dict(notebook))
    _save_record(path, notebook, indent=1)


def main():
    from .run_f2_experiment import load_training

    root = Path(__file__).resolve().parents[1]
    signals, labels = load_training(root)
    report = save_f1_models(root, signals, labels)
    path = root / "results" / "cnn_1d" / "cnn_1d_model_selection.csv"
    report.to_csv(path, index=False)
    update_f1_notebook(root)
    print(f"Rapport des six CNN · {path.relative_to(root).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
