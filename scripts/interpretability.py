"""Charger les références au F3 et expliquer leurs prédictions MIT-BIH."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .cnn import ResidualCNN1D, load_cnn_1d
from .cnn_2d import load_cnn_2d, to_scalograms
from .f2_protocol import SEED
from .preprocessing import CLASS_CODES, SAMPLING_RATE_HZ, effective_signal_lengths
from .notebook_display import LABELS
from .resnet18_final import load_resnet18
from .resnet18_report import final_test_ranking


TARGETS = (1, 3)


def selected_references(root):
    """Reprendre les cinq finalistes dans l’ordre du test commun du notebook 06."""
    ranking, labels, predictions = final_test_ranking(root / "results")
    families = {
        "XGBoost": "Classique",
        "Random forest": "Classique",
        "Residual CNN 1D": "CNN 1D",
        "ResNet-18 ECG": "CNN 2D",
    }
    names = ranking["Model"].replace(LABELS).replace({"ResNet-18 ECG": "ResNet-18"})
    ranking["Famille"] = ranking["Model"].map(families)
    ranking["Groupe"] = names + " · " + ranking["Strategy"].map(LABELS)
    ranking.index.name = "Rang au test"
    return ranking, labels, predictions


def load_cnn(reference, path):
    """Utiliser les données d’entrée et le dernier bloc spatial de chaque architecture."""
    if reference["Famille"] == "CNN 1D":
        model = load_cnn_1d(path)
        layer = model.features[-1].activation if isinstance(model, ResidualCNN1D) else model.features
        return model, layer, None
    if reference["Model"] == "ResNet-18 ECG":
        model, cwt = load_resnet18(path)
        return model, model.stages[-1], cwt
    model, cwt = load_cnn_2d(path)
    return model, model.features, cwt


def cnn_inputs(signals, cwt=None):
    values = signals if cwt is None else to_scalograms(signals, **cwt)
    return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32).unsqueeze(1)


@torch.inference_mode()
def cnn_probabilities(model, inputs, batch_size=256):
    """Calculer les probabilités en évaluation et borner la taille des lots."""
    return torch.cat([model(batch).softmax(dim=1) for batch in inputs.split(batch_size)]).numpy()


def grad_cam(model, layer, inputs, targets):
    """Calculer Grad-CAM à partir des logits et conserver la taille native de la carte."""
    activations = []

    def capture(_, _inputs, output):
        activations.append(output)

    hook = layer.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            logits = model(inputs.detach().requires_grad_(True))
            targets = torch.tensor(targets, dtype=torch.long, device=logits.device)
            score = logits.gather(1, targets[:, None]).sum()
            (gradient,) = torch.autograd.grad(score, activations[0])
    finally:
        hook.remove()

    with torch.no_grad():
        spatial_axes = tuple(range(2, gradient.ndim))
        weights = gradient.mean(dim=spatial_axes, keepdim=True)
        raw = (weights * activations[0]).sum(dim=1, keepdim=True).relu()
        mode = "linear" if inputs.ndim == 3 else "bilinear"
        resized = F.interpolate(raw, size=inputs.shape[2:], mode=mode, align_corners=False)
        maximum = raw.flatten(start_dim=1).amax(dim=1).reshape(len(raw), *([1] * (raw.ndim - 1)))
        normalized = resized / torch.where(maximum > 0, maximum, 1)
    return raw.squeeze(1).numpy(), normalized.squeeze(1).numpy()


def shared_cases(labels, predicted, *, per_group=2):
    """Tirer des lignes de test reproductibles en prenant le CNN 1D comme référence."""
    rows = []
    rng = np.random.default_rng(SEED)
    for target in TARGETS:
        groups = (
            ("Détection correcte", (labels == target) & (predicted == target)),
            ("Anomalie classée N", (labels == target) & (predicted == 0)),
            ("Fausse alerte sur N", (labels == 0) & (predicted == target)),
        )
        for description, mask in groups:
            pool = np.flatnonzero(mask)
            chosen = rng.choice(pool, size=min(len(pool), per_group), replace=False)
            rows.extend({
                "Ligne": int(index), "Cas selon le CNN 1D": description,
                "Cible": CLASS_CODES[target], "Classe réelle": CLASS_CODES[labels[index]],
                "Prédiction du CNN 1D": CLASS_CODES[predicted[index]],
                "Effectif du groupe au test": len(pool),
            } for index in chosen)
    return pd.DataFrame(rows).set_index("Ligne")


def stratified_cases(labels, *, per_class=64):
    """Fixer un échantillon de test commun pour les synthèses des modèles classiques."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(labels == target) for target in TARGETS]
    return np.concatenate([rng.choice(group, size=min(len(group), per_class), replace=False) for group in groups])


def cam_summary(signals, maps, labels, predicted):
    """Décrire les cartes par classe sans moyenner des tracés décalés."""
    temporal = maps if maps.ndim == 2 else maps.sum(axis=1)
    padding = np.arange(signals.shape[1]) >= effective_signal_lengths(signals)[:, None]
    mass = temporal.sum(axis=1)
    tail_fraction = np.divide(
        (temporal * padding).sum(axis=1), mass,
        out=np.full(len(mass), np.nan), where=mass > 0,
    )
    details = pd.DataFrame({
        "Classe réelle": [CLASS_CODES[code] for code in labels],
        "Issue": np.where(predicted == labels, "Correct", np.where(predicted == 0, "Classé N", "Autre erreur")),
        "Carte positive": mass > 0,
        "Maximum ECG": 1_000 * signals.argmax(axis=1) / SAMPLING_RATE_HZ,
        "Part de la carte en fin de tracé": 100 * tail_fraction,
        "Part du tracé en zéros terminaux": 100 * padding.mean(axis=1),
    })
    return details.groupby(["Classe réelle", "Issue"]).agg(**{
        "Battements": ("Carte positive", "size"),
        "Cartes positives": ("Carte positive", "sum"),
        "Maximum ECG · médiane (ms)": ("Maximum ECG", "median"),
        "Maximum ECG · Q1 (ms)": ("Maximum ECG", lambda values: values.quantile(0.25)),
        "Maximum ECG · Q3 (ms)": ("Maximum ECG", lambda values: values.quantile(0.75)),
        "Carte dans les zéros terminaux · médiane (%)": ("Part de la carte en fin de tracé", "median"),
        "Tracé en zéros terminaux · médiane (%)": ("Part du tracé en zéros terminaux", "median"),
    })
