"""Figures du notebook d’interprétabilité des battements ECG."""

import matplotlib.pyplot as plt
import numpy as np

from .preprocessing import SAMPLING_RATE_HZ, effective_signal_lengths


def _time(signal):
    return 1_000 * np.arange(len(signal)) / SAMPLING_RATE_HZ


def _draw_signal(axis, signal):
    time = _time(signal)
    (length,) = effective_signal_lengths(signal[None, :])
    axis.plot(time, signal, color="#183450", linewidth=1.2)
    if length < len(signal):
        axis.axvspan(time[length], time[-1], color="#65798c", alpha=0.15)
    axis.set(xlim=(time[0], time[-1]), ylabel="Amplitude")


def minirocket_figure(signal, feature, response, ppv, shap_value, target, line, predicted):
    time = _time(signal)
    above = response > feature["Seuil"]
    figure, (trace, filtered) = plt.subplots(2, 1, figsize=(9, 3.8), sharex=True, layout="constrained")
    trace.set_title(
        f"Ligne {line} · cible {target} · prédiction {predicted}\n"
        f"Filtre {feature['Filtre']} · dilatation {feature['Dilatation']} · "
        f"PPV {ppv:.1%} · SHAP {shap_value:+.3f}"
    )
    _draw_signal(trace, signal)
    filtered.plot(time, response, color="#2367a3", label="Réponse du filtre")
    filtered.axhline(feature["Seuil"], color="#c66820", linestyle="--", label="Seuil appris")
    filtered.scatter(time[above], response[above], color="#c66820", s=9, label="Dépassement")
    filtered.set(xlabel="Temps (ms)", ylabel="Réponse")
    filtered.legend(loc="upper right", fontsize=8)
    return figure


def tree_shap_figure(name, ranks):
    figure, axes = plt.subplots(1, len(ranks), figsize=(8.5, 3.8), squeeze=False, layout="constrained")
    for axis, (target, (indices, weights, count)) in zip(axes.flat, ranks.items(), strict=True):
        labels = [f"Variable {index}" for index in indices]
        axis.barh(labels, weights, color="#2367a3")
        axis.invert_yaxis()
        axis.set(xlabel="Moyenne des |SHAP|", title=f"Classe réelle {target} · {count} battements", xlim=(0, None))
    figure.suptitle(name)
    return figure


def grad_cam_1d_figure(signals, maps, titles, target):
    rows = (len(signals) + 1) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(10, 2.45 * rows), squeeze=False, layout="constrained")
    axes = list(axes.flat)
    colors = None
    for axis, signal, cam, title in zip(axes[:len(signals)], signals, maps, titles, strict=True):
        time = _time(signal)
        colors = axis.imshow(
            cam[None], extent=(time[0], time[-1], -0.07, 1.07),
            cmap="YlOrRd", vmin=0, vmax=1, aspect="auto", interpolation="nearest", alpha=0.72,
        )
        _draw_signal(axis, signal)
        axis.set(title=title, xlabel="Temps (ms)", ylim=(-0.07, 1.07))
    for axis in axes[len(signals):]:
        axis.set_visible(False)
    figure.colorbar(colors, ax=axes[:len(signals)], label="Grad-CAM normalisé", location="right", shrink=0.8)
    figure.suptitle(f"Grad-CAM 1D · {target}")
    return figure


def grad_cam_2d_figure(signals, inputs, maps, titles, cwt):
    figure, axes = plt.subplots(
        2, len(signals), figsize=(3.45 * len(signals), 4.3), squeeze=False,
        gridspec_kw={"height_ratios": [1, 2.1]}, sharex="col", layout="constrained",
    )
    frequencies = np.asarray(cwt["frequencies_hz"])
    heatmap = None
    for index, (signal, scalogram, cam, title) in enumerate(zip(signals, inputs, maps, titles, strict=True)):
        time = _time(signal)
        trace, spectrum = axes[:, index]
        _draw_signal(trace, signal)
        trace.set_title(title, fontsize=9)
        spectrum.pcolormesh(time, frequencies, scalogram, shading="nearest", cmap="Greys")
        heatmap = spectrum.pcolormesh(
            time, frequencies, cam, shading="nearest", cmap="magma", vmin=0, vmax=1, alpha=0.65 * cam,
        )
        spectrum.set(xlabel="Temps (ms)", ylabel="Fréquence (Hz)", xlim=(time[0], time[-1]))
    figure.colorbar(heatmap, ax=axes[1].tolist(), label="Grad-CAM normalisé", location="right", shrink=0.85)
    return figure
