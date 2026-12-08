"""Générer les figures du prétraitement avec python -m scripts.preprocessing_figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .eda import EDA_PLOT_STYLE, export_figure, schematic_ecg
from .preprocessing import N_SAMPLES, SAMPLING_RATE_HZ

R_PEAK_THRESHOLD = 0.9


def sample_window(rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Échantillonner une fenêtre de dix secondes d'un ECG théorique."""
    time = np.arange(10 * rate) / rate
    return time, 0.15 + 1.25 * schematic_ecg(time % 0.8)


def plot_resampling(
    raw_time: np.ndarray, raw_signal: np.ndarray,
    time: np.ndarray, normalized_signal: np.ndarray,
) -> Figure:
    """Comparer un même extrait avant et après le rééchantillonnage et la normalisation."""
    figure, (raw_ax, normalized_ax) = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True, layout="constrained")
    for ax, times, samples, color, marker_size in (
        (raw_ax, raw_time, raw_signal, "#475569", 2.7),
        (normalized_ax, time, normalized_signal, "#2563eb", 4),
    ):
        visible = (times >= 0.31) & (times <= 0.46)
        ax.plot(1000 * times[visible], samples[visible], color=color, marker="o", markersize=marker_size)
        ax.grid(axis="y")
    raw_ax.set(title="Échantillonnage d’origine (360 Hz)", ylabel="Amplitude relative")
    normalized_ax.set(title="Rééchantillonné et normalisé (125 Hz)", ylabel="Amplitude normalisée", ylim=(-0.05, 1.05))
    figure.supxlabel("Temps dans la fenêtre (ms)")
    return figure


def r_peak_candidates(normalized_signal: np.ndarray) -> np.ndarray:
    """Repérer les indices des maxima locaux qui atteignent le seuil de sélection."""
    center = normalized_signal[1:-1]
    maxima = (center > normalized_signal[:-2]) & (center >= normalized_signal[2:])
    return np.flatnonzero(maxima & (center >= R_PEAK_THRESHOLD)) + 1


def plot_extraction(
    time: np.ndarray, normalized_signal: np.ndarray,
    peak_indices: np.ndarray, interval: float, segment: slice,
) -> Figure:
    """Montrer le seuil, les pics R candidats et le segment choisi pour l'exemple."""
    peak_times = time[peak_indices]
    start = time[segment.start]
    stop = time[segment.stop]
    visible = time <= 2.4
    visible_peaks = peak_indices[peak_times <= 2.4]

    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(time[visible], normalized_signal[visible], color="#2563eb", linewidth=1.5)
    ax.axhline(R_PEAK_THRESHOLD, color="#64748b", linestyle="--", linewidth=1, label="Seuil de 0,9")
    ax.scatter(
        time[visible_peaks], normalized_signal[visible_peaks], color="#b45309",
        zorder=3, label="Pics R candidats",
    )
    ax.axvspan(start, stop, color="#2563eb", alpha=0.13, label=f"Segment extrait ({stop - start:.2f} s)")
    ax.annotate(
        "", xy=(peak_times[1], 1.08), xytext=(peak_times[0], 1.08),
        arrowprops={"arrowstyle": "<->", "color": "#334155"},
    )
    ax.text(np.mean(peak_times[:2]), 1.11, f"Intervalle R–R ({interval:.2f} s)", ha="center", color="#334155")
    ax.set(
        xlim=(0, 2.4), ylim=(-0.04, 1.21),
        xlabel="Temps dans la fenêtre (s)", ylabel="Amplitude normalisée",
        title="Des pics R candidats au segment extrait",
    )
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncols=3, frameon=False)
    return figure


def plot_zero_padding(segment: np.ndarray) -> Figure:
    """Illustrer le remplissage du segment théorique jusqu'à la taille du CSV."""
    extracted_count = len(segment)
    padding_count = N_SAMPLES - extracted_count
    samples = np.arange(1, N_SAMPLES + 1)
    padded_signal = np.pad(segment, (0, padding_count))
    boundary = extracted_count + 0.5

    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(
        samples, padded_signal, color="#2563eb", linewidth=1.5,
        label=f"Segment extrait ({extracted_count} échantillons)",
    )
    ax.axvspan(
        boundary, N_SAMPLES, color="#64748b", alpha=0.15,
        label=f"Zéros ajoutés ({padding_count} échantillons)",
    )
    ax.axvline(boundary, color="#64748b", linestyle="--", linewidth=1)
    ax.set(
        xlim=(1, N_SAMPLES), ylim=(-0.04, 1.12),
        xlabel="Numéro d’échantillon", ylabel="Amplitude normalisée",
        title=f"Remplissage à {N_SAMPLES} échantillons",
        xticks=[1, 40, 80, 120, 160, N_SAMPLES],
    )
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncols=2, frameon=False)
    return figure


def main() -> None:
    """Exporter les trois schémas du prétraitement dans visualizations/eda."""
    root = Path(__file__).resolve().parents[1]
    figure_dir = root / "visualizations" / "eda"
    plt.rcParams.update(EDA_PLOT_STYLE)

    raw_time, raw_signal = sample_window(360)
    time, signal = sample_window(SAMPLING_RATE_HZ)
    normalized_signal = (signal - signal.min()) / np.ptp(signal)
    peak_indices = r_peak_candidates(normalized_signal)
    interval = float(np.median(np.diff(time[peak_indices])))
    start = int(peak_indices[1])
    segment_samples = round(1.2 * interval * SAMPLING_RATE_HZ)
    segment = slice(start, start + segment_samples)

    export_figure(
        plot_resampling(raw_time, raw_signal, time, normalized_signal),
        figure_dir / "reechantillonnage_normalisation.png", show=False,
    )
    export_figure(
        plot_extraction(time, normalized_signal, peak_indices, interval, segment),
        figure_dir / "extraction_battements.png", show=False,
    )
    export_figure(plot_zero_padding(normalized_signal[segment]), figure_dir / "exemples_remplissage.png", show=False)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
