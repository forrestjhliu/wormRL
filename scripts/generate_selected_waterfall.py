"""Generate a publication-ready selected-neuron activity waterfall.

The figure selects neurons with the strongest event-window response to light
stimulation and plots their smoothed activity as vertically offset traces.
It writes a vector PDF for LaTeX manuscripts and a PNG preview for quick
inspection. No interactive display is used.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / "_matplotlib_config"))

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator
import numpy as np


SESSION_DIR = ROOT / "outputs" / "closed_loop_data" / "post_analyze_full_20260519_21-59-46"
H5_PATH = SESSION_DIR / "data_loader_saved.h5"
FIG_DIR = ROOT / "thesis" / "figures" / "wormrl"
OUTPUT_PDF = FIG_DIR / "20260519_21_selected_light_response_waterfall.pdf"
OUTPUT_PNG = FIG_DIR / "20260519_21_selected_light_response_waterfall.png"

SIGNAL_SOURCE = "green"
SIGNAL_FIELD = "smoothed_signals"
TOP_N = 36
BEFORE_FRAMES = 15
AFTER_FRAMES = 25
TRACE_OFFSET = 3.2
TRACE_SCALE = 0.85


def configure_style() -> None:
    plt.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "stix",
            "font.family": "STIXGeneral",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "ytick.minor.size": 2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax: plt.Axes, *, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", direction="in", top=False, right=False)
    ax.minorticks_on()
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    if grid:
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", alpha=0.3, color="gray", linewidth=0.6)


def fill_missing_columns(mat: np.ndarray) -> np.ndarray:
    out = np.asarray(mat, dtype=np.float32).copy()
    x = np.arange(out.shape[0], dtype=np.float32)
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        valid = np.isfinite(col)
        if not np.any(valid):
            out[:, col_idx] = 0.0
        elif not np.all(valid):
            out[:, col_idx] = np.interp(x, x[valid], col[valid]).astype(np.float32)
    return out


def robust_zscore_columns(mat: np.ndarray) -> np.ndarray:
    median = np.nanmedian(mat, axis=0)
    q25 = np.nanpercentile(mat, 25, axis=0)
    q75 = np.nanpercentile(mat, 75, axis=0)
    scale = (q75 - q25) / 1.349
    fallback = np.nanstd(mat, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
    z = (mat - median) / scale
    return np.clip(z, -3.0, 3.0).astype(np.float32)


def load_signal_matrix(
    h5_path: Path,
    source: str = SIGNAL_SOURCE,
    signal_field: str = SIGNAL_FIELD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table_key = f"data_loader/dataframes/{source}/ori_dataframe/table"
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"

    with h5py.File(h5_path, "r") as h5f:
        table = h5f[table_key]
        if table.dtype.names is None or signal_field not in table.dtype.names:
            available = list(table.dtype.names or ())
            raise KeyError(f"Missing {signal_field!r} in {table_key}. available={available}")
        times_col = np.asarray(table["time"][:], dtype=np.float64)
        ids_col = np.asarray(table["id"][:], dtype=np.float64)
        signal_col = np.asarray(table[signal_field][:], dtype=np.float32)
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)

    finite_time = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col)) & (ids_col >= 0)
    unique_times = np.unique(times_col[finite_time]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))

    time_to_idx = {float(t): idx for idx, t in enumerate(unique_times.tolist())}
    id_to_col = {int(neuron_id): idx for idx, neuron_id in enumerate(unique_ids.tolist())}
    signal = np.full((unique_times.shape[0], unique_ids.shape[0]), np.nan, dtype=np.float32)

    valid = finite_time & valid_id & np.isfinite(signal_col)
    for t_raw, id_raw, value in zip(times_col[valid], ids_col[valid], signal_col[valid]):
        signal[time_to_idx[float(t_raw)], id_to_col[int(round(float(id_raw)))]] = float(value)

    return unique_times, unique_ids, fill_missing_columns(signal), intervals


def light_response_scores(
    times: np.ndarray,
    z_signal: np.ndarray,
    intervals: np.ndarray,
    before_frames: int = BEFORE_FRAMES,
    after_frames: int = AFTER_FRAMES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    responses = []
    for start, end in intervals:
        start_idx = int(np.searchsorted(times, float(start), side="left"))
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)
        before_slice = slice(start_idx - before_frames, start_idx)
        after_slice = slice(end_idx + 1, end_idx + 1 + after_frames)
        if before_slice.start < 0 or after_slice.stop > z_signal.shape[0]:
            continue
        before = np.nanmean(z_signal[before_slice], axis=0)
        after = np.nanmean(z_signal[after_slice], axis=0)
        responses.append(after - before)

    if not responses:
        raise ValueError("No valid light events with complete before/after windows.")

    response_matrix = np.asarray(responses, dtype=np.float32)
    mean_response = np.nanmean(response_matrix, axis=0)
    response_std = np.nanstd(response_matrix, axis=0, ddof=1)
    sem = response_std / np.sqrt(max(1, response_matrix.shape[0]))
    score = np.abs(mean_response) / (sem + 1e-6)
    return score, mean_response, response_matrix


def select_neurons(
    neuron_ids: np.ndarray,
    score: np.ndarray,
    mean_response: np.ndarray,
    top_n: int = TOP_N,
) -> tuple[np.ndarray, np.ndarray]:
    top_cols = np.argsort(score)[-top_n:]
    # Negative-to-positive ordering gives a stable, interpretable vertical order.
    top_cols = top_cols[np.argsort(mean_response[top_cols])]
    return neuron_ids[top_cols], top_cols


def plot_selected_waterfall() -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    times, neuron_ids, signal, intervals = load_signal_matrix(H5_PATH)
    z_signal = robust_zscore_columns(signal)
    score, mean_response, _responses = light_response_scores(times, z_signal, intervals)
    selected_ids, selected_cols = select_neurons(neuron_ids, score, mean_response)

    fig, ax = plt.subplots(figsize=(7, 5))

    for start, end in intervals:
        ax.axvspan(float(start), float(end), color="#4d4d4d", alpha=0.10, lw=0, zorder=0)
        ax.axvline(float(start), color="#4d4d4d", alpha=0.24, lw=0.45, zorder=0)
        ax.axvline(float(end), color="#4d4d4d", alpha=0.18, lw=0.35, zorder=0)

    colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(selected_cols)))
    offsets = np.arange(len(selected_cols), dtype=np.float32) * TRACE_OFFSET

    for rank, (neuron_id, col_idx, color, offset) in enumerate(
        zip(selected_ids, selected_cols, colors, offsets)
    ):
        trace = z_signal[:, col_idx] * TRACE_SCALE + offset
        ax.plot(times, trace, color=color, lw=1.1, alpha=0.88, zorder=2)
        ax.fill_between(times, offset, trace, color=color, alpha=0.08, linewidth=0, zorder=1)

    style_axis(ax, grid=False)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Selected neuron ID")
    tick_step = max(1, len(selected_ids) // 8)
    tick_idx = np.arange(0, len(selected_ids), tick_step)
    ax.set_yticks(offsets[tick_idx])
    ax.set_yticklabels([str(int(neuron_id)) for neuron_id in selected_ids[tick_idx]])
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.set_ylim(-TRACE_OFFSET, float(offsets[-1] + TRACE_OFFSET))

    light_proxy = Patch(facecolor="#4d4d4d", alpha=0.10, edgecolor="none", label="Light stimulation")
    trace_proxy = Line2D([0], [0], color="#1b9e77", lw=1.5, label=f"Top {len(selected_cols)} responses")
    ax.legend(
        handles=[trace_proxy, light_proxy],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        frameon=False,
        handlelength=2.0,
        borderaxespad=0.0,
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_PDF, format="pdf", bbox_inches="tight", dpi=300)
    plt.savefig(OUTPUT_PNG, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"Saved vector figure: {OUTPUT_PDF.relative_to(ROOT)}")
    print(f"Saved preview image: {OUTPUT_PNG.relative_to(ROOT)}")
    print("Selected neuron IDs:", ", ".join(str(int(neuron_id)) for neuron_id in selected_ids))


if __name__ == "__main__":
    plot_selected_waterfall()
