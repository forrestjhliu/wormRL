"""Generate publication-style thesis figures for the WormRL AVA results.

The script is intentionally self-contained so the figures under
``thesis/figures/wormrl`` can be regenerated from the H5 and JSON analysis
artifacts without manually exporting from interactive HTML.

By default the Matplotlib style requests LaTeX text rendering. If the local
machine has no LaTeX executable, the first render attempt fails and the script
falls back to Matplotlib mathtext unless ``--strict-usetex`` is supplied.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / "_matplotlib_config"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import AutoMinorLocator
import numpy as np


FIG_DIR = ROOT / "thesis" / "figures" / "wormrl"
SESSION_21 = ROOT / "outputs" / "closed_loop_data" / "post_analyze_full_20260519_21-59-46"
SESSION_23 = ROOT / "outputs" / "closed_loop_data" / "post_analyze_full_20260519_23-35-01"
PCA_W4 = ROOT / "outputs" / "PCA" / "20260519_w4" / "ava_pca_diagnostics.json"
PCA_W5 = ROOT / "outputs" / "PCA" / "20260519_w5" / "ava_pca_diagnostics.json"

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "wormrl_blue_white_red",
    ["#2166ac", "#f7f7f7", "#b2182b"],
)
LIGHT_CMAP = ListedColormap(["#f7f7f7", "#b2182b"])

COLORS = {
    "deep_blue": "#1f4e79",
    "brick_red": "#b2182b",
    "forest_green": "#1b7837",
    "muted_orange": "#d95f02",
    "slate": "#4d6274",
    "purple": "#7570b3",
    "gray": "#7a7a7a",
}

PHASE_COLORS = {
    "train/pre-RL": COLORS["muted_orange"],
    "gap": COLORS["gray"],
    "RL test": COLORS["brick_red"],
    "naive baseline": COLORS["deep_blue"],
}


def configure_matplotlib(usetex: bool) -> None:
    """Apply global publication-style Matplotlib settings."""

    plt.rcParams.update(
        {
            "text.usetex": bool(usetex),
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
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
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    if usetex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


def style_axis(ax: plt.Axes, *, grid: bool = False, minor: bool = True) -> None:
    """Apply common axis styling."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", direction="in", top=False, right=False)
    if minor:
        ax.minorticks_on()
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    if grid:
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", alpha=0.3, color="gray", linewidth=0.6)


def style_twin_axis(ax: plt.Axes) -> None:
    """Style a secondary y-axis while keeping the visual frame minimal."""

    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", direction="in", top=False, right=True)
    ax.minorticks_on()
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def fill_missing_columns(mat: np.ndarray) -> np.ndarray:
    out = np.asarray(mat, dtype=np.float32).copy()
    x = np.arange(out.shape[0], dtype=np.float32)
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        good = np.isfinite(col)
        if not np.any(good):
            out[:, col_idx] = 0.0
        elif not np.all(good):
            out[:, col_idx] = np.interp(x, x[good], col[good]).astype(np.float32)
    return out


def robust_zscore_columns(mat: np.ndarray) -> np.ndarray:
    x = np.asarray(mat, dtype=np.float32)
    median = np.nanmedian(x, axis=0)
    q25 = np.nanpercentile(x, 25, axis=0)
    q75 = np.nanpercentile(x, 75, axis=0)
    scale = (q75 - q25) / 1.349
    std = np.nanstd(x, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, std)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
    return np.clip((x - median) / scale, -3.0, 3.0).astype(np.float32)


def load_green_signal_matrices(
    session_dir: Path,
    fields: tuple[str, ...] = ("all_raw_signals", "smoothed_signals"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    h5_path = session_dir / "data_loader_saved.h5"
    table_key = "data_loader/dataframes/green/ori_dataframe/table"
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"

    with h5py.File(h5_path, "r") as h5f:
        table = h5f[table_key]
        available = set(table.dtype.names or ())
        missing = [field for field in fields if field not in available]
        if missing:
            raise KeyError(f"Missing fields in {h5_path}: {missing}; available={sorted(available)}")
        times_col = np.asarray(table["time"][:], dtype=np.float64)
        ids_col = np.asarray(table["id"][:], dtype=np.float64)
        field_cols = {field: np.asarray(table[field][:], dtype=np.float32) for field in fields}
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)

    finite_time = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col)) & (ids_col >= 0)
    unique_times = np.unique(times_col[finite_time]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))
    time_to_idx = {float(t): idx for idx, t in enumerate(unique_times.tolist())}
    id_to_col = {int(neuron_id): idx for idx, neuron_id in enumerate(unique_ids.tolist())}

    matrices: dict[str, np.ndarray] = {}
    base_valid = finite_time & valid_id
    for field, values in field_cols.items():
        mat = np.full((unique_times.shape[0], unique_ids.shape[0]), np.nan, dtype=np.float32)
        valid = base_valid & np.isfinite(values)
        for t_raw, id_raw, val in zip(times_col[valid], ids_col[valid], values[valid]):
            t_idx = time_to_idx[float(t_raw)]
            col_idx = id_to_col[int(round(float(id_raw)))]
            mat[t_idx, col_idx] = float(val)
        matrices[field] = fill_missing_columns(mat)

    return unique_times, unique_ids, intervals, matrices


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def light_vector(times: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    light = np.zeros(times.shape[0], dtype=np.float32)
    for start, end in intervals:
        light[(times >= float(start)) & (times <= float(end))] = 1.0
    return light


def add_phase_lines(ax: plt.Axes, summary: dict) -> None:
    ymin, ymax = ax.get_ylim()
    for key, color in [
        ("train_cutoff_frame", COLORS["deep_blue"]),
        ("rl_test_start_frame", COLORS["purple"]),
        ("rl_test_end_frame", COLORS["purple"]),
        ("naive_baseline_start_frame", COLORS["deep_blue"]),
    ]:
        value = summary.get(key)
        if value is not None:
            ax.axvline(float(value), color=color, linestyle="--", lw=1.5, alpha=0.85)
    ax.set_ylim(ymin, ymax)


def percent_label(text: str) -> str:
    percent = r"\%" if plt.rcParams["text.usetex"] else "%"
    return text.replace("%", percent)


def save_figure(fig: plt.Figure, output_path: Path, *, rect: list[float] | None = None) -> None:
    plt.tight_layout(rect=rect, pad=0.45)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_light_axis(ax: plt.Axes, times: np.ndarray, intervals: np.ndarray, summary: dict) -> None:
    ax.imshow(
        light_vector(times, intervals)[None, :],
        aspect="auto",
        interpolation="nearest",
        extent=[float(times[0]), float(times[-1]), 0, 1],
        cmap=LIGHT_CMAP,
        vmin=0,
        vmax=1,
    )
    ax.set_yticks([])
    ax.set_ylabel("Light", fontsize=12)
    ax.tick_params(axis="x", labelbottom=False, length=0)
    add_phase_lines(ax, summary)
    style_axis(ax, grid=False, minor=False)


def plot_waterfall_single(
    times: np.ndarray,
    intervals: np.ndarray,
    zmat: np.ndarray,
    order: np.ndarray,
    summary: dict,
    title: str,
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(7.1, 4.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.17, 1.0], hspace=0.15)
    ax_light = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1], sharex=ax_light)

    plot_light_axis(ax_light, times, intervals, summary)
    image = ax.imshow(
        zmat[:, order].T,
        aspect="auto",
        interpolation="nearest",
        cmap=DIVERGING_CMAP,
        vmin=-2.5,
        vmax=2.5,
        extent=[float(times[0]), float(times[-1]), 0, len(order)],
    )
    add_phase_lines(ax, summary)
    style_axis(ax, grid=False, minor=True)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Frame", fontsize=12)
    ax.set_ylabel("Neuron order", fontsize=12)

    cbar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.035)
    cbar.set_label("Robust z-score", fontsize=12)
    cbar.ax.tick_params(labelsize=10, direction="in")
    save_figure(fig, output_path, rect=[0.0, 0.0, 1.0, 0.96])


def plot_waterfall_pair(
    times: np.ndarray,
    intervals: np.ndarray,
    raw_z: np.ndarray,
    smooth_z: np.ndarray,
    order: np.ndarray,
    summary: dict,
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(7.1, 6.1))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.14, 1.0, 1.0], hspace=0.34)
    ax_light = fig.add_subplot(gs[0])
    ax_raw = fig.add_subplot(gs[1], sharex=ax_light)
    ax_smooth = fig.add_subplot(gs[2], sharex=ax_light)

    plot_light_axis(ax_light, times, intervals, summary)
    images = []
    for ax, zmat, title in [
        (ax_raw, raw_z, "Raw green-channel activity"),
        (ax_smooth, smooth_z, "Smoothed green-channel activity"),
    ]:
        image = ax.imshow(
            zmat[:, order].T,
            aspect="auto",
            interpolation="nearest",
            cmap=DIVERGING_CMAP,
            vmin=-2.5,
            vmax=2.5,
            extent=[float(times[0]), float(times[-1]), 0, len(order)],
        )
        images.append(image)
        add_phase_lines(ax, summary)
        style_axis(ax, grid=False, minor=True)
        ax.set_title(title, fontsize=14)
        ax.set_ylabel("Neuron order", fontsize=12)

    ax_raw.tick_params(axis="x", labelbottom=False)
    ax_smooth.set_xlabel("Frame", fontsize=12)
    cbar = fig.colorbar(images[-1], ax=[ax_raw, ax_smooth], pad=0.01, fraction=0.035)
    cbar.set_label("Robust z-score", fontsize=12)
    cbar.ax.tick_params(labelsize=10, direction="in")
    fig.suptitle("20260519-21 activity waterfall comparison", fontsize=14, y=0.985)
    save_figure(fig, output_path, rect=[0.0, 0.0, 1.0, 0.96])


def finite_float(value: object) -> float | None:
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return None
    return value_f if np.isfinite(value_f) else None


def plot_event_improvement(sessions: list[tuple[str, dict]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.0), sharex=False)
    all_values: list[float] = []
    for _, report in sessions:
        for event in report["event_effects"]:
            value = finite_float(event.get("improvement_before_to_after"))
            if value is not None:
                all_values.append(value)
    ylim = max(1.0, float(np.nanmax(np.abs(all_values))) if all_values else 1.0) * 1.12

    for ax, (label, report) in zip(axes, sessions):
        for phase, color in PHASE_COLORS.items():
            xs: list[int] = []
            ys: list[float] = []
            for event in report["event_effects"]:
                value = finite_float(event.get("improvement_before_to_after"))
                if event.get("phase") == phase and value is not None:
                    xs.append(int(event.get("event_index")))
                    ys.append(value)
            if xs:
                ax.scatter(
                    xs,
                    ys,
                    s=26,
                    color=color,
                    alpha=0.8,
                    edgecolors="k",
                    linewidths=0.35,
                    label=phase,
                    zorder=3,
                )
        ax.axhline(0, color="#202020", linestyle="--", lw=1.5, zorder=2)
        ax.set_ylim(-ylim, ylim)
        ax.set_ylabel(r"$\Delta_i^{\mathrm{AVA}}$", fontsize=12)
        ax.set_title(label, fontsize=14, loc="left")
        style_axis(ax, grid=True, minor=True)

        metrics = report["summary"]["key_metrics"]
        text = (
            rf"RL: $n={metrics['rl_event_count']}$, "
            rf"$\bar{{\Delta}}={metrics['rl_mean_improvement']:.3f}$, "
            rf"$R^+={metrics['rl_positive_improvement_ratio']:.3f}$"
        )
        naive_mean = metrics.get("naive_mean_improvement")
        if naive_mean is not None:
            text += (
                "\n"
                rf"Naive: $n={metrics['naive_event_count']}$, "
                rf"$\bar{{\Delta}}={naive_mean:.3f}$, "
                rf"$R^+={metrics['naive_positive_improvement_ratio']:.3f}$"
            )
        ax.text(1.02, 0.95, text, transform=ax.transAxes, ha="left", va="top", fontsize=9, clip_on=False)

    axes[-1].set_xlabel("Light event index", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("AVA event-level improvement after light stimulation", fontsize=14, y=0.995)
    save_figure(fig, output_path, rect=[0.0, 0.10, 0.78, 0.94])


def plot_pca_diagnostics(pca_files: list[tuple[str, Path]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=True)

    for ax, (label, json_path) in zip(axes, pca_files):
        report = load_json(json_path)
        diagnostics = report["diagnostics"]
        pcs = np.array([int(d["pc"]) for d in diagnostics])
        loading = np.array([float(d["ava_loading_percentage"]) for d in diagnostics])
        abs_corr = np.array([abs(float(d["ava_pc_corr"])) for d in diagnostics])
        explained = np.array([float(d["explained_variance_percent"]) for d in diagnostics])

        ax.bar(
            pcs - 0.16,
            loading,
            width=0.32,
            color=COLORS["deep_blue"],
            alpha=0.82,
            edgecolor="k",
            linewidth=0.35,
            label=percent_label("AVA loading (%)"),
            zorder=3,
        )
        ax.plot(
            pcs,
            explained,
            color=COLORS["slate"],
            lw=1.5,
            marker="s",
            markersize=4,
            markeredgecolor="k",
            markeredgewidth=0.35,
            alpha=0.8,
            label=percent_label("Explained variance (%)"),
            zorder=4,
        )
        ax.set_ylabel("Percent", fontsize=12)
        ax.set_title(label, fontsize=14, loc="left")
        style_axis(ax, grid=True, minor=True)

        ax2 = ax.twinx()
        ax2.plot(
            pcs + 0.16,
            abs_corr,
            color=COLORS["brick_red"],
            lw=2.0,
            marker="o",
            markersize=4.5,
            markeredgecolor="k",
            markeredgewidth=0.35,
            alpha=0.8,
            label=r"$|\mathrm{corr}(\mathrm{AVA}, \mathrm{PC})|$",
            zorder=5,
        )
        ax2.set_ylim(0, 1.02)
        ax2.set_ylabel("Absolute correlation", fontsize=12)
        style_twin_axis(ax2)

        if ax is axes[0]:
            handles, labels = ax.get_legend_handles_labels()
            handles2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(handles + handles2, labels + labels2, loc="upper right", frameon=False)

    axes[-1].set_xlabel("Principal component", fontsize=12)
    axes[-1].set_xticks(np.arange(1, 11))
    fig.suptitle("AVA contribution to full-recording PCA space", fontsize=14, y=0.995)
    save_figure(fig, output_path, rect=[0.0, 0.0, 1.0, 0.94])


def generate_all() -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    report21 = load_json(SESSION_21 / "ava_analyze_report.json")
    report23 = load_json(SESSION_23 / "ava_analyze_report.json")
    times, _ids, intervals, matrices = load_green_signal_matrices(SESSION_21)
    raw_z = robust_zscore_columns(matrices["all_raw_signals"])
    smooth_z = robust_zscore_columns(matrices["smoothed_signals"])
    order = np.argsort(np.nanargmax(smooth_z, axis=0))
    summary21 = report21["summary"]

    outputs = [
        FIG_DIR / "20260519_21_raw_waterfall.png",
        FIG_DIR / "20260519_21_smoothed_waterfall.png",
        FIG_DIR / "20260519_21_raw_vs_smoothed_waterfall.png",
        FIG_DIR / "20260519_ava_event_improvement.png",
        FIG_DIR / "20260519_ava_pca_diagnostics.png",
    ]

    plot_waterfall_single(
        times,
        intervals,
        raw_z,
        order,
        summary21,
        "20260519-21 raw green-channel waterfall",
        outputs[0],
    )
    plot_waterfall_single(
        times,
        intervals,
        smooth_z,
        order,
        summary21,
        "20260519-21 smoothed green-channel waterfall",
        outputs[1],
    )
    plot_waterfall_pair(times, intervals, raw_z, smooth_z, order, summary21, outputs[2])
    plot_event_improvement(
        [
            ("20260519-21, AVA id 3", report21),
            ("20260519-23, AVA id 1", report23),
        ],
        outputs[3],
    )
    plot_pca_diagnostics(
        [
            ("20260519-w4, AVA id 3", PCA_W4),
            ("20260519-w5, AVA id 1", PCA_W5),
        ],
        outputs[4],
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-usetex",
        action="store_true",
        help="Fail instead of falling back when the local LaTeX toolchain is unavailable.",
    )
    args = parser.parse_args()

    configure_matplotlib(usetex=True)
    try:
        outputs = generate_all()
        mode = "usetex"
    except Exception as exc:
        if args.strict_usetex:
            raise
        print(f"WARNING: LaTeX rendering failed; regenerating with Matplotlib mathtext fallback. Error: {exc}")
        plt.close("all")
        configure_matplotlib(usetex=False)
        outputs = generate_all()
        mode = "mathtext fallback"

    print(f"Generated {len(outputs)} figure(s) using {mode}:")
    for path in outputs:
        print(f"  {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
