"""Pure full-recording PCA diagnostics for AVA association.

This script intentionally fits PCA on the full raw recording. It is for asking
whether the dominant population PCs are tightly associated with AVA, not for
auditing the exact PCA basis used during training.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


DEFAULT_SOURCE = "green"
DEFAULT_SIGNAL_FIELD = "all_raw_signals"
H5_PATH: Path = Path(r"outputs\closed_loop_data\post_analyze_full_20260519_21-59-46\data_loader_saved.h5")  # Manually set data_loader_saved.h5 path, or pass --h5-path.
AVA_ID: int = 3  # Manually set the stable AVA neuron ID, or pass --ava-id.
OUTPUT_DIR: Path = Path("outputs/PCA/20260519_w4")  


def load_signal_matrix(
    h5_path: Path,
    source: str = DEFAULT_SOURCE,
    signal_field: str = DEFAULT_SIGNAL_FIELD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a time-major signal matrix and stable neuron IDs from data_loader H5."""
    pivot_key = f"data_loader/dataframes/{source}/pivots/{signal_field}"
    table_key = f"data_loader/dataframes/{source}/ori_dataframe/table"

    with h5py.File(h5_path, "r") as h5f:
        if pivot_key in h5f:
            pivot = h5f[pivot_key]
            times = np.asarray(pivot["axis1"][:], dtype=np.float32)
            signal = np.asarray(pivot["block0_values"][:], dtype=np.float32)
            if "block0_items_level1" in pivot:
                neuron_ids = np.asarray(pivot["block0_items_level1"][:], dtype=np.int64)
            elif "block0_items_label1" in pivot:
                neuron_ids = np.asarray(pivot["block0_items_label1"][:], dtype=np.int64)
            elif "axis0_label1" in pivot and pivot["axis0_label1"].shape[0] == signal.shape[1]:
                neuron_ids = np.asarray(pivot["axis0_label1"][:], dtype=np.int64)
            else:
                neuron_ids = np.arange(signal.shape[1], dtype=np.int64)
            return times, neuron_ids, signal

        if table_key not in h5f:
            raise KeyError(f"Missing both {pivot_key!r} and {table_key!r}")
        table = h5f[table_key]
        if table.dtype.names is None or signal_field not in table.dtype.names:
            available = list(table.dtype.names or ())
            raise KeyError(f"Missing signal field {signal_field!r} in {table_key}. available={available}")

        times_col = np.asarray(table["time"][:], dtype=np.float64)
        ids_col = np.asarray(table["id"][:], dtype=np.float64)
        signal_col = np.asarray(table[signal_field][:], dtype=np.float32)

    finite_time = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col)) & (ids_col >= 0)
    unique_times = np.unique(times_col[finite_time]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))
    signal = np.full((unique_times.shape[0], unique_ids.shape[0]), np.nan, dtype=np.float32)

    rows = finite_time & valid_id & np.isfinite(signal_col)
    row_times = times_col[rows].astype(np.float32)
    row_ids = np.round(ids_col[rows]).astype(np.int64)
    row_values = signal_col[rows].astype(np.float32)

    time_idx = np.searchsorted(unique_times, row_times)
    id_idx = np.searchsorted(unique_ids, row_ids)
    valid_lookup = (
        (time_idx >= 0)
        & (time_idx < unique_times.shape[0])
        & (id_idx >= 0)
        & (id_idx < unique_ids.shape[0])
        & np.isclose(unique_times[np.clip(time_idx, 0, unique_times.shape[0] - 1)], row_times)
        & (unique_ids[np.clip(id_idx, 0, unique_ids.shape[0] - 1)] == row_ids)
    )
    signal[time_idx[valid_lookup], id_idx[valid_lookup]] = row_values[valid_lookup]
    return unique_times, unique_ids, signal


def fill_missing_by_column_mean(x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Fill non-finite signal values with per-neuron means before PCA."""
    x = np.asarray(x, dtype=np.float32)
    missing = ~np.isfinite(x)
    meta = {
        "missing_values": int(missing.sum()),
        "missing_fraction": float(missing.sum() / max(1, x.size)),
    }
    if not missing.any():
        return x.copy(), meta

    filled = x.copy()
    filled[missing] = np.nan
    col_mean = np.nanmean(filled, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0).astype(np.float32)
    row_idx, col_idx = np.where(np.isnan(filled))
    filled[row_idx, col_idx] = col_mean[col_idx]
    filled = np.nan_to_num(filled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return filled, meta


def finite_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    if int(finite.sum()) < 3:
        return float("nan")
    xs = x[finite] - float(np.mean(x[finite]))
    ys = y[finite] - float(np.mean(y[finite]))
    denom = float(np.sqrt(np.sum(xs * xs) * np.sum(ys * ys)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(xs * ys) / denom)


def fit_full_pca(signal: np.ndarray, n_components: int) -> tuple[PCA, np.ndarray]:
    n_components = int(min(max(1, n_components), signal.shape[0], signal.shape[1]))
    pca = PCA(n_components=n_components, random_state=0)
    scores = pca.fit_transform(signal).astype(np.float32)
    return pca, scores


def compute_diagnostics(
    pca: PCA,
    scores: np.ndarray,
    signal: np.ndarray,
    neuron_ids: np.ndarray,
    ava_id: int,
) -> tuple[list[dict[str, Any]], np.ndarray, int]:
    matches = np.flatnonzero(np.asarray(neuron_ids, dtype=np.int64) == int(ava_id))
    if matches.size == 0:
        raise ValueError(f"ava_id={ava_id} was not found. Available ID sample: {neuron_ids[:20].tolist()}")
    ava_col = int(matches[0])

    ava_raw = signal[:, ava_col].astype(np.float32)
    ava_mean = float(np.mean(ava_raw))
    ava_std = float(np.std(ava_raw))
    if not np.isfinite(ava_std) or ava_std <= 1e-8:
        ava_std = 1.0
    ava_z = ((ava_raw - ava_mean) / ava_std).astype(np.float32)

    components = np.asarray(pca.components_, dtype=np.float32)
    explained = np.asarray(pca.explained_variance_ratio_, dtype=np.float32)
    cumulative = np.cumsum(explained)

    rows: list[dict[str, Any]] = []
    for pc_idx in range(components.shape[0]):
        weights = components[pc_idx]
        denom = float(np.sum(weights * weights))
        ava_loading_pct = (
            float((float(weights[ava_col]) ** 2) / denom * 100.0)
            if denom > 0.0
            else float("nan")
        )
        corr = finite_corr(ava_z, scores[:, pc_idx])
        rows.append(
            {
                "pc": int(pc_idx + 1),
                "explained_variance_percent": float(explained[pc_idx] * 100.0),
                "cumulative_explained_variance_percent": float(cumulative[pc_idx] * 100.0),
                "ava_loading": float(weights[ava_col]),
                "ava_loading_percentage": ava_loading_pct,
                "ava_pc_corr": corr,
                "ava_pc_abs_corr": float(abs(corr)) if np.isfinite(corr) else float("nan"),
            }
        )
    return rows, ava_z, ava_col


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "pc",
        "explained_variance_percent",
        "cumulative_explained_variance_percent",
        "ava_loading",
        "ava_loading_percentage",
        "ava_pc_corr",
        "ava_pc_abs_corr",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_figures(
    output_dir: Path,
    rows: list[dict[str, Any]],
    times: np.ndarray,
    ava_z: np.ndarray,
    scores: np.ndarray,
    ava_id: int,
    signal_field: str,
) -> list[str]:
    figure_paths: list[Path] = []
    pcs = np.asarray([row["pc"] for row in rows], dtype=np.int32)
    ava_pct = np.asarray([row["ava_loading_percentage"] for row in rows], dtype=np.float32)
    explained = np.asarray([row["explained_variance_percent"] for row in rows], dtype=np.float32)
    abs_corr = np.asarray([row["ava_pc_abs_corr"] for row in rows], dtype=np.float32)

    plt.figure(figsize=(10, 5))
    plt.bar(pcs, ava_pct, color="#2878b5", alpha=0.85, label="AVA loading percentage")
    plt.plot(pcs, explained, color="#c82423", marker="o", linewidth=1.6, label="Explained variance")
    plt.xlabel("Principal component")
    plt.ylabel("Percent")
    plt.title(f"AVA {ava_id} percentage in full-data PCs ({signal_field})")
    plt.xticks(pcs)
    plt.legend()
    plt.tight_layout()
    path = output_dir / "ava_loading_percentage_by_pc.png"
    plt.savefig(path, dpi=220)
    figure_paths.append(path)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(pcs, abs_corr, color="#4c956c", alpha=0.9)
    plt.xlabel("Principal component")
    plt.ylabel("|corr(AVA z, PC score)|")
    plt.title(f"AVA {ava_id} correlation with full-data PC scores ({signal_field})")
    plt.xticks(pcs)
    finite_corr_values = abs_corr[np.isfinite(abs_corr)]
    corr_upper = float(np.max(finite_corr_values)) if finite_corr_values.size else 0.05
    plt.ylim(0.0, min(1.0, max(0.05, corr_upper * 1.15)))
    plt.tight_layout()
    path = output_dir / "ava_pc_abs_correlation.png"
    plt.savefig(path, dpi=220)
    figure_paths.append(path)
    plt.close()

    if scores.shape[1] >= 2:
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(scores[:, 0], scores[:, 1], c=ava_z, s=12, alpha=0.75, cmap="viridis")
        plt.colorbar(sc, label=f"AVA {ava_id} z-score")
        plt.xlabel("PC1 score")
        plt.ylabel("PC2 score")
        plt.title(f"Full-data PCA scores colored by AVA ({signal_field})")
        plt.tight_layout()
        path = output_dir / "pc1_pc2_colored_by_ava.png"
        plt.savefig(path, dpi=220)
        figure_paths.append(path)
        plt.close()

    plot_pcs = min(3, scores.shape[1])
    if plot_pcs > 0:
        fig, axes = plt.subplots(plot_pcs + 1, 1, figsize=(12, 2.4 * (plot_pcs + 1)), sharex=True)
        axes = np.asarray(axes).reshape(-1)
        axes[0].plot(times, ava_z, color="#222222", linewidth=1.0)
        axes[0].set_ylabel("AVA z")
        axes[0].set_title(f"AVA {ava_id} and top PC score time series")
        for idx in range(plot_pcs):
            z = scores[:, idx]
            z_std = float(np.std(z))
            z_plot = (z - float(np.mean(z))) / z_std if z_std > 1e-8 else z - float(np.mean(z))
            axes[idx + 1].plot(times, z_plot, linewidth=1.0, label=f"PC{idx + 1}")
            axes[idx + 1].set_ylabel(f"PC{idx + 1} z")
        axes[-1].set_xlabel("Frame/time")
        fig.tight_layout()
        path = output_dir / "ava_and_top_pc_timeseries.png"
        fig.savefig(path, dpi=220)
        figure_paths.append(path)
        plt.close(fig)
    return [str(path) for path in figure_paths]


def run_analysis(
    h5_path: Path,
    ava_id: int,
    n_components: int,
    output_dir: Path,
    source: str = DEFAULT_SOURCE,
    signal_field: str = DEFAULT_SIGNAL_FIELD,
) -> dict[str, Any]:
    times, neuron_ids, raw_signal = load_signal_matrix(h5_path, source=source, signal_field=signal_field)
    signal, fill_meta = fill_missing_by_column_mean(raw_signal)
    pca, scores = fit_full_pca(signal, n_components=n_components)
    rows, ava_z, ava_col = compute_diagnostics(pca, scores, signal, neuron_ids, ava_id=ava_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "ava_pca_diagnostics.csv"
    json_path = output_dir / "ava_pca_diagnostics.json"
    write_csv(csv_path, rows)
    figure_paths = save_figures(
        output_dir,
        rows,
        times,
        ava_z,
        scores,
        ava_id=ava_id,
        signal_field=signal_field,
    )

    summary = {
        "h5_path": str(h5_path),
        "source": source,
        "signal_field": signal_field,
        "analysis": "full_recording_pca",
        "definition": {
            "ava_loading_percentage": "component[pc, ava_col]^2 / sum_j component[pc, j]^2 * 100",
            "ava_pc_corr": "Pearson correlation between full-recording AVA z-score and PC score",
            "ava_zscore": "z-score over the same full recording used for PCA",
        },
        "frames": int(signal.shape[0]),
        "neurons": int(signal.shape[1]),
        "ava_id": int(ava_id),
        "ava_col": int(ava_col),
        "n_components": int(len(rows)),
        **fill_meta,
        "diagnostics": rows,
        "outputs": {
            "csv": str(csv_path),
            "json": str(json_path),
            "figures": figure_paths,
        },
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze AVA association with full-recording raw PCA components."
    )
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=H5_PATH,
        help="Path to data_loader_saved.h5. Overrides H5_PATH at the top of this file.",
    )
    parser.add_argument(
        "--ava-id",
        type=int,
        default=AVA_ID,
        help="Stable AVA neuron ID in the H5 neuron IDs. Overrides AVA_ID at the top of this file.",
    )
    parser.add_argument("--n-components", type=int, default=10, help="Number of PCs to fit and report")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE, help="H5 signal source, usually green")
    parser.add_argument(
        "--signal-field",
        type=str,
        default=DEFAULT_SIGNAL_FIELD,
        help="H5 signal field. Default matches the SAC raw training signal.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for CSV, JSON, and figures. Overrides OUTPUT_DIR at the top of this file.",
    )
    args = parser.parse_args()
    if args.h5_path is None:
        parser.error("Set H5_PATH at the top of utils/ava_pca.py, or pass --h5-path.")
    if args.ava_id is None:
        parser.error("Set AVA_ID at the top of utils/ava_pca.py, or pass --ava-id.")
    return args


def main() -> None:
    args = parse_args()
    summary = run_analysis(
        h5_path=args.h5_path,
        ava_id=args.ava_id,
        n_components=args.n_components,
        output_dir=args.output_dir,
        source=args.source,
        signal_field=args.signal_field,
    )
    print(f"[done] frames={summary['frames']}, neurons={summary['neurons']}, ava_col={summary['ava_col']}")
    print(f"[done] csv: {summary['outputs']['csv']}")
    print(f"[done] json: {summary['outputs']['json']}")


if __name__ == "__main__":
    main()
