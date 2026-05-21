from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .config import SMOOTHED_SIGNAL_FIELD


@dataclass(frozen=True)
class AvaH5Data:
    path: Path
    times: np.ndarray
    neuron_ids: np.ndarray
    signal: np.ndarray
    intervals: np.ndarray
    coordinates: np.ndarray
    metadata: dict[str, Any]


def load_ava_h5_data(
    h5_path: str | Path,
    *,
    signal_source: str = "green",
    signal_field: str = SMOOTHED_SIGNAL_FIELD,
) -> AvaH5Data:
    """Load activity, light intervals, and centered median neuron coordinates from H5."""

    if signal_field != SMOOTHED_SIGNAL_FIELD:
        raise ValueError(
            "AVA alignment must use the original H5 smoothed signal field "
            f"{SMOOTHED_SIGNAL_FIELD!r}; got {signal_field!r}"
        )

    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"H5 file not found: {path}")

    pivot_key = f"data_loader/dataframes/{signal_source}/pivots/{signal_field}"
    table_key = f"data_loader/dataframes/{signal_source}/ori_dataframe/table"
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"
    coord_keys = [
        "data_loader/metadata/cx",
        "data_loader/metadata/cy",
        "data_loader/metadata/cz",
    ]

    with h5py.File(path, "r") as h5f:
        for key in [interval_key, *coord_keys]:
            if key not in h5f:
                raise KeyError(f"Missing required H5 dataset: {key}")

        times, neuron_ids, signal = _load_signal_matrix(
            h5f,
            pivot_key=pivot_key,
            table_key=table_key,
            signal_field=signal_field,
        )
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)
        coordinates, coordinate_meta = _load_centered_median_coordinates(
            h5f,
            expected_neurons=neuron_ids.shape[0],
            coord_keys=coord_keys,
        )

    return AvaH5Data(
        path=path,
        times=times,
        neuron_ids=neuron_ids,
        signal=signal,
        intervals=intervals,
        coordinates=coordinates,
        metadata={
            "signal_source": signal_source,
            "signal_field": signal_field,
            "pivot_key": pivot_key,
            "table_key": table_key,
            "interval_key": interval_key,
            **coordinate_meta,
        },
    )


def _load_signal_matrix(
    h5f: h5py.File,
    *,
    pivot_key: str,
    table_key: str,
    signal_field: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pivot_key in h5f:
        pivot = h5f[pivot_key]
        times = np.asarray(pivot["axis1"][:], dtype=np.float32)
        neuron_ids = np.asarray(pivot["block0_items_level1"][:], dtype=np.int64)
        signal = np.asarray(pivot["block0_values"][:], dtype=np.float32)
        return times, neuron_ids, _forward_fill_columns(signal)

    if table_key not in h5f:
        raise KeyError(f"Missing signal pivot and table: {pivot_key}, {table_key}")

    table = h5f[table_key]
    if table.dtype.names is None or signal_field not in table.dtype.names:
        available = list(table.dtype.names or ())
        raise KeyError(
            f"Missing signal field {signal_field!r} in {table_key}. available={available}"
        )

    times_col = np.asarray(table["time"][:], dtype=np.float64)
    ids_col = np.asarray(table["id"][:], dtype=np.float64)
    signal_col = np.asarray(table[signal_field][:], dtype=np.float32)

    finite_time = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col))
    unique_times = np.unique(times_col[finite_time]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))
    if unique_times.size == 0 or unique_ids.size == 0:
        raise ValueError(f"No usable times or neuron IDs in {table_key}")

    signal = np.full((unique_times.shape[0], unique_ids.shape[0]), np.nan, dtype=np.float32)
    rows = finite_time & valid_id & np.isfinite(signal_col)
    row_times = times_col[rows].astype(np.float32)
    row_ids = np.round(ids_col[rows]).astype(np.int64)
    row_values = signal_col[rows].astype(np.float32)

    time_idx = np.searchsorted(unique_times, row_times)
    id_idx = np.searchsorted(unique_ids, row_ids)
    in_bounds = (
        (time_idx >= 0)
        & (time_idx < unique_times.shape[0])
        & (id_idx >= 0)
        & (id_idx < unique_ids.shape[0])
    )
    valid_lookup = (
        in_bounds
        & np.isclose(unique_times[np.clip(time_idx, 0, unique_times.shape[0] - 1)], row_times)
        & (unique_ids[np.clip(id_idx, 0, unique_ids.shape[0] - 1)] == row_ids)
    )
    signal[time_idx[valid_lookup], id_idx[valid_lookup]] = row_values[valid_lookup]
    return unique_times, unique_ids, _forward_fill_columns(signal)


def _load_centered_median_coordinates(
    h5f: h5py.File,
    *,
    expected_neurons: int,
    coord_keys: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    coord_arrays = [np.asarray(h5f[key][:], dtype=np.float32) for key in coord_keys]
    shapes = {arr.shape for arr in coord_arrays}
    if len(shapes) != 1:
        raise ValueError(
            "Coordinate array shapes do not match: "
            + ", ".join(f"{key}={arr.shape}" for key, arr in zip(coord_keys, coord_arrays))
        )
    if any(arr.ndim != 2 for arr in coord_arrays):
        raise ValueError(
            "Coordinate arrays must be 2D [neuron, frame]: "
            + ", ".join(f"{key}={arr.shape}" for key, arr in zip(coord_keys, coord_arrays))
        )
    row_count = int(coord_arrays[0].shape[0])
    if row_count != int(expected_neurons):
        raise ValueError(
            f"Coordinate neuron count {row_count} does not match signal neuron count "
            f"{expected_neurons}. No explicit coordinate-ID map is available in this H5."
        )

    finite_ratios = []
    for arr in coord_arrays:
        finite_ratios.append(float(np.isfinite(arr).mean()))
    coords_nt3 = np.stack(coord_arrays, axis=2).astype(np.float32)
    frame_centers = _nanmedian(coords_nt3, axis=0, keepdims=True).astype(np.float32)
    centered = (coords_nt3 - frame_centers).astype(np.float32)
    coordinates = _nanmedian(centered, axis=1).astype(np.float32)
    finite_rows = np.isfinite(coordinates).all(axis=1)
    if not bool(finite_rows.all()):
        bad = np.flatnonzero(~finite_rows).tolist()
        raise ValueError(f"Non-finite centered median coordinates for neuron rows: {bad}")

    return coordinates, {
        "coordinate_keys": coord_keys,
        "coordinate_shape": [list(arr.shape) for arr in coord_arrays],
        "coordinate_finite_ratio": finite_ratios,
        "coordinate_aggregation": "per_frame_centered_nanmedian_over_time",
        "coordinate_centering": "subtract per-frame population median of cx/cy/cz",
        "coordinate_qc": _coordinate_qc(
            raw_coordinates=coords_nt3,
            centered_coordinates=centered,
            aggregated_coordinates=coordinates,
        ),
        "coordinate_id_alignment": "metadata row order assumed to match signal neuron order",
    }


def _coordinate_qc(
    *,
    raw_coordinates: np.ndarray,
    centered_coordinates: np.ndarray,
    aggregated_coordinates: np.ndarray,
) -> dict[str, Any]:
    raw = np.asarray(raw_coordinates, dtype=np.float32)
    centered = np.asarray(centered_coordinates, dtype=np.float32)
    aggregated = np.asarray(aggregated_coordinates, dtype=np.float32)
    abs_std_xyz = _robust_std(raw, axis=1)
    centered_std_xyz = _robust_std(centered, axis=1)
    abs_jitter = _rms_xyz(abs_std_xyz)
    centered_jitter = _rms_xyz(centered_std_xyz)
    frame_centers = _nanmedian(raw, axis=0)
    cloud_drift = _rms_xyz(np.nanstd(frame_centers, axis=0))
    nearest_neighbor = _nearest_neighbor_distances(aggregated)
    nn_median = _finite_percentile(nearest_neighbor, 50)
    centered_median = _finite_percentile(centered_jitter, 50)
    ratio = (
        centered_median / nn_median
        if centered_median is not None and nn_median is not None and nn_median > 0.0
        else None
    )

    return {
        "definition": (
            "Coordinate quality control for using per-frame centered median coordinates. "
            "Jitter is the per-neuron robust temporal coordinate variability; nearest-neighbor "
            "distance is measured on the final aggregated coordinates."
        ),
        "abs_jitter_rms_median": _finite_percentile(abs_jitter, 50),
        "abs_jitter_rms_p90": _finite_percentile(abs_jitter, 90),
        "abs_jitter_rms_p95": _finite_percentile(abs_jitter, 95),
        "centered_jitter_rms_median": centered_median,
        "centered_jitter_rms_p90": _finite_percentile(centered_jitter, 90),
        "centered_jitter_rms_p95": _finite_percentile(centered_jitter, 95),
        "cloud_drift_rms": _json_float(cloud_drift),
        "nearest_neighbor_distance_median": nn_median,
        "nearest_neighbor_distance_p10": _finite_percentile(nearest_neighbor, 10),
        "jitter_to_nearest_neighbor_median": _json_float(ratio),
        "status": _coordinate_qc_status(ratio),
        "status_thresholds": {
            "stable_lt": 0.5,
            "caution_lt": 0.8,
            "coordinate_unstable_gte": 0.8,
        },
    }


def _robust_std(x: np.ndarray, *, axis: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    med = _nanmedian(arr, axis=axis, keepdims=True)
    mad = _nanmedian(np.abs(arr - med), axis=axis)
    robust = (1.4826 * mad).astype(np.float32)
    std = np.nanstd(arr, axis=axis).astype(np.float32)
    return np.where(np.isfinite(robust) & (robust > 1e-8), robust, std).astype(np.float32)


def _rms_xyz(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return np.sqrt(np.nansum(arr * arr, axis=-1)).astype(np.float32)


def _nearest_neighbor_distances(coordinates: np.ndarray) -> np.ndarray:
    coords = np.asarray(coordinates, dtype=np.float32)
    finite_rows = np.isfinite(coords).all(axis=1)
    distances = np.full((coords.shape[0],), np.nan, dtype=np.float32)
    valid = coords[finite_rows]
    if valid.shape[0] < 2:
        return distances
    delta = valid[:, None, :] - valid[None, :, :]
    d = np.sqrt(np.sum(delta * delta, axis=2)).astype(np.float32)
    np.fill_diagonal(d, np.inf)
    distances[finite_rows] = np.min(d, axis=1)
    return distances


def _finite_percentile(values: np.ndarray, percentile: float) -> float | None:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return _json_float(np.nanpercentile(finite, float(percentile)))


def _json_float(value: float | np.floating | None) -> float | None:
    if value is None:
        return None
    out = float(value)
    return out if np.isfinite(out) else None


def _coordinate_qc_status(ratio: float | None) -> str:
    if ratio is None or not np.isfinite(float(ratio)):
        return "insufficient_data"
    if ratio < 0.5:
        return "stable"
    if ratio < 0.8:
        return "caution"
    return "coordinate_unstable"


def _nanmedian(x: np.ndarray, *, axis: int, keepdims: bool = False) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(x, axis=axis, keepdims=keepdims)


def _forward_fill_columns(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    if out.ndim != 2:
        raise ValueError(f"signal matrix must be 2D, got shape={out.shape}")
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        finite_idx = np.flatnonzero(np.isfinite(col))
        if finite_idx.size == 0:
            col[:] = 0.0
            continue
        first = int(finite_idx[0])
        col[:first] = 0.0
        last_seen = np.maximum.accumulate(
            np.where(np.isfinite(col), np.arange(col.shape[0]), first)
        )
        col[:] = col[last_seen]
    return out
