from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CoordinateSummary:
    coordinates: np.ndarray
    metadata: dict[str, Any]


def summarize_centered_median_coordinates(
    coord_arrays: Sequence[np.ndarray],
    *,
    coordinate_keys: Sequence[str],
    expected_neurons: int | None = None,
) -> CoordinateSummary:
    """Summarize raw [neuron, frame] cx/cy/cz arrays as centered median coordinates."""

    arrays = [np.asarray(arr, dtype=np.float32) for arr in coord_arrays]
    keys = [str(key) for key in coordinate_keys]
    if len(arrays) != 3:
        raise ValueError(f"Expected cx/cy/cz arrays, got {len(arrays)} arrays")
    if len(keys) != len(arrays):
        raise ValueError(f"coordinate_keys length {len(keys)} does not match array count {len(arrays)}")

    shapes = {arr.shape for arr in arrays}
    if len(shapes) != 1:
        raise ValueError(
            "Coordinate array shapes do not match: "
            + ", ".join(f"{key}={arr.shape}" for key, arr in zip(keys, arrays))
        )
    if any(arr.ndim != 2 for arr in arrays):
        raise ValueError(
            "Coordinate arrays must be 2D [neuron, frame]: "
            + ", ".join(f"{key}={arr.shape}" for key, arr in zip(keys, arrays))
        )
    row_count = int(arrays[0].shape[0])
    if expected_neurons is not None and row_count != int(expected_neurons):
        raise ValueError(
            f"Coordinate neuron count {row_count} does not match signal neuron count "
            f"{expected_neurons}. No explicit coordinate-ID map is available in this H5."
        )

    finite_ratios = [float(np.isfinite(arr).mean()) for arr in arrays]
    coords_nt3 = np.stack(arrays, axis=2).astype(np.float32)
    frame_centers = nanmedian_no_warning(coords_nt3, axis=0, keepdims=True).astype(np.float32)
    centered = (coords_nt3 - frame_centers).astype(np.float32)
    coordinates = nanmedian_no_warning(centered, axis=1).astype(np.float32)
    finite_rows = np.isfinite(coordinates).all(axis=1)
    if not bool(finite_rows.all()):
        bad = np.flatnonzero(~finite_rows).tolist()
        raise ValueError(f"Non-finite centered median coordinates for neuron rows: {bad}")

    return CoordinateSummary(
        coordinates=coordinates,
        metadata={
            "coordinate_keys": keys,
            "coordinate_shape": [list(arr.shape) for arr in arrays],
            "coordinate_finite_ratio": finite_ratios,
            "coordinate_aggregation": "per_frame_centered_nanmedian_over_time",
            "coordinate_centering": "subtract per-frame population median of cx/cy/cz",
            "coordinate_qc": coordinate_qc(
                raw_coordinates=coords_nt3,
                centered_coordinates=centered,
                aggregated_coordinates=coordinates,
            ),
            "coordinate_id_alignment": "metadata row order assumed to match signal neuron order",
        },
    )


def coordinate_qc(
    *,
    raw_coordinates: np.ndarray,
    centered_coordinates: np.ndarray,
    aggregated_coordinates: np.ndarray,
) -> dict[str, Any]:
    raw = np.asarray(raw_coordinates, dtype=np.float32)
    centered = np.asarray(centered_coordinates, dtype=np.float32)
    aggregated = np.asarray(aggregated_coordinates, dtype=np.float32)
    abs_std_xyz = robust_std(raw, axis=1)
    centered_std_xyz = robust_std(centered, axis=1)
    abs_jitter = rms_xyz(abs_std_xyz)
    centered_jitter = rms_xyz(centered_std_xyz)
    frame_centers = nanmedian_no_warning(raw, axis=0)
    cloud_drift = rms_xyz(np.nanstd(frame_centers, axis=0))
    nearest_neighbor = nearest_neighbor_distances(aggregated)
    nn_median = finite_percentile(nearest_neighbor, 50)
    centered_median = finite_percentile(centered_jitter, 50)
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
        "abs_jitter_rms_median": finite_percentile(abs_jitter, 50),
        "abs_jitter_rms_p90": finite_percentile(abs_jitter, 90),
        "abs_jitter_rms_p95": finite_percentile(abs_jitter, 95),
        "centered_jitter_rms_median": centered_median,
        "centered_jitter_rms_p90": finite_percentile(centered_jitter, 90),
        "centered_jitter_rms_p95": finite_percentile(centered_jitter, 95),
        "cloud_drift_rms": json_float(cloud_drift),
        "nearest_neighbor_distance_median": nn_median,
        "nearest_neighbor_distance_p10": finite_percentile(nearest_neighbor, 10),
        "jitter_to_nearest_neighbor_median": json_float(ratio),
        "status": coordinate_qc_status(ratio),
        "status_thresholds": {
            "stable_lt": 0.5,
            "caution_lt": 0.8,
            "coordinate_unstable_gte": 0.8,
        },
    }


def robust_std(x: np.ndarray, *, axis: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    med = nanmedian_no_warning(arr, axis=axis, keepdims=True)
    mad = nanmedian_no_warning(np.abs(arr - med), axis=axis)
    robust = (1.4826 * mad).astype(np.float32)
    std = np.nanstd(arr, axis=axis).astype(np.float32)
    return np.where(np.isfinite(robust) & (robust > 1e-8), robust, std).astype(np.float32)


def rms_xyz(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return np.sqrt(np.nansum(arr * arr, axis=-1)).astype(np.float32)


def nearest_neighbor_distances(coordinates: np.ndarray) -> np.ndarray:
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


def finite_percentile(values: np.ndarray, percentile: float) -> float | None:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return json_float(np.nanpercentile(finite, float(percentile)))


def json_float(value: float | np.floating | None) -> float | None:
    if value is None:
        return None
    out = float(value)
    return out if np.isfinite(out) else None


def coordinate_qc_status(ratio: float | None) -> str:
    if ratio is None or not np.isfinite(float(ratio)):
        return "insufficient_data"
    if ratio < 0.5:
        return "stable"
    if ratio < 0.8:
        return "caution"
    return "coordinate_unstable"


def nanmedian_no_warning(x: np.ndarray, *, axis: int, keepdims: bool = False) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(x, axis=axis, keepdims=keepdims)
