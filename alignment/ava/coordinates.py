from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CoordinateSummary:
    coordinates: np.ndarray
    metadata: dict[str, Any]


def summarize_first_complete_frame_coordinates(
    coord_arrays: Sequence[np.ndarray],
    *,
    coordinate_keys: Sequence[str],
    expected_neurons: int | None = None,
) -> CoordinateSummary:
    """Use the first frame with finite cx/cy/cz coordinates for every neuron."""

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
    complete_by_frame = np.isfinite(coords_nt3).all(axis=(0, 2))
    complete_frames = np.flatnonzero(complete_by_frame)
    if complete_frames.size == 0:
        finite_counts = np.isfinite(coords_nt3).all(axis=2).sum(axis=0)
        best_frame = int(np.argmax(finite_counts)) if finite_counts.size else None
        best_count = int(finite_counts[best_frame]) if best_frame is not None else 0
        raise ValueError(
            "No complete coordinate frame found: every frame has at least one "
            "non-finite neuron coordinate. "
            f"Best frame={best_frame}, finite_neurons={best_count}/{row_count}."
        )

    selected_frame = int(complete_frames[0])
    coordinates = coords_nt3[:, selected_frame, :].astype(np.float32, copy=True)

    return CoordinateSummary(
        coordinates=coordinates,
        metadata={
            "coordinate_keys": keys,
            "coordinate_shape": [list(arr.shape) for arr in arrays],
            "coordinate_finite_ratio": finite_ratios,
            "coordinate_aggregation": "first_complete_frame",
            "coordinate_centering": "none",
            "coordinate_selected_frame": selected_frame,
            "coordinate_complete_frame_count": int(complete_frames.size),
            "coordinate_frame_count": int(coords_nt3.shape[1]),
            "coordinate_complete_frame_definition": (
                "first frame where every neuron has finite cx/cy/cz coordinates"
            ),
            "coordinate_qc": coordinate_qc(
                raw_coordinates=coords_nt3,
                aggregated_coordinates=coordinates,
                selected_frame=selected_frame,
                complete_by_frame=complete_by_frame,
            ),
            "coordinate_id_alignment": "metadata row order assumed to match signal neuron order",
        },
    )


def coordinate_qc(
    *,
    raw_coordinates: np.ndarray,
    aggregated_coordinates: np.ndarray,
    selected_frame: int,
    complete_by_frame: np.ndarray,
) -> dict[str, Any]:
    raw = np.asarray(raw_coordinates, dtype=np.float32)
    aggregated = np.asarray(aggregated_coordinates, dtype=np.float32)
    frame_complete = np.asarray(complete_by_frame, dtype=bool).reshape(-1)
    finite_neurons_per_frame = np.isfinite(raw).all(axis=2).sum(axis=0)
    nearest_neighbor = nearest_neighbor_distances(aggregated)

    return {
        "definition": (
            "Coordinate quality control for using the first complete coordinate frame. "
            "A complete frame has finite cx/cy/cz coordinates for every neuron."
        ),
        "selected_frame": int(selected_frame),
        "frame_count": int(raw.shape[1]),
        "complete_frame_count": int(frame_complete.sum()),
        "first_complete_frame": int(selected_frame),
        "selected_frame_finite_neuron_count": int(finite_neurons_per_frame[int(selected_frame)]),
        "total_neuron_count": int(raw.shape[0]),
        "nearest_neighbor_distance_median": finite_percentile(nearest_neighbor, 50),
        "nearest_neighbor_distance_p10": finite_percentile(nearest_neighbor, 10),
        "status": "ok",
    }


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


def nanmedian_no_warning(x: np.ndarray, *, axis: int, keepdims: bool = False) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(x, axis=axis, keepdims=keepdims)
