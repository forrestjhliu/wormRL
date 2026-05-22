from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

from .config import SMOOTHED_SIGNAL_FIELD
from .coordinates import summarize_first_complete_frame_coordinates


DEFAULT_LIGHT_INTERVAL_KEY = "data_loader/highlight_data/light_on_interval_in_volume"
DEFAULT_COORDINATE_KEYS = (
    "data_loader/metadata/cx",
    "data_loader/metadata/cy",
    "data_loader/metadata/cz",
)


@dataclass(frozen=True)
class AlignmentH5Data:
    path: Path
    times: np.ndarray
    neuron_ids: np.ndarray
    signal: np.ndarray
    intervals: np.ndarray
    coordinates: np.ndarray
    metadata: dict[str, Any]


AvaH5Data = AlignmentH5Data


def load_ava_h5_data(
    h5_path: str | Path,
    *,
    signal_source: str = "green",
    signal_field: str = SMOOTHED_SIGNAL_FIELD,
) -> AlignmentH5Data:
    """Load one AVA-alignment H5, enforcing use of original smoothed_signals."""

    return load_alignment_h5_data(
        h5_path,
        signal_source=signal_source,
        signal_field=signal_field,
        require_smoothed_signal=True,
    )


def load_alignment_h5_data(
    h5_path: str | Path,
    *,
    signal_source: str = "green",
    signal_field: str = SMOOTHED_SIGNAL_FIELD,
    interval_key: str = DEFAULT_LIGHT_INTERVAL_KEY,
    coordinate_keys: Sequence[str] = DEFAULT_COORDINATE_KEYS,
    require_smoothed_signal: bool = True,
) -> AlignmentH5Data:
    """Load activity, light intervals, and first-complete-frame coordinates from H5."""

    if require_smoothed_signal and signal_field != SMOOTHED_SIGNAL_FIELD:
        raise ValueError(
            "AVA alignment must use the original H5 smoothed signal field "
            f"{SMOOTHED_SIGNAL_FIELD!r}; got {signal_field!r}"
        )

    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"H5 file not found: {path}")

    pivot_key = f"data_loader/dataframes/{signal_source}/pivots/{signal_field}"
    table_key = f"data_loader/dataframes/{signal_source}/ori_dataframe/table"
    coord_keys = tuple(str(key) for key in coordinate_keys)

    with h5py.File(path, "r") as h5f:
        for key in [interval_key, *coord_keys]:
            if key not in h5f:
                raise KeyError(f"Missing required H5 dataset: {key}")

        times, neuron_ids, signal = load_signal_matrix(
            h5f,
            pivot_key=pivot_key,
            table_key=table_key,
            signal_field=signal_field,
        )
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)
        coordinate_arrays = [np.asarray(h5f[key][:], dtype=np.float32) for key in coord_keys]
        coordinate_summary = summarize_first_complete_frame_coordinates(
            coordinate_arrays,
            coordinate_keys=coord_keys,
            expected_neurons=neuron_ids.shape[0],
        )

    return AlignmentH5Data(
        path=path,
        times=times,
        neuron_ids=neuron_ids,
        signal=signal,
        intervals=intervals,
        coordinates=coordinate_summary.coordinates,
        metadata={
            "signal_source": signal_source,
            "signal_field": signal_field,
            "pivot_key": pivot_key,
            "table_key": table_key,
            "interval_key": interval_key,
            **coordinate_summary.metadata,
        },
    )


def load_signal_matrix(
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
        return times, neuron_ids, forward_fill_columns(signal)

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
    return unique_times, unique_ids, forward_fill_columns(signal)


def forward_fill_columns(x: np.ndarray) -> np.ndarray:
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
