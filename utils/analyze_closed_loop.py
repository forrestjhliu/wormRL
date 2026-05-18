"""Analyze a full closed-loop H5 recording and write an interactive report.

All parameters are imported from sac.config.AnalyzeConfig.
Edit sac/config.py to change experiment paths, cutoff times, etc.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import h5py

import numpy as np

try:
    import cupy as cp
except Exception:
    cp = None  # type: ignore[assignment]

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

try:
    from sac.config import DEFAULT_TRAIN_CONFIG as _train_cfg
except ImportError:
    import sys as _sys
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in _sys.path:
        _sys.path.insert(0, str(PROJECT_ROOT))
    from sac.config import DEFAULT_TRAIN_CONFIG as _train_cfg

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# w4 1397.0, 2009.0
# w5 1270.0, 1770.0

_EXPERIMENT_PATH = PROJECT_ROOT / r"outputs\closed_loop_data\20260507_w4"
_TRAIN_CUTOFF_TIME = 1397.0
_RL_INFERENCE_START_TIME = 2009.0

# Analysis-specific constants (not in TrainConfig)
_SIGNAL_FIELD = "smoothed_signals"
_REWARD_HORIZON = int(3 * _train_cfg.fps)
_DIST_ROLLING_WINDOW = int(25 * _train_cfg.fps)
_EVENT_BEFORE_FRAMES = int(_train_cfg.analysis_event_before_frames)
_EVENT_AFTER_FRAMES = int(_train_cfg.analysis_event_after_frames)
_LAG_SWEEP_MAX_FRAMES = int(60 * _train_cfg.fps)
_LIGHT_END_PC_WINDOW = int(30 * _train_cfg.fps)

PC_COLORS = ("#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#f59e0b", "#0891b2")
PHASE_LABELS = {
    "train/pre-RL": "data collection",
    "gap": "gap",
    "RL test": "RL inference",
}
PHASE_COLORS = {
    "train/pre-RL": "#d97706",
    "gap": "#475569",
    "RL test": "#b91c1c",
}
PHASE_LINE_COLORS = {
    "train/pre-RL": "#7c2d12",
    "gap": "#1e293b",
    "RL test": "#7f1d1d",
}


def gpu_available() -> bool:
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


_GPU_AVAILABLE = gpu_available()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value_f = float(value)
        return value_f if np.isfinite(value_f) else None
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    return value


def find_input_html(folder: Path) -> Path:
    preferred = folder / "green_waterfall_plot_smoothed.html"
    if preferred.exists():
        return preferred

    html_files = sorted(folder.glob("*.html"))
    if not html_files:
        raise FileNotFoundError(f"No HTML file found in {folder}")
    smoothed = [path for path in html_files if "smoothed" in path.name]
    return smoothed[0] if smoothed else html_files[0]


def find_h5_for_folder(folder: Path) -> Path:
    preferred = folder / "data_loader_saved.h5"
    if preferred.exists():
        return preferred

    h5_files = sorted(folder.glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No H5 file found in {folder}")
    return max(h5_files, key=lambda p: p.stat().st_size)


def parse_number(value: Any) -> float | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.reshape(-1)[0]
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return None
    return value_f if np.isfinite(value_f) else None


def manual_boundaries(
    times: np.ndarray,
    train_cutoff_time: float,
    rl_start_time: float,
    stack_frames: int,
) -> tuple[int, float, float, dict[str, Any]]:
    train_cutoff_frame = parse_number(train_cutoff_time)
    rl_start_frame = parse_number(rl_start_time)
    if train_cutoff_frame is None:
        raise ValueError("Please set _TRAIN_CUTOFF_TIME at the top of this file.")
    if rl_start_frame is None:
        raise ValueError("Please set _RL_INFERENCE_START_TIME at the top of this file.")
    if rl_start_frame < train_cutoff_frame:
        raise ValueError(
            "_RL_INFERENCE_START_TIME must be greater than or equal to _TRAIN_CUTOFF_TIME."
        )
    if train_cutoff_frame < float(times[0]) or train_cutoff_frame > float(times[-1]):
        raise ValueError(
            f"_TRAIN_CUTOFF_TIME={train_cutoff_frame} is outside the recording time range "
            f"[{float(times[0])}, {float(times[-1])}]."
        )
    if rl_start_frame < float(times[0]) or rl_start_frame > float(times[-1]):
        raise ValueError(
            f"_RL_INFERENCE_START_TIME={rl_start_frame} is outside the recording time range "
            f"[{float(times[0])}, {float(times[-1])}]."
        )

    training_frames = int(np.searchsorted(times, train_cutoff_frame, side="right"))
    if training_frames < stack_frames + 1:
        raise ValueError(
            f"_TRAIN_CUTOFF_TIME={train_cutoff_frame} leaves only {training_frames} "
            f"training frames; need at least {stack_frames + 1}."
        )
    metadata = {
        "boundary_source": "manual_constants",
        "manual_train_cutoff_time": float(train_cutoff_frame),
        "manual_rl_inference_start_time": float(rl_start_frame),
    }
    return training_frames, float(train_cutoff_frame), float(rl_start_frame), metadata


def load_signal_matrix(
    h5_path: Path,
    source: str = "green",
    signal_field: str = "smoothed_signals",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pivot_key = f"data_loader/dataframes/{source}/pivots/{signal_field}"
    table_key = f"data_loader/dataframes/{source}/ori_dataframe/table"
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"

    with h5py.File(h5_path, "r") as h5f:
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)
        if pivot_key in h5f:
            pivot = h5f[pivot_key]
            times = np.asarray(pivot["axis1"][:], dtype=np.float32)
            signal = np.asarray(pivot["block0_values"][:], dtype=np.float32)
            ids = np.asarray(pivot["block0_items_level1"][:], dtype=np.int64)
            return times, ids, forward_fill_columns(signal), intervals

        table = h5f[table_key]
        if table.dtype.names is None or signal_field not in table.dtype.names:
            available = list(table.dtype.names or ())
            raise KeyError(f"Missing signal field {signal_field!r} in {table_key}. available={available}")
        times_col = np.asarray(table["time"][:], dtype=np.float64)
        ids_col = np.asarray(table["id"][:], dtype=np.float64)
        signal_col = np.asarray(table[signal_field][:], dtype=np.float32)

    finite_time = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col))
    unique_times = np.unique(times_col[finite_time]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))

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
    return unique_times, unique_ids, forward_fill_columns(signal), intervals


def forward_fill_columns(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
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


def build_light_vector(times: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    light = np.zeros(times.shape[0], dtype=np.float32)
    for start, end in np.asarray(intervals, dtype=np.float32):
        light[(times >= float(start)) & (times <= float(end))] = 1.0
    return light


def build_stacked_states(z: np.ndarray, stack_frames: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    states = np.full((z.shape[0], z.shape[1] * stack_frames), np.nan, dtype=np.float32)
    for idx in range(stack_frames - 1, z.shape[0]):
        states[idx] = z[idx - stack_frames + 1 : idx + 1].reshape(-1)
    return states


def choose_post_light_mean_target(
    train_times: np.ndarray,
    train_states: np.ndarray,
    train_light: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    target_post_light_frames = int(3 * _train_cfg.fps)  # Current analysis version uses legacy 1..N; comment out when using data_utils target mode.
    limit = min(train_states.shape[0], train_light.shape[0], train_times.shape[0])
    states = train_states[:limit]
    light = train_light[:limit]
    valid_mask = np.isfinite(states).all(axis=1)

    # Keep the legacy analysis target behavior for this version.
    # This ignores config.py target_post_light_* and uses local offsets 1..N.
    # TODO: replace this local target selection with sac.data_utils.select_target()
    # so training and analysis share the same target_mode implementation.
    light_idx = np.flatnonzero(light > 0.5)
    if light_idx.size == 0:
        raise ValueError("target_mode=post_light_mean found no light-on frames in training data.")

    offsets = np.arange(1, target_post_light_frames + 1, dtype=np.int64)
    target_indices = (light_idx[:, None] + offsets[None, :]).reshape(-1)
    target_indices = np.unique(target_indices[(target_indices >= 0) & (target_indices < limit)])
    target_indices = target_indices[valid_mask[target_indices]]
    if target_indices.size == 0:
        raise ValueError("target_mode=post_light_mean found no valid post-light states.")

    metadata = {
        "target_mode": _train_cfg.target_mode,
        "target_description": (
            "Mean of valid stacked training states "
            f"1..{target_post_light_frames} frames after light-on frames."
        ),
        "target_post_light_frames": target_post_light_frames,
        "target_indices": target_indices.astype(int).tolist(),
        "target_frame_times": train_times[target_indices].astype(float).tolist(),
        "target_sample_count": int(target_indices.shape[0]),
        "target_stack_frame_time_span": [
            float(train_times[max(0, int(target_indices[0]) - _train_cfg.stack_frames + 1)]),
            float(train_times[int(target_indices[-1])]),
        ],
        "light_on_training_frames": int(light_idx.shape[0]),
    }
    return states[target_indices].mean(axis=0).astype(np.float32), metadata


def distance_to_target(states: np.ndarray, target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float32).reshape(1, -1)
    finite = np.isfinite(states).all(axis=1)
    dist = np.full(states.shape[0], np.nan, dtype=np.float32)
    if _GPU_AVAILABLE and finite.any():
        try:
            states_gpu = cp.asarray(states[finite], dtype=cp.float32)
            target_gpu = cp.asarray(target, dtype=cp.float32)
            dist[finite] = cp.asnumpy(cp.linalg.norm(states_gpu - target_gpu, axis=1)).astype(np.float32)
            return dist
        except Exception:
            pass
    dist[finite] = np.linalg.norm(states[finite] - target, axis=1)
    return dist


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    if _GPU_AVAILABLE:
        try:
            x_gpu = cp.asarray(x, dtype=cp.float32)
            finite_gpu = cp.isfinite(x_gpu)
            filled_gpu = cp.where(finite_gpu, x_gpu, 0.0).astype(cp.float64)
            counts_gpu = finite_gpu.astype(cp.int64)
            csum_gpu = cp.concatenate([cp.asarray([0.0], dtype=cp.float64), cp.cumsum(filled_gpu)])
            ccount_gpu = cp.concatenate([cp.asarray([0], dtype=cp.int64), cp.cumsum(counts_gpu)])
            idx_gpu = cp.arange(x_gpu.shape[0], dtype=cp.int64)
            lo_gpu = cp.maximum(0, idx_gpu - int(window) + 1)
            hi_gpu = idx_gpu + 1
            sums_gpu = csum_gpu[hi_gpu] - csum_gpu[lo_gpu]
            nums_gpu = ccount_gpu[hi_gpu] - ccount_gpu[lo_gpu]

            out_gpu = cp.full(x_gpu.shape[0], cp.nan, dtype=cp.float32)
            valid_gpu = nums_gpu > 0
            out_gpu[valid_gpu] = (sums_gpu[valid_gpu] / nums_gpu[valid_gpu]).astype(cp.float32)
            return cp.asnumpy(out_gpu)
        except Exception:
            pass

    finite = np.isfinite(x)
    filled = np.where(finite, x, 0.0).astype(np.float64)
    counts = finite.astype(np.int64)
    csum = np.concatenate([[0.0], np.cumsum(filled)])
    ccount = np.concatenate([[0], np.cumsum(counts)])
    idx = np.arange(x.shape[0], dtype=np.int64)
    lo = np.maximum(0, idx - int(window) + 1)
    hi = idx + 1
    sums = csum[hi] - csum[lo]
    nums = ccount[hi] - ccount[lo]

    out = np.full(x.shape[0], np.nan, dtype=np.float32)
    valid = nums > 0
    out[valid] = (sums[valid] / nums[valid]).astype(np.float32)
    return out


def reward_like_improvement(dist: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(dist.shape[0], np.nan, dtype=np.float32)
    if horizon > 0 and dist.shape[0] > horizon:
        out[:-horizon] = dist[:-horizon] - dist[horizon:]
    return out


def phase_for_time(value: float, train_cutoff_frame: float, rl_start_frame: float) -> str:
    if value <= train_cutoff_frame:
        return "train/pre-RL"
    if value >= rl_start_frame:
        return "RL test"
    return "gap"


def phase_array(times: np.ndarray, train_cutoff_frame: float, rl_start_frame: float) -> np.ndarray:
    phase = np.full(times.shape[0], "gap", dtype=object)
    phase[times <= train_cutoff_frame] = "train/pre-RL"
    phase[times >= rl_start_frame] = "RL test"
    return phase


def window_mean(values: np.ndarray, indices: range) -> float:
    selected = np.asarray([values[i] for i in indices if 0 <= i < values.shape[0]], dtype=np.float32)
    selected = selected[np.isfinite(selected)]
    return float(selected.mean()) if selected.size else float("nan")


def event_effect_table(
    times: np.ndarray,
    intervals: np.ndarray,
    dist: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event_idx, (start, end) in enumerate(np.asarray(intervals, dtype=np.float32)):
        start_f = float(start)
        phase = phase_for_time(start_f, train_cutoff_frame, rl_start_frame)
        start_idx = int(np.searchsorted(times, start_f, side="left"))
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)

        before = window_mean(dist, range(start_idx - _EVENT_BEFORE_FRAMES, start_idx))
        during = window_mean(dist, range(start_idx, end_idx + 1))
        after = window_mean(dist, range(end_idx + 1, end_idx + 1 + _EVENT_AFTER_FRAMES))
        during_values = dist[start_idx : end_idx + 1] if start_idx <= end_idx else np.asarray([])
        finite_during = during_values[np.isfinite(during_values)]
        min_during = float(finite_during.min()) if finite_during.size else float("nan")

        rows.append(
            {
                "event_index": int(event_idx),
                "start": start_f,
                "end": float(end),
                "duration": float(end - start),
                "phase": phase,
                "start_idx": int(start_idx),
                "end_idx": int(end_idx),
                "distance_before": before,
                "distance_during_mean": during,
                "distance_after": after,
                "distance_min_during": min_during,
                "improvement_before_to_after": (
                    before - after if np.isfinite(before) and np.isfinite(after) else float("nan")
                ),
                "improvement_before_to_min": (
                    before - min_during
                    if np.isfinite(before) and np.isfinite(min_during)
                    else float("nan")
                ),
            }
        )
    return rows


def lag_sweep_by_phase(
    times: np.ndarray,
    intervals: np.ndarray,
    dist: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
) -> dict[str, Any]:
    lags = np.arange(0, _LAG_SWEEP_MAX_FRAMES + 1, dtype=np.int64)
    phases = ("train/pre-RL", "RL test")
    raw = {
        phase: {
            "distance": [[] for _ in lags],
            "improvement_from_before": [[] for _ in lags],
        }
        for phase in phases
    }

    for start, _end in np.asarray(intervals, dtype=np.float32):
        phase = phase_for_time(float(start), train_cutoff_frame, rl_start_frame)
        if phase not in raw:
            continue
        start_idx = int(np.searchsorted(times, float(start), side="left"))
        before = window_mean(dist, range(start_idx - _EVENT_BEFORE_FRAMES, start_idx))
        for lag_idx, lag in enumerate(lags.tolist()):
            idx = start_idx + int(lag)
            if 0 <= idx < dist.shape[0] and np.isfinite(dist[idx]):
                distance = float(dist[idx])
                raw[phase]["distance"][lag_idx].append(distance)
                if np.isfinite(before):
                    raw[phase]["improvement_from_before"][lag_idx].append(float(before - distance))

    result: dict[str, Any] = {
        "reference": "light_start_plus_lag",
        "max_lag": _LAG_SWEEP_MAX_FRAMES,
        "lags": lags.astype(int).tolist(),
        "phases": {},
    }
    for phase in phases:
        distance_mean = []
        improvement_mean = []
        counts = []
        for dist_values, improvement_values in zip(
            raw[phase]["distance"], raw[phase]["improvement_from_before"]
        ):
            dist_arr = np.asarray(dist_values, dtype=np.float32)
            improvement_arr = np.asarray(improvement_values, dtype=np.float32)
            counts.append(int(dist_arr.size))
            distance_mean.append(float(np.mean(dist_arr)) if dist_arr.size else float("nan"))
            improvement_mean.append(
                float(np.mean(improvement_arr)) if improvement_arr.size else float("nan")
            )

        d_arr = np.asarray(distance_mean, dtype=np.float32)
        i_arr = np.asarray(improvement_mean, dtype=np.float32)
        best_d_idx = int(np.nanargmin(d_arr)) if np.isfinite(d_arr).any() else -1
        best_i_idx = int(np.nanargmax(i_arr)) if np.isfinite(i_arr).any() else -1
        result["phases"][phase] = {
            "event_count": int(max(counts)) if counts else 0,
            "counts": counts,
            "mean_distance": distance_mean,
            "mean_improvement_from_before": improvement_mean,
            "best_lag_distance": int(lags[best_d_idx]) if best_d_idx >= 0 else None,
            "best_lag_improvement": int(lags[best_i_idx]) if best_i_idx >= 0 else None,
            "best_min_distance": float(d_arr[best_d_idx]) if best_d_idx >= 0 else None,
            "best_max_improvement": float(i_arr[best_i_idx]) if best_i_idx >= 0 else None,
        }
    return result


def build_pc_waterfall(
    pc_scores: np.ndarray,
    target_current: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    values = np.asarray(pc_scores, dtype=np.float32)
    n_pc = values.shape[1]
    centers = np.zeros(n_pc, dtype=np.float32)
    robust_ranges: list[float] = []
    centered = values.copy()
    for pc_idx in range(n_pc):
        col = values[:, pc_idx]
        finite = col[np.isfinite(col)]
        if finite.size:
            centers[pc_idx] = float(np.median(finite))
            q05, q95 = np.percentile(finite, [5, 95])
            robust_ranges.append(float(max(q95 - q05, 1e-6)))
        centered[:, pc_idx] = col - centers[pc_idx]

    offset = float(max(np.median(robust_ranges) * 1.6, 1.0)) if robust_ranges else 1.0
    offsets = np.arange(n_pc - 1, -1, -1, dtype=np.float32) * offset
    shifted = centered + offsets.reshape(1, -1)
    target_shifted = target_current.reshape(-1)[:n_pc] - centers + offsets
    return shifted.astype(np.float32), target_shifted.astype(np.float32), centers, offsets, offset


def build_light_end_pc_windows(
    times: np.ndarray,
    pc_shifted: np.ndarray,
    intervals: np.ndarray,
    pc_offsets: np.ndarray | None = None,
    window: int = _LIGHT_END_PC_WINDOW,
) -> dict[str, Any]:
    rel = np.arange(-int(window), int(window) + 1, dtype=np.int64)
    zero_rel_idx = int(np.flatnonzero(rel == 0)[0])
    if pc_offsets is None:
        baseline_offsets = np.zeros(pc_shifted.shape[1], dtype=np.float32)
    else:
        baseline_offsets = np.asarray(pc_offsets, dtype=np.float32).reshape(-1)
        if baseline_offsets.shape[0] != pc_shifted.shape[1]:
            raise ValueError("pc_offsets must have one value per PC dimension")

    event_end_indices: list[int] = []
    event_end_times: list[float] = []
    traces: list[np.ndarray] = []
    for _start, end in np.asarray(intervals, dtype=np.float32):
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)
        idx = end_idx + rel
        if end_idx < 0 or idx[0] < 0 or idx[-1] >= pc_shifted.shape[0]:
            continue
        event_end_indices.append(end_idx)
        event_end_times.append(float(times[end_idx]))
        trace = pc_shifted[idx].astype(np.float32, copy=True)
        trace = trace - trace[zero_rel_idx].reshape(1, -1) + baseline_offsets.reshape(1, -1)
        traces.append(trace)

    if traces:
        trace_arr = np.stack(traces, axis=0).astype(np.float32)
        mean = np.nanmean(trace_arr, axis=0).astype(np.float32)
        std = np.nanstd(trace_arr, axis=0).astype(np.float32)
    else:
        trace_arr = np.empty((0, rel.shape[0], pc_shifted.shape[1]), dtype=np.float32)
        mean = np.full((rel.shape[0], pc_shifted.shape[1]), np.nan, dtype=np.float32)
        std = np.full((rel.shape[0], pc_shifted.shape[1]), np.nan, dtype=np.float32)

    return {
        "relative_frames": rel.astype(int),
        "event_end_indices": event_end_indices,
        "event_end_times": event_end_times,
        "traces": trace_arr,
        "mean": mean,
        "std": std,
        "event_count": int(trace_arr.shape[0]),
        "zero_aligned_relative_frame": int(rel[zero_rel_idx]),
    }


def build_target_aligned_pc_waterfall(
    times: np.ndarray,
    pc_scores: np.ndarray,
    intervals: np.ndarray,
    target_current: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
    window: int = _LIGHT_END_PC_WINDOW,
) -> dict[str, Any]:
    """Build event-aligned scalar PC scores where positive means moving toward target.

    For each light event, the light-end PC state is used as that event's baseline.
    The target direction is event_baseline -> post_light_mean target. Each relative
    frame is projected onto that unit direction, so 0 is the light-end frame and
    positive values are movement toward the target state.
    """
    values = np.asarray(pc_scores, dtype=np.float32)
    target = np.asarray(target_current, dtype=np.float32).reshape(-1)
    n_pc = min(values.shape[1], target.shape[0])
    rel = np.arange(-int(window), int(window) + 1, dtype=np.int64)

    event_indices: list[int] = []
    event_start_times: list[float] = []
    event_end_times: list[float] = []
    phases: list[str] = []
    scores: list[np.ndarray] = []

    for event_idx, (start, end) in enumerate(np.asarray(intervals, dtype=np.float32)):
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)
        idx = end_idx + rel
        if end_idx < 0 or idx[0] < 0 or idx[-1] >= values.shape[0]:
            continue

        baseline = values[end_idx, :n_pc].astype(np.float32)
        direction = target[:n_pc] - baseline
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm <= 1e-6:
            aligned = np.full(rel.shape, np.nan, dtype=np.float32)
        else:
            unit = (direction / norm).astype(np.float32)
            aligned = ((values[idx, :n_pc] - baseline.reshape(1, -1)) @ unit).astype(np.float32)

        event_indices.append(int(event_idx))
        event_start_times.append(float(start))
        event_end_times.append(float(times[end_idx]))
        phases.append(phase_for_time(float(start), train_cutoff_frame, rl_start_frame))
        scores.append(aligned)

    if scores:
        score_arr = np.stack(scores, axis=0).astype(np.float32)
    else:
        score_arr = np.empty((0, rel.shape[0]), dtype=np.float32)

    return {
        "relative_frames": rel.astype(int),
        "event_indices": event_indices,
        "event_start_times": event_start_times,
        "event_end_times": event_end_times,
        "phases": phases,
        "scores": score_arr,
        "event_count": int(score_arr.shape[0]),
        "definition": "dot(PC_t - PC_light_end, unit(PC_target - PC_light_end)); positive means toward target",
    }


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    r = int(value[0:2], 16)
    g = int(value[2:4], 16)
    b = int(value[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def axis_ref(axis_name: str) -> str:
    return axis_name.replace("axis", "")


def subplot_axis_refs(fig: go.Figure, row: int) -> tuple[str, str]:
    subplot = fig.get_subplot(row, 1)
    return axis_ref(subplot.xaxis._plotly_name), axis_ref(subplot.yaxis._plotly_name)


def add_phase_vline(
    fig: go.Figure,
    x: float,
    row: int,
    label: str,
    color: str = "#dc2626",
) -> None:
    xref, yref = subplot_axis_refs(fig, row)
    fig.add_shape(
        type="line",
        x0=x,
        x1=x,
        y0=0,
        y1=1,
        xref=xref,
        yref=f"{yref} domain",
        line={"color": color, "width": 1.5, "dash": "dash"},
    )
    fig.add_annotation(
        x=x,
        y=0.96,
        xref=xref,
        yref=f"{yref} domain",
        text=label,
        showarrow=False,
        yanchor="top",
        xshift=8,
        bgcolor="rgba(255,255,255,0.82)",
        bordercolor=color,
        borderwidth=1,
        font={"size": 12, "color": color},
    )


def add_light_rectangles(
    fig: go.Figure,
    intervals: np.ndarray,
    row: int,
    train_cutoff_frame: float,
    rl_start_frame: float,
) -> None:
    xref, yref = subplot_axis_refs(fig, row)
    for start, end in np.asarray(intervals, dtype=np.float32):
        phase = phase_for_time(float(start), train_cutoff_frame, rl_start_frame)
        if phase == "train/pre-RL":
            color = "rgba(245, 158, 11, 0.16)"
        elif phase == "RL test":
            color = "rgba(220, 38, 38, 0.13)"
        else:
            color = "rgba(100, 116, 139, 0.08)"
        fig.add_shape(
            type="rect",
            x0=float(start),
            x1=float(end),
            y0=0,
            y1=1,
            xref=xref,
            yref=f"{yref} domain",
            fillcolor=color,
            line_width=0,
            layer="below",
        )


def add_zero_line(fig: go.Figure, row: int) -> None:
    xref, yref = subplot_axis_refs(fig, row)
    fig.add_shape(
        type="line",
        x0=0,
        x1=1,
        y0=0,
        y1=0,
        xref=f"{xref} domain",
        yref=yref,
        line={"color": "#64748b", "width": 1, "dash": "dash"},
    )


def legend_name_for_row(row: int) -> str:
    return "legend" if row == 1 else f"legend{row}"


def subplot_y_center(fig: go.Figure, row: int) -> float:
    subplot = fig.get_subplot(row, 1)
    if hasattr(subplot, "domain"):
        domain = subplot.domain.to_plotly_json()
        y0, y1 = domain["y"]
    else:
        y0, y1 = fig.layout[subplot.yaxis._plotly_name].to_plotly_json()["domain"]
    return float((y0 + y1) / 2.0)


def configure_per_subplot_legends(fig: go.Figure) -> dict[str, Any]:
    axis_to_row = {}
    for row in (1, 3, 4, 5, 6, 7, 8, 9):
        xref, _yref = subplot_axis_refs(fig, row)
        axis_to_row[xref] = row

    for trace in fig.data:
        scene_ref = getattr(trace, "scene", None)
        if scene_ref:
            trace.legend = legend_name_for_row(2)
            continue

        xaxis_ref = getattr(trace, "xaxis", None) or "x"
        row = axis_to_row.get(xaxis_ref, 1)
        trace.legend = legend_name_for_row(row)

    base_layout = {
        "orientation": "v",
        "x": 1.01,
        "xanchor": "left",
        "yanchor": "middle",
        "bgcolor": "rgba(255,255,255,0.88)",
        "bordercolor": "#cbd5e1",
        "borderwidth": 1,
        "font": {"size": 11, "color": "#0f172a"},
        "itemsizing": "constant",
        "tracegroupgap": 3,
    }
    return {
        legend_name_for_row(row): {**base_layout, "y": subplot_y_center(fig, row)}
        for row in range(1, 10)
    }


def metric_values(event_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rl_delta = np.asarray(
        [
            row["improvement_before_to_after"]
            for row in event_rows
            if row.get("phase") == "RL test"
        ],
        dtype=np.float32,
    )
    rl_delta = rl_delta[np.isfinite(rl_delta)]
    if rl_delta.size == 0:
        return {
            "definition": "Delta_i = distance_before - distance_after",
            "rl_event_count": 0,
            "rl_mean_improvement": None,
            "rl_positive_improvement_ratio": None,
        }
    return {
        "definition": "Delta_i = distance_before - distance_after",
        "rl_event_count": int(rl_delta.size),
        "rl_mean_improvement": float(np.mean(rl_delta)),
        "rl_positive_improvement_ratio": float(np.mean(rl_delta > 0)),
        "rl_improvement_std": float(np.std(rl_delta)),
    }


def metric_line(metrics: dict[str, Any]) -> str:
    mean_improvement = metrics.get("rl_mean_improvement")
    positive_ratio = metrics.get("rl_positive_improvement_ratio")
    disc_return = metrics.get("rl_discounted_return")
    if mean_improvement is None or positive_ratio is None:
        return "RL positive improvement ratio=N/A; RL mean improvement=N/A"
    parts = [
        f"RL positive improvement ratio={positive_ratio:.1%}",
        f"RL mean improvement={mean_improvement:.4f}",
    ]
    if disc_return is not None:
        parts.append(f"RL discounted return={disc_return:.4f}")
    return "; ".join(parts)


def metric_title_lines(metrics: dict[str, Any]) -> str:
    mean_improvement = metrics.get("rl_mean_improvement")
    positive_ratio = metrics.get("rl_positive_improvement_ratio")
    disc_return = metrics.get("rl_discounted_return")
    disc_return_avg = metrics.get("rl_discounted_return_avg")
    lines: list[str] = []
    if mean_improvement is not None:
        lines.append(f"RL improvement mean: {mean_improvement:.4f}")
    if positive_ratio is not None:
        lines.append(f"RL positive improvement ratio: {positive_ratio:.1%}")
    if disc_return is not None and disc_return_avg is not None:
        lines.append(
            f"RL discounted return: {disc_return:.4f}  |  "
            f"avg: {disc_return_avg:.4f}"
        )
    if not lines:
        return "RL improvement mean: N/A<br>RL positive improvement ratio: N/A"
    return "<br>".join(lines)


def build_summary(
    input_html: Path,
    h5_path: Path,
    html_out: Path,
    json_out: Path,
    times: np.ndarray,
    ids: np.ndarray,
    pca: PCA,
    target_metadata: dict[str, Any],
    training_frames: int,
    train_cutoff_frame: float,
    rl_start_frame: float,
    boundary_metadata: dict[str, Any],
    event_rows: list[dict[str, Any]],
    lag_data: dict[str, Any],
    dist: np.ndarray,
    improvement_h: np.ndarray,
    light: np.ndarray,
) -> dict[str, Any]:
    phases = phase_array(times, train_cutoff_frame, rl_start_frame)
    metrics = metric_values(event_rows)
    events_by_phase: dict[str, Any] = {}
    for phase in ("train/pre-RL", "gap", "RL test"):
        rows = [row for row in event_rows if row["phase"] == phase]
        improvements = np.asarray(
            [row["improvement_before_to_after"] for row in rows], dtype=np.float32
        )
        improvements = improvements[np.isfinite(improvements)]
        events_by_phase[phase] = {
            "count": len(rows),
            "improvement_mean": float(np.mean(improvements)) if improvements.size else None,
            "positive_improvement_ratio": (
                float(np.mean(improvements > 0)) if improvements.size else None
            ),
        }

    distance_by_phase: dict[str, Any] = {}
    for phase in ("train/pre-RL", "gap", "RL test"):
        values = dist[phases == phase]
        values = values[np.isfinite(values)]
        distance_by_phase[phase] = {
            "count": int(values.size),
            "mean": float(np.mean(values)) if values.size else None,
            "min": float(np.min(values)) if values.size else None,
            "max": float(np.max(values)) if values.size else None,
        }

    improvement_values = improvement_h[np.isfinite(improvement_h)]

    # Discounted return over RL test period
    action_mask = light > 0.5
    gated_reward = np.where(action_mask & np.isfinite(improvement_h), improvement_h, 0.0)
    rl_ret_mask = phases == "RL test"
    rl_ret_idx = np.flatnonzero(rl_ret_mask & np.isfinite(gated_reward))
    if rl_ret_idx.size > 0:
        t0 = int(rl_ret_idx[0])
        discounts = np.power(_train_cfg.gamma, (rl_ret_idx - t0).astype(np.float64))
        disc_return = float(np.sum(gated_reward[rl_ret_idx] * discounts))
        disc_return_avg = disc_return / float(rl_ret_idx.size)
    else:
        disc_return = 0.0
        disc_return_avg = 0.0

    return {
        "summary": {
            "input_html": input_html,
            "source_h5": h5_path,
            "output_html": html_out,
            "summary_json": json_out,
            "signal_source": _train_cfg.signal_source,
            "signal_field": _SIGNAL_FIELD,
            "target_mode": _train_cfg.target_mode,
            "pca_dim": _train_cfg.pca_dim,
            "stack_frames": _train_cfg.stack_frames,
            "training_frames": int(training_frames),
            "train_cutoff_frame": float(train_cutoff_frame),
            "rl_test_start_frame": float(rl_start_frame),
            "closed_loop_frames": int(times.shape[0]),
            "time_range": [float(times[0]), float(times[-1])],
            "neurons": int(ids.shape[0]),
            "neuron_ids": ids.astype(int).tolist(),
            "target_sample_count": target_metadata.get("target_sample_count"),
            "key_metrics": metrics,
            "boundary_metadata": boundary_metadata,
            "events": events_by_phase,
            "distance": distance_by_phase,
            "reward_like_improvement": {
                "definition": f"distance[t] - distance[t + {_REWARD_HORIZON}]",
                "mean": float(np.mean(improvement_values)) if improvement_values.size else None,
            },
            "discounted_return": {
                "definition": f"G = sum gamma^t * r_t, gamma={_train_cfg.gamma}, action-gated",
                "cumulative": disc_return,
                "average_per_frame": disc_return_avg,
                "rl_test_frames": int(rl_ret_idx.size) if rl_ret_idx.size > 0 else 0,
            },
            "pca_explained_variance_percent": (
                pca.explained_variance_ratio_[:_train_cfg.pca_dim].astype(np.float32) * 100.0
            ).astype(float).tolist(),
            **target_metadata,
        },
        "event_effects": event_rows,
        "lag_sweep": lag_data,
        "notes": [
            "Delta_i is distance_before - distance_after for each light event.",
            "RL mean improvement is the average Delta_i over RL test events.",
            "RL positive improvement ratio is the fraction of RL test events with Delta_i > 0.",
            "Training data is the first training_frames frames of the same full-flow H5 file.",
            "Target mode post_light_mean uses valid stacked states "
            f"1..{int(3 * _train_cfg.fps)} frames after training light-on frames.",
        ],
    }


def build_html(
    html_out: Path,
    times: np.ndarray,
    pc_scores: np.ndarray,
    pc_shifted: np.ndarray,
    target_current: np.ndarray,
    target_shifted: np.ndarray,
    pc_offsets: np.ndarray,
    pca_variance_percent: np.ndarray,
    light: np.ndarray,
    pop_mean: np.ndarray,
    dist: np.ndarray,
    dist_ma: np.ndarray,
    improvement_h: np.ndarray,
    intervals: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
    event_rows: list[dict[str, Any]],
    lag_data: dict[str, Any],
    metrics: dict[str, Any],
    light_end_pc: dict[str, Any],
    target_aligned_pc: dict[str, Any],
) -> None:
    row_heights = [0.14, 0.12, 0.085, 0.085, 0.105, 0.09, 0.08, 0.08, 0.105, 0.12]
    fig = make_subplots(
        rows=10,
        cols=1,
        specs=[
            [{"type": "xy"}],
            [{"type": "scene"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
        ],
        subplot_titles=[
            "Smoothed activity projected onto PC1-PC6",
            "Trajectory in PCA space",
            "Lag sweep: mean distance to target after light start",
            "Lag sweep: improvement from pre-light baseline",
            "Distance to target over time",
            "Per-event improvement for data collection and RL inference",
            "Before vs after event distance",
            "Population activity and light intervals",
            "Light-end aligned delta PC score trajectories",
            "Target-aligned PC score waterfall: positive is movement toward target",
        ],
        vertical_spacing=0.028,
        row_heights=row_heights,
    )

    for row in (1, 5, 6, 8):
        add_light_rectangles(fig, intervals, row, train_cutoff_frame, rl_start_frame)
        add_phase_vline(fig, train_cutoff_frame, row, "training", "#f59e0b")
        add_phase_vline(fig, rl_start_frame, row, "inference", "#dc2626")

    for pc_idx in range(_train_cfg.pca_dim):
        color = PC_COLORS[pc_idx % len(PC_COLORS)]
        pc_name = f"PC{pc_idx + 1}"
        customdata = np.column_stack(
            [
                pc_scores[:, pc_idx],
                np.full(times.shape[0], target_current[pc_idx], dtype=np.float32),
                np.full(times.shape[0], pca_variance_percent[pc_idx], dtype=np.float32),
            ]
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=pc_shifted[:, pc_idx],
                mode="lines",
                line={"color": color, "width": 1.6},
                name=f"{pc_name} ({pca_variance_percent[pc_idx]:.1f}% var)",
                customdata=customdata,
                hovertemplate=(
                    f"frame=%{{x:.0f}}<br>{pc_name} score=%{{customdata[0]:.4f}}"
                    "<br>post_light_mean target=%{customdata[1]:.4f}"
                    "<br>explained variance=%{customdata[2]:.2f}%<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[times[0], times[-1]],
                y=[target_shifted[pc_idx], target_shifted[pc_idx]],
                mode="lines",
                line={"color": color, "width": 1.2, "dash": "dash"},
                name="post_light_mean target PC line",
                legendgroup="target_pc",
                showlegend=pc_idx == 0,
                hovertemplate=f"{pc_name} target=%{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    pc_y = np.concatenate([pc_shifted[np.isfinite(pc_shifted)], target_shifted])
    if pc_y.size:
        fig.update_yaxes(
            range=[float(pc_y.min() - 1.0), float(pc_y.max() + 1.0)],
            tickmode="array",
            tickvals=pc_offsets.astype(float).tolist(),
            ticktext=[f"PC{i + 1}" for i in range(_train_cfg.pca_dim)],
            row=1,
            col=1,
        )

    phases = phase_array(times, train_cutoff_frame, rl_start_frame)
    for phase, color, size in [
        ("train/pre-RL", "#d97706", 3),
        ("gap", "#475569", 3),
        ("RL test", "#b91c1c", 4),
    ]:
        mask = phases == phase
        if not mask.any():
            continue
        fig.add_trace(
            go.Scatter3d(
                x=pc_scores[mask, 0],
                y=pc_scores[mask, 1],
                z=pc_scores[mask, 2],
                mode="markers",
                marker={"size": size, "color": color, "opacity": 0.65},
                name=f"trajectory {PHASE_LABELS[phase]}",
                customdata=times[mask],
                hovertemplate=(
                    f"{PHASE_LABELS[phase]}<br>frame=%{{customdata:.0f}}"
                    "<br>PC1=%{x:.4f}<br>PC2=%{y:.4f}<br>PC3=%{z:.4f}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
    fig.add_trace(
        go.Scatter3d(
            x=[target_current[0]],
            y=[target_current[1]],
            z=[target_current[2]],
            mode="markers",
            marker={"size": 8, "color": "#111827", "symbol": "diamond"},
            name="target state",
            hovertemplate="post_light_mean target<extra></extra>",
        ),
        row=2,
        col=1,
    )

    lags = np.asarray(lag_data["lags"], dtype=np.float32)
    for phase, color in [("train/pre-RL", "#d97706"), ("RL test", "#b91c1c")]:
        phase_data = lag_data["phases"][phase]
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=phase_data["mean_distance"],
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 4},
                name=f"{PHASE_LABELS[phase]} lag distance",
                hovertemplate=(
                    f"{PHASE_LABELS[phase]}<br>lag=%{{x:.0f}}"
                    "<br>distance=%{y:.4f}<extra></extra>"
                ),
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=phase_data["mean_improvement_from_before"],
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 4},
                name=f"{PHASE_LABELS[phase]} lag improvement",
                hovertemplate=(
                    f"{PHASE_LABELS[phase]}<br>lag=%{{x:.0f}}"
                    "<br>improvement=%{y:.4f}<extra></extra>"
                ),
            ),
            row=4,
            col=1,
        )
    add_zero_line(fig, 4)

    fig.add_trace(
        go.Scatter(
            x=times,
            y=dist,
            mode="lines",
            line={"color": "#94a3b8", "width": 0.8},
            name="distance",
            hovertemplate="frame=%{x:.0f}<br>distance=%{y:.4f}<extra></extra>",
        ),
        row=5,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=dist_ma,
            mode="lines",
            line={"color": "#0f172a", "width": 2.1},
            name=f"distance rolling mean ({_DIST_ROLLING_WINDOW})",
            hovertemplate="frame=%{x:.0f}<br>rolling distance=%{y:.4f}<extra></extra>",
        ),
        row=5,
        col=1,
    )

    event_colors = [PHASE_COLORS[row["phase"]] for row in event_rows]
    for phase in ("train/pre-RL", "gap", "RL test"):
        phase_rows = [row for row in event_rows if row["phase"] == phase]
        if not phase_rows:
            continue
        fig.add_trace(
            go.Bar(
                x=[row["start"] for row in phase_rows],
                y=[row["improvement_before_to_after"] for row in phase_rows],
                width=[
                    max(3.0, min(8.0, float(row["duration"]) if np.isfinite(row["duration"]) else 3.0))
                    for row in phase_rows
                ],
                marker={
                    "color": PHASE_COLORS[phase],
                    "opacity": 0.95,
                    "line": {"color": PHASE_LINE_COLORS[phase], "width": 1.3},
                },
                name=f"{PHASE_LABELS[phase]} event improvement",
                customdata=np.asarray(
                    [
                        [row["event_index"], PHASE_LABELS[phase], row["distance_before"], row["distance_after"]]
                        for row in phase_rows
                    ],
                    dtype=object,
                ),
                hovertemplate=(
                    "event=%{customdata[0]}<br>phase=%{customdata[1]}"
                    "<br>before=%{customdata[2]:.4f}<br>after=%{customdata[3]:.4f}"
                    "<br>Delta_i=%{y:.4f}<extra></extra>"
                ),
            ),
            row=6,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[row["start"] for row in phase_rows],
                y=[row["improvement_before_to_after"] for row in phase_rows],
                mode="markers",
                marker={
                    "color": PHASE_LINE_COLORS[phase],
                    "size": 6,
                    "line": {"color": "#ffffff", "width": 0.8},
                },
                name=f"{PHASE_LABELS[phase]} improvement marker",
                showlegend=False,
                hoverinfo="skip",
            ),
            row=6,
            col=1,
        )
    add_zero_line(fig, 6)

    before = [row["distance_before"] for row in event_rows]
    after = [row["distance_after"] for row in event_rows]
    fig.add_trace(
        go.Scatter(
            x=before,
            y=after,
            mode="markers",
            marker={
                "color": event_colors,
                "size": 9,
                "opacity": 0.9,
                "line": {"color": "#111827", "width": 0.6},
            },
            name="event before vs after",
            customdata=np.asarray(
                [[row["event_index"], PHASE_LABELS[row["phase"]]] for row in event_rows],
                dtype=object,
            ),
            hovertemplate=(
                "event=%{customdata[0]}<br>phase=%{customdata[1]}"
                "<br>before=%{x:.4f}<br>after=%{y:.4f}<extra></extra>"
            ),
        ),
        row=7,
        col=1,
    )
    finite_ba = np.asarray(before + after, dtype=np.float32)
    finite_ba = finite_ba[np.isfinite(finite_ba)]
    if finite_ba.size:
        lo = float(finite_ba.min())
        hi = float(finite_ba.max())
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line={"color": "#64748b", "width": 1, "dash": "dash"},
                name="no change",
                showlegend=False,
            ),
            row=7,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=times,
            y=pop_mean,
            mode="lines",
            line={"color": "#16a34a", "width": 1.4},
            name="population mean",
            hovertemplate="frame=%{x:.0f}<br>population mean=%{y:.4f}<extra></extra>",
        ),
        row=8,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=light * float(np.nanmax(pop_mean) if np.isfinite(pop_mean).any() else 1.0),
            mode="lines",
            line={"color": "#dc2626", "width": 1.1},
            name="light on",
            hovertemplate="frame=%{x:.0f}<br>light=%{customdata:.0f}<extra></extra>",
            customdata=light,
        ),
        row=8,
        col=1,
    )

    rel_frames = np.asarray(light_end_pc["relative_frames"], dtype=np.int64)
    aligned_traces = np.asarray(light_end_pc["traces"], dtype=np.float32)
    aligned_mean = np.asarray(light_end_pc["mean"], dtype=np.float32)
    aligned_std = np.asarray(light_end_pc["std"], dtype=np.float32)
    event_count = int(light_end_pc["event_count"])
    for pc_idx in range(_train_cfg.pca_dim):
        color = PC_COLORS[pc_idx % len(PC_COLORS)]
        pc_name = f"PC{pc_idx + 1}"
        if event_count:
            for event_idx in range(event_count):
                fig.add_trace(
                    go.Scatter(
                        x=rel_frames,
                        y=aligned_traces[event_idx, :, pc_idx],
                        mode="lines",
                        line={"color": color, "width": 0.8, "dash": "dash"},
                        opacity=0.16,
                        name=f"{pc_name} individual",
                        showlegend=False,
                        customdata=aligned_traces[event_idx, :, pc_idx] - pc_offsets[pc_idx],
                        hovertemplate=(
                            f"{pc_name} event {event_idx}<br>"
                            "relative frame=%{x:.0f}<br>"
                            "delta from frame 0=%{customdata:.4f}<extra></extra>"
                        ),
                    ),
                    row=9,
                    col=1,
                )

            upper = aligned_mean[:, pc_idx] + aligned_std[:, pc_idx]
            lower = aligned_mean[:, pc_idx] - aligned_std[:, pc_idx]
            fig.add_trace(
                go.Scatter(
                    x=rel_frames,
                    y=upper,
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=9,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=rel_frames,
                    y=lower,
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor=hex_to_rgba(color, 0.12),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=9,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=rel_frames,
                    y=aligned_mean[:, pc_idx],
                    mode="lines",
                    line={"color": color, "width": 2.2},
                    name=f"{pc_name} mean +/- std (n={event_count})",
                    customdata=aligned_mean[:, pc_idx] - pc_offsets[pc_idx],
                    hovertemplate=(
                        f"{pc_name}<br>relative frame=%{{x:.0f}}"
                        "<br>mean delta from frame 0=%{customdata:.4f}<extra></extra>"
                    ),
                ),
                row=9,
                col=1,
            )

    xref9, yref9 = subplot_axis_refs(fig, 9)
    fig.add_shape(
        type="line",
        x0=0,
        x1=0,
        y0=0,
        y1=1,
        xref=xref9,
        yref=f"{yref9} domain",
        line={"color": "#111827", "width": 1.4, "dash": "dot"},
    )
    fig.add_annotation(
        x=0,
        y=0.96,
        xref=xref9,
        yref=f"{yref9} domain",
        text="light end",
        showarrow=False,
        yanchor="top",
        xshift=8,
        bgcolor="rgba(255,255,255,0.82)",
        bordercolor="#111827",
        borderwidth=1,
        font={"size": 12, "color": "#111827"},
    )
    if rel_frames.size:
        fig.update_xaxes(range=[float(rel_frames[0]), float(rel_frames[-1])], row=9, col=1)
    fig.update_yaxes(
        tickmode="array",
        tickvals=pc_offsets.astype(float).tolist(),
        ticktext=[f"PC{i + 1}" for i in range(_train_cfg.pca_dim)],
        row=9,
        col=1,
    )

    target_rel = np.asarray(target_aligned_pc["relative_frames"], dtype=np.int64)
    target_scores = np.asarray(target_aligned_pc["scores"], dtype=np.float32)
    target_event_count = int(target_aligned_pc["event_count"])
    if target_event_count > 0 and target_rel.size > 0:
        event_y = np.arange(target_event_count, dtype=np.int64)
        finite_target = target_scores[np.isfinite(target_scores)]
        if finite_target.size:
            z_abs = float(max(np.percentile(np.abs(finite_target), 98), 1e-6))
        else:
            z_abs = 1.0

        customdata = np.empty(target_scores.shape + (4,), dtype=object)
        event_indices = list(target_aligned_pc["event_indices"])
        event_start_times = list(target_aligned_pc["event_start_times"])
        event_end_times = list(target_aligned_pc["event_end_times"])
        event_phases = list(target_aligned_pc["phases"])
        for row_idx in range(target_event_count):
            customdata[row_idx, :, 0] = event_indices[row_idx]
            customdata[row_idx, :, 1] = event_start_times[row_idx]
            customdata[row_idx, :, 2] = event_end_times[row_idx]
            customdata[row_idx, :, 3] = PHASE_LABELS.get(event_phases[row_idx], event_phases[row_idx])

        fig.add_trace(
            go.Heatmap(
                x=target_rel,
                y=event_y,
                z=target_scores,
                zmid=0.0,
                zmin=-z_abs,
                zmax=z_abs,
                colorscale=[
                    [0.0, "#2563eb"],
                    [0.5, "#f8fafc"],
                    [1.0, "#dc2626"],
                ],
                colorbar={
                    "title": "Target-aligned<br>delta PC score",
                    "len": 0.16,
                    "y": 0.075,
                    "yanchor": "middle",
                },
                name="target-aligned event waterfall",
                customdata=customdata,
                hovertemplate=(
                    "event=%{customdata[0]}<br>phase=%{customdata[3]}"
                    "<br>light start=%{customdata[1]:.0f}<br>light end=%{customdata[2]:.0f}"
                    "<br>relative frame=%{x:.0f}<br>target-aligned delta=%{z:.4f}<extra></extra>"
                ),
            ),
            row=10,
            col=1,
        )

        xref10, yref10 = subplot_axis_refs(fig, 10)
        fig.add_shape(
            type="line",
            x0=0,
            x1=0,
            y0=0,
            y1=1,
            xref=xref10,
            yref=f"{yref10} domain",
            line={"color": "#111827", "width": 1.4, "dash": "dot"},
        )
        fig.add_annotation(
            x=0,
            y=0.96,
            xref=xref10,
            yref=f"{yref10} domain",
            text="light end",
            showarrow=False,
            yanchor="top",
            xshift=8,
            bgcolor="rgba(255,255,255,0.82)",
            bordercolor="#111827",
            borderwidth=1,
            font={"size": 12, "color": "#111827"},
        )

        boundaries = [
            idx for idx in range(1, target_event_count)
            if event_phases[idx] != event_phases[idx - 1]
        ]
        for boundary in boundaries:
            fig.add_shape(
                type="line",
                x0=float(target_rel[0]),
                x1=float(target_rel[-1]),
                y0=float(boundary) - 0.5,
                y1=float(boundary) - 0.5,
                xref=xref10,
                yref=yref10,
                line={"color": "#111827", "width": 1.0, "dash": "dash"},
            )

        if target_event_count > 1:
            y_tick_step = max(1, int(np.ceil(target_event_count / 12)))
            y_ticks = event_y[::y_tick_step]
            fig.update_yaxes(
                tickmode="array",
                tickvals=y_ticks.astype(float).tolist(),
                ticktext=[str(int(v)) for v in y_ticks],
                autorange="reversed",
                row=10,
                col=1,
            )
    else:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="x10 domain",
            yref="y10 domain",
            text="No valid target-aligned event windows",
            showarrow=False,
            font={"size": 14, "color": "#64748b"},
        )

    variance_line = "Explained variance: " + " | ".join(
        f"PC{i + 1}={float(v):.1f}%" for i, v in enumerate(pca_variance_percent)
    )
    fig.add_annotation(
        x=float(times[0]),
        y=1.0,
        xref="x",
        yref="y domain",
        text=variance_line,
        showarrow=False,
        xanchor="left",
        yanchor="top",
        bgcolor="rgba(255,255,255,0.82)",
        bordercolor="#cbd5e1",
        borderwidth=1,
        font={"size": 13, "color": "#0f172a"},
    )

    legend_layout = configure_per_subplot_legends(fig)
    fig.update_layout(
        title={
            "text": (
                "Closed-loop target-state and policy-effect report<br>"
                f"<sup>{metric_title_lines(metrics)}</sup><br>"
                f"<sup>target={_train_cfg.target_mode}; PCA={_train_cfg.pca_dim}; stack={_train_cfg.stack_frames}; "
                f"inference starts at frame {rl_start_frame:.0f}</sup>"
            ),
            "x": 0.02,
            "xanchor": "left",
            "y": 0.99,
            "yanchor": "top",
            "font": {"size": 22},
        },
        template="plotly_white",
        font={"size": 14},
        hoverlabel={"font_size": 13},
        height=4900,
        width=1720,
        margin={"l": 88, "r": 390, "t": 310, "b": 90},
        **legend_layout,
        scene={
            "xaxis_title": "PC1",
            "yaxis_title": "PC2",
            "zaxis_title": "PC3",
            "camera": {"eye": {"x": 1.6, "y": 1.4, "z": 1.1}},
        },
    )

    fig.update_xaxes(title_text="Frame", row=1, col=1)
    fig.update_yaxes(title_text="PC score (offset)", row=1, col=1)
    fig.update_xaxes(title_text="Lag after light start (frames)", row=3, col=1)
    fig.update_yaxes(title_text="Mean distance", row=3, col=1)
    fig.update_xaxes(title_text="Lag after light start (frames)", row=4, col=1)
    fig.update_yaxes(title_text="Mean improvement", row=4, col=1)
    fig.update_xaxes(title_text="Frame", row=5, col=1)
    fig.update_yaxes(title_text="L2 distance", row=5, col=1)
    fig.update_xaxes(title_text="Event start frame", row=6, col=1)
    fig.update_yaxes(title_text="improvement", row=6, col=1)
    fig.update_xaxes(title_text="Distance before", row=7, col=1)
    fig.update_yaxes(title_text="Distance after", row=7, col=1)
    fig.update_xaxes(title_text="Frame", row=8, col=1)
    fig.update_yaxes(title_text="Activity / light", row=8, col=1)
    fig.update_xaxes(title_text="Frame relative to light end", row=9, col=1)
    fig.update_yaxes(title_text="Delta PC score from frame 0 (offset)", row=9, col=1)
    fig.update_xaxes(title_text="Frame relative to light end", row=10, col=1)
    fig.update_yaxes(title_text="Light event (ordered by time)", row=10, col=1)
    fig.update_annotations(font_size=16)
    for annotation in fig.layout.annotations:
        text = str(annotation.text)
        if text in {"training", "inference", "light end"}:
            annotation.font.size = 12
        elif text.startswith("Explained variance:"):
            annotation.font.size = 13

    html_out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(html_out), include_plotlyjs="cdn")


def build_report() -> dict[str, Any]:
    experiment_path = _EXPERIMENT_PATH
    if not experiment_path.is_absolute():
        experiment_path = PROJECT_ROOT / experiment_path
    if not experiment_path.exists():
        raise FileNotFoundError(f"Experiment path not found: {experiment_path}")

    if experiment_path.is_file():
        input_html = experiment_path
        out_dir = input_html.parent
    else:
        out_dir = experiment_path
        input_html = find_input_html(out_dir)

    h5_path = find_h5_for_folder(out_dir)
    html_out = out_dir / "analyze_report.html"
    json_out = out_dir / "analyze_report.json"

    started = time.perf_counter()
    print(f"[analyze] experiment folder: {out_dir}")
    print(f"[analyze] input HTML: {input_html}")
    print(f"[analyze] source H5: {h5_path}")
    print(f"[analyze] GPU acceleration: {'cupy' if _GPU_AVAILABLE else 'disabled'}")

    times, ids, signal, intervals = load_signal_matrix(h5_path)
    training_frames, train_cutoff_frame, rl_start_frame, boundary_metadata = manual_boundaries(
        times,
        train_cutoff_time=_TRAIN_CUTOFF_TIME,
        rl_start_time=_RL_INFERENCE_START_TIME,
        stack_frames=_train_cfg.stack_frames,
    )
    print(
        "[analyze] loaded "
        f"{signal.shape[0]} frames x {signal.shape[1]} neurons; "
        f"training_cutoff={train_cutoff_frame:.3f}; "
        f"inference_start={rl_start_frame:.3f}"
    )

    train_signal = signal[:training_frames]
    light = build_light_vector(times, intervals)
    train_light = light[:training_frames]

    pca = PCA(n_components=_train_cfg.pca_dim, random_state=0)
    train_z = pca.fit_transform(train_signal).astype(np.float32)
    full_z = pca.transform(signal).astype(np.float32)

    train_states = build_stacked_states(train_z, _train_cfg.stack_frames)
    full_states = build_stacked_states(full_z, _train_cfg.stack_frames)
    target, target_metadata = choose_post_light_mean_target(
        times[:training_frames], train_states, train_light
    )

    dist = distance_to_target(full_states, target)
    dist_ma = rolling_mean(dist, _DIST_ROLLING_WINDOW)
    improvement_h = reward_like_improvement(dist, _REWARD_HORIZON)
    pop_mean = np.nanmean(signal, axis=1).astype(np.float32)

    # Discounted return (RL objective: G = sum gamma^t * r_t)
    gated_reward = np.where(
        (light > 0.5) & np.isfinite(improvement_h), improvement_h, 0.0
    )
    rl_mask = times >= rl_start_frame
    rl_idx = np.flatnonzero(rl_mask & np.isfinite(gated_reward))
    if rl_idx.size > 0:
        t0 = int(rl_idx[0])
        discounts = np.power(_train_cfg.gamma, (rl_idx - t0).astype(np.float64))
        rl_discounted_return = float(np.sum(gated_reward[rl_idx] * discounts))
        rl_discounted_return_avg = rl_discounted_return / float(rl_idx.size)
    else:
        rl_discounted_return = 0.0
        rl_discounted_return_avg = 0.0

    event_rows = event_effect_table(times, intervals, dist, train_cutoff_frame, rl_start_frame)
    lag_data = lag_sweep_by_phase(times, intervals, dist, train_cutoff_frame, rl_start_frame)
    metrics = metric_values(event_rows)
    metrics["rl_discounted_return"] = rl_discounted_return
    metrics["rl_discounted_return_avg"] = rl_discounted_return_avg

    target_matrix = target.reshape(_train_cfg.stack_frames, _train_cfg.pca_dim)
    target_current = target_matrix[-1]
    pc_scores = full_z[:, :_train_cfg.pca_dim]
    pc_shifted, target_shifted, _pc_centers, pc_offsets, _pc_y_offset = build_pc_waterfall(
        pc_scores, target_current
    )
    pca_variance_percent = pca.explained_variance_ratio_[:_train_cfg.pca_dim].astype(np.float32) * 100.0
    light_end_pc = build_light_end_pc_windows(
        times=times,
        pc_shifted=pc_shifted,
        intervals=intervals,
        pc_offsets=pc_offsets,
    )
    target_aligned_pc = build_target_aligned_pc_waterfall(
        times=times,
        pc_scores=pc_scores,
        intervals=intervals,
        target_current=target_current,
        train_cutoff_frame=train_cutoff_frame,
        rl_start_frame=rl_start_frame,
    )

    build_html(
        html_out=html_out,
        times=times,
        pc_scores=pc_scores,
        pc_shifted=pc_shifted,
        target_current=target_current,
        target_shifted=target_shifted,
        pc_offsets=pc_offsets,
        pca_variance_percent=pca_variance_percent,
        light=light,
        pop_mean=pop_mean,
        dist=dist,
        dist_ma=dist_ma,
        improvement_h=improvement_h,
        intervals=intervals,
        train_cutoff_frame=train_cutoff_frame,
        rl_start_frame=rl_start_frame,
        event_rows=event_rows,
        lag_data=lag_data,
        metrics=metrics,
        light_end_pc=light_end_pc,
        target_aligned_pc=target_aligned_pc,
    )

    payload = build_summary(
        input_html=input_html,
        h5_path=h5_path,
        html_out=html_out,
        json_out=json_out,
        times=times,
        ids=ids,
        pca=pca,
        target_metadata=target_metadata,
        training_frames=training_frames,
        train_cutoff_frame=train_cutoff_frame,
        rl_start_frame=rl_start_frame,
        boundary_metadata=boundary_metadata,
        event_rows=event_rows,
        lag_data=lag_data,
        dist=dist,
        improvement_h=improvement_h,
        light=light,
    )
    json_out.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - started
    print(f"[analyze] HTML saved: {html_out}")
    print(f"[analyze] JSON saved: {json_out}")
    print(f"[analyze] {metric_line(metrics)}")
    print(f"[timing] done in {elapsed:.2f}s")
    return payload


def main() -> None:
    build_report()


if __name__ == "__main__":
    main()
