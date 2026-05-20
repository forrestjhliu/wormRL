"""Generate a legacy interactive target-state and policy-effect report for 2026-04-30.

The report reconstructs the online DQN feature space from the 971-frame
training H5, uses the training-time mean_last target, then projects the full
closed-loop experiment into the same PCA/stacked-state space. The primary
panel shows raw closed-loop activity projected onto PC1-PC6. Frame 1163
is treated as the start of the trained-policy test/deployment phase.
Distances in this report are legacy PCA/vector L2 distances, not the current
AVA scalar target distance used by the SAC/AVA closed-loop path.

Outputs:
  outputs/post_analyze_20260430/target_policy_effect_interactive.html
  outputs/post_analyze_20260430/target_policy_effect_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA


OUT_DIR = Path("outputs/post_analyze_20260430")
TRAIN_H5 = OUT_DIR / "w2_train_data_loader_saved.h5"
CLOSED_LOOP_H5 = OUT_DIR / "20260430_closed_loop.h5"
HTML_OUT = OUT_DIR / "target_policy_effect_interactive.html"
SUMMARY_OUT = OUT_DIR / "target_policy_effect_summary.json"

SIGNAL_SOURCE = "green"
SIGNAL_FIELD = "all_raw_signals"
PCA_DIM = 6
STACK_FRAMES = 5
TARGET_MODE = "mean_last"
TARGET_MEAN_LAST_K = 5
LAG_MARKER_FRAMES: tuple[int, ...] = ()
LAG_SWEEP_MAX_FRAMES = 60
TRAIN_CUTOFF_FRAME = 971.0
RL_TEST_START_FRAME = 1163.0
REWARD_HORIZON = 3
GAMMA = 0.99
EVENT_BEFORE_FRAMES = 3
EVENT_AFTER_FRAMES = 5
PC_COLORS = ("#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#f59e0b", "#0891b2")


def _as_float(value: object) -> float | None:
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return None
    return value_f if np.isfinite(value_f) else None


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    value_f = _as_float(value)
    if isinstance(value, (float, np.floating)) or value_f is not None:
        return value_f
    return value


def load_signal_matrix(
    h5_path: Path,
    source: str = SIGNAL_SOURCE,
    signal_field: str = SIGNAL_FIELD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a time-major signal matrix from data_loader_saved-style H5."""
    table_key = f"data_loader/dataframes/{source}/ori_dataframe/table"
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"

    with h5py.File(h5_path, "r") as h5f:
        table = h5f[table_key]
        if table.dtype.names is None or signal_field not in table.dtype.names:
            available = list(table.dtype.names or ())
            raise KeyError(f"Missing signal field {signal_field!r} in {table_key}. available={available}")
        times_col = np.asarray(table["time"][:], dtype=np.float64)
        ids_col = np.asarray(table["id"][:], dtype=np.float64)
        signal_col = np.asarray(table[signal_field][:], dtype=np.float32)
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)

    finite_time = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col)) & (ids_col > 0)
    unique_times = np.unique(times_col[finite_time]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))

    time_to_idx = {float(t): idx for idx, t in enumerate(unique_times.tolist())}
    id_to_col = {int(nid): idx for idx, nid in enumerate(unique_ids.tolist())}

    signal = np.full((unique_times.shape[0], unique_ids.shape[0]), np.nan, dtype=np.float32)
    valid_rows = finite_time & valid_id & np.isfinite(signal_col)
    for t_raw, id_raw, val in zip(times_col[valid_rows], ids_col[valid_rows], signal_col[valid_rows]):
        t_idx = time_to_idx.get(float(t_raw))
        col_idx = id_to_col.get(int(round(float(id_raw))))
        if t_idx is not None and col_idx is not None:
            signal[t_idx, col_idx] = float(val)

    signal = forward_fill_columns(signal)
    return unique_times, unique_ids, signal, intervals


def forward_fill_columns(x: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs column-wise, then replace remaining leading NaNs by zero."""
    out = np.asarray(x, dtype=np.float32).copy()
    for j in range(out.shape[1]):
        last = np.nan
        for i in range(out.shape[0]):
            if np.isfinite(out[i, j]):
                last = out[i, j]
            elif np.isfinite(last):
                out[i, j] = last
        col = out[:, j]
        col[~np.isfinite(col)] = 0.0
    return out


def align_signal_to_ids(signal: np.ndarray, ids: np.ndarray, target_ids: np.ndarray) -> np.ndarray:
    """Align a signal matrix to the training neuron-id order."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    target_ids = np.asarray(target_ids, dtype=np.int64).reshape(-1)
    id_to_col = {int(nid): idx for idx, nid in enumerate(ids.tolist())}
    aligned = np.full((signal.shape[0], target_ids.shape[0]), np.nan, dtype=np.float32)
    for out_col, neuron_id in enumerate(target_ids.tolist()):
        src_col = id_to_col.get(int(neuron_id))
        if src_col is not None:
            aligned[:, out_col] = signal[:, src_col]
    return forward_fill_columns(aligned)


def build_light_vector(times: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    e = np.zeros(times.shape[0], dtype=np.float32)
    for start, end in np.asarray(intervals, dtype=np.float32):
        mask = (times >= float(start)) & (times <= float(end))
        e[mask] = 1.0
    return e


def build_stacked_states(z: np.ndarray, stack_frames: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    state_dim = z.shape[1] * int(stack_frames)
    states = np.full((z.shape[0], state_dim), np.nan, dtype=np.float32)
    for i in range(int(stack_frames) - 1, z.shape[0]):
        states[i] = z[i - int(stack_frames) + 1 : i + 1].reshape(-1)
    return states


def choose_mean_last_target(
    train_times: np.ndarray,
    train_states: np.ndarray,
    k: int = TARGET_MEAN_LAST_K,
) -> tuple[np.ndarray, dict]:
    valid_mask = np.isfinite(train_states).all(axis=1)
    valid = train_states[valid_mask]
    if valid.shape[0] == 0:
        raise ValueError("No valid training states available for target selection.")

    k = max(1, min(int(k), valid.shape[0]))
    valid_indices = np.flatnonzero(valid_mask)
    target_indices = valid_indices[-k:]
    metadata = {
        "target_indices": target_indices.astype(int).tolist(),
        "target_frame_times": train_times[target_indices].astype(float).tolist(),
        "target_sample_count": int(target_indices.shape[0]),
        "target_stack_frame_time_span": [
            float(train_times[max(0, int(target_indices[0]) - STACK_FRAMES + 1)]),
            float(train_times[int(target_indices[-1])]),
        ],
    }
    return valid[-k:].mean(axis=0).astype(np.float32), metadata


def phase_for_times(times: np.ndarray) -> np.ndarray:
    phase = np.full(times.shape[0], "gap", dtype=object)
    phase[times <= TRAIN_CUTOFF_FRAME] = "train/pre-RL"
    phase[times >= RL_TEST_START_FRAME] = "RL test"
    return phase


def distance_to_target(states: np.ndarray, target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float32).reshape(1, -1)
    finite = np.isfinite(states).all(axis=1)
    dist = np.full(states.shape[0], np.nan, dtype=np.float32)
    dist[finite] = np.linalg.norm(states[finite] - target, axis=1)
    return dist


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.full_like(x, np.nan, dtype=np.float32)
    for i in range(x.shape[0]):
        lo = max(0, i - int(window) + 1)
        chunk = x[lo : i + 1]
        if np.isfinite(chunk).any():
            out[i] = float(np.nanmean(chunk))
    return out


def build_pc_waterfall(
    pc_scores: np.ndarray,
    target_current: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    values = np.asarray(pc_scores, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"pc_scores must be 2D, got shape={values.shape}")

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
    target_shifted = np.asarray(target_current, dtype=np.float32).reshape(-1)[:n_pc] - centers + offsets
    return shifted.astype(np.float32), target_shifted.astype(np.float32), centers, offsets, offset


def reward_like_improvement(dist: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(dist.shape[0], np.nan, dtype=np.float32)
    if horizon <= 0 or dist.shape[0] <= horizon:
        return out
    out[:-horizon] = dist[:-horizon] - dist[horizon:]
    return out


def summarize_window(dist: np.ndarray, indices: Iterable[int]) -> float:
    values = np.asarray([dist[i] for i in indices if 0 <= i < dist.shape[0]], dtype=np.float32)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def event_effect_table(times: np.ndarray, intervals: np.ndarray, dist: np.ndarray) -> list[dict]:
    rows: list[dict] = []
    for idx, (start, end) in enumerate(np.asarray(intervals, dtype=np.float32)):
        phase = "RL test" if float(start) >= RL_TEST_START_FRAME else "train/pre-RL"
        if float(start) >= TRAIN_CUTOFF_FRAME and float(start) < RL_TEST_START_FRAME:
            phase = "gap"

        start_idx = int(np.searchsorted(times, float(start), side="left"))
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)

        before = summarize_window(dist, range(start_idx - EVENT_BEFORE_FRAMES, start_idx))
        during = summarize_window(dist, range(start_idx, end_idx + 1))
        after = summarize_window(dist, range(end_idx + 1, end_idx + 1 + EVENT_AFTER_FRAMES))
        min_during = float(np.nanmin(dist[start_idx : end_idx + 1])) if start_idx <= end_idx else float("nan")

        rows.append(
            {
                "event_index": int(idx),
                "start": float(start),
                "end": float(end),
                "duration": float(end - start),
                "phase": phase,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "distance_before": before,
                "distance_during_mean": during,
                "distance_after": after,
                "distance_min_during": min_during,
                "improvement_before_to_after": before - after if np.isfinite(before) and np.isfinite(after) else float("nan"),
                "improvement_before_to_min": before - min_during if np.isfinite(before) and np.isfinite(min_during) else float("nan"),
            }
        )
    return rows


def lag_sweep_by_phase(
    times: np.ndarray,
    intervals: np.ndarray,
    dist: np.ndarray,
    max_lag: int = LAG_SWEEP_MAX_FRAMES,
) -> dict:
    lags = np.arange(0, int(max_lag) + 1, dtype=np.int64)
    phases = ("train/pre-RL", "RL test")
    raw: dict[str, dict[str, list[list[float]]]] = {
        phase: {
            "distance": [[] for _ in lags],
            "improvement_from_before": [[] for _ in lags],
        }
        for phase in phases
    }

    for start, _end in np.asarray(intervals, dtype=np.float32):
        start_f = float(start)
        if start_f <= TRAIN_CUTOFF_FRAME:
            phase = "train/pre-RL"
        elif start_f >= RL_TEST_START_FRAME:
            phase = "RL test"
        else:
            continue

        start_idx = int(np.searchsorted(times, start_f, side="left"))
        before = summarize_window(dist, range(start_idx - EVENT_BEFORE_FRAMES, start_idx))
        for lag_idx, lag in enumerate(lags.tolist()):
            idx = start_idx + int(lag)
            if 0 <= idx < dist.shape[0] and np.isfinite(dist[idx]):
                distance = float(dist[idx])
                raw[phase]["distance"][lag_idx].append(distance)
                if np.isfinite(before):
                    raw[phase]["improvement_from_before"][lag_idx].append(float(before - distance))

    result: dict[str, object] = {
        "reference": "light_start_plus_lag",
        "max_lag": int(max_lag),
        "lags": lags.astype(int).tolist(),
        "marked_lags": [int(lag) for lag in LAG_MARKER_FRAMES],
        "phases": {},
    }

    for phase in phases:
        distance_mean = []
        improvement_mean = []
        counts = []
        for distance_values, improvement_values in zip(raw[phase]["distance"], raw[phase]["improvement_from_before"]):
            distances = np.asarray(distance_values, dtype=np.float32)
            improvements = np.asarray(improvement_values, dtype=np.float32)
            counts.append(int(distances.size))
            distance_mean.append(float(np.nanmean(distances)) if distances.size else float("nan"))
            improvement_mean.append(float(np.nanmean(improvements)) if improvements.size else float("nan"))

        distance_arr = np.asarray(distance_mean, dtype=np.float32)
        improvement_arr = np.asarray(improvement_mean, dtype=np.float32)
        finite_distance = np.isfinite(distance_arr)
        finite_improvement = np.isfinite(improvement_arr)

        best_distance_idx = int(np.nanargmin(distance_arr)) if finite_distance.any() else None
        best_improvement_idx = int(np.nanargmax(improvement_arr)) if finite_improvement.any() else None
        result["phases"][phase] = {
            "event_count": int(max(counts) if counts else 0),
            "counts": counts,
            "mean_distance": distance_mean,
            "mean_improvement_from_before": improvement_mean,
            "best_lag_by_min_distance": int(lags[best_distance_idx]) if best_distance_idx is not None else None,
            "best_min_distance": float(distance_arr[best_distance_idx]) if best_distance_idx is not None else float("nan"),
            "best_lag_by_max_improvement": int(lags[best_improvement_idx]) if best_improvement_idx is not None else None,
            "best_max_improvement": float(improvement_arr[best_improvement_idx]) if best_improvement_idx is not None else float("nan"),
        }

    return result


def mean_where(values: np.ndarray, mask: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float32)[np.asarray(mask, dtype=bool)]
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def build_summary(
    train_times: np.ndarray,
    times: np.ndarray,
    light: np.ndarray,
    dist: np.ndarray,
    improvement: np.ndarray,
    event_rows: list[dict],
    lag_sweep: dict,
    pca: PCA,
    train_ids: np.ndarray,
    target_metadata: dict,
) -> dict:
    rl_mask = times >= RL_TEST_START_FRAME
    pre_mask = times <= TRAIN_CUTOFF_FRAME
    rl_idx = np.flatnonzero(rl_mask & np.isfinite(dist))
    start_window = rl_idx[: min(50, rl_idx.shape[0])]
    end_window = rl_idx[-min(50, rl_idx.shape[0]) :] if rl_idx.shape[0] else np.array([], dtype=np.int64)

    rl_events = [r for r in event_rows if r["phase"] == "RL test"]
    pre_events = [r for r in event_rows if r["phase"] == "train/pre-RL"]

    def event_mean(rows: list[dict], key: str) -> float:
        vals = np.asarray([r[key] for r in rows], dtype=np.float32)
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if vals.size else float("nan")

    def event_positive_ratio(rows: list[dict], key: str) -> float:
        vals = np.asarray([r[key] for r in rows], dtype=np.float32)
        vals = vals[np.isfinite(vals)]
        return float((vals > 0).mean()) if vals.size else float("nan")

    action_mask = light > 0.5
    return {
        "train_h5": TRAIN_H5,
        "closed_loop_h5": CLOSED_LOOP_H5,
        "html": HTML_OUT,
        "signal_source": SIGNAL_SOURCE,
        "signal_field": SIGNAL_FIELD,
        "pca_dim": PCA_DIM,
        "stack_frames": STACK_FRAMES,
        "target_mode": TARGET_MODE,
        "target_description": "Mean of the last five valid stacked states from the 971-frame training H5 raw signal field, matching sac.data_utils mean_last.",
        "target_mean_last_k": TARGET_MEAN_LAST_K,
        "target_sample_count": int(target_metadata["target_sample_count"]),
        "target_state_end_times_in_training": target_metadata["target_frame_times"],
        "target_stack_frame_time_span": target_metadata["target_stack_frame_time_span"],
        "train_cutoff_frame": TRAIN_CUTOFF_FRAME,
        "rl_test_start_frame": RL_TEST_START_FRAME,
        "training_frames": int(train_times.shape[0]),
        "closed_loop_frames": int(times.shape[0]),
        "neurons": int(train_ids.shape[0]),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.astype(float).tolist(),
        "pca_cumulative_explained_variance": float(np.sum(pca.explained_variance_ratio_)),
        "distance": {
            "pre_mean": mean_where(dist, pre_mask),
            "rl_mean": mean_where(dist, rl_mask),
            "rl_start_window_mean": summarize_window(dist, start_window),
            "rl_end_window_mean": summarize_window(dist, end_window),
            "rl_start_to_end_window_improvement": summarize_window(dist, start_window) - summarize_window(dist, end_window),
            "rl_min": mean_where(np.array([np.nanmin(dist[rl_mask])], dtype=np.float32), np.array([True])),
        },
        "reward_like_improvement_h3": {
            "light_on_mean": mean_where(improvement, action_mask),
            "light_off_mean": mean_where(improvement, ~action_mask),
            "rl_light_on_mean": mean_where(improvement, action_mask & rl_mask),
            "rl_light_off_mean": mean_where(improvement, (~action_mask) & rl_mask),
        },
        "events": {
            "pre_count": len(pre_events),
            "rl_count": len(rl_events),
            "pre_before_to_after_mean": event_mean(pre_events, "improvement_before_to_after"),
            "improvement": event_mean(rl_events, "improvement_before_to_after"),
            "pre_positive_before_to_after_ratio": event_positive_ratio(pre_events, "improvement_before_to_after"),
            "improvement_ration": event_positive_ratio(rl_events, "improvement_before_to_after"),
            "pre_before_to_min_mean": event_mean(pre_events, "improvement_before_to_min"),
            "rl_before_to_min_mean": event_mean(rl_events, "improvement_before_to_min"),
        },
        "lag_sweep": lag_sweep,
    }


def subplot_axis_refs(row: int, col: int) -> tuple[str, str]:
    axis_refs = {
        (1, 1): ("x", "y"),
        (3, 1): ("x2", "y2"),
        (4, 1): ("x3", "y3"),
        (5, 1): ("x4", "y4"),
        (6, 1): ("x5", "y5"),
        (7, 1): ("x6", "y6"),
        (8, 1): ("x7", "y7"),
    }
    try:
        return axis_refs[(row, col)]
    except KeyError as exc:
        raise ValueError(f"No xy axis mapping for subplot row={row}, col={col}") from exc


def add_phase_vlines(fig: go.Figure, row: int, col: int) -> None:
    xref, yref = subplot_axis_refs(row, col)
    for x, color, width in (
        (TRAIN_CUTOFF_FRAME, "#2563eb", 1.5),
        (RL_TEST_START_FRAME, "#7c3aed", 1.7),
    ):
        fig.add_shape(
            type="line",
            x0=x,
            x1=x,
            y0=0,
            y1=1,
            xref=xref,
            yref=f"{yref} domain",
            line={"color": color, "width": width, "dash": "dash"},
        )


def add_reference_hline(fig: go.Figure, y: float, row: int, col: int, color: str = "#475569") -> None:
    xref, yref = subplot_axis_refs(row, col)
    fig.add_shape(
        type="line",
        x0=0,
        x1=1,
        y0=float(y),
        y1=float(y),
        xref=f"{xref} domain",
        yref=yref,
        line={"color": color, "width": 1, "dash": "dash"},
    )


def add_lag_band(fig: go.Figure, row: int, col: int) -> None:
    if not LAG_MARKER_FRAMES:
        return
    xref, yref = subplot_axis_refs(row, col)
    fig.add_shape(
        type="rect",
        x0=min(LAG_MARKER_FRAMES) - 0.5,
        x1=max(LAG_MARKER_FRAMES) + 0.5,
        y0=0,
        y1=1,
        xref=xref,
        yref=f"{yref} domain",
        fillcolor="rgba(22, 163, 74, 0.12)",
        line_width=0,
        layer="below",
    )


def add_light_rectangles(fig: go.Figure, intervals: np.ndarray, row: int, col: int) -> None:
    xref, yref = subplot_axis_refs(row, col)
    for start, end in intervals:
        start_f = float(start)
        if start_f < TRAIN_CUTOFF_FRAME:
            color = "rgba(245, 158, 11, 0.16)"
        elif start_f >= RL_TEST_START_FRAME:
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


def build_html_report() -> dict:
    train_times, train_ids, train_signal, _train_intervals = load_signal_matrix(TRAIN_H5)
    times, ids, closed_signal_raw, intervals = load_signal_matrix(CLOSED_LOOP_H5)
    closed_signal = align_signal_to_ids(closed_signal_raw, ids, train_ids)
    light = build_light_vector(times, intervals)

    pca = PCA(n_components=PCA_DIM, random_state=0)
    train_z = pca.fit_transform(train_signal).astype(np.float32)
    full_z = pca.transform(closed_signal).astype(np.float32)

    train_states = build_stacked_states(train_z, STACK_FRAMES)
    full_states = build_stacked_states(full_z, STACK_FRAMES)
    target, target_metadata = choose_mean_last_target(train_times, train_states)

    dist = distance_to_target(full_states, target)
    dist_ma = rolling_mean(dist, window=25)
    improvement_h = reward_like_improvement(dist, REWARD_HORIZON)
    pop_mean = np.nanmean(closed_signal, axis=1)
    phases = phase_for_times(times)
    event_rows = event_effect_table(times, intervals, dist)
    lag_sweep = lag_sweep_by_phase(times, intervals, dist)
    summary = build_summary(train_times, times, light, dist, improvement_h, event_rows, lag_sweep, pca, train_ids, target_metadata)

    target_matrix = target.reshape(STACK_FRAMES, PCA_DIM)
    target_current = target_matrix[-1]
    summary["target_current_pc_values"] = target_current.astype(float).tolist()
    summary["target_state_pc_stack"] = target_matrix.astype(float).tolist()

    pc_scores = full_z[:, :PCA_DIM]
    pc_shifted, target_shifted, pc_centers, pc_offsets, pc_y_offset = build_pc_waterfall(pc_scores, target_current)
    pca_variance_percent = pca.explained_variance_ratio_[:PCA_DIM].astype(np.float32) * 100.0
    variance_text = "Explained variance: " + " | ".join(
        f"PC{i + 1}={float(v):.1f}%" for i, v in enumerate(pca_variance_percent)
    )
    summary["pc_waterfall"] = {
        "source_h5": CLOSED_LOOP_H5,
        "signal_field": SIGNAL_FIELD,
        "trace": "closed-loop raw signal projected with training PCA",
        "pc_centers_subtracted_for_display": pc_centers.astype(float).tolist(),
        "pc_vertical_offset": float(pc_y_offset),
        "pca_explained_variance_percent": pca_variance_percent.astype(float).tolist(),
    }

    row_heights = [0.18, 0.15, 0.11, 0.11, 0.14, 0.11, 0.10, 0.10]
    n_rows = 8
    vs = 0.035
    total_w = sum(row_heights) + vs * (n_rows - 1)
    legend_y_centers = []
    for i in range(n_rows):
        below = sum(row_heights[i + 1 :]) + vs * (n_rows - 1 - i)
        y0 = below / total_w
        y1 = (below + row_heights[i]) / total_w
        legend_y_centers.append((y0 + y1) / 2)

    fig = make_subplots(
        rows=8,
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
        ],
        subplot_titles=[
            "Smoothed closed-loop activity projected onto PC1-PC6",
            "Closed-loop trajectory in PCA space",
            "Lag sweep: mean distance to target after light start",
            "Lag sweep: improvement from pre-light baseline",
            "Distance to target over time",
            "Per-event distance improvement",
            "Before vs after event distance",
            "Population activity and light intervals",
        ],
        vertical_spacing=vs,
        row_heights=row_heights,
    )

    add_light_rectangles(fig, intervals, row=1, col=1)
    add_phase_vlines(fig, row=1, col=1)
    for pc_idx in range(PCA_DIM):
        pc_name = f"PC{pc_idx + 1}"
        color = PC_COLORS[pc_idx % len(PC_COLORS)]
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
                line={"color": color, "width": 1.8},
                name=f"{pc_name} ({pca_variance_percent[pc_idx]:.1f}% var)",
                legend="legend",
                customdata=customdata,
                hovertemplate=(
                    f"frame=%{{x:.0f}}<br>{pc_name} score=%{{customdata[0]:.4f}}"
                    "<br>mean_last target=%{customdata[1]:.4f}"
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
                line={"color": color, "width": 1.3, "dash": "dash"},
                name="mean_last target PC line",
                legend="legend",
                legendgroup="mean_last_target",
                showlegend=pc_idx == 0,
                customdata=np.asarray(
                    [
                        [target_current[pc_idx], pca_variance_percent[pc_idx]],
                        [target_current[pc_idx], pca_variance_percent[pc_idx]],
                    ],
                    dtype=np.float32,
                ),
                hovertemplate=(
                    f"{pc_name} mean_last target=%{{customdata[0]:.4f}}"
                    "<br>explained variance=%{customdata[1]:.2f}%<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    pc_y_values = np.concatenate([pc_shifted[np.isfinite(pc_shifted)], target_shifted[np.isfinite(target_shifted)]])
    if pc_y_values.size:
        pc_y_min = float(np.min(pc_y_values) - pc_y_offset * 0.35)
        pc_y_max = float(np.max(pc_y_values) + pc_y_offset * 0.45)
        fig.update_yaxes(range=[pc_y_min, pc_y_max], row=1, col=1)
        fig.add_annotation(
            x=float(times[0]),
            y=pc_y_max,
            text=variance_text,
            showarrow=False,
            xanchor="left",
            yanchor="top",
            align="left",
            bgcolor="rgba(255,255,255,0.82)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font={"size": 15, "color": "#0f172a"},
            row=1,
            col=1,
        )

    pc_traces = [
        ("train/pre-RL", "#64748b", 4),
        ("gap", "#2563eb", 4),
        ("RL test", "#dc2626", 5),
    ]
    for phase_name, color, size in pc_traces:
        mask = phases == phase_name
        fig.add_trace(
            go.Scatter3d(
                x=full_z[mask, 0],
                y=full_z[mask, 1],
                z=full_z[mask, 2],
                mode="markers+lines",
                marker={"size": size, "color": color, "opacity": 0.72},
                line={"color": color, "width": 2},
                name=phase_name,
                legend="legend2",
                text=[f"frame {float(t):.0f}<br>phase={phase_name}" for t in times[mask]],
                hovertemplate="%{text}<br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{z:.3f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    light_mask = (light > 0.5) & (times >= RL_TEST_START_FRAME)
    fig.add_trace(
        go.Scatter3d(
            x=full_z[light_mask, 0],
            y=full_z[light_mask, 1],
            z=full_z[light_mask, 2],
            mode="markers",
            marker={"size": 6, "color": "#f59e0b", "symbol": "diamond", "opacity": 0.92},
            name="RL light-on frames",
            legend="legend2",
            hovertemplate="RL light frame<br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{z:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[target_current[0]],
            y=[target_current[1]],
            z=[target_current[2]],
            mode="markers+text",
            marker={"size": 10, "color": "#16a34a", "symbol": "diamond"},
            text=["target"],
            textposition="top center",
            name="target current PC",
            legend="legend2",
            hovertemplate="target current slice<br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{z:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    lags = np.asarray(lag_sweep["lags"], dtype=np.float32)
    lag_styles = [
        ("train/pre-RL", "#64748b", "train/pre-RL"),
        ("RL test", "#dc2626", "RL test"),
    ]
    for phase_name, color, label in lag_styles:
        phase_sweep = lag_sweep["phases"][phase_name]
        counts = phase_sweep["counts"]
        mean_distance = np.asarray(phase_sweep["mean_distance"], dtype=np.float32)
        mean_improvement = np.asarray(phase_sweep["mean_improvement_from_before"], dtype=np.float32)
        hover = [
            f"{label}<br>lag={int(lag)}<br>events={int(count)}"
            for lag, count in zip(lags, counts)
        ]
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=mean_distance,
                mode="lines+markers",
                marker={"size": 6, "color": color},
                line={"color": color, "width": 2.4},
                name=f"{label} lag distance",
                legend="legend3",
                text=hover,
                hovertemplate="%{text}<br>mean distance=%{y:.4f}<extra></extra>",
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=mean_improvement,
                mode="lines+markers",
                marker={"size": 6, "color": color},
                line={"color": color, "width": 2.4, "dash": "dot" if phase_name == "train/pre-RL" else "solid"},
                name=f"{label} lag improvement",
                legend="legend4",
                text=hover,
                hovertemplate="%{text}<br>mean improvement=%{y:.4f}<extra></extra>",
            ),
            row=4,
            col=1,
        )

        best_distance_lag = phase_sweep["best_lag_by_min_distance"]
        if best_distance_lag is not None:
            idx = int(best_distance_lag)
            fig.add_trace(
                go.Scatter(
                    x=[best_distance_lag],
                    y=[mean_distance[idx]],
                    mode="markers",
                    marker={"size": 13, "color": color, "symbol": "star"},
                    name=f"{label} closest lag",
                    legend="legend3",
                    showlegend=False,
                    hovertemplate=f"{label}<br>closest lag=%{{x:.0f}}<br>distance=%{{y:.4f}}<extra></extra>",
                ),
                row=3,
                col=1,
            )

        best_improvement_lag = phase_sweep["best_lag_by_max_improvement"]
        if best_improvement_lag is not None:
            idx = int(best_improvement_lag)
            fig.add_trace(
                go.Scatter(
                    x=[best_improvement_lag],
                    y=[mean_improvement[idx]],
                    mode="markers",
                    marker={"size": 13, "color": color, "symbol": "star"},
                    name=f"{label} best improvement lag",
                    legend="legend4",
                    showlegend=False,
                    hovertemplate=f"{label}<br>best improvement lag=%{{x:.0f}}<br>improvement=%{{y:.4f}}<extra></extra>",
                ),
                row=4,
                col=1,
            )

    add_lag_band(fig, row=3, col=1)
    add_lag_band(fig, row=4, col=1)
    add_reference_hline(fig, y=0.0, row=4, col=1)

    fig.add_trace(
        go.Scatter(
            x=times,
            y=dist,
            mode="lines",
            line={"color": "#94a3b8", "width": 1},
            name="distance to target",
            legend="legend5",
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
            line={"color": "#0f172a", "width": 2.5},
            name="distance rolling mean",
            legend="legend5",
            hovertemplate="frame=%{x:.0f}<br>rolling distance=%{y:.4f}<extra></extra>",
        ),
        row=5,
        col=1,
    )
    add_light_rectangles(fig, intervals, row=5, col=1)
    add_phase_vlines(fig, row=5, col=1)

    event_x = [r["start"] for r in event_rows]
    event_y = [r["improvement_before_to_after"] for r in event_rows]
    event_colors = [
        "#dc2626" if r["phase"] == "RL test" else "#f59e0b" if r["phase"] == "train/pre-RL" else "#94a3b8"
        for r in event_rows
    ]
    fig.add_trace(
        go.Bar(
            x=event_x,
            y=event_y,
            marker_color=event_colors,
            name="before-after improvement",
            legend="legend6",
            hovertext=[
                (
                    f"event {r['event_index']}<br>phase={r['phase']}<br>"
                    f"start={r['start']:.0f}<br>duration={r['duration']:.2f}<br>"
                    f"before={r['distance_before']:.4f}<br>after={r['distance_after']:.4f}<br>"
                    f"improvement={r['improvement_before_to_after']:.4f}"
                )
                for r in event_rows
            ],
            hovertemplate="%{hovertext}<extra></extra>",
        ),
        row=6,
        col=1,
    )
    add_reference_hline(fig, y=0.0, row=6, col=1)
    add_phase_vlines(fig, row=6, col=1)

    before = [r["distance_before"] for r in event_rows]
    after = [r["distance_after"] for r in event_rows]
    event_labels = [f"{r['phase']} {r['event_index']}" for r in event_rows]
    fig.add_trace(
        go.Scatter(
            x=before,
            y=after,
            mode="markers",
            marker={"color": event_colors, "size": 8, "opacity": 0.8},
            name="event before/after",
            legend="legend7",
            text=event_labels,
            hovertemplate="%{text}<br>before=%{x:.4f}<br>after=%{y:.4f}<extra></extra>",
        ),
        row=7,
        col=1,
    )
    finite_before_after = np.asarray(before + after, dtype=np.float32)
    finite_before_after = finite_before_after[np.isfinite(finite_before_after)]
    if finite_before_after.size:
        mn = float(np.min(finite_before_after))
        mx = float(np.max(finite_before_after))
        fig.add_trace(
            go.Scatter(
                x=[mn, mx],
                y=[mn, mx],
                mode="lines",
                line={"color": "#64748b", "dash": "dash"},
                name="no change",
                legend="legend7",
                hoverinfo="skip",
            ),
            row=7,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=times,
            y=pop_mean,
            mode="lines",
            line={"color": "#14532d", "width": 1.2},
            name="population mean",
            legend="legend8",
            hovertemplate="frame=%{x:.0f}<br>population mean=%{y:.4f}<extra></extra>",
        ),
        row=8,
        col=1,
    )
    light_scaled = np.nanmin(pop_mean) + light * (np.nanmax(pop_mean) - np.nanmin(pop_mean)) * 0.12
    fig.add_trace(
        go.Scatter(
            x=times,
            y=light_scaled,
            mode="lines",
            line={"color": "#dc2626", "width": 1},
            name="light-on indicator",
            legend="legend8",
            hovertemplate="frame=%{x:.0f}<br>light on=%{customdata}<extra></extra>",
            customdata=light.astype(int),
        ),
        row=8,
        col=1,
    )
    add_light_rectangles(fig, intervals, row=8, col=1)
    add_phase_vlines(fig, row=8, col=1)

    distance_summary = summary["distance"]
    event_summary = summary["events"]
    lag_summary = summary["lag_sweep"]["phases"]["RL test"]
    subtitle = (
        f"Target matches training mean_last on {SIGNAL_FIELD} ({TARGET_MODE}, PCA={PCA_DIM}, stack={STACK_FRAMES}). "
        f"RL test starts at frame {RL_TEST_START_FRAME:.0f}. "
        f"RL closest lag = {lag_summary['best_lag_by_min_distance']} frames. "
        f"RL start-to-end window distance improvement = "
        f"{distance_summary['rl_start_to_end_window_improvement']:.4f}; "
        f"improvement = {event_summary['improvement']:.4f}; "
        f"improvement_ration = {event_summary['improvement_ration']:.1%}."
    )

    fig.update_layout(
        title={
            "text": "2026-04-30 closed-loop target-state and policy-effect report<br>"
            f"<sup>{subtitle}</sup>",
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 28},
        },
        template="plotly_white",
        font={"size": 18},
        hoverlabel={"font_size": 17},
        height=5600,
        width=1400,
        legend=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[0],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        legend2=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[1],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        legend3=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[2],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        legend4=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[3],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        legend5=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[4],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        legend6=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[5],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        legend7=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[6],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        legend8=dict(
            orientation="v", yanchor="middle", y=legend_y_centers[7],
            xanchor="left", x=1.02, font={"size": 18},
        ),
        margin={"l": 95, "r": 260, "t": 150, "b": 80},
    )
    fig.update_annotations(font_size=22)
    fig.update_annotations(selector={"text": variance_text}, font_size=15)
    fig.update_xaxes(title_text="Frame / time", row=1, col=1)
    fig.update_yaxes(
        title_text="PC score + display offset",
        tickmode="array",
        tickvals=pc_offsets.astype(float).tolist(),
        ticktext=[f"PC{i + 1}<br>{pca_variance_percent[i]:.1f}%" for i in range(PCA_DIM)],
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Lag after light start (frames)", row=3, col=1)
    fig.update_yaxes(title_text="Legacy mean L2 distance", row=3, col=1)
    fig.update_xaxes(title_text="Lag after light start (frames)", row=4, col=1)
    fig.update_yaxes(title_text="Mean baseline - lag distance", row=4, col=1)
    fig.update_xaxes(title_text="Frame / time", row=5, col=1)
    fig.update_yaxes(title_text="Legacy L2 distance", row=5, col=1)
    fig.update_xaxes(title_text="Event start frame", row=6, col=1)
    fig.update_yaxes(title_text="Before - after distance", row=6, col=1)
    fig.update_xaxes(title_text="Distance before event", row=7, col=1)
    fig.update_yaxes(title_text="Distance after event", row=7, col=1)
    fig.update_xaxes(title_text="Frame / time", row=8, col=1)
    fig.update_yaxes(title_text="Population mean raw green signal", row=8, col=1)
    fig.update_layout(
        scene={
            "xaxis": {"title": {"text": "PC1", "font": {"size": 20}}, "tickfont": {"size": 16}},
            "yaxis": {"title": {"text": "PC2", "font": {"size": 20}}, "tickfont": {"size": 16}},
            "zaxis": {"title": {"text": "PC3", "font": {"size": 20}}, "tickfont": {"size": 16}},
        }
    )
    fig.update_xaxes(title_font={"size": 20}, tickfont={"size": 17})
    fig.update_yaxes(title_font={"size": 20}, tickfont={"size": 17})

    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(HTML_OUT), include_plotlyjs="cdn")

    payload = {
        "summary": summary,
        "event_effects": event_rows,
        "notes": [
            "Positive before-to-after improvement means the trajectory is closer to target after the event.",
            "Target matches sac.data_utils mode=mean_last: mean of the last five valid stacked training states from all_raw_signals.",
            "The first panel subtracts each PC median only for waterfall display; hover values report raw PC scores.",
            "Lag sweep is observational: it shows timing relative to light events, not causal proof.",
            "PCA sign is arbitrary; distances and relative trajectories are computed consistently in the reconstructed basis.",
        ],
    }
    SUMMARY_OUT.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = build_html_report()
    print(f"[OK] HTML saved: {HTML_OUT}")
    print(f"[OK] Summary saved: {SUMMARY_OUT}")
    print(json.dumps(json_safe(summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
