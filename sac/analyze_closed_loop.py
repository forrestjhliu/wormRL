"""Legacy vector-target post-analysis for closed-loop optogenetics experiments.

Generates an interactive HTML report + JSON summary from:
  - Training outputs (train_log.jsonl, PCA, target state)
  - Closed-loop experiment H5 data

Called by sac.zmq_closed_loop after training+inference, or standalone.
This module assumes a stacked PCA/vector target and reports Euclidean/L2
distance. AVA scalar-target runs skip this module and should use the AVA
distance definition |z_AVA - z_target|.

Outputs:
  {output_dir}/closed_loop_analysis.html
  {output_dir}/closed_loop_analysis.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    from .config import RAW_SIGNAL_FIELD, SIGNAL_FIELD_CHOICES, fps
except ImportError:
    from config import RAW_SIGNAL_FIELD, SIGNAL_FIELD_CHOICES, fps

# ============================================================
# Constants
# ============================================================

PCA_DIM_DEFAULT = 6
STACK_FRAMES_DEFAULT = int(3 * fps)
LAG_SWEEP_MAX_FRAMES = int(60 * fps)
EVENT_BEFORE_FRAMES = int(3 * fps)
EVENT_AFTER_FRAMES = int(5 * fps)
REWARD_HORIZON = int(3 * fps)
DIST_ROLLING_WINDOW = int(25 * fps)
PC_COLORS = ("#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#f59e0b", "#0891b2")


# ============================================================
# Data Loading
# ============================================================

def load_signal_matrix(
    h5_path: Path,
    source: str = "green",
    signal_field: str = RAW_SIGNAL_FIELD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load time-major signal matrix from a data_loader_saved-style H5.

    Returns (unique_times, unique_ids, signal_mat, intervals).
    """
    table_key = f"data_loader/dataframes/{source}/ori_dataframe/table"
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"

    with h5py.File(h5_path, "r") as h5f:
        table = h5f[table_key]
        if signal_field not in table.dtype.names:
            available = list(table.dtype.names or ())
            raise KeyError(f"Missing raw signal field {signal_field!r} in {table_key}. available={available}")
        times_col = np.asarray(table["time"][:], dtype=np.float64)
        ids_col = np.asarray(table["id"][:], dtype=np.float64)
        signal_col = np.asarray(table[signal_field][:], dtype=np.float32)
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)

    # Filter valid rows
    finite_t = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col)) & (ids_col > 0)
    unique_times = np.unique(times_col[finite_t]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))

    time_to_idx = {float(t): idx for idx, t in enumerate(unique_times)}
    id_to_col = {int(nid): idx for idx, nid in enumerate(unique_ids)}

    signal = np.full((len(unique_times), len(unique_ids)), np.nan, dtype=np.float32)
    valid_rows = finite_t & valid_id & np.isfinite(signal_col)
    for t_raw, id_raw, val in zip(times_col[valid_rows], ids_col[valid_rows], signal_col[valid_rows]):
        t_idx = time_to_idx.get(float(t_raw))
        col_idx = id_to_col.get(int(round(float(id_raw))))
        if t_idx is not None and col_idx is not None:
            signal[t_idx, col_idx] = float(val)

    signal = _forward_fill_columns(signal)
    return unique_times, unique_ids, signal, intervals


def _forward_fill_columns(x: np.ndarray) -> np.ndarray:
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
    """Align signal matrix columns to match target neuron ID order."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    target_ids = np.asarray(target_ids, dtype=np.int64).reshape(-1)
    id_to_col = {int(nid): idx for idx, nid in enumerate(ids)}
    aligned = np.full((signal.shape[0], len(target_ids)), np.nan, dtype=np.float32)
    for out_col, nid in enumerate(target_ids):
        src_col = id_to_col.get(int(nid))
        if src_col is not None:
            aligned[:, out_col] = signal[:, src_col]
    return _forward_fill_columns(aligned)


def build_light_vector(times: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    e = np.zeros(len(times), dtype=np.float32)
    for s, end in np.asarray(intervals, dtype=np.float32):
        e[(times >= float(s)) & (times <= float(end))] = 1.0
    return e


def load_eval_log(out_dir: Path) -> Dict[str, Any]:
    """Load train_log.jsonl and aggregate across ensemble agents by step."""
    log_path = out_dir / "train_log.jsonl"
    if not log_path.exists():
        return {}

    records: List[dict] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return {}

    by_step: Dict[int, List[dict]] = {}
    for r in records:
        step = r["step"]
        by_step.setdefault(step, []).append(r)

    steps = sorted(by_step.keys())
    keys = [
        "pseudo_reward_hard_lift", "pseudo_reward_soft_lift",
        "pseudo_reward_hard_raw", "pseudo_reward_soft_raw",
        "pseudo_reward_action1_ratio", "pseudo_reward_conditional_raw_mean",
        "pseudo_reward_conditional_lift_mean", "pseudo_reward_positive_pick_ratio",
        "convergence_score", "critic_loss", "entropy_gap_ma",
        "critic_cv", "critic_rel_improve", "mean_prob_action1",
    ]
    aggregated: Dict[str, list] = {"steps": steps}
    for key in keys:
        try:
            aggregated[key] = [float(np.mean([r[key] for r in by_step[s]])) for s in steps]
        except KeyError:
            aggregated[key] = [np.nan] * len(steps)

    # Best values
    hard_lift = np.array(aggregated["pseudo_reward_hard_lift"])
    finite = np.isfinite(hard_lift)
    if finite.any():
        best_idx = int(np.argmax(hard_lift[finite]))
        aggregated["best_step"] = steps[best_idx]
        for key in keys:
            aggregated[f"best_{key}"] = aggregated[key][best_idx]
    return aggregated


def load_reference(out_dir: Path) -> Dict[str, Any]:
    ref_path = out_dir / "pseudo_reward_reference.json"
    if ref_path.exists():
        with open(ref_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ============================================================
# State Building & Distance
# ============================================================

def build_stacked_states(z: np.ndarray, stack_frames: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    state_dim = z.shape[1] * stack_frames
    states = np.full((z.shape[0], state_dim), np.nan, dtype=np.float32)
    for i in range(stack_frames - 1, z.shape[0]):
        states[i] = z[i - stack_frames + 1 : i + 1].reshape(-1)
    return states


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
        lo = max(0, i - window + 1)
        chunk = x[lo : i + 1]
        if np.isfinite(chunk).any():
            out[i] = float(np.nanmean(chunk))
    return out


# ============================================================
# PC Waterfall
# ============================================================

def build_pc_waterfall(
    pc_scores: np.ndarray,
    target_current: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    values = np.asarray(pc_scores, dtype=np.float32)
    n_pc = values.shape[1]
    centers = np.zeros(n_pc, dtype=np.float32)
    robust_ranges: List[float] = []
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


# ============================================================
# Event Analysis
# ============================================================

def _window_mean(dist: np.ndarray, indices: range) -> float:
    vals = np.asarray([dist[i] for i in indices if 0 <= i < len(dist)], dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else float("nan")


def event_effect_table(
    times: np.ndarray,
    intervals: np.ndarray,
    dist: np.ndarray,
    rl_start_frame: float,
) -> List[dict]:
    rows: List[dict] = []
    for idx, (start, end) in enumerate(np.asarray(intervals, dtype=np.float32)):
        phase = "RL" if float(start) >= rl_start_frame else "Pre-RL"
        start_idx = int(np.searchsorted(times, float(start), side="left"))
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)

        before = _window_mean(dist, range(start_idx - EVENT_BEFORE_FRAMES, start_idx))
        after = _window_mean(dist, range(end_idx + 1, end_idx + 1 + EVENT_AFTER_FRAMES))
        during = _window_mean(dist, range(start_idx, end_idx + 1))
        min_during = float(np.nanmin(dist[start_idx : end_idx + 1])) if start_idx <= end_idx else float("nan")

        improvement_ba = before - after if np.isfinite(before) and np.isfinite(after) else float("nan")
        improvement_bm = before - min_during if np.isfinite(before) and np.isfinite(min_during) else float("nan")

        rows.append({
            "event_index": idx, "start": float(start), "end": float(end),
            "duration": float(end - start), "phase": phase,
            "distance_before": before, "distance_during_mean": during,
            "distance_after": after, "distance_min_during": min_during,
            "improvement_before_to_after": improvement_ba,
            "improvement_before_to_min": improvement_bm,
        })
    return rows


def lag_sweep(
    times: np.ndarray,
    intervals: np.ndarray,
    dist: np.ndarray,
    rl_start_frame: float,
    max_lag: int = LAG_SWEEP_MAX_FRAMES,
) -> dict:
    lags = np.arange(0, max_lag + 1, dtype=np.int64)
    phases = ("Pre-RL", "RL")
    raw: dict = {p: {"distance": [[] for _ in lags], "improvement": [[] for _ in lags]} for p in phases}

    for start, _end in np.asarray(intervals, dtype=np.float32):
        phase = "RL" if float(start) >= rl_start_frame else "Pre-RL"
        start_idx = int(np.searchsorted(times, float(start), side="left"))
        before = _window_mean(dist, range(start_idx - EVENT_BEFORE_FRAMES, start_idx))
        for lag_i, lag in enumerate(lags):
            idx = start_idx + int(lag)
            if 0 <= idx < len(dist) and np.isfinite(dist[idx]):
                d = float(dist[idx])
                raw[phase]["distance"][lag_i].append(d)
                if np.isfinite(before):
                    raw[phase]["improvement"][lag_i].append(float(before - d))

    result: dict = {"lags": lags.astype(int).tolist(), "max_lag": int(max_lag), "phases": {}}
    for phase in phases:
        dist_mean, impr_mean, counts = [], [], []
        for d_vals, i_vals in zip(raw[phase]["distance"], raw[phase]["improvement"]):
            d_arr = np.asarray(d_vals, dtype=np.float32)
            i_arr = np.asarray(i_vals, dtype=np.float32)
            counts.append(int(d_arr.size))
            dist_mean.append(float(np.nanmean(d_arr)) if d_arr.size else float("nan"))
            impr_mean.append(float(np.nanmean(i_arr)) if i_arr.size else float("nan"))

        d_arr = np.array(dist_mean, dtype=np.float32)
        i_arr = np.array(impr_mean, dtype=np.float32)
        best_d_idx = int(np.nanargmin(d_arr)) if np.isfinite(d_arr).any() else -1
        best_i_idx = int(np.nanargmax(i_arr)) if np.isfinite(i_arr).any() else -1

        result["phases"][phase] = {
            "event_count": int(max(counts)) if counts else 0,
            "counts": counts,
            "mean_distance": dist_mean,
            "mean_improvement": impr_mean,
            "best_lag_distance": int(lags[best_d_idx]) if best_d_idx >= 0 else None,
            "best_lag_improvement": int(lags[best_i_idx]) if best_i_idx >= 0 else None,
            "best_min_distance": float(d_arr[best_d_idx]) if best_d_idx >= 0 else float("nan"),
            "best_max_improvement": float(i_arr[best_i_idx]) if best_i_idx >= 0 else float("nan"),
        }
    return result


# ============================================================
# HTML Report
# ============================================================

def _add_phase_vlines(fig: go.Figure, row: int, col: int, xref: str, yref: str,
                      rl_start: float) -> None:
    for x, color, label in [(rl_start, "#dc2626", "RL start")]:
        fig.add_shape(
            type="line", x0=x, x1=x, y0=0, y1=1,
            xref=xref, yref=f"{yref} domain",
            line={"color": color, "width": 1.5, "dash": "dash"},
        )


def _add_light_rectangles(fig: go.Figure, intervals: np.ndarray, row: int, col: int,
                          xref: str, yref: str, rl_start: float) -> None:
    for s, e in intervals:
        color = "rgba(220,38,38,0.13)" if float(s) >= rl_start else "rgba(245,158,11,0.16)"
        fig.add_shape(
            type="rect", x0=float(s), x1=float(e), y0=0, y1=1,
            xref=xref, yref=f"{yref} domain",
            fillcolor=color, line_width=0, layer="below",
        )


def _add_ref_hline(fig: go.Figure, y: float, row: int, col: int, xref: str, yref: str) -> None:
    fig.add_shape(
        type="line", x0=0, x1=1, y0=y, y1=y,
        xref=f"{xref} domain", yref=yref,
        line={"color": "#64748b", "width": 1, "dash": "dash"},
    )


def build_html(
    times: np.ndarray,
    pc_shifted: np.ndarray,
    target_shifted: np.ndarray,
    pc_offsets: np.ndarray,
    pca_variance_pct: np.ndarray,
    dist: np.ndarray,
    dist_ma: np.ndarray,
    intervals: np.ndarray,
    rl_start_frame: float,
    event_rows: List[dict],
    lag_data: dict,
    eval_log: dict,
    output_path: Path,
    summary_text: str,
) -> Path:
    n_pc = pc_shifted.shape[1]
    n_rows = 6
    fig = make_subplots(
        rows=n_rows, cols=1,
        specs=[[{"type": "xy"}], [{"type": "xy"}], [{"type": "xy"}],
               [{"type": "xy"}], [{"type": "xy"}], [{"type": "xy"}]],
        subplot_titles=[
            "PC Waterfall (raw closed-loop activity projected via training PCA)",
            "Legacy L2 Distance to Vector Target State",
            "Lag Sweep: Distance & Improvement after Light Onset",
            "Per-Event Improvement (before - after distance)",
            "RL Training: Pseudo Reward Lift",
            "RL Training: Convergence, Critic Loss & Action Selectivity",
        ],
        vertical_spacing=0.06,
        row_heights=[0.22, 0.18, 0.18, 0.16, 0.13, 0.13],
    )

    # ---- Panel 1: PC Waterfall ----
    xref1, yref1 = "x", "y"
    _add_light_rectangles(fig, intervals, 1, 1, xref1, yref1, rl_start_frame)
    _add_phase_vlines(fig, 1, 1, xref1, yref1, rl_start_frame)

    for pc_idx in range(n_pc):
        color = PC_COLORS[pc_idx % len(PC_COLORS)]
        fig.add_trace(go.Scatter(
            x=times, y=pc_shifted[:, pc_idx],
            mode="lines", line={"color": color, "width": 1.6},
            name=f"PC{pc_idx + 1} ({pca_variance_pct[pc_idx]:.1f}%)",
            hovertemplate=f"frame=%{{x:.0f}}<br>PC{pc_idx + 1}=%{{y:.3f}}<extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[times[0], times[-1]],
            y=[target_shifted[pc_idx], target_shifted[pc_idx]],
            mode="lines", line={"color": color, "width": 1.2, "dash": "dash"},
            name=f"target PC{pc_idx + 1}", showlegend=False,
            hovertemplate=f"target PC{pc_idx + 1}=%{{y:.3f}}<extra></extra>",
        ), row=1, col=1)

    pc_y_min = float(np.nanmin(pc_shifted) - 1.0)
    pc_y_max = float(np.nanmax(pc_shifted) + 1.0)
    fig.update_yaxes(
        range=[pc_y_min, pc_y_max], row=1, col=1,
        tickmode="array", tickvals=pc_offsets.astype(float).tolist(),
        ticktext=[f"PC{i + 1}" for i in range(n_pc)],
    )

    # ---- Panel 2: legacy vector-target L2 distance ----
    xref2, yref2 = "x2", "y2"
    _add_light_rectangles(fig, intervals, 2, 1, xref2, yref2, rl_start_frame)
    _add_phase_vlines(fig, 2, 1, xref2, yref2, rl_start_frame)
    fig.add_trace(go.Scatter(
        x=times, y=dist, mode="lines",
        line={"color": "#94a3b8", "width": 0.8}, name="Legacy L2 distance",
        hovertemplate="frame=%{x:.0f}<br>distance=%{y:.4f}<extra></extra>",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=times, y=dist_ma, mode="lines",
        line={"color": "#0f172a", "width": 2.2}, name=f"rolling mean ({DIST_ROLLING_WINDOW})",
        hovertemplate="frame=%{x:.0f}<br>rolling distance=%{y:.4f}<extra></extra>",
    ), row=2, col=1)

    # ---- Panel 3: Lag Sweep (dual y-axis) ----
    lags = np.array(lag_data["lags"], dtype=np.float32)
    for phase, color in [("Pre-RL", "#f59e0b"), ("RL", "#dc2626")]:
        ps = lag_data["phases"][phase]
        fig.add_trace(go.Scatter(
            x=lags, y=ps["mean_distance"], mode="lines+markers",
            marker={"size": 5}, line={"color": color, "width": 2},
            name=f"{phase} distance",
            hovertemplate=f"{phase}<br>lag=%{{x:.0f}}<br>distance=%{{y:.4f}}<extra></extra>",
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=lags, y=ps["mean_improvement"], mode="lines+markers",
            marker={"size": 5}, line={"color": color, "width": 2, "dash": "dot"},
            name=f"{phase} improvement", yaxis="y9",
            hovertemplate=f"{phase}<br>lag=%{{x:.0f}}<br>improvement=%{{y:.4f}}<extra></extra>",
        ), row=3, col=1)
    _add_ref_hline(fig, 0.0, 3, 1, "x3", "y3")

    # ---- Panel 4: Per-Event Improvement ----
    event_x = [r["start"] for r in event_rows]
    event_y = [r["improvement_before_to_after"] for r in event_rows]
    event_colors = ["#dc2626" if r["phase"] == "RL" else "#f59e0b" for r in event_rows]
    fig.add_trace(go.Bar(
        x=event_x, y=event_y, marker_color=event_colors,
        name="before→after improvement",
        hovertemplate="event %{customdata[0]}<br>phase=%{customdata[1]}<br>"
                       "improvement=%{y:.4f}<extra></extra>",
        customdata=np.array([[r["event_index"], r["phase"]] for r in event_rows]),
    ), row=4, col=1)
    _add_ref_hline(fig, 0.0, 4, 1, "x4", "y4")
    _add_phase_vlines(fig, 4, 1, "x4", "y4", rl_start_frame)

    # ---- Panel 5: Pseudo Reward Lift ----
    if eval_log:
        steps = eval_log["steps"]
        fig.add_trace(go.Scatter(
            x=steps, y=eval_log["pseudo_reward_hard_lift"],
            mode="lines", line={"color": "#dc2626", "width": 2.2},
            name="Hard Lift (p>0.5)",
            hovertemplate="step=%{x}<br>hard lift=%{y:.3f}<extra></extra>",
        ), row=5, col=1)
        fig.add_trace(go.Scatter(
            x=steps, y=eval_log["pseudo_reward_soft_lift"],
            mode="lines", line={"color": "#2563eb", "width": 1.5, "dash": "dash"},
            name="Soft Lift (p-weighted)",
            hovertemplate="step=%{x}<br>soft lift=%{y:.3f}<extra></extra>",
        ), row=5, col=1)
        _add_ref_hline(fig, 0.0, 5, 1, "x5", "y5")

    # ---- Panel 6: Training Diagnostics ----
    if eval_log:
        steps = eval_log["steps"]
        # Convergence score
        fig.add_trace(go.Scatter(
            x=steps, y=eval_log["convergence_score"],
            mode="lines", line={"color": "#7c3aed", "width": 2},
            name="Convergence Score",
            hovertemplate="step=%{x}<br>convergence=%{y:.4f}<extra></extra>",
        ), row=6, col=1)
        # Critic loss (SAC equivalent of TD Error)
        fig.add_trace(go.Scatter(
            x=steps, y=eval_log["critic_loss"],
            mode="lines", line={"color": "#0891b2", "width": 1.5},
            name="Critic Loss (≈TD Error)",
            hovertemplate="step=%{x}<br>critic_loss=%{y:.4f}<extra></extra>",
        ), row=6, col=1)
        # Action selectivity
        fig.add_trace(go.Scatter(
            x=steps, y=eval_log["pseudo_reward_action1_ratio"],
            mode="lines", line={"color": "#16a34a", "width": 1.5, "dash": "dash"},
            name="Action=1 Ratio",
            hovertemplate="step=%{x}<br>action1_ratio=%{y:.3f}<extra></extra>",
        ), row=6, col=1)

    # ---- Layout ----
    fig.update_layout(
        title={
            "text": f"Closed-Loop Optogenetics Analysis<br><sup>{summary_text}</sup>",
            "x": 0.02, "xanchor": "left",
            "font": {"size": 22},
        },
        template="plotly_white",
        font={"size": 14},
        hoverlabel={"font_size": 13},
        height=3400,
        width=1400,
        margin={"l": 80, "r": 40, "t": 120, "b": 60},
    )
    fig.update_xaxes(title_text="Frame / time", row=1, col=1)
    fig.update_yaxes(title_text="PC score (offset)", row=1, col=1)
    fig.update_xaxes(title_text="Frame / time", row=2, col=1)
    fig.update_yaxes(title_text="Legacy L2 distance", row=2, col=1)
    fig.update_xaxes(title_text="Lag after light start (frames)", row=3, col=1)
    fig.update_yaxes(title_text="Mean distance", row=3, col=1)
    fig.update_xaxes(title_text="Event start frame", row=4, col=1)
    fig.update_yaxes(title_text="Before − after distance", row=4, col=1)
    fig.update_xaxes(title_text="Training step", row=5, col=1)
    fig.update_yaxes(title_text="Pseudo Reward Lift (σ)", row=5, col=1)
    fig.update_xaxes(title_text="Training step", row=6, col=1)
    fig.update_yaxes(title_text="Score / Loss / Ratio", row=6, col=1)
    fig.update_annotations(font_size=16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path


# ============================================================
# JSON Summary
# ============================================================

def build_summary(
    times: np.ndarray,
    dist: np.ndarray,
    intervals: np.ndarray,
    rl_start_frame: float,
    event_rows: List[dict],
    lag_data: dict,
    eval_log: dict,
    reference: dict,
    pca_variance_pct: np.ndarray,
    pca_dim: int,
    stack_frames: int,
    n_neurons: int,
) -> dict:
    rl_mask = times >= rl_start_frame
    pre_mask = ~rl_mask

    rl_dist = dist[rl_mask]
    rl_dist_finite = rl_dist[np.isfinite(rl_dist)]
    pre_dist = dist[pre_mask]
    pre_dist_finite = pre_dist[np.isfinite(pre_dist)]

    # Distance summary
    dist_summary = {
        "pre_rl_mean": float(np.mean(pre_dist_finite)) if pre_dist_finite.size else float("nan"),
        "rl_mean": float(np.mean(rl_dist_finite)) if rl_dist_finite.size else float("nan"),
        "rl_min": float(np.min(rl_dist_finite)) if rl_dist_finite.size else float("nan"),
    }
    rl_summary_window = int(50 * fps)
    if rl_dist_finite.size >= rl_summary_window:
        dist_summary["rl_start_window_mean"] = float(np.mean(rl_dist_finite[:rl_summary_window]))
        dist_summary["rl_end_window_mean"] = float(np.mean(rl_dist_finite[-rl_summary_window:]))
        dist_summary["rl_start_to_end_improvement"] = (
            dist_summary["rl_start_window_mean"] - dist_summary["rl_end_window_mean"]
        )

    # Event summary
    rl_events = [r for r in event_rows if r["phase"] == "RL"]
    pre_events = [r for r in event_rows if r["phase"] == "Pre-RL"]
    event_summary = {
        "pre_count": len(pre_events), "rl_count": len(rl_events),
    }
    for label, rows in [("pre", pre_events), ("rl", rl_events)]:
        imp = np.array([r["improvement_before_to_after"] for r in rows], dtype=np.float32)
        imp = imp[np.isfinite(imp)]
        event_summary[f"{label}_improvement_mean"] = float(np.mean(imp)) if imp.size else float("nan")
        event_summary[f"{label}_improvement_positive_ratio"] = float((imp > 0).mean()) if imp.size else float("nan")
        event_summary[f"{label}_improvement_std"] = float(np.std(imp)) if imp.size else float("nan")

    # Duration summary
    rl_dur = np.array([r["duration"] for r in rl_events])
    pre_dur = np.array([r["duration"] for r in pre_events])
    event_summary["pre_duration_mean"] = float(np.mean(pre_dur)) if pre_dur.size else float("nan")
    event_summary["rl_duration_mean"] = float(np.mean(rl_dur)) if rl_dur.size else float("nan")

    # RL training summary
    train_summary = {}
    if eval_log:
        train_summary = {
            "training_steps": eval_log["steps"][-1] if eval_log.get("steps") else 0,
            "final_hard_lift": eval_log.get("pseudo_reward_hard_lift", [np.nan])[-1],
            "final_soft_lift": eval_log.get("pseudo_reward_soft_lift", [np.nan])[-1],
            "final_convergence_score": eval_log.get("convergence_score", [np.nan])[-1],
            "final_action1_ratio": eval_log.get("pseudo_reward_action1_ratio", [np.nan])[-1],
            "final_critic_loss": eval_log.get("critic_loss", [np.nan])[-1],
        }
        if "best_step" in eval_log:
            train_summary.update({
                "best_step": eval_log["best_step"],
                "best_hard_lift": eval_log.get("best_pseudo_reward_hard_lift", np.nan),
                "best_hard_raw": eval_log.get("best_pseudo_reward_hard_raw", np.nan),
                "best_action1_ratio": eval_log.get("best_pseudo_reward_action1_ratio", np.nan),
                "best_positive_pick_ratio": eval_log.get("best_pseudo_reward_positive_pick_ratio", np.nan),
            })

    return {
        "experiment": {
            "total_frames": int(len(times)),
            "neurons": int(n_neurons),
            "pca_dim": int(pca_dim),
            "stack_frames": int(stack_frames),
            "rl_start_frame": float(rl_start_frame),
            "time_range": [float(times[0]), float(times[-1])],
        },
        "pca": {
            "explained_variance_pct": pca_variance_pct.astype(float).tolist(),
            "cumulative_variance_pct": float(np.sum(pca_variance_pct)),
        },
        "distance": dist_summary,
        "events": event_summary,
        "lag_sweep": lag_data,
        "training": train_summary,
        "reference_baseline": reference,
    }


# ============================================================
# Main Entry Point
# ============================================================

def analyze_closed_loop(
    out_dir: Path,
    closed_loop_h5: Path,
    *,
    output_dir: Optional[Path] = None,
    rl_start_frame: Optional[float] = None,
    signal_source: str = "green",
    signal_field: str = RAW_SIGNAL_FIELD,
) -> Path:
    """Run post-analysis and generate HTML report + JSON summary.

    Args:
        out_dir: Training output directory (contains train_log.jsonl, PCA, target, etc.)
        closed_loop_h5: Closed-loop experiment H5 file to analyze.
        output_dir: Where to save outputs (defaults to out_dir / 'analysis').
        rl_start_frame: Frame index where RL-driven stimulation begins.
                        Auto-detected if None.
        signal_source: H5 signal channel (green/red/ratio).
        signal_field: H5 signal field. Only all_raw_signals is supported.

    Returns:
        Path to the generated HTML report.
    """
    out_dir = Path(out_dir)
    closed_loop_h5 = Path(closed_loop_h5)
    if output_dir is None:
        output_dir = out_dir / "analysis"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[analyze] Loading training artifacts from {out_dir} ...")
    # Load training artifacts
    pca_components = np.load(out_dir / "pca_components.npy").astype(np.float32)
    pca_mean = np.load(out_dir / "pca_mean.npy").astype(np.float32)
    target_state = np.load(out_dir / "target_state.npy").astype(np.float32)
    try:
        train_neuron_ids = np.load(out_dir / "neuron_ids.npy").astype(np.int64)
    except FileNotFoundError:
        train_neuron_ids = None

    # Load config for pca_dim, stack_frames
    config_path = out_dir / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        pca_dim = config.get("pca_dim", PCA_DIM_DEFAULT)
        stack_frames = config.get("stack_frames", STACK_FRAMES_DEFAULT)
        if signal_source is None:
            signal_source = config.get("signal_source", "green")
    else:
        pca_dim = PCA_DIM_DEFAULT
        stack_frames = STACK_FRAMES_DEFAULT

    # Load closed-loop H5 signals
    print(f"[analyze] Loading closed-loop H5: {closed_loop_h5}")
    times, ids, signal_mat, intervals = load_signal_matrix(
        closed_loop_h5, source=signal_source, signal_field=signal_field,
    )
    print(f"[analyze] Closed-loop data: {signal_mat.shape} (T x N), "
          f"{len(intervals)} light events, time range [{times[0]:.0f}, {times[-1]:.0f}]")

    # Align neuron IDs
    if train_neuron_ids is not None:
        signal_mat = align_signal_to_ids(signal_mat, ids, train_neuron_ids)
        n_neurons = len(train_neuron_ids)
    else:
        n_neurons = signal_mat.shape[1]

    # PCA projection
    print(f"[analyze] PCA projection: {signal_mat.shape[1]} neurons → {pca_dim} PCs")
    pca_dim_actual = min(pca_dim, pca_components.shape[0])
    z = (signal_mat - pca_mean.reshape(1, -1)) @ pca_components[:pca_dim_actual].T
    z = z.astype(np.float32)

    # Load explained variance
    try:
        explained_var = np.load(out_dir / "pca_explained_variance_ratio.npy").astype(np.float32)
        explained_var = explained_var[:pca_dim_actual]
    except FileNotFoundError:
        explained_var = np.full(pca_dim_actual, np.nan, dtype=np.float32)
    pca_variance_pct = explained_var * 100.0

    # Frame stacking & target
    states = build_stacked_states(z, stack_frames)
    target_current = target_state.reshape(stack_frames, pca_dim_actual)[-1]

    # Distance
    dist = distance_to_target(states, target_state)
    dist_ma = rolling_mean(dist, window=DIST_ROLLING_WINDOW)

    # Build light vector
    light = build_light_vector(times, intervals)

    # Auto-detect RL start frame if not provided
    if rl_start_frame is None:
        # Heuristic: look for the first interval with duration < 3s (RL uses ~1s pulses)
        durations = intervals[:, 1] - intervals[:, 0]
        short_mask = durations < 3.0
        if short_mask.any():
            rl_start_frame = float(intervals[short_mask][0, 0])
        else:
            rl_start_frame = float(times[-1])  # treat all as pre-RL
        print(f"[analyze] Auto-detected RL start frame: {rl_start_frame:.0f}")

    # Event analysis
    print(f"[analyze] Computing event metrics ...")
    event_rows = event_effect_table(times, intervals, dist, rl_start_frame)
    lag_data = lag_sweep(times, intervals, dist, rl_start_frame)

    # Load training eval log & reference
    eval_log = load_eval_log(out_dir)
    reference = load_reference(out_dir)

    # Event summary for subtitle
    rl_events = [r for r in event_rows if r["phase"] == "RL"]
    pre_events = [r for r in event_rows if r["phase"] == "Pre-RL"]
    rl_imp = np.array([r["improvement_before_to_after"] for r in rl_events], dtype=np.float32)
    rl_imp = rl_imp[np.isfinite(rl_imp)]
    rl_imp_mean = float(np.mean(rl_imp)) if rl_imp.size else float("nan")
    rl_imp_pos = float((rl_imp > 0).mean()) if rl_imp.size else float("nan")

    rl_lag = lag_data["phases"]["RL"]
    best_lag = rl_lag.get("best_lag_distance", "N/A")

    summary_text = (
        f"RL start @ frame {rl_start_frame:.0f}. "
        f"Events: Pre-RL={len(pre_events)}, RL={len(rl_events)}. "
        f"RL best lag={best_lag}. "
        f"RL improvement mean={rl_imp_mean:.4f}, positive ratio={rl_imp_pos:.1%}. "
    )
    if eval_log:
        final_lift = eval_log.get("pseudo_reward_hard_lift", [np.nan])[-1]
        final_conv = eval_log.get("convergence_score", [np.nan])[-1]
        summary_text += (
            f"Final Hard Lift={final_lift:.2f}σ, "
            f"Convergence={final_conv:.3f}."
        )

    # Build HTML
    print(f"[analyze] Generating HTML report ...")
    _pw = build_pc_waterfall(z[:, :pca_dim_actual], target_current)
    html_path = output_dir / "closed_loop_analysis.html"
    build_html(
        times=times,
        pc_shifted=_pw[0],
        target_shifted=_pw[1],
        pc_offsets=_pw[3],
        pca_variance_pct=pca_variance_pct,
        dist=dist,
        dist_ma=dist_ma,
        intervals=intervals,
        rl_start_frame=rl_start_frame,
        event_rows=event_rows,
        lag_data=lag_data,
        eval_log=eval_log,
        output_path=html_path,
        summary_text=summary_text,
    )

    # Build JSON summary
    json_path = output_dir / "closed_loop_analysis.json"
    summary = build_summary(
        times=times, dist=dist, intervals=intervals,
        rl_start_frame=rl_start_frame, event_rows=event_rows,
        lag_data=lag_data, eval_log=eval_log, reference=reference,
        pca_variance_pct=pca_variance_pct, pca_dim=pca_dim_actual,
        stack_frames=stack_frames, n_neurons=n_neurons,
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print(f"[analyze] HTML saved: {html_path}")
    print(f"[analyze] JSON saved: {json_path}")
    return html_path


# ============================================================
# Standalone CLI
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Closed-loop optogenetics post-analysis")
    parser.add_argument("--out-dir", required=True, type=Path,
                        help="Training output directory (with train_log.jsonl, PCA, target)")
    parser.add_argument("--closed-loop-h5", required=True, type=Path,
                        help="Closed-loop experiment H5 file")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory for HTML/JSON (default: out_dir/analysis)")
    parser.add_argument("--rl-start-frame", type=float, default=None,
                        help="Frame index where RL-driven stimulation begins (auto-detect if omitted)")
    parser.add_argument("--signal-source", default="green",
                        help="H5 signal channel (default: green)")
    parser.add_argument("--signal-field", default=RAW_SIGNAL_FIELD, choices=SIGNAL_FIELD_CHOICES,
                        help="H5 signal field (only all_raw_signals is supported)")
    args = parser.parse_args()

    analyze_closed_loop(
        out_dir=args.out_dir,
        closed_loop_h5=args.closed_loop_h5,
        output_dir=args.output_dir,
        rl_start_frame=args.rl_start_frame,
        signal_source=args.signal_source,
        signal_field=args.signal_field,
    )
