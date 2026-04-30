"""HTML visualization generators for SAC replay validation results.

Provides two Plotly-based HTML reports:
- save_validation_prediction_html: waterfall neuron activity + p(light) timeline + predictions
- save_pc_policy_distribution_html: 3D PC-space policy distribution with time slider
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---- utils imports (relative first, absolute fallback) ----
try:
    from utils.path_utils import ensure_parent, resolve_output_path
except ImportError:
    import sys as _sys

    _project_root = str(Path(__file__).resolve().parents[1])
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)
    from utils.path_utils import ensure_parent, resolve_output_path

try:
    from scripts.vis_web_utils import draw_waterfall_plot
except ImportError:
    draw_waterfall_plot = None


# ============================================================
# Shared helpers
# ============================================================


def _rows_to_float_array(
    rows: Sequence[Dict[str, Any]], key: str, default: float = np.nan
) -> np.ndarray:
    values: List[float] = []
    for row in rows:
        value = row.get(key, default)
        if value == "":
            value = default
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            values.append(default)
    return np.asarray(values, dtype=np.float32)


def _rows_to_int_array(
    rows: Sequence[Dict[str, Any]], key: str, default: int = 0
) -> np.ndarray:
    values: List[int] = []
    for row in rows:
        value = row.get(key, default)
        if value == "":
            value = default
        try:
            values.append(int(value))
        except (TypeError, ValueError):
            values.append(default)
    return np.asarray(values, dtype=np.int64)


def _contiguous_true_ranges(mask: np.ndarray) -> List[Tuple[int, int]]:
    mask_bool = np.asarray(mask, dtype=bool).reshape(-1)
    ranges: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, value in enumerate(mask_bool.tolist()):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            ranges.append((start, idx - 1))
            start = None
    if start is not None:
        ranges.append((start, mask_bool.shape[0] - 1))
    return ranges


def _frame_durations_from_times(frame_time: np.ndarray) -> np.ndarray:
    times = np.asarray(frame_time, dtype=np.float32).reshape(-1)
    if times.size == 0:
        return np.zeros(0, dtype=np.float32)

    durations = np.ones(times.shape[0], dtype=np.float32)
    finite = np.isfinite(times)
    if int(finite.sum()) < 2:
        return durations

    diffs = np.diff(times)
    valid_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if valid_diffs.size == 0:
        return durations

    default_dt = float(np.median(valid_diffs))
    durations[:] = default_dt
    usable = np.isfinite(diffs) & (diffs > 0)
    durations[:-1] = np.where(usable, diffs, default_dt).astype(np.float32)
    return durations


def _decision_frequency_stats(
    rows: Sequence[Dict[str, Any]],
    action_threshold: float,
) -> Dict[str, Any]:
    n = len(rows)
    frame_time = _rows_to_float_array(rows, "frame_time")
    ready = _rows_to_float_array(rows, "state_ready", default=0.0) > 0.5
    recorded = _rows_to_float_array(rows, "recorded_light_on", default=0.0) > 0.5
    p_light = _rows_to_float_array(rows, "p_light_on", default=0.0)
    pred = ready & (p_light >= float(action_threshold))

    durations = _frame_durations_from_times(frame_time)
    if durations.shape[0] != n:
        durations = np.ones(n, dtype=np.float32)
    total_duration = float(np.sum(durations))
    pred_duration = float(np.sum(durations[pred])) if n else 0.0
    recorded_duration = float(np.sum(durations[recorded])) if n else 0.0

    return {
        "frames": int(n),
        "ready_frames": int(ready.sum()),
        "threshold": float(action_threshold),
        "pred_light_frames": int(pred.sum()),
        "recorded_light_frames": int(recorded.sum()),
        "pred_light_frame_ratio": float(pred.sum() / n) if n else 0.0,
        "recorded_light_frame_ratio": float(recorded.sum() / n) if n else 0.0,
        "total_duration": total_duration,
        "pred_light_duration": pred_duration,
        "recorded_light_duration": recorded_duration,
        "pred_light_duration_ratio": (
            float(pred_duration / total_duration) if total_duration > 0 else 0.0
        ),
        "recorded_light_duration_ratio": (
            float(recorded_duration / total_duration) if total_duration > 0 else 0.0
        ),
        "mean_p_light_on": float(np.mean(p_light[ready])) if ready.any() else 0.0,
    }


def _auto_waterfall_offset(activity: np.ndarray) -> float:
    x = np.asarray(activity, dtype=np.float32)
    if x.ndim != 2 or x.size == 0:
        return 1.0

    ranges: List[float] = []
    for col_idx in range(x.shape[1]):
        col = x[:, col_idx]
        finite = col[np.isfinite(col)]
        if finite.size:
            q05, q95 = np.percentile(finite, [5, 95])
            ranges.append(float(max(q95 - q05, 1e-6)))
    if not ranges:
        return 1.0
    return float(max(np.median(ranges) * 1.35, 1e-3))


def _x_bounds_for_range(
    x_values: np.ndarray, start: int, end: int
) -> Tuple[float, float]:
    x = np.asarray(x_values, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return float(start) - 0.5, float(end) + 0.5

    finite_diffs = np.diff(x)
    finite_diffs = finite_diffs[np.isfinite(finite_diffs) & (finite_diffs != 0)]
    default_step = (
        float(np.median(np.abs(finite_diffs))) if finite_diffs.size else 1.0
    )
    left_step = (
        abs(float(x[start] - x[start - 1])) if start > 0 else default_step
    )
    right_step = (
        abs(float(x[end + 1] - x[end])) if end + 1 < x.size else default_step
    )
    return float(x[start]) - 0.5 * left_step, float(x[end]) + 0.5 * right_step


def _build_waterfall_traces_with_existing_interface(
    x_values: np.ndarray,
    activity: np.ndarray,
    neuron_ids: np.ndarray,
    y_offset: float,
) -> Tuple[List[Any], Dict[str, Any]]:
    if draw_waterfall_plot is None:
        raise ImportError(
            "scripts.vis_web_utils.draw_waterfall_plot is required for validation waterfall HTML"
        )

    x = np.asarray(x_values, dtype=np.float32).reshape(-1)
    values = np.asarray(activity, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"activity must be 2D, got shape={values.shape}")

    if neuron_ids.shape[0] == values.shape[1]:
        ids = [int(v) for v in neuron_ids.tolist()]
    else:
        ids = list(range(values.shape[1]))
    y_dict = {ids[col_idx]: values[:, col_idx] for col_idx in range(values.shape[1])}

    waterfall_fig = draw_waterfall_plot(
        x=x,
        y_dict=y_dict,
        y_offset=float(y_offset),
        id_list=ids,
        fill_area=True,
        fig=go.Figure(),
    )
    return list(waterfall_fig.data), {}


def _project_frame_pcs(features: np.ndarray, pca: Any) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"features must be 2D, got shape={x.shape}")

    pca_mean = np.asarray(pca.mean_, dtype=np.float32).reshape(-1)
    if x.shape[1] != pca_mean.shape[0]:
        raise ValueError(
            f"PCA feature dim mismatch: features={x.shape[1]}, pca={pca_mean.shape[0]}"
        )

    bad = ~np.isfinite(x)
    if bool(bad.any()):
        x = x.copy()
        row_idx, col_idx = np.where(bad)
        x[row_idx, col_idx] = pca_mean[col_idx]
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return pca.transform(x).astype(np.float32)


# ============================================================
# Public HTML generators
# ============================================================


def save_validation_prediction_html(
    output_path: Path,
    features: np.ndarray,
    neuron_ids: np.ndarray,
    rows: Sequence[Dict[str, Any]],
    target_state: np.ndarray,
    pca_dim: int,
    action_threshold: float,
) -> Path:
    """Generate validation waterfall + p(light) timeline HTML report."""
    output_path = resolve_output_path(output_path)
    ensure_parent(output_path)

    n = len(rows)
    x_vals = np.arange(n, dtype=np.int64)
    seq_idx = _rows_to_int_array(rows, "seq_idx")
    frame_idx = _rows_to_int_array(rows, "frame_index")
    frame_time = _rows_to_float_array(rows, "frame_time")
    ready = _rows_to_float_array(rows, "state_ready", default=0.0) > 0.5
    recorded = _rows_to_float_array(rows, "recorded_light_on", default=0.0) > 0.5
    p_light = _rows_to_float_array(rows, "p_light_on", default=0.0)
    pred = ready & (p_light >= float(action_threshold))
    frequency = _decision_frequency_stats(rows, action_threshold)

    valid_seq = seq_idx[(seq_idx >= 0) & (seq_idx < int(features.shape[0]))]
    if valid_seq.size == n:
        waterfall_activity = features[seq_idx]
    else:
        waterfall_activity = np.zeros((max(1, n), 1), dtype=np.float32)
    x_plot = frame_idx.astype(np.float32)
    if x_plot.shape[0] != n or not np.isfinite(x_plot).all():
        x_plot = x_vals.astype(np.float32)
    y_offset = _auto_waterfall_offset(waterfall_activity)

    custom = (
        np.stack(
            [
                seq_idx.astype(np.float32),
                frame_idx.astype(np.float32),
                frame_time.astype(np.float32),
                ready.astype(np.float32),
                recorded.astype(np.float32),
            ],
            axis=1,
        )
        if n
        else np.zeros((0, 5), dtype=np.float32)
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.84, 0.16],
        vertical_spacing=0.045,
    )

    waterfall_traces, _waterfall_layout = _build_waterfall_traces_with_existing_interface(
        x_values=x_plot,
        activity=waterfall_activity,
        neuron_ids=neuron_ids,
        y_offset=y_offset,
    )
    for trace in waterfall_traces:
        fig.add_trace(trace, row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=p_light,
            mode="lines",
            line=dict(color="#1f77b4", width=2.0),
            customdata=custom,
            name="p(light)",
            hovertemplate=(
                "validation frame=%{x}<br>seq_idx=%{customdata[0]:.0f}"
                "<br>frame_index=%{customdata[1]:.0f}<br>frame_time=%{customdata[2]:.3f}"
                "<br>p(light)=%{y:.3f}<br>ready=%{customdata[3]:.0f}"
                "<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=recorded.astype(np.float32),
            mode="lines",
            fill="tozeroy",
            line=dict(color="#d62728", width=1.0),
            fillcolor="rgba(214,39,40,0.14)",
            name="recorded light",
        ),
        row=2,
        col=1,
    )
    pred_points = pred
    fig.add_trace(
        go.Scatter(
            x=x_plot[pred_points],
            y=p_light[pred_points],
            mode="markers",
            marker=dict(color="#ff9f1c", size=8, line=dict(color="#111111", width=0.8)),
            name="predicted light",
        ),
        row=2,
        col=1,
    )

    for start, end in _contiguous_true_ranges(pred_points):
        x0, x1 = _x_bounds_for_range(x_plot, start, end)
        for row_num in (1, 2):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(255, 191, 0, 0.24)",
                line_width=0,
                layer="below",
                row=row_num,
                col=1,
            )

    fig.add_hline(
        y=float(action_threshold),
        line=dict(color="#444444", width=1, dash="dash"),
        annotation_text=f"threshold={float(action_threshold):.2f}",
        annotation_position="top left",
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Neuron activity offset", showticklabels=False, row=1, col=1)
    fig.update_yaxes(title_text="Probability", range=[-0.05, 1.05], row=2, col=1)
    fig.update_xaxes(title_text="Volume/frame index", row=1, col=1)
    fig.update_xaxes(title_text="Volume/frame index", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=35, r=260, t=86, b=42),
        title=dict(
            text=(
                "Validation Replay "
                f" | predicted={frequency['pred_light_frame_ratio']:.2%}"
                f" ({frequency['pred_light_frames']}/{max(1, frequency['frames'])} frames)"
                f" | recorded={frequency['recorded_light_frame_ratio']:.2%}"
                f" | duration ratio={frequency['pred_light_duration_ratio']:.2%}"
            ),
            font=dict(size=15),
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.01,
            traceorder="normal",
            font=dict(size=10),
            itemsizing="constant",
        ),
    )
    fig.add_annotation(
        text=(
            f"Predicted light duration: {frequency['pred_light_duration']:.3g} / "
            f"{frequency['total_duration']:.3g} time units; "
            f"mean p(light)={frequency['mean_p_light_on']:.3f}; "
            f"threshold={frequency['threshold']:.2f}"
        ),
        xref="paper",
        yref="paper",
        x=0.0,
        y=1.055,
        showarrow=False,
        align="left",
        font=dict(size=12),
    )
    fig.write_html(
        str(output_path),
        include_plotlyjs="cdn",
        default_width="100%",
        default_height="100vh",
        config={"responsive": True},
    )
    return output_path


def save_pc_policy_distribution_html(
    output_path: Path,
    pc_scores: np.ndarray,
    rows: Sequence[Dict[str, Any]],
    target_state: np.ndarray,
    pca_dim: int,
    action_threshold: float,
) -> Path:
    """Generate 3D PC-space policy distribution HTML with time slider."""
    output_path = resolve_output_path(output_path)
    ensure_parent(output_path)

    n = len(rows)
    seq_idx = _rows_to_int_array(rows, "seq_idx")
    frame_idx = _rows_to_int_array(rows, "frame_index")
    frame_time = _rows_to_float_array(rows, "frame_time")
    ready = _rows_to_float_array(rows, "state_ready", default=0.0) > 0.5
    p_light = _rows_to_float_array(rows, "p_light_on", default=0.0)
    pred = ready & (p_light >= float(action_threshold))
    frequency = _decision_frequency_stats(rows, action_threshold)

    valid = (seq_idx >= 0) & (seq_idx < int(pc_scores.shape[0]))
    pcs = np.full((n, 3), np.nan, dtype=np.float32)
    pcs[valid] = 0.0
    if valid.any():
        copied = pc_scores[seq_idx[valid], : min(pc_scores.shape[1], 3)]
        pcs[valid, : copied.shape[1]] = copied

    target = np.asarray(target_state, dtype=np.float32).reshape(-1)
    target_current = np.zeros(3, dtype=np.float32)
    if target.size:
        current_slice = (
            target[-int(pca_dim) :] if target.size >= int(pca_dim) else target
        )
        target_current[: min(current_slice.size, 3)] = current_slice[:3]
    else:
        target_current[:] = np.nan

    custom = (
        np.stack(
            [
                seq_idx.astype(np.float32),
                frame_idx.astype(np.float32),
                frame_time.astype(np.float32),
                p_light.astype(np.float32),
            ],
            axis=1,
        )
        if n
        else np.zeros((0, 4), dtype=np.float32)
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scatter3d"}, {"type": "xy"}]],
        column_widths=[0.62, 0.38],
        horizontal_spacing=0.10,
        subplot_titles=(
            "Validation frames in 3D PC space; color is p(light)",
            "PC distribution grouped by predicted action",
        ),
    )

    scatter_mask = (
        ready
        & np.isfinite(pcs[:, 0])
        & np.isfinite(pcs[:, 1])
        & np.isfinite(pcs[:, 2])
    )
    trajectory_indices = np.flatnonzero(scatter_mask)
    fig.add_trace(
        go.Scatter3d(
            x=pcs[scatter_mask, 0],
            y=pcs[scatter_mask, 1],
            z=pcs[scatter_mask, 2],
            mode="markers",
            marker=dict(
                color=p_light[scatter_mask],
                colorscale="Viridis",
                cmin=0,
                cmax=1,
                size=4,
                opacity=0.56,
                colorbar=dict(title="p(light)", x=0.56),
            ),
            customdata=custom[scatter_mask],
            name="validation frames",
            hovertemplate=(
                "PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{z:.3f}"
                "<br>seq_idx=%{customdata[0]:.0f}"
                "<br>frame_index=%{customdata[1]:.0f}<br>frame_time=%{customdata[2]:.3f}"
                "<br>p(light)=%{customdata[3]:.3f}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    pred_mask = scatter_mask & pred
    fig.add_trace(
        go.Scatter3d(
            x=pcs[pred_mask, 0],
            y=pcs[pred_mask, 1],
            z=pcs[pred_mask, 2],
            mode="markers",
            marker=dict(symbol="diamond", color="#ff7f0e", size=5, line=dict(width=2)),
            name="predicted light",
        ),
        row=1,
        col=1,
    )
    if np.isfinite(target_current).all():
        fig.add_trace(
            go.Scatter3d(
                x=[target_current[0]],
                y=[target_current[1]],
                z=[target_current[2]],
                mode="markers+text",
                marker=dict(
                    symbol="diamond",
                    color="#d62728",
                    size=9,
                    line=dict(color="#111111", width=1),
                ),
                text=["target_state current"],
                textposition="top center",
                name="target_state current",
            ),
            row=1,
            col=1,
        )

    trajectory_trace_idx: Optional[int] = None
    current_trace_idx: Optional[int] = None
    if trajectory_indices.size > 0:
        first_idx = int(trajectory_indices[0])
        current_text = (
            f"frame={int(frame_idx[first_idx])}<br>"
            f"time={float(frame_time[first_idx]):.3f}<br>"
            f"p(light)={float(p_light[first_idx]):.3f}"
        )
        trajectory_trace_idx = len(fig.data)
        fig.add_trace(
            go.Scatter3d(
                x=[pcs[first_idx, 0]],
                y=[pcs[first_idx, 1]],
                z=[pcs[first_idx, 2]],
                mode="lines",
                line=dict(color="rgba(31,119,180,0.90)", width=5),
                name="trajectory to current time",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        current_trace_idx = len(fig.data)
        fig.add_trace(
            go.Scatter3d(
                x=[pcs[first_idx, 0]],
                y=[pcs[first_idx, 1]],
                z=[pcs[first_idx, 2]],
                mode="markers+text",
                marker=dict(
                    symbol="circle",
                    color="#ff7f0e" if pred[first_idx] else "#1f77b4",
                    size=8,
                    line=dict(color="#ffffff", width=1.0),
                ),
                text=[current_text],
                textposition="top center",
                customdata=custom[[first_idx]],
                name="current frame",
                hovertemplate=(
                    "current frame<br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<br>PC3=%{z:.3f}"
                    "<br>seq_idx=%{customdata[0]:.0f}"
                    "<br>frame_index=%{customdata[1]:.0f}<br>frame_time=%{customdata[2]:.3f}"
                    "<br>p(light)=%{customdata[3]:.3f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    group_specs = [
        ("PC1 no light", pcs[scatter_mask & ~pred, 0], "#7f7f7f"),
        ("PC1 predicted light", pcs[pred_mask, 0], "#ff7f0e"),
        ("PC2 no light", pcs[scatter_mask & ~pred, 1], "#bdbdbd"),
        ("PC2 predicted light", pcs[pred_mask, 1], "#ffbb78"),
        ("PC3 no light", pcs[scatter_mask & ~pred, 2], "#9edae5"),
        ("PC3 predicted light", pcs[pred_mask, 2], "#17becf"),
    ]
    for label, values, color in group_specs:
        values = values[np.isfinite(values)]
        fig.add_trace(
            go.Violin(
                y=values,
                name=label,
                box_visible=True,
                meanline_visible=True,
                points=False,
                line_color=color,
                fillcolor=color,
                opacity=0.58,
            ),
            row=1,
            col=2,
        )

    if trajectory_trace_idx is not None and current_trace_idx is not None:
        frames = []
        slider_steps = []
        for frame_num, row_idx in enumerate(trajectory_indices.tolist()):
            upto = trajectory_indices[: frame_num + 1]
            frame_name = str(frame_num)
            label = (
                str(int(frame_idx[row_idx]))
                if np.isfinite(frame_idx[row_idx])
                else str(frame_num)
            )
            current_text = (
                f"frame={int(frame_idx[row_idx])}<br>"
                f"time={float(frame_time[row_idx]):.3f}<br>"
                f"p(light)={float(p_light[row_idx]):.3f}"
            )
            frames.append(
                go.Frame(
                    name=frame_name,
                    data=[
                        go.Scatter3d(
                            x=pcs[upto, 0],
                            y=pcs[upto, 1],
                            z=pcs[upto, 2],
                            mode="lines",
                            line=dict(color="rgba(31,119,180,0.90)", width=5),
                        ),
                        go.Scatter3d(
                            x=[pcs[row_idx, 0]],
                            y=[pcs[row_idx, 1]],
                            z=[pcs[row_idx, 2]],
                            mode="markers+text",
                            marker=dict(
                                symbol="circle",
                                color="#ff7f0e" if pred[row_idx] else "#1f77b4",
                                size=8,
                                line=dict(color="#ffffff", width=1.0),
                            ),
                            text=[current_text],
                            textposition="top center",
                            customdata=custom[[row_idx]],
                        ),
                    ],
                    traces=[trajectory_trace_idx, current_trace_idx],
                )
            )
            slider_steps.append(
                {
                    "method": "animate",
                    "label": label,
                    "args": [
                        [frame_name],
                        {
                            "mode": "immediate",
                            "frame": {"duration": 0, "redraw": True},
                            "transition": {"duration": 0},
                        },
                    ],
                }
            )
        fig.frames = frames
        fig.update_layout(
            sliders=[
                {
                    "active": 0,
                    "currentvalue": {"prefix": "Frame: ", "font": {"size": 12}},
                    "pad": {"b": 10, "t": 45},
                    "len": 0.93,
                    "x": 0.04,
                    "y": -0.08,
                    "steps": slider_steps,
                }
            ],
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "left",
                    "x": 0.04,
                    "y": -0.15,
                    "showactive": False,
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "fromcurrent": True,
                                    "frame": {"duration": 35, "redraw": True},
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [
                                [None],
                                {
                                    "mode": "immediate",
                                    "frame": {"duration": 0, "redraw": False},
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                    ],
                }
            ],
        )

    fig.update_scenes(
        xaxis_title="PC1",
        yaxis_title="PC2",
        zaxis_title="PC3",
        aspectmode="data",
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="PC score", row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        height=760,
        title=dict(
            text=(
                "3D PC Policy Distribution with Time Slider"
                f" | threshold={float(action_threshold):.2f}"
                f" | predicted={frequency['pred_light_frame_ratio']:.2%}"
                f" ({frequency['pred_light_frames']}/{max(1, frequency['frames'])} frames)"
                f" | recorded={frequency['recorded_light_frame_ratio']:.2%}"
            ),
            font=dict(size=15),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path
