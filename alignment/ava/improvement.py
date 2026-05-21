from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EventImprovementResult:
    mean_improvement: np.ndarray
    event_improvements: np.ndarray
    event_rows: list[dict[str, Any]]
    before_frames: int
    after_frames: int


def compute_light_end_improvement(
    signal: np.ndarray,
    times: np.ndarray,
    intervals: np.ndarray,
    *,
    before_frames: int,
    after_frames: int,
) -> EventImprovementResult:
    """Compute per-neuron post-light-end minus pre-light-end activity."""

    activity = np.asarray(signal, dtype=np.float32)
    frame_times = np.asarray(times, dtype=np.float32).reshape(-1)
    light_intervals = np.asarray(intervals, dtype=np.float32)
    if activity.ndim != 2:
        raise ValueError(f"signal must be 2D [time, neuron], got shape={activity.shape}")
    if frame_times.shape[0] != activity.shape[0]:
        raise ValueError(
            f"times length {frame_times.shape[0]} does not match signal frames {activity.shape[0]}"
        )
    if light_intervals.ndim != 2 or light_intervals.shape[1] != 2:
        raise ValueError(f"intervals must have shape [event, 2], got {light_intervals.shape}")
    if before_frames < 1 or after_frames < 1:
        raise ValueError(
            f"before_frames and after_frames must be >= 1, got {before_frames}, {after_frames}"
        )

    event_values: list[np.ndarray] = []
    event_rows: list[dict[str, Any]] = []
    for event_index, (start, end) in enumerate(light_intervals):
        end_idx = int(np.searchsorted(frame_times, float(end), side="right") - 1)
        if end_idx < 0 or end_idx >= activity.shape[0]:
            event_rows.append(
                {
                    "event_index": int(event_index),
                    "start": float(start),
                    "end": float(end),
                    "end_idx": int(end_idx),
                    "used": False,
                    "reason": "end_idx_out_of_bounds",
                }
            )
            continue

        before_idx = np.arange(end_idx - int(before_frames), end_idx, dtype=np.int64)
        after_idx = np.arange(end_idx + 1, end_idx + 1 + int(after_frames), dtype=np.int64)
        before_idx = before_idx[(before_idx >= 0) & (before_idx < activity.shape[0])]
        after_idx = after_idx[(after_idx >= 0) & (after_idx < activity.shape[0])]
        if before_idx.size == 0 or after_idx.size == 0:
            event_rows.append(
                {
                    "event_index": int(event_index),
                    "start": float(start),
                    "end": float(end),
                    "end_idx": int(end_idx),
                    "used": False,
                    "reason": "empty_before_or_after_window",
                }
            )
            continue

        before = np.nanmean(activity[before_idx], axis=0)
        after = np.nanmean(activity[after_idx], axis=0)
        improvement = (after - before).astype(np.float32)
        if not np.isfinite(improvement).any():
            event_rows.append(
                {
                    "event_index": int(event_index),
                    "start": float(start),
                    "end": float(end),
                    "end_idx": int(end_idx),
                    "used": False,
                    "reason": "no_finite_improvement",
                }
            )
            continue

        event_values.append(improvement)
        event_rows.append(
            {
                "event_index": int(event_index),
                "start": float(start),
                "end": float(end),
                "end_idx": int(end_idx),
                "used": True,
                "before_start_idx": int(before_idx[0]),
                "before_end_idx": int(before_idx[-1]),
                "after_start_idx": int(after_idx[0]),
                "after_end_idx": int(after_idx[-1]),
                "before_frame_count": int(before_idx.size),
                "after_frame_count": int(after_idx.size),
            }
        )

    if event_values:
        event_improvements = np.stack(event_values, axis=0).astype(np.float32)
        mean_improvement = np.nanmean(event_improvements, axis=0).astype(np.float32)
    else:
        event_improvements = np.empty((0, activity.shape[1]), dtype=np.float32)
        mean_improvement = np.full((activity.shape[1],), np.nan, dtype=np.float32)

    return EventImprovementResult(
        mean_improvement=mean_improvement,
        event_improvements=event_improvements,
        event_rows=event_rows,
        before_frames=int(before_frames),
        after_frames=int(after_frames),
    )
