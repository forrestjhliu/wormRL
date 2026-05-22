"""Legacy post-light-mean target helpers.

This file preserves the old stimulus-conditioned target construction for
reading historical analyses. New SAC/closed-loop code should use
target_mode="ava" instead.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def resolve_post_light_frame_offsets(
    post_light_frames: int,
    post_light_frame_start: int = 0,
) -> Tuple[int, int, np.ndarray]:
    """Resolve old inclusive post-light frame offsets.

    Offsets are relative to each light event end: 0 is the final light-on frame,
    1 is the first frame after the light turns off, and so on.
    """
    start = int(post_light_frame_start)
    end = int(post_light_frames)
    if start < 0:
        raise ValueError(f"post_light_frame_start must be >= 0, got {start}")
    if end < start:
        raise ValueError(
            "post_light_frame_end must be >= post_light_frame_start, "
            f"got start={start}, end={end}"
        )
    return start, end, np.arange(start, end + 1, dtype=np.int64)


def light_event_end_indices(e_t: np.ndarray) -> np.ndarray:
    """Return final frame index of each contiguous light-on event."""
    light_on = np.asarray(e_t, dtype=np.float32).reshape(-1) > 0.5
    if light_on.shape[0] == 0:
        return np.asarray([], dtype=np.int64)
    padded = np.concatenate([[False], light_on, [False]])
    return (np.flatnonzero(padded[:-1] & ~padded[1:]) - 1).astype(np.int64)


def select_post_light_mean_target(
    states_tkd: np.ndarray,
    e_t: np.ndarray,
    *,
    post_light_frames: int,
    post_light_frame_start: int = 0,
    index: Optional[int] = None,
) -> np.ndarray:
    """Old target: mean of valid stacked states after recorded light events.

    ``index`` is ignored and kept only to make historical call sites easier to
    compare with newer target-selection signatures.
    """
    _ = index
    states = np.asarray(states_tkd, dtype=np.float32)
    e = np.asarray(e_t, dtype=np.float32).reshape(-1)
    t = min(int(e.shape[0]), int(states.shape[0]))
    if t <= 0:
        raise ValueError("empty states/e_t for legacy post_light_mean target")
    states = states[:t]
    e = e[:t]
    valid_mask = np.isfinite(states).all(axis=1)

    _start, _end, offsets = resolve_post_light_frame_offsets(
        post_light_frames=int(post_light_frames),
        post_light_frame_start=int(post_light_frame_start),
    )
    light_idx = light_event_end_indices(e)
    if light_idx.shape[0] == 0:
        raise ValueError("legacy post_light_mean found no light-on events")

    candidate_idx = (light_idx[:, None].astype(np.int64) + offsets[None, :]).reshape(-1)
    candidate_idx = np.unique(candidate_idx[(candidate_idx >= 0) & (candidate_idx < t)])
    candidate_idx = candidate_idx[valid_mask[candidate_idx]]
    if candidate_idx.shape[0] == 0:
        raise ValueError("legacy post_light_mean found no valid post-light states")
    return states[candidate_idx].mean(axis=0).astype(np.float32)
