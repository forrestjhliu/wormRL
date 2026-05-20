import argparse
import json
import os
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np
import zmq

print(
    "[legacy] scripts/legacy/post_light_mean/legacy_post_light_mean_naive_baseline.py preserves the "
    "old post_light_mean naive baseline for historical analysis. Do not use it "
    "for new AVA-target experiments."
)

try:
    from sac.config import (
        DEFAULT_TRAIN_CONFIG,
        RAW_SIGNAL_FIELD,
        SIGNAL_FIELD_CHOICES,
        SIGNAL_SOURCE_CHOICES,
        TrainConfig,
    )
    from sac.data_utils import (
        compute_reward_signal,
    )
    from sac.h5_to_feature import (
        extract_frame_index,
        generate_messages_from_h5,
        load_light_labels_for_frame_times,
        messages_to_feature_matrix,
    )
    from sac.inference_logging import (
        build_inference_log_metadata,
        extract_frame_time_info,
        write_inference_log_jsonl,
    )
except ImportError:
    from config import (
        DEFAULT_TRAIN_CONFIG,
        RAW_SIGNAL_FIELD,
        SIGNAL_FIELD_CHOICES,
        SIGNAL_SOURCE_CHOICES,
        TrainConfig,
    )
    from data_utils import (
        compute_reward_signal,
    )
    from h5_to_feature import (
        extract_frame_index,
        generate_messages_from_h5,
        load_light_labels_for_frame_times,
        messages_to_feature_matrix,
    )
    from inference_logging import (
        build_inference_log_metadata,
        extract_frame_time_info,
        write_inference_log_jsonl,
    )

try:
    from scripts.legacy.post_light_mean.legacy_post_light_mean_target import (
        light_event_end_indices,
        resolve_post_light_frame_offsets,
    )
except ImportError:
    from legacy_post_light_mean_target import (
        light_event_end_indices,
        resolve_post_light_frame_offsets,
    )

try:
    from utils.filter import batch_denoise_median_sg
except ImportError:
    batch_denoise_median_sg = None


DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD = -0.5


def find_most_light_responsive_neuron(ratio: np.ndarray, e: np.ndarray) -> dict[str, Any]:
    """Find the neuron whose next-step change is most affected by light on/off."""
    if ratio.ndim != 2:
        raise ValueError(f"ratio must be 2D (T, F), got shape={ratio.shape}")
    if ratio.shape[0] < 2:
        raise ValueError("ratio is too short; need at least 2 time steps.")

    e_bin = (np.asarray(e).reshape(-1) > 0.5).astype(np.int64)
    if e_bin.shape[0] != ratio.shape[0]:
        t = min(e_bin.shape[0], ratio.shape[0])
        ratio = ratio[:t]
        e_bin = e_bin[:t]

    delta = ratio[1:] - ratio[:-1]
    a = e_bin[:-1]
    on_mask = a == 1
    off_mask = a == 0

    if int(on_mask.sum()) == 0 or int(off_mask.sum()) == 0:
        raise ValueError("Need both light-on and light-off samples to estimate responsiveness.")

    delta_on = delta[on_mask]
    delta_off = delta[off_mask]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mu_on = np.nanmean(delta_on, axis=0)
        mu_off = np.nanmean(delta_off, axis=0)
    diff = mu_on - mu_off

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        var_on = np.nanvar(delta_on, axis=0)
        var_off = np.nanvar(delta_off, axis=0)
    pooled_std = np.sqrt(0.5 * (var_on + var_off) + 1e-8)
    effect = diff / pooled_std

    effect = np.nan_to_num(effect, nan=0.0, posinf=0.0, neginf=0.0)
    score = np.abs(effect)
    neuron_idx = int(np.argmax(score))

    topk = min(10, score.shape[0])
    top_idx = np.argsort(score)[::-1][:topk]
    top_list = []
    for i in top_idx:
        top_list.append(
            {
                "neuron_index": int(i),
                "score_abs_effect": float(score[i]),
                "effect_size": float(effect[i]),
                "delta_on_minus_off": float(diff[i]),
            }
        )

    return {
        "neuron_index": neuron_idx,
        "effect_size": float(effect[neuron_idx]),
        "delta_on_minus_off": float(diff[neuron_idx]),
        "light_on_samples": int(on_mask.sum()),
        "light_off_samples": int(off_mask.sum()),
        "top_responsive_neurons": top_list,
    }


def _post_light_mean_targets(
    ratio: np.ndarray,
    e: np.ndarray,
    *,
    post_light_frames: int = DEFAULT_TRAIN_CONFIG.target_post_light_frames,
) -> tuple[np.ndarray, dict[str, Any]]:
    ratio = np.asarray(ratio, dtype=np.float32)
    e_bin = (np.asarray(e, dtype=np.float32).reshape(-1) > 0.5).astype(np.int64)
    t = min(int(ratio.shape[0]), int(e_bin.shape[0]))
    if t <= 0:
        raise ValueError("empty ratio/e for post_light_mean targets")
    ratio = ratio[:t]
    e_bin = e_bin[:t]

    offset_start, offset_end, offsets = resolve_post_light_frame_offsets(
        post_light_frames=int(post_light_frames),
    )
    light_idx = light_event_end_indices(e_bin)
    if light_idx.shape[0] == 0:
        raise ValueError("post_light_mean targets found no light-on events")

    candidate_idx = (light_idx[:, None].astype(np.int64) + offsets[None, :]).reshape(-1)
    candidate_idx = np.unique(candidate_idx[(candidate_idx >= 0) & (candidate_idx < t)])
    if candidate_idx.shape[0] == 0:
        raise ValueError("post_light_mean targets found no candidate frames")

    values = ratio[candidate_idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        targets = np.nanmean(values, axis=0).astype(np.float32)

    finite_counts = np.isfinite(values).sum(axis=0)
    metadata = {
        "target_mode": "post_light_mean",
        "post_light_frame_start": int(offset_start),
        "post_light_frame_end": int(offset_end),
        "light_event_count": int(light_idx.shape[0]),
        "target_sample_count": int(candidate_idx.shape[0]),
        "finite_target_count": int(np.isfinite(targets).sum()),
        "min_finite_samples_per_target": int(finite_counts.min()) if finite_counts.size else 0,
    }
    return targets, metadata


def _light_event_start_end_indices(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    light_on = (np.asarray(e).reshape(-1) > 0.5).astype(bool)
    padded = np.concatenate([[False], light_on, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    return starts.astype(np.int64), ends.astype(np.int64)


def find_most_light_improved_neuron(
    ratio: np.ndarray,
    e: np.ndarray,
    *,
    post_light_frames: int = DEFAULT_TRAIN_CONFIG.target_post_light_frames,
    before_frames: int = DEFAULT_TRAIN_CONFIG.analysis_event_before_frames,
    after_frames: int = DEFAULT_TRAIN_CONFIG.analysis_event_after_frames,
) -> dict[str, Any]:
    """Find the neuron with the largest event-window toward-target improvement."""
    if ratio.ndim != 2:
        raise ValueError(f"ratio must be 2D (T, F), got shape={ratio.shape}")
    before_frames = int(before_frames)
    after_frames = int(after_frames)
    if before_frames < 1 or after_frames < 1:
        raise ValueError(
            f"before_frames and after_frames must be >= 1, got {before_frames}, {after_frames}"
        )
    if ratio.shape[0] < before_frames + after_frames + 1:
        raise ValueError("ratio is too short for event-window improvement selection.")

    e_bin = (np.asarray(e).reshape(-1) > 0.5).astype(np.int64)
    if e_bin.shape[0] != ratio.shape[0]:
        t = min(e_bin.shape[0], ratio.shape[0])
        ratio = ratio[:t]
        e_bin = e_bin[:t]

    targets, target_metadata = _post_light_mean_targets(
        ratio,
        e_bin,
        post_light_frames=int(post_light_frames),
    )
    valid_target = np.isfinite(targets)
    if not bool(valid_target.any()):
        raise ValueError("No finite post_light_mean targets for improvement selection.")

    starts, ends = _light_event_start_end_indices(e_bin)
    event_improvements = []
    for start_idx, end_idx in zip(starts.tolist(), ends.tolist()):
        before_idx = np.arange(start_idx - before_frames, start_idx, dtype=np.int64)
        after_idx = np.arange(end_idx + 1, end_idx + 1 + after_frames, dtype=np.int64)
        before_idx = before_idx[(before_idx >= 0) & (before_idx < ratio.shape[0])]
        after_idx = after_idx[(after_idx >= 0) & (after_idx < ratio.shape[0])]
        if before_idx.size == 0 or after_idx.size == 0:
            continue
        before_dist = np.abs(ratio[before_idx] - targets[None, :])
        after_dist = np.abs(ratio[after_idx] - targets[None, :])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            before = np.nanmean(before_dist, axis=0)
            after = np.nanmean(after_dist, axis=0)
        event_improvements.append(before - after)

    if not event_improvements:
        raise ValueError("No valid light events for event-window improvement selection.")

    improvement = np.stack(event_improvements, axis=0).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_improvement = np.nanmean(improvement, axis=0)
        std_improvement = np.nanstd(improvement, axis=0)

    score = np.where(valid_target & np.isfinite(mean_improvement), mean_improvement, -np.inf)
    if not bool(np.isfinite(score).any()):
        raise ValueError("No finite improvement scores for neuron selection.")
    neuron_idx = int(np.argmax(score))

    topk = min(10, score.shape[0])
    finite_order_scores = np.nan_to_num(score, nan=-np.inf)
    top_idx = np.argsort(finite_order_scores)[::-1][:topk]
    top_list = []
    for i in top_idx:
        if not np.isfinite(score[i]):
            continue
        top_list.append(
            {
                "neuron_index": int(i),
                "score_mean_event_improvement": float(score[i]),
                "mean_event_improvement": float(mean_improvement[i]),
                "std_event_improvement": float(std_improvement[i]),
                "target_value": float(targets[i]),
            }
        )

    return {
        "neuron_index": neuron_idx,
        "score_mean_event_improvement": float(score[neuron_idx]),
        "mean_event_improvement": float(mean_improvement[neuron_idx]),
        "std_event_improvement": float(std_improvement[neuron_idx]),
        "target_value": float(targets[neuron_idx]),
        "event_before_frames": int(before_frames),
        "event_after_frames": int(after_frames),
        "light_event_count": int(len(event_improvements)),
        "top_improved_neurons": top_list,
        "target": target_metadata,
    }


def estimate_light_effect_for_neuron(ratio: np.ndarray, e: np.ndarray, neuron_index: int) -> dict[str, Any]:
    """Estimate light effect size for a specific neuron index."""
    if ratio.ndim != 2:
        raise ValueError(f"ratio must be 2D (T, F), got shape={ratio.shape}")
    if neuron_index < 0 or neuron_index >= ratio.shape[1]:
        raise ValueError(f"neuron_index out of range: {neuron_index}, valid=[0, {ratio.shape[1]-1}]")
    if ratio.shape[0] < 2:
        raise ValueError("ratio is too short; need at least 2 time steps.")

    e_bin = (np.asarray(e).reshape(-1) > 0.5).astype(np.int64)
    t = min(ratio.shape[0], e_bin.shape[0])
    ratio = ratio[:t]
    e_bin = e_bin[:t]

    trace = ratio[:, neuron_index]
    delta = trace[1:] - trace[:-1]
    a = e_bin[:-1]
    on = delta[a == 1]
    off = delta[a == 0]
    if on.size == 0 or off.size == 0:
        raise ValueError("Need both light-on and light-off samples to estimate responsiveness.")

    mu_on = finite_mean(on)
    mu_off = finite_mean(off)
    if not np.isfinite(mu_on) or not np.isfinite(mu_off):
        raise ValueError(f"Selected neuron {neuron_index} has no finite light-on/off deltas.")
    diff = mu_on - mu_off

    on_finite = on[np.isfinite(on)]
    off_finite = off[np.isfinite(off)]
    var_on = float(np.var(on_finite)) if on_finite.size > 0 else 0.0
    var_off = float(np.var(off_finite)) if off_finite.size > 0 else 0.0
    pooled_std = float(np.sqrt(0.5 * (var_on + var_off) + 1e-8))
    effect = float(diff / pooled_std)

    return {
        "neuron_index": int(neuron_index),
        "effect_size": effect,
        "delta_on_minus_off": diff,
        "light_on_samples": int((a == 1).sum()),
        "light_off_samples": int((a == 0).sum()),
    }


def estimate_light_improvement_for_neuron(
    ratio: np.ndarray,
    e: np.ndarray,
    neuron_index: int,
    target_value: float,
    *,
    before_frames: int = DEFAULT_TRAIN_CONFIG.analysis_event_before_frames,
    after_frames: int = DEFAULT_TRAIN_CONFIG.analysis_event_after_frames,
) -> dict[str, Any]:
    """Estimate event-window improvement for one neuron's distance to its scalar target."""
    if ratio.ndim != 2:
        raise ValueError(f"ratio must be 2D (T, F), got shape={ratio.shape}")
    if neuron_index < 0 or neuron_index >= ratio.shape[1]:
        raise ValueError(f"neuron_index out of range: {neuron_index}, valid=[0, {ratio.shape[1]-1}]")
    before_frames = int(before_frames)
    after_frames = int(after_frames)
    if before_frames < 1 or after_frames < 1:
        raise ValueError(
            f"before_frames and after_frames must be >= 1, got {before_frames}, {after_frames}"
        )

    e_bin = (np.asarray(e).reshape(-1) > 0.5).astype(np.int64)
    t = min(ratio.shape[0], e_bin.shape[0])
    if t < before_frames + after_frames + 1:
        raise ValueError("Need more frames to estimate event-window improvement.")
    trace = np.asarray(ratio[:t, neuron_index], dtype=np.float32)
    e_bin = e_bin[:t]

    starts, ends = _light_event_start_end_indices(e_bin)
    event_improvements = []
    for start_idx, end_idx in zip(starts.tolist(), ends.tolist()):
        before_idx = np.arange(start_idx - before_frames, start_idx, dtype=np.int64)
        after_idx = np.arange(end_idx + 1, end_idx + 1 + after_frames, dtype=np.int64)
        before_idx = before_idx[(before_idx >= 0) & (before_idx < trace.shape[0])]
        after_idx = after_idx[(after_idx >= 0) & (after_idx < trace.shape[0])]
        if before_idx.size == 0 or after_idx.size == 0:
            continue
        before_dist = np.abs(trace[before_idx] - float(target_value))
        after_dist = np.abs(trace[after_idx] - float(target_value))
        before_dist = before_dist[np.isfinite(before_dist)]
        after_dist = after_dist[np.isfinite(after_dist)]
        if before_dist.size == 0 or after_dist.size == 0:
            continue
        event_improvements.append(float(before_dist.mean() - after_dist.mean()))

    if not event_improvements:
        raise ValueError(f"Selected neuron {neuron_index} has no finite event-window improvement.")

    improvement = np.asarray(event_improvements, dtype=np.float32)

    return {
        "neuron_index": int(neuron_index),
        "mean_event_improvement": float(np.mean(improvement)),
        "std_event_improvement": float(np.std(improvement)),
        "positive_event_improvement_ratio": float(np.mean(improvement > 0.0)),
        "event_before_frames": int(before_frames),
        "event_after_frames": int(after_frames),
        "target_value": float(target_value),
        "light_event_count": int(improvement.shape[0]),
    }


def decide_actions(
    neuron_trace: np.ndarray,
    trace_mean: float,
    trace_std: float,
    signed_error_threshold: float,
    cooldown_steps: int,
) -> np.ndarray:
    """
    Naive policy:
    - Compute the selected neuron's raw training z-score.
    - Light on only when z-score is below signed_error_threshold.
    - Optional cooldown suppresses dense consecutive lights.
    """
    actions = np.zeros(neuron_trace.shape[0], dtype=np.int64)
    cooldown = 0

    for t, v in enumerate(neuron_trace):
        raw_action = decide_action_for_value(
            value=float(v),
            trace_mean=trace_mean,
            trace_std=trace_std,
            signed_error_threshold=signed_error_threshold,
        )

        if cooldown > 0:
            actions[t] = 0
            cooldown -= 1
        else:
            actions[t] = raw_action
            if raw_action == 1 and cooldown_steps > 0:
                cooldown = cooldown_steps

    return actions


def decide_action_for_value(
    value: float,
    trace_mean: float,
    trace_std: float,
    signed_error_threshold: float,
) -> int:
    """Return one naive light action for one scalar neuron value."""
    if not np.isfinite(value):
        return 0

    mean = float(trace_mean)
    scale = float(trace_std)
    if not np.isfinite(mean):
        return 0
    if not np.isfinite(scale) or scale <= 0.0:
        return 0

    value_z = (float(value) - mean) / scale
    return int(1 if value_z < float(signed_error_threshold) else 0)


def finite_mean(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size > 0 else float("nan")


def estimate_post_light_mean_target(
    trace: np.ndarray,
    e: np.ndarray,
    *,
    post_light_frames: int = DEFAULT_TRAIN_CONFIG.target_post_light_frames,
) -> dict[str, Any]:
    """Scalar version of the SAC post_light_mean target for one selected neuron."""
    x = np.asarray(trace, dtype=np.float32).reshape(-1)
    e_bin = (np.asarray(e, dtype=np.float32).reshape(-1) > 0.5).astype(np.int64)
    t = min(int(x.shape[0]), int(e_bin.shape[0]))
    if t <= 0:
        raise ValueError("empty trace/e for post_light_mean target")
    x = x[:t]
    e_bin = e_bin[:t]

    offset_start, offset_end, offsets = resolve_post_light_frame_offsets(
        post_light_frames=int(post_light_frames),
    )
    light_idx = light_event_end_indices(e_bin)
    if light_idx.shape[0] == 0:
        raise ValueError("post_light_mean target found no light-on events")

    candidate_idx = (light_idx[:, None].astype(np.int64) + offsets[None, :]).reshape(-1)
    candidate_idx = np.unique(candidate_idx[(candidate_idx >= 0) & (candidate_idx < t)])
    values = x[candidate_idx]
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("post_light_mean target found no finite post-light values")

    return {
        "target_value": float(values.mean()),
        "target_mode": "post_light_mean",
        "post_light_frame_start": int(offset_start),
        "post_light_frame_end": int(offset_end),
        "light_event_count": int(light_idx.shape[0]),
        "target_sample_count": int(values.shape[0]),
    }


class InferenceActionGuard:
    """Same hard inference-time light safety limits used by zmq_closed_loop."""

    def __init__(
        self,
        *,
        enabled: bool,
        duty_window_frames: int,
        max_duty_cycle: float,
    ) -> None:
        self.enabled = bool(enabled)
        self.duty_window_frames = max(int(duty_window_frames), 0)
        self.max_duty_cycle = float(max_duty_cycle)
        self.history = deque(maxlen=self.duty_window_frames or None)
        self.blocked_by_reason = {
            "duty_cap": 0,
        }

    def filter(self, raw_action: int, frame_index: int) -> tuple[int, Optional[str]]:
        final_action = int(raw_action)
        reason: Optional[str] = None

        if self.enabled and raw_action == 1:
            if self._would_exceed_duty_cap():
                final_action = 0
                reason = "duty_cap"

        if reason is not None:
            self.blocked_by_reason[reason] += 1

        self._record(final_action, frame_index)
        return final_action, reason

    def _would_exceed_duty_cap(self) -> bool:
        if self.duty_window_frames <= 0 or self.max_duty_cycle < 0:
            return False
        existing_on = int(sum(self.history))
        if len(self.history) == self.duty_window_frames and self.history:
            existing_on -= int(self.history[0])
        projected_on = existing_on + 1
        return (projected_on / float(self.duty_window_frames)) > self.max_duty_cycle

    def _record(self, final_action: int, frame_index: int) -> None:
        is_on = int(final_action == 1)
        if self.duty_window_frames > 0:
            self.history.append(is_on)

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "duty_window_frames": self.duty_window_frames,
            "max_duty_cycle": self.max_duty_cycle,
            "blocked_by_reason": dict(self.blocked_by_reason),
            "blocked_total": int(sum(self.blocked_by_reason.values())),
        }


def load_training_data_like_sac(
    *,
    h5_path: str,
    signal_source: str,
    signal_field: str,
    output_channel_sources: Optional[str],
    fill_missing: str,
    limit_frames: int,
    channel_index: int,
    denoise_enabled: bool,
    denoise_median_kernel: int,
    denoise_savgol_window: int,
    denoise_savgol_polyorder: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build the naive-policy training matrix through the same ZMQ path used by SAC."""
    messages, generation_meta = generate_messages_from_h5(
        h5_path=Path(h5_path),
        signal_source=signal_source,
        signal_field=signal_field,
        output_channel_sources=output_channel_sources,
        fill_missing=fill_missing,
        limit_frames=int(limit_frames),
    )
    if len(messages) < 2:
        raise ValueError(f"Too few generated ZMQ messages: {len(messages)}")

    frame_times = np.asarray([float(m.get("frame_time", np.nan)) for m in messages], dtype=np.float32)
    light, light_intervals = load_light_labels_for_frame_times(Path(h5_path), frame_times)
    features, neuron_ids, coverage = messages_to_feature_matrix(messages, channel_index=int(channel_index))

    if denoise_enabled:
        if batch_denoise_median_sg is None:
            raise RuntimeError("denoise_enabled=True but utils.filter.batch_denoise_median_sg is unavailable.")
        features = batch_denoise_median_sg(
            features.copy(),
            median_kernel=int(denoise_median_kernel),
            savgol_window=int(denoise_savgol_window),
            savgol_polyorder=int(denoise_savgol_polyorder),
        )

    meta = {
        "source": "sac_zmq_path",
        "signal_source": signal_source,
        "signal_field": signal_field,
        "output_channel_sources": generation_meta.get("output_channel_sources"),
        "fill_missing": fill_missing,
        "limit_frames": int(limit_frames),
        "channel_index": int(channel_index),
        "messages": int(len(messages)),
        "neurons": int(neuron_ids.shape[0]),
        "mean_coverage_ratio": float(np.mean(coverage)) if coverage.size else 0.0,
        "median_coverage_ratio": float(np.median(coverage)) if coverage.size else 0.0,
        "light_interval_count": int(np.asarray(light_intervals).shape[0]),
        "denoise_enabled": bool(denoise_enabled),
        "denoise_median_kernel": int(denoise_median_kernel),
        "denoise_savgol_window": int(denoise_savgol_window),
        "denoise_savgol_polyorder": int(denoise_savgol_polyorder),
    }
    return features, light, neuron_ids.astype(np.int64), meta


def select_naive_policy_parameters(
    ratio: np.ndarray,
    e: np.ndarray,
    neuron_ids: np.ndarray,
    *,
    neuron_index: Optional[int],
    ava_id: Optional[int],
    target_value_arg: Optional[float],
    target_last_k: int,
    deadband_arg: Optional[float],
    deadband_scale: float,
    signed_error_threshold: float = DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
    ava_z_threshold_arg: Optional[float] = None,
) -> dict[str, Any]:
    # target_last_k is kept for existing callers; default target now matches SAC post_light_mean.
    _ = target_last_k
    if ava_id is None and neuron_index is None:
        raise ValueError("Naive AVA threshold controller requires --ava_id or --neuron_index.")

    improvement = find_most_light_improved_neuron(ratio, e)

    if ava_id is not None:
        matches = np.flatnonzero(np.asarray(neuron_ids, dtype=np.int64) == int(ava_id))
        if matches.size == 0:
            raise ValueError(f"--ava_id not found in ZMQ neuron IDs: {ava_id}")
        selected_idx = int(matches[0])
    elif neuron_index is not None:
        selected_idx = int(neuron_index)

    if selected_idx < 0 or selected_idx >= ratio.shape[1]:
        raise ValueError(f"selected neuron index out of range: {selected_idx}, valid=[0, {ratio.shape[1]-1}]")

    selected_effect = estimate_light_effect_for_neuron(ratio, e, selected_idx)
    selected_trace = ratio[:, selected_idx]
    finite_trace = selected_trace[np.isfinite(selected_trace)]
    if finite_trace.size == 0:
        raise ValueError(f"Selected neuron index {selected_idx} has no finite values.")
    trace_mean = float(np.nanmean(selected_trace))
    trace_std = float(np.nanstd(selected_trace))
    if not np.isfinite(trace_std) or trace_std <= 0:
        trace_std = 1.0

    policy_light_effect_direction = int(selected_effect["light_effect_direction"])
    if ava_z_threshold_arg is not None:
        z_threshold = float(ava_z_threshold_arg)
        target_value = float(trace_mean + z_threshold * trace_std)
        target_info = {
            "target_value": float(target_value),
            "target_mode": "ava_z_threshold",
            "ava_z_threshold": float(z_threshold),
            "trace_mean": float(trace_mean),
            "trace_std": float(trace_std),
        }
        signed_error_threshold = z_threshold
        deadband_arg = None
    elif target_value_arg is None:
        if selected_idx == int(improvement["neuron_index"]):
            target_value = float(improvement["target_value"])
            target_info = dict(improvement["target"])
            target_info["target_value"] = float(target_value)
        else:
            target_info = estimate_post_light_mean_target(
                selected_trace,
                e,
                post_light_frames=DEFAULT_TRAIN_CONFIG.target_post_light_frames,
            )
            target_value = float(target_info["target_value"])
    else:
        target_value = float(target_value_arg)
        target_info = {
            "target_value": float(target_value),
            "target_mode": "manual",
        }

    error_scale = trace_std

    if deadband_arg is None:
        threshold = float(signed_error_threshold)
        deadband = abs(threshold) * error_scale
    else:
        deadband = abs(float(deadband_arg))
        threshold = -deadband / error_scale

    selected_improvement = estimate_light_improvement_for_neuron(
        ratio,
        e,
        selected_idx,
        target_value,
    )

    return {
        "improvement": improvement,
        "selected_effect": selected_effect,
        "selected_improvement": selected_improvement,
        "ava_index": int(selected_idx),
        "ava_id": int(np.asarray(neuron_ids, dtype=np.int64)[selected_idx]),
        "target_value": float(target_value),
        "target": target_info,
        "deadband": float(deadband),
        "error_scale": float(error_scale),
        "signed_error_threshold": float(threshold),
        "ava_z_threshold": None if ava_z_threshold_arg is None else float(ava_z_threshold_arg),
        "trace_mean": float(trace_mean),
        "trace_std": float(trace_std),
        "raw_value_threshold": float(trace_mean + threshold * trace_std),
    }


def extract_online_neuron_value(message: dict, neuron_id: int, channel_index: int) -> float:
    fluorescence = np.asarray(message.get("fluorescence"), dtype=np.float32)
    online_ids = np.asarray(message.get("neuron_pred_ids", []), dtype=np.float64).reshape(-1)
    if fluorescence.ndim == 1:
        if int(channel_index) != 0:
            raise ValueError(f"channel_index={channel_index} but message fluorescence is 1D")
        values = fluorescence.reshape(-1)
    elif fluorescence.ndim >= 2:
        if int(channel_index) < 0 or int(channel_index) >= fluorescence.shape[1]:
            raise ValueError(
                f"channel_index out of range: {channel_index}, available=[0,{fluorescence.shape[1] - 1}]"
            )
        values = fluorescence[:, int(channel_index)].reshape(-1)
    else:
        raise ValueError(f"unexpected fluorescence shape: {fluorescence.shape}")

    count = min(values.shape[0], online_ids.shape[0])
    for row_idx in range(count):
        raw_id = online_ids[row_idx]
        if not (np.isfinite(raw_id) and np.isclose(raw_id, round(raw_id))):
            continue
        if int(round(float(raw_id))) == int(neuron_id):
            value = float(values[row_idx])
            return value if np.isfinite(value) else float("nan")
    return float("nan")


def compute_offline_metrics(
    ratio: np.ndarray,
    e: np.ndarray,
    selected_idx: int,
    target_value: float,
    actions_pred: np.ndarray,
    states: np.ndarray,
    target_state: np.ndarray,
    reward_on_action_only: bool,
) -> dict[str, Any]:
    """Compute comparable offline metrics under the same reward construction used in training."""
    e_bin = (np.asarray(e).reshape(-1) > 0.5).astype(np.int64)
    t = min(ratio.shape[0], e_bin.shape[0], actions_pred.shape[0], states.shape[0])

    ratio = ratio[:t]
    e_bin = e_bin[:t]
    actions_pred = actions_pred[:t]
    states = states[:t]

    # 统一奖励信号计算（修改 horizon 或 reward 策略只需改 data_utils.compute_reward_signal 一处）
    target_flat = np.asarray(target_state, dtype=np.float32).reshape(-1)
    if target_flat.shape[0] == 1:
        reward_distance_kwargs: dict[str, Any] = {
            "distance_mode": "target_neuron",
            "distance_state_index": int(selected_idx),
        }
    else:
        reward_distance_kwargs = {"distance_mode": "euclidean"}
    raw, _stats = compute_reward_signal(
        states,
        target=target_flat,
        action_mask=None,
        normalize=False,
        clip=0.0,
        **reward_distance_kwargs,
    )
    # 使用 compute_reward_signal 返回的 start/end（与内部一致）
    start = int(_stats["start_index"])
    end = int(_stats["end_index_exclusive"])
    a_rec = e_bin[start:end]
    a_pred = actions_pred[start:end]

    reward_raw = raw  # shape (end - start,)
    reward_lift = reward_raw - float(np.nanmean(reward_raw))

    if reward_on_action_only:
        reward_pred = reward_raw * a_pred.astype(np.float32)
        reward_rec = reward_raw * a_rec.astype(np.float32)
        reward_lift_pred = reward_lift * a_pred.astype(np.float32)
        reward_lift_rec = reward_lift * a_rec.astype(np.float32)
    else:
        reward_pred = reward_raw
        reward_rec = reward_raw
        reward_lift_pred = reward_lift
        reward_lift_rec = reward_lift

    trace = ratio[:, selected_idx]
    abs_err = np.abs(trace - target_value)
    finite_err = np.isfinite(abs_err)
    mae_all = finite_mean(abs_err) if int(finite_err.sum()) > 0 else float("nan")

    abs_err_eval = abs_err[start:end]
    mae_eval = finite_mean(abs_err_eval)

    # One-step error change: negative means moving closer to target.
    err_t = np.abs(trace[:-1] - target_value)
    err_t1 = np.abs(trace[1:] - target_value)
    err_delta = err_t1 - err_t

    pred_mask = actions_pred[:-1] == 1
    rec_mask = e_bin[:-1] == 1
    pred_delta_mean = finite_mean(err_delta[pred_mask]) if int(pred_mask.sum()) > 0 else float("nan")
    rec_delta_mean = finite_mean(err_delta[rec_mask]) if int(rec_mask.sum()) > 0 else float("nan")

    pred_eval_mask = a_pred == 1
    rec_eval_mask = a_rec == 1
    pred_conditional_raw = float(np.mean(reward_raw[pred_eval_mask])) if int(pred_eval_mask.sum()) > 0 else float("nan")
    rec_conditional_raw = float(np.mean(reward_raw[rec_eval_mask])) if int(rec_eval_mask.sum()) > 0 else float("nan")
    pred_positive_pick = float((reward_raw[pred_eval_mask] > 0).mean()) if int(pred_eval_mask.sum()) > 0 else float("nan")
    rec_positive_pick = float((reward_raw[rec_eval_mask] > 0).mean()) if int(rec_eval_mask.sum()) > 0 else float("nan")

    return {
        "eval_start": int(start),
        "eval_end_exclusive": int(end),
        "eval_steps": int(end - start),
        "pred_action1_ratio": float(a_pred.mean()),
        "recorded_action1_ratio": float(a_rec.mean()),
        "action_agreement": float((a_pred == a_rec).mean()),
        "mae_neuron_all": mae_all,
        "mae_neuron_eval_window": mae_eval,
        "mean_error_delta_when_pred_action1": pred_delta_mean,
        "mean_error_delta_when_recorded_action1": rec_delta_mean,
        "pseudo_reward_mean_pred": float(np.mean(reward_pred)),
        "pseudo_reward_mean_recorded": float(np.mean(reward_rec)),
        "pseudo_reward_sum_pred": float(np.sum(reward_pred)),
        "pseudo_reward_sum_recorded": float(np.sum(reward_rec)),
        "pseudo_reward_lift_mean_pred": float(np.mean(reward_lift_pred)),
        "pseudo_reward_lift_mean_recorded": float(np.mean(reward_lift_rec)),
        "pseudo_reward_lift_sum_pred": float(np.sum(reward_lift_pred)),
        "pseudo_reward_lift_sum_recorded": float(np.sum(reward_lift_rec)),
        "pseudo_reward_conditional_raw_mean_pred": pred_conditional_raw,
        "pseudo_reward_conditional_raw_mean_recorded": rec_conditional_raw,
        "pseudo_reward_positive_pick_ratio_pred": pred_positive_pick,
        "pseudo_reward_positive_pick_ratio_recorded": rec_positive_pick,
        "pseudo_reward_raw_mean": float(np.mean(reward_raw)),
        "pseudo_reward_raw_sum": float(np.sum(reward_raw)),
    }


def save_diagnostics_plot(
    out_dir: str,
    ratio: np.ndarray,
    e: np.ndarray,
    selected_idx: int,
    target_value: float,
    actions_pred: np.ndarray,
    metrics: dict[str, Any],
    states: np.ndarray,
    target_state: np.ndarray,
    reward_on_action_only: bool,
) -> Optional[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None

    e_bin = (np.asarray(e).reshape(-1) > 0.5).astype(np.int64)
    t = min(ratio.shape[0], e_bin.shape[0], actions_pred.shape[0], states.shape[0])
    ratio = ratio[:t]
    e_bin = e_bin[:t]
    actions_pred = actions_pred[:t]
    states = states[:t]

    start = int(metrics["eval_start"])
    end = int(metrics["eval_end_exclusive"])

    # 统一奖励信号（可视化用，与 compute_offline_metrics 逻辑一致）
    target_flat = np.asarray(target_state, dtype=np.float32).reshape(-1)
    if target_flat.shape[0] == 1:
        reward_distance_kwargs: dict[str, Any] = {
            "distance_mode": "target_neuron",
            "distance_state_index": int(selected_idx),
        }
    else:
        reward_distance_kwargs = {"distance_mode": "euclidean"}
    raw_reward, _ = compute_reward_signal(
        states,
        target=target_flat,
        action_mask=None,
        normalize=False,
        clip=0.0,
        **reward_distance_kwargs,
    )
    reward_raw = raw_reward
    if reward_on_action_only:
        reward_pred = reward_raw * actions_pred[start:end].astype(np.float32)
        reward_rec = reward_raw * e_bin[start:end].astype(np.float32)
    else:
        reward_pred = reward_raw
        reward_rec = reward_raw

    neuron_trace = ratio[:, selected_idx]
    x = np.arange(t)
    x_eval = np.arange(start, end)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=False)

    ax0 = axes[0]
    ax0.plot(x, neuron_trace, color="#1f77b4", linewidth=1.2, label=f"neuron_{selected_idx}")
    ax0.axhline(target_value, color="#d62728", linestyle="--", linewidth=1.2, label="target_value")
    ax0.set_title("Naive Policy: Selected Neuron Trace")
    ax0.set_ylabel("Signal")
    ax0.grid(alpha=0.3, linestyle="--")
    ax0.legend(loc="best")

    ax1 = axes[1]
    ax1.step(x, e_bin, where="post", color="#555555", linewidth=1.0, label="recorded_action")
    ax1.step(x, actions_pred, where="post", color="#2ca02c", linewidth=1.0, label="naive_action")
    ax1.set_title("Recorded vs Naive Actions")
    ax1.set_ylabel("Action")
    ax1.set_ylim(-0.1, 1.1)
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="best")

    ax2 = axes[2]
    ax2.plot(x_eval, np.cumsum(reward_pred), color="#2ca02c", linewidth=1.4, label="cum_pseudo_reward_naive")
    ax2.plot(x_eval, np.cumsum(reward_rec), color="#555555", linewidth=1.2, label="cum_pseudo_reward_recorded")
    ax2.set_title("Pseudo Reward Comparison (Replay-style Window)")
    ax2.set_xlabel("Time Step")
    ax2.set_ylabel("Cumulative Reward")
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(loc="best")

    fig.tight_layout()
    path = os.path.join(out_dir, "naive_policy_diagnostics.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run_naive_online_inference(
    *,
    h5_path: str,
    signal_source: str,
    out_dir: str,
    zmq_host: str = "127.0.0.1",
    zmq_port: int = 33091,
    channel_index: int = DEFAULT_TRAIN_CONFIG.channel_index,
    duration_sec: float = -1.0,
    labjack_enabled: bool = False,
    signal_field: str = RAW_SIGNAL_FIELD,
    output_channel_sources: Optional[str] = "red,green,ratio",
    fill_missing: str = "nan",
    limit_frames: int = 0,
    denoise_enabled: bool = False,
    denoise_median_kernel: int = 7,
    denoise_savgol_window: int = 11,
    denoise_savgol_polyorder: int = 3,
    neuron_index: Optional[int] = None,
    ava_id: Optional[int] = None,
    target_value_arg: Optional[float] = None,
    target_last_k: int = 50,
    deadband_arg: Optional[float] = None,
    deadband_scale: float = DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
    signed_error_threshold: float = DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
    ava_z_threshold_arg: Optional[float] = None,
    cooldown_steps: int = 0,
    inference_guard_enabled: bool = DEFAULT_TRAIN_CONFIG.inference_guard_enabled,
    inference_duty_window_frames: int = DEFAULT_TRAIN_CONFIG.inference_duty_window_frames,
    inference_max_duty_cycle: float = DEFAULT_TRAIN_CONFIG.inference_max_duty_cycle,
) -> dict[str, Any]:
    """Load data, select most event-improved neuron, run ZMQ real-time inference.

    Saves ``naive_online_result.json`` to ``out_dir``.
    """
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1. Load data ----
    print("[naive-online] Loading training data...")
    ratio, e, neuron_ids, meta = load_training_data_like_sac(
        h5_path=h5_path,
        signal_source=signal_source,
        signal_field=signal_field,
        output_channel_sources=output_channel_sources,
        fill_missing=fill_missing,
        limit_frames=int(limit_frames),
        channel_index=int(channel_index),
        denoise_enabled=bool(denoise_enabled),
        denoise_median_kernel=int(denoise_median_kernel),
        denoise_savgol_window=int(denoise_savgol_window),
        denoise_savgol_polyorder=int(denoise_savgol_polyorder),
    )
    print(f"[naive-online] feature matrix: {ratio.shape}, light_on={int(e.sum())}, channel={channel_index}")

    # ---- 2. Select policy ----
    policy = select_naive_policy_parameters(
        ratio,
        e,
        neuron_ids,
        neuron_index=neuron_index,
        ava_id=ava_id,
        target_value_arg=target_value_arg,
        target_last_k=int(target_last_k),
        deadband_arg=deadband_arg,
        deadband_scale=float(deadband_scale),
        signed_error_threshold=float(signed_error_threshold),
        ava_z_threshold_arg=ava_z_threshold_arg,
    )
    ava_index = int(policy["ava_index"])
    run_ava_id = int(policy["ava_id"])
    selected_effect = policy["selected_effect"]
    target_value = float(policy["target_value"])
    deadband = float(policy["deadband"])
    error_scale = float(policy["error_scale"])
    signed_error_threshold = float(policy["signed_error_threshold"])
    trace_mean = float(policy["trace_mean"])
    trace_std = float(policy["trace_std"])
    raw_value_threshold = float(policy["raw_value_threshold"])

    print(
        "[naive-online] selected most-improved neuron: "
        f"ava_index={ava_index}, ava_id={run_ava_id}, "
        f"effect={float(selected_effect['effect_size']):.6f}, "
        f"target={target_value:.6f}, "
        f"z_threshold={signed_error_threshold:.3f}, raw_value_threshold={raw_value_threshold:.6f}, "
        f"trace_mean={trace_mean:.6f}, trace_std={trace_std:.6f}, error_scale={error_scale:.6f}, "
        f"deadband={deadband:.6f}"
    )
    print(f"[naive-online] running for {float(duration_sec):.1f}s, labjack={labjack_enabled}")

    # ---- 3. Setup ZMQ SUB + optional LabJack ----
    labjack_sender = None
    if labjack_enabled:
        from utils.send_labjack_protocol import LabJackProtocolSender
        labjack_sender = LabJackProtocolSender()
        labjack_sender.connect()
        labjack_sender.send_operations([labjack_sender.make_operation(0, [0, 0, 0, 0, 0, 0, 0, 0])])
        print(f"[naive-online] LabJack output enabled -> {labjack_sender.endpoint}")

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt_string(zmq.SUBSCRIBE, "")
    sock.setsockopt(zmq.RCVTIMEO, 2000)
    sock.connect(f"tcp://{zmq_host}:{int(zmq_port)}")
    print(f"[naive-online] listening on tcp://{zmq_host}:{int(zmq_port)}")

    # ---- 4. Inference loop ----
    frames = 0
    matched_frames = 0
    raw_action1_count = 0
    action1_count = 0
    cooldown = 0
    action_guard = InferenceActionGuard(
        enabled=bool(inference_guard_enabled),
        duty_window_frames=int(inference_duty_window_frames),
        max_duty_cycle=float(inference_max_duty_cycle),
    )
    frame_diagnostics: list[dict[str, Any]] = []
    run_until_interrupted = float(duration_sec) <= 0.0
    t_start_mono = time.monotonic()
    t_start_utc = time.time()

    try:
        while run_until_interrupted or (time.monotonic() - t_start_mono) < float(duration_sec):
            try:
                msg = sock.recv_pyobj()
            except zmq.Again:
                continue

            if msg is None:
                break
            if not isinstance(msg, dict):
                continue

            frames += 1
            source_frame_index = extract_frame_index(msg, frames)
            frame_time_info = extract_frame_time_info(msg, source_frame_index)
            value = extract_online_neuron_value(msg, run_ava_id, int(channel_index))
            matched_frames += int(np.isfinite(value))
            raw_action = decide_action_for_value(
                value=value,
                trace_mean=trace_mean,
                trace_std=trace_std,
                signed_error_threshold=signed_error_threshold,
            )
            value_z = None
            if np.isfinite(value) and trace_std > 0.0:
                value_z = (float(value) - trace_mean) / trace_std

            if cooldown > 0:
                action = 0
                cooldown -= 1
            else:
                action = int(raw_action)
                if action == 1 and int(cooldown_steps) > 0:
                    cooldown = int(cooldown_steps)

            guard_input_action = int(action)
            raw_action1_count += int(guard_input_action == 1)
            action, block_reason = action_guard.filter(guard_input_action, frames)
            frame_diagnostics.append(
                {
                    "frame": int(frames),
                    "source_frame_index": int(source_frame_index),
                    "frame_time": frame_time_info["frame_time"],
                    "frame_time_source": frame_time_info["frame_time_source"],
                    "frame_time_fallback": bool(frame_time_info["frame_time_fallback"]),
                    "ava_id": int(run_ava_id),
                    "selected_value": float(value),
                    "selected_value_z": None if value_z is None else float(value_z),
                    "policy_action": int(raw_action),
                    "raw_action": int(guard_input_action),
                    "action": int(action),
                    "p_action1": float(raw_action),
                    "matched": bool(np.isfinite(value)),
                    "cooldown_remaining": int(cooldown),
                    "block_reason": block_reason,
                }
            )

            if action == 1:
                action1_count += 1
                if labjack_sender is not None:
                    labjack_sender.send_operations([
                        labjack_sender.make_operation(DEFAULT_TRAIN_CONFIG.light_pulse_ms, [0, 0, 0, 0, 0, 0, 0, 1]),
                        labjack_sender.make_operation(0, [0, 0, 0, 0, 0, 0, 0, 0]),
                    ])
                    print(
                        f"[naive-online] frame={frames:5d} value={value:.6f} z={float(value_z):.3f} "
                        f">>> LIGHT ON (channel 7, {DEFAULT_TRAIN_CONFIG.light_pulse_ms}ms) <<<"
                    )
            elif frames % 100 == 0:
                guard_suffix = f", blocked={block_reason}" if block_reason else ""
                print(
                    f"[naive-online] frames={frames}, matched={matched_frames}, "
                    f"action1_ratio={action1_count / max(1, frames):.3f}{guard_suffix}"
                )
    except KeyboardInterrupt:
        print("[naive-online] interrupted")
        interrupted = True
    else:
        interrupted = False
    finally:
        sock.close()
        if labjack_sender is not None:
            labjack_sender.send_operations([
                labjack_sender.make_operation(0, [0, 0, 0, 0, 0, 0, 0, 0]),
            ])
            labjack_sender.close()
        print("[naive-online] cleanup complete")

    t_end_utc = time.time()
    elapsed_sec = float(time.monotonic() - t_start_mono)
    guard_stats = action_guard.summary()
    guard_stats.update(
        {
            "raw_action1_count": int(raw_action1_count),
            "final_action1_count": int(action1_count),
            "raw_action1_ratio": float(raw_action1_count / max(1, frames)),
            "final_action1_ratio": float(action1_count / max(1, frames)),
            "interrupted": bool(interrupted),
        }
    )
    inference_log_path = Path(out_dir) / "naive_inference_log.jsonl"
    inference_log_metadata = build_inference_log_metadata(
        controller="naive",
        mode="real",
        frame_records=frame_diagnostics,
        t_start_utc=float(t_start_utc),
        t_end_utc=float(t_end_utc),
        elapsed_sec=elapsed_sec,
        interrupted=bool(interrupted),
        extra={
            "ava_id": int(run_ava_id),
            "ava_index": int(ava_index),
        },
    )
    write_inference_log_jsonl(
        inference_log_path,
        metadata=inference_log_metadata,
        frame_records=frame_diagnostics,
    )
    print(f"[naive-online] inference log saved: {inference_log_path}")
    if int(inference_log_metadata["frame_time_missing_count"]) > 0:
        print(
            "[naive-online] WARNING: "
            f"{inference_log_metadata['frame_time_missing_count']} inference frames "
            "did not include frame_time."
        )
    if int(inference_log_metadata["frame_time_fallback_count"]) > 0:
        print(
            "[naive-online] WARNING: "
            f"{inference_log_metadata['frame_time_fallback_count']} inference frames "
            "used frame_index as frame_time fallback."
        )

    online_result = {
        "mode": "online",
        "interrupted": bool(interrupted),
        "t_start_utc": float(t_start_utc),
        "t_end_utc": float(t_end_utc),
        "elapsed_sec": elapsed_sec,
        "ava_id": int(run_ava_id),
        "inference_log": inference_log_metadata,
        "inference_log_path": str(inference_log_path),
        "frames": int(frames),
        "matched_frames": int(matched_frames),
        "raw_action1_count": int(raw_action1_count),
        "action1_count": int(action1_count),
        "action1_ratio": float(action1_count / max(1, frames)),
        "inference_guard": guard_stats,
    }
    summary = {
        "ava_id": int(run_ava_id),
        "h5_path": h5_path,
        "signal_source": signal_source,
        "channel_index": int(channel_index),
        "duration_sec": float(duration_sec),
        "training_data": meta,
        "policy": policy,
        "online": online_result,
    }

    out_path = os.path.join(out_dir, "naive_online_result.json")
    with open(out_path, "w", encoding="utf-8") as writer:
        json.dump(summary, writer, ensure_ascii=False, indent=2)
    print(f"[naive-online] saved summary: {out_path}")
    print(f"[naive-online] ava_id={run_ava_id}, action1_count={action1_count}, frames={frames}")
    return summary


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    ap = argparse.ArgumentParser(description="Naive baseline policy for comparing against RL policy.")
    ap.add_argument("--h5_path", type=str, default=defaults.h5_path, help="Input h5 data path.")
    ap.add_argument(
        "--signal_source",
        "--signal-source",
        type=str,
        default=defaults.signal_source,
        choices=SIGNAL_SOURCE_CHOICES,
        help="Neural signal source in data_loader_saved.h5.",
    )
    ap.add_argument("--out_dir", type=str, default=os.path.join("outputs", "runs_naive_policy"), help="Output directory.")
    ap.add_argument("--signal_field", "--signal-field", type=str, default=RAW_SIGNAL_FIELD, choices=SIGNAL_FIELD_CHOICES)
    ap.add_argument("--output_channel_sources", "--output-channel-sources", type=str, default="red,green,ratio")
    ap.add_argument("--fill_missing", "--fill-missing", type=str, default="nan", choices=("nan", "zero", "ffill"))
    ap.add_argument("--limit_frames", "--limit-frames", type=int, default=0)
    ap.add_argument(
        "--channel_index",
        "--channel-index",
        type=int,
        default=defaults.channel_index,
        help="Which ZMQ fluorescence column to use (0=red, 1=green, 2=ratio).",
    )

    ap.add_argument("--denoise_enabled", action=argparse.BooleanOptionalAction, default=defaults.denoise_enabled)
    ap.add_argument("--denoise_median_kernel", type=int, default=defaults.denoise_median_kernel)
    ap.add_argument("--denoise_savgol_window", type=int, default=defaults.denoise_savgol_window)
    ap.add_argument("--denoise_savgol_polyorder", type=int, default=defaults.denoise_savgol_polyorder)

    ap.add_argument("--neuron_index", type=int, default=None, help="Force selected neuron index; skip auto-search.")
    ap.add_argument("--ava_id", type=int, default=None, help="Force AVA neuron ID; preferred for ZMQ/online use.")
    ap.add_argument(
        "--target_value",
        type=float,
        default=None,
        help="Target value for selected neuron. If omitted, uses SAC-style post_light_mean.",
    )
    ap.add_argument("--target_last_k", type=int, default=50, help="Legacy compatibility; ignored by post_light_mean.")

    ap.add_argument(
        "--deadband",
        type=float,
        default=None,
        help="Legacy absolute distance below the training mean. If set, light when z < -deadband/std.",
    )
    ap.add_argument(
        "--signed_error_threshold",
        type=float,
        default=None,
        help="Legacy name for the selected neuron's z threshold; light when z-score is below this value.",
    )
    ap.add_argument(
        "--ava_z_threshold",
        type=float,
        default=None,
        help="Alias for the selected neuron's z threshold; light when training z-score is below this value.",
    )
    ap.add_argument(
        "--deadband_scale",
        type=float,
        default=DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
        help="Legacy alias for the z threshold when --signed_error_threshold and --deadband are omitted.",
    )
    ap.add_argument("--cooldown_steps", type=int, default=0, help="Suppress immediate repeated lights.")
    ap.add_argument(
        "--inference_guard_enabled",
        action=argparse.BooleanOptionalAction,
        default=defaults.inference_guard_enabled,
    )
    ap.add_argument("--inference_duty_window_frames", type=int, default=defaults.inference_duty_window_frames)
    ap.add_argument("--inference_max_duty_cycle", type=float, default=defaults.inference_max_duty_cycle)

    # ZMQ / LabJack
    ap.add_argument("--zmq_host", type=str, default="127.0.0.1", help="ZMQ PUB host.")
    ap.add_argument("--zmq_port", type=int, default=33091, help="ZMQ PUB port.")
    ap.add_argument("--labjack_enabled", action=argparse.BooleanOptionalAction, default=False,
                    help="Enable LabJack light stimulation.")
    ap.add_argument(
        "--duration_sec",
        type=float,
        default = -1.0,
        help="Inference duration in seconds. Use <=0 to run until Ctrl+C.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_naive_online_inference(
        h5_path=args.h5_path,
        signal_source=args.signal_source,
        out_dir=args.out_dir,
        zmq_host=args.zmq_host,
        zmq_port=args.zmq_port,
        channel_index=int(args.channel_index),
        duration_sec=float(args.duration_sec),
        labjack_enabled=bool(args.labjack_enabled),
        signal_field=args.signal_field,
        output_channel_sources=args.output_channel_sources,
        fill_missing=args.fill_missing,
        limit_frames=int(args.limit_frames),
        denoise_enabled=bool(args.denoise_enabled),
        denoise_median_kernel=int(args.denoise_median_kernel),
        denoise_savgol_window=int(args.denoise_savgol_window),
        denoise_savgol_polyorder=int(args.denoise_savgol_polyorder),
        neuron_index=args.neuron_index,
        ava_id=args.ava_id,
        target_value_arg=args.target_value,
        target_last_k=int(args.target_last_k),
        deadband_arg=args.deadband,
        deadband_scale=float(args.deadband_scale),
        signed_error_threshold=(
            float(args.signed_error_threshold)
            if args.signed_error_threshold is not None
            else float(args.deadband_scale)
        ),
        ava_z_threshold_arg=args.ava_z_threshold,
        cooldown_steps=int(args.cooldown_steps),
        inference_guard_enabled=bool(args.inference_guard_enabled),
        inference_duty_window_frames=int(args.inference_duty_window_frames),
        inference_max_duty_cycle=float(args.inference_max_duty_cycle),
    )


if __name__ == "__main__":
    main()
