#!/usr/bin/env python
"""Legacy analysis of WormRL H5 datasets and trained SAC actor light-on tendencies.

Outputs are intentionally written under scripts/ so the analysis is easy to
move together with the commands and figures that produced it.
This script reconstructs an older PCA/vector-target reward and its
``distance_to_target`` fields are Euclidean/L2 distances, not the current AVA
scalar distance definition.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from sac.config import fps
    from sac.sac_agent import MLP
except Exception as exc:  # pragma: no cover - fallback only for unusual imports
    raise RuntimeError("Could not import sac.sac_agent.MLP; run from repo root with pixi.") from exc


@dataclass
class DatasetBundle:
    label: str
    path: Path
    signal_source: str
    signal: np.ndarray
    times: np.ndarray
    neuron_ids: np.ndarray
    light: np.ndarray
    light_intervals: np.ndarray
    table_rows: int
    dropped_rows: int


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def finite_col_mean_fill(x: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    x = np.asarray(x, dtype=np.float32)
    y = x.copy()
    bad = ~np.isfinite(y)
    stats = {
        "nan_or_inf_count": int(bad.sum()),
        "nan_or_inf_fraction": float(bad.mean()) if y.size else 0.0,
        "empty_rows": int((~np.isfinite(y)).all(axis=1).sum()) if y.ndim == 2 else 0,
        "empty_cols": int((~np.isfinite(y)).all(axis=0).sum()) if y.ndim == 2 else 0,
    }
    if bad.any():
        y[bad] = np.nan
        col_mean = np.nanmean(y, axis=0)
        col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0).astype(np.float32)
        rows, cols = np.where(np.isnan(y))
        y[rows, cols] = col_mean[cols]
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y.astype(np.float32), stats


def available_signal_sources(h5_path: Path) -> List[str]:
    out: List[str] = []
    with h5py.File(h5_path, "r") as f:
        base = "data_loader/dataframes"
        if base in f:
            out = sorted(list(f[base].keys()))
    return out


def load_data_loader_h5(h5_path: Path, label: str, signal_source: str) -> DatasetBundle:
    """Load data_loader_saved*.h5 in the same observation style as training."""
    with h5py.File(h5_path, "r") as f:
        table_key = f"data_loader/dataframes/{signal_source}/ori_dataframe/table"
        if table_key not in f:
            raise KeyError(
                f"Missing {table_key}. Available signal sources: {available_signal_sources(h5_path)}"
            )
        table = f[table_key][:]
        table_rows = int(table.shape[0])
        names = table.dtype.names or ()
        required = {"time", "id", "all_raw_signals"}
        if not required.issubset(set(names)):
            raise KeyError(f"{table_key} fields={names}; required={required}")

        time_col = np.asarray(table["time"])
        id_col = np.asarray(table["id"], dtype=np.float64)
        signal_col = np.asarray(table["all_raw_signals"], dtype=np.float32)

        unique_times = np.unique(time_col)
        time_to_idx = {t: i for i, t in enumerate(unique_times.tolist())}

        row_mask = np.isfinite(signal_col) & np.isfinite(id_col) & np.isclose(id_col, np.round(id_col)) & (id_col >= 0)
        dropped_rows = int((~row_mask).sum())
        times = time_col[row_mask]
        ids = np.round(id_col[row_mask]).astype(np.int64)
        signals = signal_col[row_mask]
        neuron_ids = np.unique(ids)
        if neuron_ids.size == 0:
            raise ValueError(f"No finite rows with valid neuron ids in {h5_path}")

        id_to_col = {int(neuron_id): col for col, neuron_id in enumerate(neuron_ids.tolist())}
        signal = np.full((len(unique_times), len(neuron_ids)), np.nan, dtype=np.float32)
        for t, neuron_id, value in zip(times, ids, signals):
            t_idx = time_to_idx[t]
            signal[t_idx, id_to_col[int(neuron_id)]] = float(value)

        interval_key = "data_loader/highlight_data/light_on_interval_in_volume"
        if interval_key in f:
            light_intervals = np.asarray(f[interval_key][:], dtype=np.float32)
        else:
            light_intervals = np.empty((0, 2), dtype=np.float32)

    light = np.zeros(len(unique_times), dtype=np.float32)
    if light_intervals.size:
        for start, end in light_intervals:
            mask = (unique_times >= float(start)) & (unique_times <= float(end))
            light[mask] = 1.0

    return DatasetBundle(
        label=label,
        path=h5_path,
        signal_source=signal_source,
        signal=signal,
        times=np.asarray(unique_times, dtype=np.float32),
        neuron_ids=neuron_ids.astype(np.int64),
        light=light.astype(np.float32),
        light_intervals=light_intervals,
        table_rows=table_rows,
        dropped_rows=dropped_rows,
    )


def extract_light_runs(light: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a = (np.asarray(light).reshape(-1) > 0.5).astype(np.int8)
    if a.size == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64)
    padded = np.r_[0, a, 0]
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1
    on_runs = np.stack([starts, ends], axis=1) if starts.size else np.empty((0, 2), dtype=np.int64)

    inv = 1 - a
    padded_off = np.r_[0, inv, 0]
    changes_off = np.diff(padded_off)
    off_starts = np.where(changes_off == 1)[0]
    off_ends = np.where(changes_off == -1)[0] - 1
    off_runs = (
        np.stack([off_starts, off_ends], axis=1) if off_starts.size else np.empty((0, 2), dtype=np.int64)
    )
    return on_runs, off_runs


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    x = x[mask]
    y = y[mask]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def build_stacked_states(scores: np.ndarray, stack_frames: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    t, pca_dim = scores.shape
    states = np.full((t, pca_dim * stack_frames), np.nan, dtype=np.float32)
    for i in range(stack_frames - 1, t):
        states[i] = scores[i - stack_frames + 1 : i + 1].reshape(-1)
    return states


def compute_reward_window(
    states: np.ndarray,
    light: np.ndarray,
    target: np.ndarray,
    horizon: int = int(3 * fps),
) -> Dict[str, Any]:
    """Legacy vector-target reward window using Euclidean/L2 distance."""
    states = np.asarray(states, dtype=np.float32)
    light = np.asarray(light, dtype=np.float32).reshape(-1)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    valid = np.isfinite(states).all(axis=1)
    start = int(np.argmax(valid)) if bool(valid.any()) else 0
    end = int(states.shape[0] - horizon - 1)
    if end <= start:
        return {"start": start, "end": end, "n": 0}

    cur = states[start:end]
    fut = states[start + horizon : end + horizon]
    mask = np.isfinite(cur).all(axis=1) & np.isfinite(fut).all(axis=1)
    cur = cur[mask]
    fut = fut[mask]
    indices = np.arange(start, end, dtype=np.int64)[mask]
    actions = (light[indices] > 0.5).astype(np.float32)
    d_t = np.linalg.norm(cur - target, axis=1)
    d_fut = np.linalg.norm(fut - target, axis=1)
    raw = (d_t - d_fut).astype(np.float32)
    action_only = raw * actions
    return {
        "start": int(start),
        "end": int(end),
        "n": int(raw.shape[0]),
        "indices": indices,
        "actions": actions,
        "distance_t": d_t.astype(np.float32),
        "raw": raw,
        "action_only_raw": action_only.astype(np.float32),
    }


def describe_array(x: np.ndarray, prefix: str = "") -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {
            f"{prefix}mean": float("nan"),
            f"{prefix}std": float("nan"),
            f"{prefix}p05": float("nan"),
            f"{prefix}p50": float("nan"),
            f"{prefix}p95": float("nan"),
        }
    return {
        f"{prefix}mean": float(np.mean(x)),
        f"{prefix}std": float(np.std(x)),
        f"{prefix}p05": float(np.percentile(x, 5)),
        f"{prefix}p50": float(np.percentile(x, 50)),
        f"{prefix}p95": float(np.percentile(x, 95)),
    }


def event_triggered_mean(
    values: np.ndarray,
    light: np.ndarray,
    pre: int = int(30 * fps),
    post: int = int(60 * fps),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    light = (np.asarray(light).reshape(-1) > 0.5).astype(np.int8)
    onsets = np.where(np.diff(np.r_[0, light]) == 1)[0]
    offsets = np.arange(-pre, post + 1)
    windows: List[np.ndarray] = []
    for onset in onsets:
        idx = onset + offsets
        if idx.min() < 0 or idx.max() >= values.shape[0]:
            continue
        windows.append(values[idx])
    if not windows:
        return offsets, np.empty((0, len(offsets), values.shape[1]), dtype=np.float32), np.full(
            (len(offsets), values.shape[1]), np.nan, dtype=np.float32
        )
    arr = np.stack(windows, axis=0)
    return offsets, arr, np.nanmean(arr, axis=0)


def analyze_dataset(
    bundle: DatasetBundle,
    pca_dim: int,
    stack_frames: int,
    out_dir: Path,
) -> Dict[str, Any]:
    signal_filled, missing_stats = finite_col_mean_fill(bundle.signal)
    n_comp = int(min(10, signal_filled.shape[0], signal_filled.shape[1]))
    pca = PCA(n_components=n_comp, random_state=0)
    scores = pca.fit_transform(signal_filled)
    use_scores = scores[:, :pca_dim]
    states = build_stacked_states(use_scores, stack_frames=stack_frames)
    valid_states = states[np.isfinite(states).all(axis=1)]
    target = valid_states[-min(int(50 * fps), len(valid_states)) :].mean(axis=0) if len(valid_states) else np.zeros(
        pca_dim * stack_frames, dtype=np.float32
    )
    rewards = compute_reward_window(states, bundle.light, target=target)

    on_runs, off_runs = extract_light_runs(bundle.light)
    on_lengths = on_runs[:, 1] - on_runs[:, 0] + 1 if len(on_runs) else np.asarray([], dtype=np.int64)
    off_lengths = off_runs[:, 1] - off_runs[:, 0] + 1 if len(off_runs) else np.asarray([], dtype=np.int64)
    dt = np.diff(bundle.times) if bundle.times.size > 1 else np.asarray([], dtype=np.float32)

    signal_mean = np.nanmean(bundle.signal, axis=0)
    signal_std = np.nanstd(bundle.signal, axis=0)
    top_var_idx = np.argsort(-np.nan_to_num(signal_std, nan=-np.inf))[:10]
    pc_light_corr = [safe_corr(scores[:, i], bundle.light) for i in range(min(6, scores.shape[1]))]

    reward_stats: Dict[str, Any] = {}
    if rewards.get("n", 0):
        raw = rewards["raw"]
        action = rewards["actions"]
        action_only = rewards["action_only_raw"]
        reward_stats.update(describe_array(raw, "raw_reward_"))
        reward_stats.update(describe_array(action_only, "action_only_reward_"))
        reward_stats["raw_reward_positive_fraction"] = float((raw > 0).mean())
        reward_stats["action_only_reward_positive_fraction"] = float((action_only > 0).mean())
        reward_stats["action_rate_in_reward_window"] = float(action.mean())
        reward_stats["raw_reward_mean_when_light_on"] = float(raw[action > 0.5].mean()) if np.any(action > 0.5) else float("nan")
        reward_stats["raw_reward_mean_when_light_off"] = float(raw[action <= 0.5].mean()) if np.any(action <= 0.5) else float("nan")
        reward_stats["distance_to_target_corr_with_light"] = safe_corr(rewards["distance_t"], action)
    else:
        reward_stats["raw_reward_mean"] = float("nan")

    z_signal = (signal_filled - signal_filled.mean(axis=0, keepdims=True)) / (
        signal_filled.std(axis=0, keepdims=True) + 1e-6
    )
    mean_activity = z_signal.mean(axis=1)
    offsets, eta, eta_mean = event_triggered_mean(mean_activity, bundle.light, pre=int(30 * fps), post=int(60 * fps))
    if eta.size:
        base_mask = offsets < 0
        early_mask = (offsets >= 0) & (offsets <= int(10 * fps))
        late_mask = (offsets >= int(11 * fps)) & (offsets <= int(40 * fps))
        event_stats = {
            "event_windows": int(eta.shape[0]),
            "event_baseline_mean_activity": float(np.nanmean(eta_mean[base_mask, 0])),
            "event_early_mean_activity": float(np.nanmean(eta_mean[early_mask, 0])),
            "event_late_mean_activity": float(np.nanmean(eta_mean[late_mask, 0])),
            "event_late_minus_baseline": float(np.nanmean(eta_mean[late_mask, 0]) - np.nanmean(eta_mean[base_mask, 0])),
        }
    else:
        event_stats = {
            "event_windows": 0,
            "event_late_minus_baseline": float("nan"),
        }

    summary: Dict[str, Any] = {
        "label": bundle.label,
        "path": str(bundle.path),
        "signal_source": bundle.signal_source,
        "table_rows": bundle.table_rows,
        "dropped_rows": bundle.dropped_rows,
        "timepoints": int(bundle.signal.shape[0]),
        "neurons": int(bundle.signal.shape[1]),
        "time_min": float(bundle.times.min()) if bundle.times.size else float("nan"),
        "time_max": float(bundle.times.max()) if bundle.times.size else float("nan"),
        "dt_median": float(np.median(dt)) if dt.size else float("nan"),
        "dt_std": float(np.std(dt)) if dt.size else float("nan"),
        "light_on_fraction": float(bundle.light.mean()) if bundle.light.size else 0.0,
        "light_on_frames": int(bundle.light.sum()),
        "light_events": int(len(on_runs)),
        "light_on_run_mean": float(on_lengths.mean()) if on_lengths.size else 0.0,
        "light_on_run_median": float(np.median(on_lengths)) if on_lengths.size else 0.0,
        "light_off_run_mean": float(off_lengths.mean()) if off_lengths.size else 0.0,
        "light_off_run_median": float(np.median(off_lengths)) if off_lengths.size else 0.0,
        "signal_mean_global": float(np.nanmean(bundle.signal)),
        "signal_std_global": float(np.nanstd(bundle.signal)),
        "pca_dim_used_for_rl": int(pca_dim),
        "stack_frames": int(stack_frames),
        "valid_stacked_states": int(len(valid_states)),
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_.tolist()],
        "pca_cumulative_6": float(np.sum(pca.explained_variance_ratio_[: min(6, len(pca.explained_variance_ratio_))])),
        "pc_light_corr": [float(x) for x in pc_light_corr],
        "top_variable_neurons": [
            {
                "neuron_id": int(bundle.neuron_ids[i]),
                "mean": float(signal_mean[i]),
                "std": float(signal_std[i]),
            }
            for i in top_var_idx
        ],
    }
    summary.update(missing_stats)
    summary.update(reward_stats)
    summary.update(event_stats)

    detail_dir = out_dir / "tables"
    ensure_dir(detail_dir)
    reward_csv = detail_dir / f"{bundle.label}_reward_samples.csv"
    if rewards.get("n", 0):
        with reward_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "light_action", "distance_to_target", f"raw_reward_dt_to_dt{int(3 * fps)}", "action_only_reward"])
            for idx, action, dist, raw, aon in zip(
                rewards["indices"], rewards["actions"], rewards["distance_t"], rewards["raw"], rewards["action_only_raw"]
            ):
                writer.writerow([int(idx), float(action), float(dist), float(raw), float(aon)])
        summary["reward_samples_csv"] = str(reward_csv)

    pca_csv = detail_dir / f"{bundle.label}_pca_variance.csv"
    with pca_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pc", "explained_variance_ratio", "light_corr"])
        for i, evr in enumerate(pca.explained_variance_ratio_):
            corr = pc_light_corr[i] if i < len(pc_light_corr) else float("nan")
            writer.writerow([i + 1, float(evr), float(corr)])
    summary["pca_variance_csv"] = str(pca_csv)

    return {
        "summary": summary,
        "signal_filled": signal_filled,
        "scores": scores,
        "states": states,
        "target": target,
        "rewards": rewards,
        "event_offsets": offsets,
        "event_mean": eta_mean,
        "pca": pca,
    }


def plot_dataset_overview(dataset_results: Sequence[Dict[str, Any]], out_path: Path) -> None:
    n = len(dataset_results)
    fig, axes = plt.subplots(n, 4, figsize=(18, 4.5 * n), squeeze=False)
    for row, result in enumerate(dataset_results):
        summary = result["summary"]
        scores = result["scores"]
        light = result["bundle"].light
        times = result["bundle"].times

        ax = axes[row, 0]
        ax.plot(times, light, color="#222222", lw=1.1)
        ax.set_title(f"{summary['label']} light action")
        ax.set_xlabel("volume/time index")
        ax.set_ylabel("light on")
        ax.set_ylim(-0.05, 1.05)

        ax = axes[row, 1]
        evr = np.asarray(summary["pca_explained_variance_ratio"], dtype=np.float32)
        ax.bar(np.arange(1, len(evr) + 1), evr * 100.0, color="#4C78A8")
        ax.plot(np.arange(1, len(evr) + 1), np.cumsum(evr) * 100.0, color="#F58518", marker="o")
        ax.set_title("PCA variance")
        ax.set_xlabel("PC")
        ax.set_ylabel("variance %")

        ax = axes[row, 2]
        if scores.shape[1] >= 2:
            scatter = ax.scatter(scores[:, 0], scores[:, 1], c=light, s=8, cmap="coolwarm", alpha=0.75)
            fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04, label="light")
        ax.set_title("PC1-PC2 colored by light")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

        ax = axes[row, 3]
        offsets = result["event_offsets"]
        event_mean = result["event_mean"]
        if np.size(event_mean) and np.isfinite(event_mean).any():
            ax.plot(offsets, event_mean[:, 0], color="#54A24B", lw=2.0)
            ax.axvline(0, color="#222222", ls="--", lw=1.0)
            ax.axhline(0, color="#999999", ls=":", lw=1.0)
        ax.set_title("Mean z-activity around light onset")
        ax.set_xlabel("frames around onset")
        ax.set_ylabel("mean z activity")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def torch_load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_actor(path: Path, state_dim: int, hidden: int) -> MLP:
    ckpt = torch_load_checkpoint(path)
    actor = MLP(state_dim, 2, hidden)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    return actor


def transform_with_saved_pca(signal_filled: np.ndarray, pca_mean_path: Path, pca_components_path: Path) -> Optional[np.ndarray]:
    if not pca_mean_path.exists() or not pca_components_path.exists():
        return None
    mean = np.load(pca_mean_path).astype(np.float32).reshape(-1)
    components = np.load(pca_components_path).astype(np.float32)
    if signal_filled.shape[1] != mean.shape[0] or components.shape[1] != mean.shape[0]:
        return None
    return (signal_filled.astype(np.float32) - mean[None, :]) @ components.T


def batched_policy_outputs(actors: Sequence[MLP], states: np.ndarray, batch_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    states = np.asarray(states, dtype=np.float32)
    probs: List[np.ndarray] = []
    logits: List[np.ndarray] = []
    with torch.no_grad():
        for actor in actors:
            actor_probs: List[np.ndarray] = []
            actor_logits: List[np.ndarray] = []
            for start in range(0, states.shape[0], batch_size):
                x = torch.from_numpy(states[start : start + batch_size]).float()
                z = actor(x)
                p = F.softmax(z, dim=-1)
                actor_logits.append(z.cpu().numpy())
                actor_probs.append(p.cpu().numpy())
            logits.append(np.concatenate(actor_logits, axis=0))
            probs.append(np.concatenate(actor_probs, axis=0))
    return np.stack(probs, axis=0), np.stack(logits, axis=0)


def gradient_saliency(actors: Sequence[MLP], states: np.ndarray, batch_size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    states = np.asarray(states, dtype=np.float32)
    abs_acc = np.zeros(states.shape[1], dtype=np.float64)
    signed_acc = np.zeros(states.shape[1], dtype=np.float64)
    count = 0
    for actor in actors:
        actor.eval()
        for start in range(0, states.shape[0], batch_size):
            x = torch.from_numpy(states[start : start + batch_size]).float()
            x.requires_grad_(True)
            logits = actor(x)
            diff = logits[:, 1] - logits[:, 0]
            actor.zero_grad(set_to_none=True)
            diff.sum().backward()
            grad = x.grad.detach().cpu().numpy()
            abs_acc += np.abs(grad).sum(axis=0)
            signed_acc += grad.sum(axis=0)
            count += grad.shape[0]
    denom = max(count * len(actors) / max(len(actors), 1), 1)
    # count already includes every actor batch sample, because it is incremented inside actor loop.
    denom = max(count, 1)
    return (abs_acc / denom).astype(np.float32), (signed_acc / denom).astype(np.float32)


def feature_names(pca_dim: int, stack_frames: int) -> List[str]:
    names: List[str] = []
    for lag in range(-(stack_frames - 1), 1):
        for pc in range(1, pca_dim + 1):
            names.append(f"lag{lag}_PC{pc}")
    return names


def compute_feature_table(
    states: np.ndarray,
    mean_prob_light: np.ndarray,
    mean_logit_diff: np.ndarray,
    abs_grad: np.ndarray,
    signed_grad: np.ndarray,
    pca_dim: int,
    stack_frames: int,
) -> List[Dict[str, Any]]:
    names = feature_names(pca_dim, stack_frames)
    p90 = np.percentile(mean_prob_light, 90)
    p10 = np.percentile(mean_prob_light, 10)
    high = states[mean_prob_light >= p90]
    low = states[mean_prob_light <= p10]
    rows: List[Dict[str, Any]] = []
    for i, name in enumerate(names):
        feat = states[:, i]
        std = float(np.std(feat) + 1e-8)
        high_mean = float(high[:, i].mean()) if len(high) else float("nan")
        low_mean = float(low[:, i].mean()) if len(low) else float("nan")
        rows.append(
            {
                "feature": name,
                "lag": int(i // pca_dim - (stack_frames - 1)),
                "pc": int(i % pca_dim + 1),
                "grad_abs_mean": float(abs_grad[i]),
                "grad_signed_mean": float(signed_grad[i]),
                "corr_with_prob_light": safe_corr(feat, mean_prob_light),
                "corr_with_logit_diff": safe_corr(feat, mean_logit_diff),
                "high_p90_mean": high_mean,
                "low_p10_mean": low_mean,
                "high_minus_low": float(high_mean - low_mean),
                "high_minus_low_std_units": float((high_mean - low_mean) / std),
                "feature_mean": float(np.mean(feat)),
                "feature_std": float(np.std(feat)),
            }
        )
    rows.sort(key=lambda r: abs(float(r["high_minus_low_std_units"])) + 5.0 * float(r["grad_abs_mean"]), reverse=True)
    return rows


def partial_dependence(
    actors: Sequence[MLP],
    states: np.ndarray,
    feature_indices: Sequence[int],
    grid_points: int = 41,
) -> Dict[int, Dict[str, np.ndarray]]:
    base = np.median(states, axis=0).astype(np.float32)
    curves: Dict[int, Dict[str, np.ndarray]] = {}
    for idx in feature_indices:
        vals = np.linspace(np.percentile(states[:, idx], 5), np.percentile(states[:, idx], 95), grid_points).astype(np.float32)
        batch = np.repeat(base[None, :], grid_points, axis=0)
        batch[:, idx] = vals
        probs, _ = batched_policy_outputs(actors, batch, batch_size=grid_points)
        p1 = probs[:, :, 1]
        curves[int(idx)] = {
            "x": vals,
            "mean": p1.mean(axis=0),
            "std": p1.std(axis=0),
        }
    return curves


def analyze_agent(
    train_result: Dict[str, Any],
    bundle: DatasetBundle,
    out_dir: Path,
    agent_out_dir: Path,
    max_agents: Optional[int] = None,
) -> Dict[str, Any]:
    cfg = load_json(agent_out_dir / "config.json")
    pca_dim = int(cfg.get("pca_dim", 6))
    stack_frames = int(cfg.get("stack_frames", int(5 * fps)))
    hidden = int(cfg.get("hidden", 64))
    state_dim = pca_dim * stack_frames
    ckpt_dir = agent_out_dir / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("agent_*.pt"))
    if max_agents is not None:
        ckpts = ckpts[: int(max_agents)]
    if not ckpts:
        raise FileNotFoundError(f"No agent_*.pt checkpoints under {ckpt_dir}")

    signal_filled = train_result["signal_filled"]
    saved_scores = transform_with_saved_pca(
        signal_filled,
        agent_out_dir / "pca_mean.npy",
        agent_out_dir / "pca_components.npy",
    )
    if saved_scores is None:
        saved_scores = train_result["scores"][:, :pca_dim].astype(np.float32)
        pca_basis_note = "used freshly fitted PCA from analysis script"
    else:
        saved_scores = saved_scores[:, :pca_dim].astype(np.float32)
        pca_basis_note = "used saved PCA basis from training output"

    states_all = build_stacked_states(saved_scores, stack_frames=stack_frames)
    valid_mask = np.isfinite(states_all).all(axis=1)
    states = states_all[valid_mask].astype(np.float32)
    valid_indices = np.where(valid_mask)[0].astype(np.int64)
    actors = [load_actor(path, state_dim=state_dim, hidden=hidden) for path in ckpts]
    probs, logits = batched_policy_outputs(actors, states)
    p1_agents = probs[:, :, 1]
    logit_diff_agents = logits[:, :, 1] - logits[:, :, 0]
    mean_p1 = p1_agents.mean(axis=0)
    mean_logit_diff = logit_diff_agents.mean(axis=0)
    std_p1 = p1_agents.std(axis=0)
    vote = (mean_p1 > 0.5).astype(np.float32)

    rewards = compute_reward_window(states_all, bundle.light, target=np.load(agent_out_dir / "target_state.npy"))
    aligned_reward: Dict[str, Any] = {}
    if rewards.get("n", 0):
        idx_to_pos = {int(idx): pos for pos, idx in enumerate(valid_indices.tolist())}
        reward_positions = np.asarray([idx_to_pos.get(int(idx), -1) for idx in rewards["indices"]], dtype=np.int64)
        keep = reward_positions >= 0
        p_for_rewards = mean_p1[reward_positions[keep]]
        raw = rewards["raw"][keep]
        action = rewards["actions"][keep]
        aligned_reward = {
            "policy_prob_corr_with_raw_reward": safe_corr(p_for_rewards, raw),
            "policy_prob_mean_highest_reward_quartile": float(p_for_rewards[raw >= np.percentile(raw, 75)].mean()),
            "policy_prob_mean_lowest_reward_quartile": float(p_for_rewards[raw <= np.percentile(raw, 25)].mean()),
            "policy_prob_mean_recorded_light_on": float(p_for_rewards[action > 0.5].mean()) if np.any(action > 0.5) else float("nan"),
            "policy_prob_mean_recorded_light_off": float(p_for_rewards[action <= 0.5].mean()) if np.any(action <= 0.5) else float("nan"),
            "raw_reward_mean_when_policy_light": float(raw[p_for_rewards > 0.5].mean()) if np.any(p_for_rewards > 0.5) else float("nan"),
            "raw_reward_positive_fraction_when_policy_light": float((raw[p_for_rewards > 0.5] > 0).mean()) if np.any(p_for_rewards > 0.5) else float("nan"),
        }

    abs_grad, signed_grad = gradient_saliency(actors, states)
    feature_rows = compute_feature_table(
        states,
        mean_prob_light=mean_p1,
        mean_logit_diff=mean_logit_diff,
        abs_grad=abs_grad,
        signed_grad=signed_grad,
        pca_dim=pca_dim,
        stack_frames=stack_frames,
    )

    tables_dir = out_dir / "tables"
    ensure_dir(tables_dir)
    feature_csv = tables_dir / "agent_feature_importance.csv"
    with feature_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(feature_rows[0].keys()))
        writer.writeheader()
        writer.writerows(feature_rows)

    top_indices = []
    names = feature_names(pca_dim, stack_frames)
    name_to_idx = {name: i for i, name in enumerate(names)}
    for row in feature_rows[:6]:
        top_indices.append(name_to_idx[row["feature"]])
    curves = partial_dependence(actors, states, top_indices[:4])

    # Approximate neuron-space direction using current-frame PC high-minus-low direction.
    components_path = agent_out_dir / "pca_components.npy"
    neuron_direction_rows: List[Dict[str, Any]] = []
    if components_path.exists():
        components = np.load(components_path).astype(np.float32)
        if components.shape[1] == bundle.neuron_ids.shape[0]:
            current_rows = [r for r in feature_rows if int(r["lag"]) == 0]
            delta_pc = np.zeros(components.shape[0], dtype=np.float32)
            for r in current_rows:
                pc_idx = int(r["pc"]) - 1
                if pc_idx < len(delta_pc):
                    delta_pc[pc_idx] = float(r["high_minus_low"])
            delta_neuron = delta_pc @ components
            order = np.argsort(-np.abs(delta_neuron))[:20]
            for idx in order:
                neuron_direction_rows.append(
                    {
                        "neuron_id": int(bundle.neuron_ids[idx]),
                        "approx_high_light_minus_low_light_signal": float(delta_neuron[idx]),
                    }
                )
            neuron_csv = tables_dir / "agent_top_neuron_policy_direction.csv"
            with neuron_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["neuron_id", "approx_high_light_minus_low_light_signal"]
                )
                writer.writeheader()
                writer.writerows(neuron_direction_rows)
        else:
            neuron_csv = None
    else:
        neuron_csv = None

    bin_edges = np.linspace(0.0, 1.0, 11)
    bin_rows: List[Dict[str, Any]] = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (mean_p1 >= lo) & (mean_p1 < hi if hi < 1.0 else mean_p1 <= hi)
        bin_rows.append(
            {
                "prob_light_bin": f"{lo:.1f}-{hi:.1f}",
                "count": int(mask.sum()),
                "fraction": float(mask.mean()) if len(mask) else 0.0,
                "mean_agent_disagreement_std": float(std_p1[mask].mean()) if np.any(mask) else float("nan"),
            }
        )
    bin_csv = tables_dir / "agent_prob_light_bins.csv"
    with bin_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(bin_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bin_rows)

    summary = {
        "agent_out_dir": str(agent_out_dir),
        "checkpoint_count": int(len(ckpts)),
        "checkpoint_files": [str(p) for p in ckpts],
        "config": cfg,
        "pca_basis_note": pca_basis_note,
        "valid_states_evaluated": int(states.shape[0]),
        "mean_prob_light": float(mean_p1.mean()),
        "std_prob_light_over_time": float(mean_p1.std()),
        "median_prob_light": float(np.median(mean_p1)),
        "p05_prob_light": float(np.percentile(mean_p1, 5)),
        "p95_prob_light": float(np.percentile(mean_p1, 95)),
        "policy_light_fraction_threshold_0p5": float(vote.mean()),
        "high_conf_light_fraction_threshold_0p8": float((mean_p1 > 0.8).mean()),
        "mean_ensemble_disagreement_std": float(std_p1.mean()),
        "feature_importance_csv": str(feature_csv),
        "prob_light_bins_csv": str(bin_csv),
        "top_features": feature_rows[:10],
        "top_neuron_direction_csv": str(neuron_csv) if neuron_csv else None,
        "top_neuron_directions": neuron_direction_rows[:10],
    }
    summary.update(aligned_reward)

    return {
        "summary": summary,
        "states": states,
        "valid_indices": valid_indices,
        "scores": saved_scores,
        "mean_p1": mean_p1,
        "std_p1": std_p1,
        "mean_logit_diff": mean_logit_diff,
        "feature_rows": feature_rows,
        "curves": curves,
        "pca_dim": pca_dim,
        "stack_frames": stack_frames,
        "feature_names": names,
    }


def plot_agent_tendency(agent_result: Dict[str, Any], train_result: Dict[str, Any], bundle: DatasetBundle, out_path: Path) -> None:
    mean_p1 = agent_result["mean_p1"]
    std_p1 = agent_result["std_p1"]
    valid_indices = agent_result["valid_indices"]
    scores = agent_result["scores"]
    valid_scores = scores[valid_indices]
    feature_rows = agent_result["feature_rows"]
    pca_dim = int(agent_result["pca_dim"])
    stack_frames = int(agent_result["stack_frames"])

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    ax = axes[0, 0]
    ax.hist(mean_p1, bins=40, color="#4C78A8", alpha=0.9)
    ax.axvline(0.5, color="#D62728", ls="--", lw=1.5, label="light threshold")
    ax.set_title("Ensemble P(light) distribution")
    ax.set_xlabel("P(light)")
    ax.set_ylabel("state count")
    ax.legend()

    ax = axes[0, 1]
    if valid_scores.shape[1] >= 2:
        sc = ax.scatter(valid_scores[:, 0], valid_scores[:, 1], c=mean_p1, s=10, cmap="viridis", alpha=0.78)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="P(light)")
    ax.set_title("Policy tendency on current PC space")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    ax = axes[0, 2]
    light = bundle.light[valid_indices]
    max_points = min(900, len(valid_indices))
    if max_points:
        idx = np.linspace(0, len(valid_indices) - 1, max_points).astype(int)
        ax.plot(valid_indices[idx], mean_p1[idx], color="#4C78A8", lw=1.2, label="P(light)")
        ax.fill_between(
            valid_indices[idx],
            np.clip(mean_p1[idx] - std_p1[idx], 0, 1),
            np.clip(mean_p1[idx] + std_p1[idx], 0, 1),
            color="#4C78A8",
            alpha=0.18,
            label="agent std",
        )
        ax.plot(valid_indices[idx], light[idx], color="#E45756", lw=0.8, alpha=0.65, label="recorded light")
    ax.set_title("Policy vs recorded light over time")
    ax.set_xlabel("time index")
    ax.set_ylabel("probability / action")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    heat = np.zeros((stack_frames, pca_dim), dtype=np.float32)
    for row in feature_rows:
        lag = int(row["lag"])
        pc = int(row["pc"]) - 1
        lag_row = lag + (stack_frames - 1)
        if 0 <= lag_row < stack_frames and 0 <= pc < pca_dim:
            heat[lag_row, pc] = float(row["grad_abs_mean"])
    im = ax.imshow(heat, aspect="auto", cmap="magma")
    ax.set_title("Actor gradient saliency")
    ax.set_xlabel("PC")
    ax.set_ylabel("lag")
    ax.set_xticks(np.arange(pca_dim))
    ax.set_xticklabels([f"PC{i}" for i in range(1, pca_dim + 1)])
    ax.set_yticks(np.arange(stack_frames))
    ax.set_yticklabels([str(i - (stack_frames - 1)) for i in range(stack_frames)])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="mean |d logit diff / d feature|")

    ax = axes[1, 1]
    for feature_idx, curve in agent_result["curves"].items():
        name = agent_result["feature_names"][feature_idx]
        x = curve["x"]
        y = curve["mean"]
        s = curve["std"]
        ax.plot(x, y, lw=2.0, label=name)
        ax.fill_between(x, np.clip(y - s, 0, 1), np.clip(y + s, 0, 1), alpha=0.12)
    ax.axhline(0.5, color="#999999", ls="--", lw=1.0)
    ax.set_title("Partial dependence of top features")
    ax.set_xlabel("feature value")
    ax.set_ylabel("P(light)")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    rewards = compute_reward_window(
        build_stacked_states(agent_result["scores"][:, :pca_dim], stack_frames=stack_frames),
        bundle.light,
        target=np.load(Path(agent_result["summary"]["agent_out_dir"]) / "target_state.npy"),
    )
    if rewards.get("n", 0):
        idx_to_pos = {int(idx): pos for pos, idx in enumerate(valid_indices.tolist())}
        pos = np.asarray([idx_to_pos.get(int(i), -1) for i in rewards["indices"]], dtype=np.int64)
        keep = pos >= 0
        p = mean_p1[pos[keep]]
        raw = rewards["raw"][keep]
        qs = np.quantile(p, np.linspace(0, 1, 6))
        xs = []
        means = []
        errs = []
        for i in range(len(qs) - 1):
            if i == len(qs) - 2:
                mask = (p >= qs[i]) & (p <= qs[i + 1])
            else:
                mask = (p >= qs[i]) & (p < qs[i + 1])
            if np.any(mask):
                xs.append(float((qs[i] + qs[i + 1]) / 2))
                means.append(float(raw[mask].mean()))
                errs.append(float(raw[mask].std() / math.sqrt(max(mask.sum(), 1))))
        ax.errorbar(xs, means, yerr=errs, marker="o", color="#54A24B", lw=2.0)
        ax.axhline(0, color="#999999", ls="--", lw=1.0)
    ax.set_title("Replay reward by policy-probability bin")
    ax.set_xlabel("P(light) bin center")
    ax.set_ylabel("mean raw reward d(t)-d(t+3)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=190)
    plt.close(fig)


def write_csv_dicts(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def short_float(x: Any, digits: int = 4) -> str:
    try:
        val = float(x)
    except Exception:
        return str(x)
    if math.isnan(val):
        return "nan"
    return f"{val:.{digits}f}"


def generate_report(
    dataset_summaries: Sequence[Dict[str, Any]],
    agent_summary: Dict[str, Any],
    out_dir: Path,
    dataset_fig: Path,
    agent_fig: Path,
) -> str:
    lines: List[str] = []
    lines.append("# WormRL H5 数据与 SAC Agent 打光倾向分析")
    lines.append("")
    lines.append("## 运行产物")
    lines.append("")
    lines.append(f"- 数据总览图: `{dataset_fig}`")
    lines.append(f"- Agent 打光倾向图: `{agent_fig}`")
    lines.append(f"- 汇总 JSON: `{out_dir / 'analysis_summary.json'}`")
    lines.append(f"- 表格目录: `{out_dir / 'tables'}`")
    lines.append("")
    lines.append("## 数据特征")
    lines.append("")
    for s in dataset_summaries:
        lines.append(f"### {s['label']} ({Path(s['path']).name})")
        lines.append("")
        lines.append(
            f"- 观测矩阵: {s['timepoints']} 帧 x {s['neurons']} 个神经元；"
            f"NaN/Inf 比例 {short_float(100 * s['nan_or_inf_fraction'], 2)}%。"
        )
        lines.append(
            f"- 打光稀疏性: on 帧占比 {short_float(100 * s['light_on_fraction'], 2)}%，"
            f"事件数 {s['light_events']}，on-run 中位长度 {short_float(s['light_on_run_median'], 2)} 帧。"
        )
        lines.append(
            f"- PCA: 前 6 个 PC 累计解释 {short_float(100 * s['pca_cumulative_6'], 2)}% 方差；"
            f"PC-light 相关前几项为 {[short_float(v, 3) for v in s['pc_light_corr'][:4]]}。"
        )
        lines.append(
            f"- 以训练里的 `mean_last` 目标和 horizon={int(3 * fps)} 计算，raw reward 均值 "
            f"{short_float(s.get('raw_reward_mean'))}，正 reward 比例 "
            f"{short_float(100 * s.get('raw_reward_positive_fraction', float('nan')), 2)}%。"
        )
        lines.append(
            f"- 记录数据中打光时 raw reward 均值 {short_float(s.get('raw_reward_mean_when_light_on'))}，"
            f"未打光时 {short_float(s.get('raw_reward_mean_when_light_off'))}。"
        )
        lines.append(
            f"- 打光 onset 后群体平均 z-activity 的 late-baseline 变化为 "
            f"{short_float(s.get('event_late_minus_baseline'))}，可作为是否存在光刺激响应的快速诊断。"
        )
        lines.append("")
    lines.append("## 对后续 RL 训练的直接启发")
    lines.append("")
    lines.append(
        "- 记录动作高度不平衡，打光帧只占少数；offline replay 训练时应继续显式报告 action=1 比例，"
        "必要时做 action-balanced sampling 或者单独评估 action=1 的 Q 值校准。"
    )
    lines.append(
        "- PCA 前 6 维已经覆盖主要低维动力学，但 PC 与打光的线性相关不强；策略很可能依赖短时历史和非线性组合，"
        "所以保留 frame stacking 是合理的。"
    )
    lines.append(
        "- `raw_reward_when_light_on` 与 `raw_reward_when_light_off` 的差异可以检查 reward 是否真的由动作驱动；"
        "若打光窗口 reward 不优于未打光，建议把 reward 拆成状态变化项和光照代价项，再做 counterfactual/IPS 评估。"
    )
    lines.append(
        "- 两个 H5 的神经元数量、缺失率、PCA 方差和光照节律可以作为 domain shift 指标；跨文件训练时不要默认共用 PCA，"
        "除非神经元集合和排列完全一致。"
    )
    lines.append("")
    lines.append("## Agent 倾向于什么时候打光")
    lines.append("")
    lines.append(
        f"- 载入 {agent_summary['checkpoint_count']} 个 checkpoint；平均 P(light)="
        f"{short_float(agent_summary['mean_prob_light'])}，按 0.5 阈值实际会打光 "
        f"{short_float(100 * agent_summary['policy_light_fraction_threshold_0p5'], 2)}% 的状态。"
    )
    lines.append(
        f"- ensemble 分歧均值 {short_float(agent_summary['mean_ensemble_disagreement_std'])}；"
        f"P(light) 5/50/95 分位为 {short_float(agent_summary['p05_prob_light'])}/"
        f"{short_float(agent_summary['median_prob_light'])}/{short_float(agent_summary['p95_prob_light'])}。"
    )
    if "policy_prob_corr_with_raw_reward" in agent_summary:
        lines.append(
            f"- P(light) 与 replay raw reward 的相关为 {short_float(agent_summary['policy_prob_corr_with_raw_reward'])}；"
            f"最高 reward 四分位 P(light)={short_float(agent_summary['policy_prob_mean_highest_reward_quartile'])}，"
            f"最低 reward 四分位 P(light)={short_float(agent_summary['policy_prob_mean_lowest_reward_quartile'])}。"
        )
    lines.append("- 影响 P(light) 最大的 stacked PCA 特征如下，`lag0` 是当前帧，负数是历史帧：")
    for row in agent_summary["top_features"][:6]:
        direction = "更高时更倾向打光" if float(row["high_minus_low_std_units"]) > 0 else "更低时更倾向打光"
        lines.append(
            f"  - `{row['feature']}`: {direction}；high-low="
            f"{short_float(row['high_minus_low_std_units'])} std，corr(P)="
            f"{short_float(row['corr_with_prob_light'])}，grad={short_float(row['grad_abs_mean'])}。"
        )
    if agent_summary.get("top_neuron_directions"):
        top_neurons = agent_summary["top_neuron_directions"][:5]
        pretty = ", ".join(
            f"{x['neuron_id']}({short_float(x['approx_high_light_minus_low_light_signal'])})" for x in top_neurons
        )
        lines.append(
            f"- 用当前帧 PC 方向近似反投影到神经元空间，最相关的神经元方向为: {pretty}。"
        )
    lines.append("")
    lines.append("## 可复现命令")
    lines.append("")
    lines.append("```powershell")
    lines.append("pixi run python scripts/analyze_rl_data_agent.py")
    lines.append("```")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze WormRL H5 data and trained SAC agents.")
    parser.add_argument(
        "--h5-paths",
        nargs="+",
        type=Path,
        default=[
            Path("data/Raw_Data/20260311/data_loader_saved.h5"),
            Path("data/Raw_Data/20260311/data_loader_saved_w6.h5"),
        ],
    )
    parser.add_argument("--labels", nargs="+", default=["saved", "saved_w6"])
    parser.add_argument("--signal-source", default=None, help="Default: use agent config signal_source, else green.")
    parser.add_argument("--agent-out-dir", type=Path, default=Path("outputs/runs_discrete_sac"))
    parser.add_argument("--output-dir", type=Path, default=Path("scripts/rl_analysis_outputs"))
    parser.add_argument("--max-agents", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir
    ensure_dir(out_dir)
    ensure_dir(out_dir / "figures")
    ensure_dir(out_dir / "tables")

    if len(args.labels) != len(args.h5_paths):
        raise ValueError("--labels length must match --h5-paths length")

    cfg = load_json(args.agent_out_dir / "config.json") if (args.agent_out_dir / "config.json").exists() else {}
    signal_source = args.signal_source or cfg.get("signal_source", "green")
    pca_dim = int(cfg.get("pca_dim", 6))
    stack_frames = int(cfg.get("stack_frames", int(5 * fps)))

    command_record = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "h5py": h5py.__version__,
        "signal_source": signal_source,
        "agent_out_dir": str(args.agent_out_dir),
    }
    with (out_dir / "command_record.json").open("w", encoding="utf-8") as f:
        json.dump(command_record, f, ensure_ascii=False, indent=2)
    actual_command = subprocess.list2cmdline(["pixi", "run", "python"] + sys.argv)
    with (out_dir / "commands_used.md").open("w", encoding="utf-8") as f:
        f.write("# Commands used\n\n")
        f.write("```powershell\n")
        f.write(actual_command + "\n")
        f.write("\n")
        f.write("# optional wrapper\n")
        f.write(".\\scripts\\run_rl_analysis.ps1\n")
        f.write("```\n")

    dataset_results: List[Dict[str, Any]] = []
    dataset_summaries: List[Dict[str, Any]] = []
    for label, path in zip(args.labels, args.h5_paths):
        bundle = load_data_loader_h5(path, label=label, signal_source=signal_source)
        result = analyze_dataset(bundle, pca_dim=pca_dim, stack_frames=stack_frames, out_dir=out_dir)
        result["bundle"] = bundle
        dataset_results.append(result)
        dataset_summaries.append(result["summary"])
        print(
            f"[dataset] {label}: T={result['summary']['timepoints']}, neurons={result['summary']['neurons']}, "
            f"light={100 * result['summary']['light_on_fraction']:.2f}%, "
            f"PCA6={100 * result['summary']['pca_cumulative_6']:.2f}%"
        )

    dataset_fig = out_dir / "figures" / "data_overview.png"
    plot_dataset_overview(dataset_results, dataset_fig)

    summary_csv = out_dir / "tables" / "dataset_summary.csv"
    write_csv_dicts(summary_csv, dataset_summaries)

    train_label = Path(cfg.get("h5_path", "")).name
    train_idx = 0
    for i, result in enumerate(dataset_results):
        if Path(result["summary"]["path"]).name == train_label:
            train_idx = i
            break
    agent_result = analyze_agent(
        dataset_results[train_idx],
        bundle=dataset_results[train_idx]["bundle"],
        out_dir=out_dir,
        agent_out_dir=args.agent_out_dir,
        max_agents=args.max_agents,
    )
    agent_fig = out_dir / "figures" / "agent_light_tendency.png"
    plot_agent_tendency(agent_result, dataset_results[train_idx], dataset_results[train_idx]["bundle"], agent_fig)
    print(
        f"[agent] checkpoints={agent_result['summary']['checkpoint_count']}, "
        f"mean P(light)={agent_result['summary']['mean_prob_light']:.4f}, "
        f"threshold action ratio={agent_result['summary']['policy_light_fraction_threshold_0p5']:.4f}"
    )

    all_summary = {
        "datasets": dataset_summaries,
        "agent": agent_result["summary"],
        "figures": {
            "data_overview": str(dataset_fig),
            "agent_light_tendency": str(agent_fig),
        },
    }
    with (out_dir / "analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    report = generate_report(dataset_summaries, agent_result["summary"], out_dir, dataset_fig, agent_fig)
    report_path = out_dir / "analysis_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[done] report={report_path}")
    print(f"[done] figures={dataset_fig}; {agent_fig}")


if __name__ == "__main__":
    main()
