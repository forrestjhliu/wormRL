"""Shared frame loading and policy helpers for offline and online workflows."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

try:
    from . import h5_to_zmq
    from .config import DEFAULT_TRAIN_CONFIG, RAW_SIGNAL_FIELD, SIGNAL_SOURCE_CHOICES, TrainConfig
    from .sac_agent import DiscreteSACAgent
except ImportError:
    import h5_to_zmq
    from config import DEFAULT_TRAIN_CONFIG, RAW_SIGNAL_FIELD, SIGNAL_SOURCE_CHOICES, TrainConfig
    from sac_agent import DiscreteSACAgent


@dataclass
class H5FrameData:
    features: np.ndarray
    light: np.ndarray
    frame_times: np.ndarray
    neuron_ids: np.ndarray
    coverage: np.ndarray
    light_intervals: np.ndarray
    meta: Dict[str, Any]


def parse_output_channel_sources(output_channel_sources: Optional[str]) -> Tuple[str, str, str]:
    return h5_to_zmq.parse_output_sources(output_channel_sources or "red,green,ratio")


def selected_output_source(output_channel_sources: Optional[str], channel_index: int) -> Tuple[str, Tuple[str, str, str]]:
    sources = parse_output_channel_sources(output_channel_sources)
    idx = int(channel_index)
    if idx < 0 or idx >= len(sources):
        raise ValueError(f"channel_index out of range: {idx}, available=[0,{len(sources) - 1}]")
    return sources[idx], sources


def require_raw_signal_field(signal_field: str) -> str:
    value = str(signal_field).strip()
    if value != RAW_SIGNAL_FIELD:
        raise ValueError(
            f"Only raw H5 signals are supported for model features: "
            f"signal_field must be {RAW_SIGNAL_FIELD!r}, got {signal_field!r}."
        )
    return value


def load_light_labels_for_frame_times(
    h5_path: Path,
    frame_times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"
    with h5py.File(h5_path, "r") as h5f:
        if interval_key not in h5f:
            raise KeyError(f"missing light interval key: {interval_key}")
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)

    times = np.asarray(frame_times, dtype=np.float32).reshape(-1)
    labels = np.zeros(times.shape[0], dtype=np.float32)
    for start, end in intervals:
        mask = (times >= float(start)) & (times <= float(end))
        labels[mask] = 1.0
    return labels, intervals


def load_h5_frame_data(
    h5_path: Path,
    *,
    signal_source: str,
    signal_field: str,
    output_channel_sources: Optional[str],
    channel_index: int,
    fill_missing: str,
    limit_frames: int,
) -> H5FrameData:
    """Load the training feature matrix directly from H5.

    This uses the same channel extraction and missing-value policy as the
    previous H5 -> ZMQ-like-message path, without constructing messages first.
    """
    signal_field = require_raw_signal_field(signal_field)
    if signal_source not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")

    selected_source, sources = selected_output_source(output_channel_sources, channel_index)

    with h5py.File(h5_path, "r") as h5f:
        unique_ids, unique_times = h5_to_zmq.extract_ids_and_times(h5f, signal_source=signal_source)
        features = h5_to_zmq.load_channel_matrix(
            h5f=h5f,
            channel_name=selected_source,
            signal_field=signal_field,
            unique_ids=unique_ids,
            unique_times=unique_times,
        )

    features = h5_to_zmq.apply_fill_policy(features, fill_missing)
    frame_times = np.asarray(unique_times, dtype=np.float32)
    total_source_frames = int(frame_times.shape[0])

    if int(limit_frames) > 0:
        n = min(int(limit_frames), int(features.shape[0]))
        features = features[:n]
        frame_times = frame_times[:n]

    light, light_intervals = load_light_labels_for_frame_times(h5_path, frame_times)
    coverage = (
        np.isfinite(features).sum(axis=1).astype(np.float32) / float(max(1, features.shape[1]))
        if features.ndim == 2
        else np.zeros(0, dtype=np.float32)
    )

    meta = {
        "signal_source": signal_source,
        "signal_field": signal_field,
        "output_channel_sources": list(sources),
        "selected_output_source": selected_source,
        "channel_index": int(channel_index),
        "fill_missing": fill_missing,
        "source_timepoints": total_source_frames,
        "loaded_frames": int(features.shape[0]),
        "neurons": int(unique_ids.shape[0]),
    }
    return H5FrameData(
        features=np.asarray(features, dtype=np.float32),
        light=np.asarray(light, dtype=np.float32),
        frame_times=frame_times,
        neuron_ids=np.asarray(unique_ids, dtype=np.int64),
        coverage=coverage,
        light_intervals=light_intervals,
        meta=meta,
    )


def generate_messages_from_h5(
    h5_path: Path,
    signal_source: str,
    signal_field: str,
    output_channel_sources: Optional[str],
    fill_missing: str,
    limit_frames: int,
) -> Tuple[List[dict], Dict[str, Any]]:
    signal_field = require_raw_signal_field(signal_field)
    output_sources = output_channel_sources or "red,green,ratio"
    src0, src1, src2 = h5_to_zmq.parse_output_sources(output_sources)

    with h5py.File(h5_path, "r") as h5f:
        unique_ids, unique_times = h5_to_zmq.extract_ids_and_times(h5f, signal_source=signal_source)
        source_matrix: Dict[str, np.ndarray] = {}
        for source in (src0, src1, src2):
            source_matrix[source] = h5_to_zmq.load_channel_matrix(
                h5f=h5f,
                channel_name=source,
                signal_field=signal_field,
                unique_ids=unique_ids,
                unique_times=unique_times,
            )

    for source in list(source_matrix.keys()):
        source_matrix[source] = h5_to_zmq.apply_fill_policy(source_matrix[source], fill_missing)

    t = int(unique_times.shape[0])
    n = int(unique_ids.shape[0])
    output_channels = np.zeros((t, n, 3), dtype=np.float32)
    for channel_idx, source in enumerate((src0, src1, src2)):
        output_channels[:, :, channel_idx] = source_matrix[source]

    messages = h5_to_zmq.build_messages(
        unique_ids=unique_ids,
        unique_times=unique_times,
        output_channels=output_channels,
        limit_frames=int(limit_frames),
    )
    meta = {
        "signal_source": signal_source,
        "signal_field": signal_field,
        "output_channel_sources": [src0, src1, src2],
        "fill_missing": fill_missing,
        "source_timepoints": int(t),
        "generated_messages": int(len(messages)),
        "neurons": int(n),
    }
    return messages, meta


def messages_to_feature_matrix(
    messages: Sequence[dict],
    channel_index: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not messages:
        raise ValueError("messages must be non-empty")

    id_chunks: List[np.ndarray] = []
    for message in messages:
        ids_raw = np.asarray(message.get("neuron_pred_ids", []), dtype=np.float64).reshape(-1)
        valid = np.isfinite(ids_raw) & np.isclose(ids_raw, np.round(ids_raw)) & (ids_raw >= 0)
        if np.any(valid):
            id_chunks.append(np.round(ids_raw[valid]).astype(np.int64))
    if not id_chunks:
        raise ValueError("No valid neuron_pred_ids found in ZMQ messages.")

    neuron_ids = np.unique(np.concatenate(id_chunks))
    id_to_col = {int(nid): idx for idx, nid in enumerate(neuron_ids.tolist())}
    features = np.full((len(messages), neuron_ids.shape[0]), np.nan, dtype=np.float32)
    coverage = np.zeros(len(messages), dtype=np.float32)

    for i, message in enumerate(messages):
        fluorescence = np.asarray(message.get("fluorescence"), dtype=np.float32)
        online_ids_raw = np.asarray(message.get("neuron_pred_ids", []), dtype=np.float64).reshape(-1)
        if fluorescence.ndim == 1:
            if int(channel_index) != 0:
                raise ValueError(f"channel_index={channel_index} but message fluorescence is 1D")
            values = fluorescence.reshape(-1)
        elif fluorescence.ndim >= 2:
            if int(channel_index) < 0 or int(channel_index) >= fluorescence.shape[1]:
                raise ValueError(
                    f"channel_index out of range: {channel_index}, "
                    f"available=[0,{fluorescence.shape[1] - 1}]"
                )
            values = fluorescence[:, int(channel_index)].reshape(-1)
        else:
            raise ValueError(f"unexpected fluorescence shape: {fluorescence.shape}")

        count = min(values.shape[0], online_ids_raw.shape[0])
        matched = 0
        for row_idx in range(count):
            neuron_id_raw = online_ids_raw[row_idx]
            if not (np.isfinite(neuron_id_raw) and np.isclose(neuron_id_raw, round(neuron_id_raw))):
                continue
            neuron_id = int(round(float(neuron_id_raw)))
            col_idx = id_to_col.get(neuron_id)
            if col_idx is None:
                continue
            value = float(values[row_idx])
            if np.isfinite(value):
                features[i, col_idx] = value
                matched += 1
        coverage[i] = float(matched / max(1, neuron_ids.shape[0]))

    return features, neuron_ids.astype(np.int64), coverage


def extract_frame_index(message: dict, fallback: int) -> int:
    for key in ("frame_index", "frame_idx", "volume_index", "volume_number"):
        value = message.get(key, None)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)) and np.isfinite(float(value)):
            return int(value)

    volume_name = message.get("volume_name", "")
    if isinstance(volume_name, str):
        match = re.search(r"(\d+)$", volume_name)
        if match is not None:
            try:
                return int(match.group(1))
            except ValueError:
                pass
    return int(fallback)


def compute_binary_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, Any]:
    pred_bool = np.asarray(pred).reshape(-1).astype(np.int8) > 0
    truth_bool = np.asarray(truth).reshape(-1).astype(np.int8) > 0
    if pred_bool.shape[0] != truth_bool.shape[0]:
        raise ValueError(f"pred/truth length mismatch: {pred_bool.shape[0]} vs {truth_bool.shape[0]}")

    tp = int(np.logical_and(pred_bool, truth_bool).sum())
    tn = int(np.logical_and(~pred_bool, ~truth_bool).sum())
    fp = int(np.logical_and(pred_bool, ~truth_bool).sum())
    fn = int(np.logical_and(~pred_bool, truth_bool).sum())

    def div_or_none(num: int, den: int) -> Optional[float]:
        return float(num / den) if den else None

    precision = div_or_none(tp, tp + fp)
    recall = div_or_none(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = float(2 * precision * recall / (precision + recall))

    return {
        "count": int(pred_bool.shape[0]),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": div_or_none(tp + tn, pred_bool.shape[0]),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def load_ensemble_agents(
    run_dir: Path,
    num_agents: Optional[int],
    device: str,
    checkpoint_subdir: str = "checkpoints",
) -> Tuple[List[DiscreteSACAgent], Dict[str, Any]]:
    config_path = run_dir / "config.json"
    pca_components_path = run_dir / "pca_components.npy"
    pca_mean_path = run_dir / "pca_mean.npy"
    if not config_path.exists():
        raise FileNotFoundError(f"missing config: {config_path}")
    if not pca_components_path.exists() or not pca_mean_path.exists():
        raise FileNotFoundError("missing pca artifacts in run_dir")

    with config_path.open("r", encoding="utf-8") as reader:
        cfg = json.load(reader)

    pca_dim = int(cfg["pca_dim"])
    stack_frames = int(cfg["stack_frames"])
    hidden = int(cfg["hidden"])
    target_entropy = float(cfg["target_entropy"])
    configured_ava_id = cfg.get("ava_id")
    state_frame_dim = int(cfg.get("state_frame_dim", pca_dim + (1 if configured_ava_id is not None else 0)))
    state_dim = int(state_frame_dim * stack_frames)

    resolved_num_agents = (
        int(cfg.get("ensemble_n", DEFAULT_TRAIN_CONFIG.ensemble_n))
        if num_agents is None
        else int(num_agents)
    )
    if resolved_num_agents <= 0:
        raise ValueError(f"num_agents must be > 0, got {resolved_num_agents}")

    agents: List[DiscreteSACAgent] = []
    loaded_ckpts: List[str] = []
    checkpoint_dir = run_dir / str(checkpoint_subdir)
    for idx in range(resolved_num_agents):
        ckpt_path = checkpoint_dir / f"agent_{idx:02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing checkpoint: {ckpt_path}")

        agent = DiscreteSACAgent(
            state_dim=state_dim,
            act_dim=2,
            hidden=hidden,
            target_entropy=target_entropy,
            device=device,
        )
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.q1.load_state_dict(ckpt["q1"])
        agent.q2.load_state_dict(ckpt["q2"])
        agent.q1_t.load_state_dict(ckpt["q1_t"])
        agent.q2_t.load_state_dict(ckpt["q2_t"])

        log_alpha = ckpt.get("log_alpha", 0.0)
        log_alpha_value = float(np.asarray(log_alpha).reshape(-1)[0])
        agent.log_alpha = torch.tensor(log_alpha_value, device=agent.device, requires_grad=True)

        agent.actor.eval()
        agent.q1.eval()
        agent.q2.eval()
        agent.q1_t.eval()
        agent.q2_t.eval()
        agents.append(agent)
        loaded_ckpts.append(str(ckpt_path))

    meta = {
        "pca_dim": pca_dim,
        "state_frame_dim": state_frame_dim,
        "stack_frames": stack_frames,
        "state_dim": state_dim,
        "hidden": hidden,
        "target_entropy": target_entropy,
        "num_agents": resolved_num_agents,
        "checkpoint_subdir": str(checkpoint_subdir),
        "signal_source": str(cfg.get("signal_source", DEFAULT_TRAIN_CONFIG.signal_source)),
        "loaded_checkpoints": loaded_ckpts,
    }
    return agents, meta


def ensemble_action(
    agents: Sequence[DiscreteSACAgent],
    state: np.ndarray,
    threshold: float,
) -> Tuple[int, float]:
    if state.ndim != 1:
        raise ValueError(f"state must be 1D, got shape={state.shape}")
    prob_list: List[float] = []
    for agent in agents:
        prob = float(agent.act_prob(state[None, :])[0, 1])
        prob_list.append(prob)
    p_action1 = float(np.mean(prob_list))
    action = int(1 if p_action1 >= threshold else 0)
    return action, p_action1


def make_train_config(
    *,
    h5_path: Path,
    signal_source: str,
    out_dir: Path,
    device: str,
    seed: int,
    pca_dim: int,
    stack_frames: int,
    updates: int,
    batch_size: int,
    warmup_samples: int,
    replay_size: int,
    ensemble_n: int,
    eval_every: int,
    hidden: int,
    gamma: float,
    tau: float,
    lr_actor: float,
    lr_critic: float,
    lr_alpha: float,
    target_entropy: float,
    reward_on_action_only: bool,
    reward_clip: float,
    action_penalty_lambda: float,
    target_mode: str,
    target_index: Optional[int],
    target_file: Optional[str],
    target_post_light_frames: int,
    ava_id: Optional[int] = None,
    target_quantile: float = DEFAULT_TRAIN_CONFIG.target_quantile,
    distance_mode: str = DEFAULT_TRAIN_CONFIG.distance_mode,
    channel_index: int = DEFAULT_TRAIN_CONFIG.channel_index,
) -> TrainConfig:
    return TrainConfig(
        h5_path=str(h5_path),
        signal_source=signal_source,
        channel_index=int(channel_index),
        out_dir=str(out_dir),
        device=device,
        seed=int(seed),
        pca_dim=int(pca_dim),
        stack_frames=int(stack_frames),
        gamma=float(gamma),
        tau=float(tau),
        batch_size=int(batch_size),
        updates=int(updates),
        warmup_samples=int(warmup_samples),
        replay_size=int(replay_size),
        lr_actor=float(lr_actor),
        lr_critic=float(lr_critic),
        lr_alpha=float(lr_alpha),
        hidden=int(hidden),
        target_entropy=float(target_entropy),
        reward_on_action_only=bool(reward_on_action_only),
        reward_clip=float(reward_clip),
        action_penalty_lambda=float(action_penalty_lambda),
        ensemble_n=int(ensemble_n),
        eval_every=int(eval_every),
        target_mode=str(target_mode),
        target_index=target_index,
        target_file=target_file,
        ava_id=ava_id,
        target_quantile=float(target_quantile),
        distance_mode=str(distance_mode),
        target_post_light_frames=int(target_post_light_frames),
        denoise_enabled=False,
    )
