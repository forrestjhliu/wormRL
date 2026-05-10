"""Closed-loop replay: train on early time split of ZMQ messages, predict on the rest;
or load trained checkpoints and replay frame-by-frame.
"""

import csv
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

# ---- sac-package imports (relative first, absolute fallback) ----
try:
    from . import h5_to_zmq
    from .config import (
        DEFAULT_TRAIN_CONFIG,
        SIGNAL_SOURCE_CHOICES,
        TrainConfig,
    )
    from .data_utils import (
        OnlineFeatureProjector,
        load_offline_neuron_ids,
        project_states_with_pca,
    )
    from .plot_html import (
        _decision_frequency_stats,
        _project_frame_pcs,
        save_pc_policy_distribution_html,
        save_validation_prediction_html,
    )
    from .sac_agent import DiscreteSACAgent
    from .train_sac import resolve_device, train_sac_from_arrays
except ImportError:
    import h5_to_zmq
    from config import (
        DEFAULT_TRAIN_CONFIG,
        SIGNAL_SOURCE_CHOICES,
        TrainConfig,
    )
    from data_utils import (
        OnlineFeatureProjector,
        load_offline_neuron_ids,
        project_states_with_pca,
    )
    from sac.plot_html import (
        _decision_frequency_stats,
        _project_frame_pcs,
        save_pc_policy_distribution_html,
        save_validation_prediction_html,
    )
    from sac_agent import DiscreteSACAgent
    from train_sac import resolve_device, train_sac_from_arrays

# ---- utils imports (independent try/except with sys.path fallback) ----
try:
    from utils.filter import batch_denoise_median_sg
    from utils.path_utils import ensure_parent, resolve_input_path, resolve_output_path
except ImportError:
    import sys as _sys
    _project_root = str(Path(__file__).resolve().parents[1])
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)
    from utils.filter import batch_denoise_median_sg
    from utils.path_utils import ensure_parent, resolve_input_path, resolve_output_path


# ============================================================
# Helper functions
# ============================================================

def load_pickled_messages(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"input pickle not found: {path}")

    messages: List[dict] = []
    with path.open("rb") as reader:
        while True:
            try:
                obj = pickle.load(reader)
            except EOFError:
                break
            if isinstance(obj, dict):
                messages.append(obj)
    if not messages:
        raise RuntimeError(f"no valid dict messages in pickle: {path}")
    return messages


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
    state_dim = int(pca_dim * stack_frames)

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
            state_dim=state_dim, act_dim=2, hidden=hidden,
            target_entropy=target_entropy, device=device,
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
        "pca_dim": pca_dim, "stack_frames": stack_frames, "state_dim": state_dim,
        "hidden": hidden, "target_entropy": target_entropy,
        "num_agents": resolved_num_agents,
        "checkpoint_subdir": str(checkpoint_subdir),
        "signal_source": str(cfg.get("signal_source", DEFAULT_TRAIN_CONFIG.signal_source)),
        "loaded_checkpoints": loaded_ckpts,
    }
    return agents, meta


def ensemble_action(
    agents: Sequence[DiscreteSACAgent], state: np.ndarray, threshold: float,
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


def generate_messages_from_h5(
    h5_path: Path,
    signal_source: str,
    signal_field: str,
    output_channel_sources: Optional[str],
    fill_missing: str,
    limit_frames: int,
) -> Tuple[List[dict], Dict[str, Any]]:
    output_sources = output_channel_sources or "red,green,ratio"
    src0, src1, src2 = h5_to_zmq.parse_output_sources(output_sources)

    with h5py.File(h5_path, "r") as h5f:
        unique_ids, unique_times = h5_to_zmq.extract_ids_and_times(h5f, signal_source=signal_source)
        source_matrix: Dict[str, np.ndarray] = {}
        for source in (src0, src1, src2):
            source_matrix[source] = h5_to_zmq.load_channel_matrix(
                h5f=h5f, channel_name=source, signal_field=signal_field,
                unique_ids=unique_ids, unique_times=unique_times,
            )

    for source in list(source_matrix.keys()):
        source_matrix[source] = h5_to_zmq.apply_fill_policy(source_matrix[source], fill_missing)

    t = int(unique_times.shape[0])
    n = int(unique_ids.shape[0])
    output_channels = np.zeros((t, n, 3), dtype=np.float32)
    for channel_idx, source in enumerate((src0, src1, src2)):
        output_channels[:, :, channel_idx] = source_matrix[source]

    messages = h5_to_zmq.build_messages(
        unique_ids=unique_ids, unique_times=unique_times,
        output_channels=output_channels, limit_frames=int(limit_frames),
    )
    meta = {
        "signal_source": signal_source, "signal_field": signal_field,
        "output_channel_sources": [src0, src1, src2],
        "fill_missing": fill_missing,
        "source_timepoints": int(t), "generated_messages": int(len(messages)),
        "neurons": int(n),
    }
    return messages, meta


def load_light_labels_for_frame_times(
    h5_path: Path, frame_times: np.ndarray,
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


def messages_to_feature_matrix(
    messages: Sequence[dict], channel_index: int,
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
        "count": int(pred_bool.shape[0]), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": div_or_none(tp + tn, pred_bool.shape[0]),
        "precision": precision, "recall": recall, "f1": f1,
    }


def build_test_prediction_rows(
    ensemble: Any,
    states: np.ndarray,
    messages: Sequence[dict],
    light: np.ndarray,
    split_idx: int,
    threshold: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    test_indices = np.arange(int(split_idx), len(messages), dtype=np.int64)
    ready_mask = np.isfinite(states[test_indices]).all(axis=1)
    ready_indices = test_indices[ready_mask]

    p_action1 = np.zeros(test_indices.shape[0], dtype=np.float32)
    pred_action = np.zeros(test_indices.shape[0], dtype=np.int64)
    if ready_indices.shape[0] > 0:
        probs = ensemble.act_prob(states[ready_indices].astype(np.float32))
        ready_p = probs[:, 1].astype(np.float32)
        p_action1[ready_mask] = ready_p
        pred_action[ready_mask] = (ready_p >= float(threshold)).astype(np.int64)

    for local_idx, seq_idx in enumerate(test_indices.tolist()):
        message = messages[seq_idx]
        recorded = int(1 if float(light[seq_idx]) > 0.5 else 0)
        predicted = int(pred_action[local_idx])
        rows.append({
            "seq_idx": int(seq_idx),
            "volume_name": str(message.get("volume_name", "<unknown>")),
            "frame_index": int(extract_frame_index(message, fallback=seq_idx)),
            "frame_time": float(message.get("frame_time", np.nan)),
            "split": "test",
            "state_ready": int(1 if ready_mask[local_idx] else 0),
            "pred_light_on": predicted,
            "p_light_on": float(p_action1[local_idx]),
            "recorded_light_on": recorded,
            "correct": int(1 if predicted == recorded else 0) if ready_mask[local_idx] else "",
        })

    if ready_indices.shape[0] > 0:
        truth_ready = (light[ready_indices] > 0.5).astype(np.int64)
        pred_ready = pred_action[ready_mask]
        metrics = compute_binary_metrics(pred_ready, truth_ready)
        metrics.update({
            "test_frames": int(test_indices.shape[0]),
            "test_ready_frames": int(ready_indices.shape[0]),
            "pred_light_on_ratio": float(pred_ready.mean()) if pred_ready.size else 0.0,
            "recorded_light_on_ratio": float(truth_ready.mean()) if truth_ready.size else 0.0,
            "mean_p_light_on": float(p_action1[ready_mask].mean()) if ready_indices.shape[0] else 0.0,
        })
    else:
        metrics = {
            "test_frames": int(test_indices.shape[0]), "test_ready_frames": 0,
            "pred_light_on_ratio": 0.0, "recorded_light_on_ratio": 0.0, "mean_p_light_on": 0.0,
        }
    return rows, metrics

# ============================================================
# Main workflow: train-zmq-split
# ============================================================

def run_train_zmq_split(
    h5_path: Path,
    out_dir: Path,
    *,
    # ZMQ generation
    signal_source: str = DEFAULT_TRAIN_CONFIG.signal_source,
    signal_field: str = "all_raw_signals",
    output_channel_sources: Optional[str] = None,
    fill_missing: str = "nan",
    limit_frames: int = 0,
    # split
    split_ratio: float = 0.70,
    channel_index: int = 0,
    # output paths (None → auto-generate under out_dir)
    output_zmq_pkl: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    output_summary_json: Optional[Path] = None,
    output_validation_html: Optional[Path] = None,
    output_pc_policy_html: Optional[Path] = None,
    # denoising
    denoise_enabled: bool = DEFAULT_TRAIN_CONFIG.denoise_enabled,
    denoise_median_kernel: int = DEFAULT_TRAIN_CONFIG.denoise_median_kernel,
    denoise_savgol_window: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_window,
    denoise_savgol_polyorder: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_polyorder,
    # training (delegated to train_sac_from_arrays)
    device: str = DEFAULT_TRAIN_CONFIG.device,
    seed: int = DEFAULT_TRAIN_CONFIG.seed,
    pca_dim: int = DEFAULT_TRAIN_CONFIG.pca_dim,
    stack_frames: int = DEFAULT_TRAIN_CONFIG.stack_frames,
    updates: int = DEFAULT_TRAIN_CONFIG.updates,
    batch_size: int = DEFAULT_TRAIN_CONFIG.batch_size,
    warmup_samples: int = DEFAULT_TRAIN_CONFIG.warmup_samples,
    replay_size: int = DEFAULT_TRAIN_CONFIG.replay_size,
    ensemble_n: int = DEFAULT_TRAIN_CONFIG.ensemble_n,
    eval_every: int = DEFAULT_TRAIN_CONFIG.eval_every,
    hidden: int = DEFAULT_TRAIN_CONFIG.hidden,
    gamma: float = DEFAULT_TRAIN_CONFIG.gamma,
    tau: float = DEFAULT_TRAIN_CONFIG.tau,
    lr_actor: float = DEFAULT_TRAIN_CONFIG.lr_actor,
    lr_critic: float = DEFAULT_TRAIN_CONFIG.lr_critic,
    lr_alpha: float = DEFAULT_TRAIN_CONFIG.lr_alpha,
    target_entropy: float = DEFAULT_TRAIN_CONFIG.target_entropy,
    reward_on_action_only: bool = DEFAULT_TRAIN_CONFIG.reward_on_action_only,
    reward_clip: float = DEFAULT_TRAIN_CONFIG.reward_clip,
    action_penalty_lambda: float = DEFAULT_TRAIN_CONFIG.action_penalty_lambda,
    target_mode: str = DEFAULT_TRAIN_CONFIG.target_mode,
    target_index: Optional[int] = DEFAULT_TRAIN_CONFIG.target_index,
    target_file: Optional[str] = DEFAULT_TRAIN_CONFIG.target_file,
    target_post_light_frames: int = DEFAULT_TRAIN_CONFIG.target_post_light_frames,
    # prediction
    action_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Generate ZMQ messages from H5, train SAC ensemble on early split, predict on the rest.

    Pipeline:
      H5 → ZMQ messages → feature matrix [T,F] → denoise → split train/test
          → train SAC ensemble on train split (PCA + stacking + replay + vectorized training)
          → project all features with trained PCA → ensemble inference on test split
          → save predictions CSV + summary JSON

    Args:
        h5_path: Path to data_loader_saved.h5
        out_dir: Output directory for all artifacts

    --- ZMQ generation ---
        signal_source: H5 data_loader source table (default "green")
        signal_field: Column in the data_loader table
        output_channel_sources: "red,green,ratio" comma-separated 3-channel sources
        fill_missing: "nan" | "zero" | "ffill" — missing-value policy in ZMQ generation
        limit_frames: If > 0, cap ZMQ messages to first N frames

    --- Split ---
        split_ratio: Fraction of early frames for training (default 0.70)
        channel_index: Which fluorescence channel column to use for control (default 0)

    --- Output paths (auto-generated under out_dir if None) ---
        output_zmq_pkl: Path to save generated ZMQ pickle stream
        output_csv: Path for per-frame prediction CSV
        output_summary_json: Path for summary JSON
        output_validation_html: HTML summary of validation activity, model light decisions, and target_state
        output_pc_policy_html: HTML plot of PC-space policy tendency

    --- Denoising (applied to full feature matrix before split) ---
        denoise_enabled: If True, apply Median+Savitzky-Golay batch denoising
        denoise_median_kernel: Median filter kernel size along time axis
        denoise_savgol_window: Savitzky-Golay window length
        denoise_savgol_polyorder: Savitzky-Golay polynomial order

    --- Training (delegated to train_sac_from_arrays) ---
        device: "auto" | "cpu" | "cuda:0"
        seed: Random seed
        pca_dim: PCA components (default from config.py TrainConfig)
        stack_frames: Consecutive PCA frames stacked into one state (default from config.py TrainConfig)
        updates: Total SAC training steps (default from config.py TrainConfig)
        batch_size: SGD batch size
        warmup_samples: Minimum replay samples before training
        replay_size: Replay buffer capacity
        ensemble_n: Number of SAC agents in ensemble (default from config.py TrainConfig)
        eval_every: Steps between evaluation points
        hidden: MLP hidden layer size
        gamma: Discount factor
        tau: Target network soft-update rate
        lr_actor / lr_critic / lr_alpha: Learning rates
        target_entropy: Target entropy for automatic alpha tuning
        reward_on_action_only: If True, zero reward when no recorded light stimulus
        reward_clip: Reward normalization clip bound
        action_penalty_lambda: Penalty subtracted on recorded light-on frames before reward normalization
        target_mode: "post_light_mean" | "mean_last" | "from_index" | "from_file"
        target_index: Frame index for "from_index" mode
        target_file: .npy file for "from_file" mode
        target_post_light_frames: Number of frames after light-on frames to average for "post_light_mean"

    --- Prediction ---
        action_threshold: Ensemble mean p(action=1) threshold for binary decision (default 0.5)

    Returns a summary dict (also written to output_summary_json).
    """
    # ---- 参数校验与路径解析 ----
    device = resolve_device(device)
    if signal_source not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")
    if not (0.0 < float(split_ratio) < 1.0):
        raise ValueError(f"split_ratio must be between 0 and 1, got {split_ratio}")

    h5_path = resolve_input_path(h5_path, "h5")
    out_dir = resolve_output_path(out_dir)
    if output_zmq_pkl is None:
        output_zmq_pkl = out_dir / "virtual_zmq_messages.pkl"
    if output_csv is None:
        output_csv = out_dir / "test_light_predictions.csv"
    if output_summary_json is None:
        output_summary_json = out_dir / "summary.json"
    if output_validation_html is None:
        output_validation_html = out_dir / "validation_light_predictions.html"
    if output_pc_policy_html is None:
        output_pc_policy_html = out_dir / "pc_policy_distribution.html"
    output_zmq_pkl = resolve_output_path(output_zmq_pkl)
    output_csv = resolve_output_path(output_csv)
    output_summary_json = resolve_output_path(output_summary_json)
    output_validation_html = resolve_output_path(output_validation_html)
    output_pc_policy_html = resolve_output_path(output_pc_policy_html)

    # ---- 1. H5 → ZMQ 消息生成 ----
    print(f"[ZMQ] h5={h5_path}")
    messages, generation_meta = generate_messages_from_h5(
        h5_path=h5_path, signal_source=signal_source, signal_field=signal_field,
        output_channel_sources=output_channel_sources, fill_missing=fill_missing,
        limit_frames=int(limit_frames),
    )
    if len(messages) < 10:
        raise ValueError(f"Too few generated ZMQ messages: {len(messages)}")

    ensure_parent(output_zmq_pkl)
    h5_to_zmq.save_pickle_stream(messages, output_zmq_pkl)
    print(f"[ZMQ] generated={len(messages)}, saved={output_zmq_pkl}")

    # ---- 2. ZMQ 消息 → 特征矩阵 [T,F] + 光刺激标签 ----
    frame_times = np.asarray([float(m.get("frame_time", np.nan)) for m in messages], dtype=np.float32)
    light, light_intervals = load_light_labels_for_frame_times(h5_path, frame_times)
    features, neuron_ids, coverage = messages_to_feature_matrix(messages, channel_index=int(channel_index))

    # ---- 3. 全特征矩阵降噪 (Median + Savitzky-Golay) ----
    if denoise_enabled:
        print(f"[denoise] applying batch_denoise_median_sg on full features ({features.shape}) "
              f"median_kernel={denoise_median_kernel}, savgol_window={denoise_savgol_window}")
        features = batch_denoise_median_sg(
            features, median_kernel=denoise_median_kernel,
            savgol_window=denoise_savgol_window, savgol_polyorder=denoise_savgol_polyorder,
        )
        print(f"[denoise] done")

    # ---- 4. 时间序列切分: 前 split_ratio 训练, 剩余测试 ----
    total_frames = len(messages)
    split_idx = int(np.floor(total_frames * float(split_ratio)))
    min_train_end = int(stack_frames) + 5
    if split_idx < min_train_end or split_idx >= total_frames:
        raise ValueError(
            f"Invalid train split: split_idx={split_idx}, total_frames={total_frames}, "
            f"minimum_train_end={min_train_end}"
        )

    # ---- 5. SAC 集成训练 (PCA + 帧堆叠 + replay + 向量化训练) ----
    train_cfg = TrainConfig(
        h5_path=str(h5_path), signal_source=signal_source, out_dir=str(out_dir),
        device=device, seed=int(seed), pca_dim=int(pca_dim),
        stack_frames=int(stack_frames), gamma=float(gamma), tau=float(tau),
        batch_size=int(batch_size), updates=int(updates),
        warmup_samples=int(warmup_samples), replay_size=int(replay_size),
        lr_actor=float(lr_actor), lr_critic=float(lr_critic), lr_alpha=float(lr_alpha),
        hidden=int(hidden), target_entropy=float(target_entropy),
        reward_on_action_only=bool(reward_on_action_only), reward_clip=float(reward_clip),
        action_penalty_lambda=float(action_penalty_lambda),
        ensemble_n=int(ensemble_n), eval_every=int(eval_every),
        target_mode=str(target_mode), target_index=target_index, target_file=target_file,
        target_post_light_frames=int(target_post_light_frames),
        denoise_enabled=False,
    )
    train_result = train_sac_from_arrays(features[:split_idx], light[:split_idx], train_cfg)
    ensemble = train_result["ensemble"]
    pca = train_result["pca"]

    # ---- 6. 全量特征 PCA 投影 + 帧堆叠 → states [T, state_dim] ----
    states = project_states_with_pca(features, pca, stack_frames=int(stack_frames))
    pca_meta = {
        "pca_dim": int(getattr(pca, "n_components_", pca_dim)),
        "stack_frames": int(stack_frames),
        "state_dim": int(states.shape[1]),
        "pca_train_explained_variance_ratio": [
            float(x) for x in np.asarray(pca.explained_variance_ratio_).reshape(-1).tolist()
        ],
        "pca_train_cumulative_variance": float(np.sum(pca.explained_variance_ratio_)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "neuron_ids.npy", neuron_ids.astype(np.int64))

    # ---- 7. 测试集集成推理: ensemble 投票 → binary action ----
    rows, prediction_stats = build_test_prediction_rows(
        ensemble=ensemble, states=states, messages=messages, light=light,
        split_idx=split_idx, threshold=float(action_threshold),
    )
    validation_frequency = _decision_frequency_stats(rows, action_threshold=float(action_threshold))
    validation_html_path = save_validation_prediction_html(
        output_path=output_validation_html,
        features=features,
        neuron_ids=neuron_ids,
        rows=rows,
        target_state=train_result["target"],
        pca_dim=int(pca_meta["pca_dim"]),
        action_threshold=float(action_threshold),
    )
    frame_pc_scores = _project_frame_pcs(features, pca)
    pc_policy_html_path = save_pc_policy_distribution_html(
        output_path=output_pc_policy_html,
        pc_scores=frame_pc_scores,
        rows=rows,
        target_state=train_result["target"],
        pca_dim=int(pca_meta["pca_dim"]),
        action_threshold=float(action_threshold),
    )

    # ---- 8. 输出 CSV + JSON ----
    ensure_parent(output_csv)
    fieldnames = [
        "seq_idx", "volume_name", "frame_index", "frame_time", "split",
        "state_ready", "pred_light_on", "p_light_on", "recorded_light_on", "correct",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as writer:
        csv_writer = csv.DictWriter(writer, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    summary = {
        "mode": "train-zmq-split", "h5_path": str(h5_path),
        "output_zmq_pkl": str(output_zmq_pkl), "out_dir": str(out_dir),
        "output_csv": str(output_csv),
        "output_validation_html": str(validation_html_path),
        "output_pc_policy_html": str(pc_policy_html_path),
        "total_frames": int(total_frames), "train_frames": int(split_idx),
        "test_frames": int(total_frames - split_idx),
        "split_ratio": float(split_ratio),
        "split_frame_time": float(frame_times[split_idx]) if split_idx < frame_times.shape[0] else None,
        "signal_source": signal_source, "channel_index": int(channel_index),
        "light_interval_count": int(light_intervals.shape[0]),
        "train_recorded_light_on_ratio": float((light[:split_idx] > 0.5).mean()) if split_idx > 0 else 0.0,
        "test_recorded_light_on_ratio": float((light[split_idx:] > 0.5).mean()) if split_idx < len(light) else 0.0,
        "mean_message_coverage": float(np.mean(coverage)) if coverage.size else 0.0,
        "median_message_coverage": float(np.median(coverage)) if coverage.size else 0.0,
        "generation": generation_meta, "pca": pca_meta,
        "replay": train_result["dataset_stats"],
        "pseudo_reference": train_result["pseudo_reference"],
        "train": train_result["ensemble_summary"],
        "agent_summaries": train_result["agent_summaries"],
        "prediction": prediction_stats,
        "validation_frequency": validation_frequency,
        "action_threshold": float(action_threshold), "device": device,
        "note": (
            "ZMQ messages are generated via sac.h5_to_zmq. Training is delegated to "
            "sac.train_sac.train_sac_from_arrays on the first split_ratio messages; "
            "the final segment is used for light on/off decisions."
        ),
    }

    ensure_parent(output_summary_json)
    with output_summary_json.open("w", encoding="utf-8") as writer:
        json.dump(summary, writer, ensure_ascii=False, indent=2)

    print(
        f"[DONE] train={split_idx}, test={total_frames - split_idx}, "
        f"test_pred_light_ratio={prediction_stats.get('pred_light_on_ratio', 0.0):.4f}, "
        f"test_recorded_light_ratio={prediction_stats.get('recorded_light_on_ratio', 0.0):.4f}"
    )
    if prediction_stats.get("accuracy") is not None:
        print(f"[DONE] test_accuracy={prediction_stats['accuracy']:.4f}")
    print(
        f"[DONE] validation_pred_light_frequency="
        f"{validation_frequency['pred_light_frame_ratio']:.4f} "
        f"({validation_frequency['pred_light_frames']}/{validation_frequency['frames']} frames), "
        f"duration_ratio={validation_frequency['pred_light_duration_ratio']:.4f}"
    )
    print(f"[DONE] predictions={output_csv}")
    print(f"[DONE] validation_html={validation_html_path}")
    print(f"[DONE] pc_policy_html={pc_policy_html_path}")
    print(f"[DONE] summary={output_summary_json}")
    return summary


# ============================================================
# Main workflow: checkpoint-replay
# ============================================================

def run_checkpoint_replay(
    input_pkl: Path,
    run_dir: Path,
    train_h5_path: Path,
    *,
    output_csv: Optional[Path] = None,
    output_summary_json: Optional[Path] = None,
    signal_source: Optional[str] = None,
    channel_index: int = 0,
    action_threshold: float = 0.5,
    num_agents: Optional[int] = None,
    checkpoint_subdir: str = "checkpoints",
    fill_policy: str = "carry",
    device: str = DEFAULT_TRAIN_CONFIG.device,
    denoise_enabled: bool = DEFAULT_TRAIN_CONFIG.denoise_enabled,
    denoise_median_kernel: int = DEFAULT_TRAIN_CONFIG.denoise_median_kernel,
    denoise_savgol_window: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_window,
    denoise_savgol_polyorder: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_polyorder,
) -> Dict[str, Any]:
    """Load trained SAC ensemble and replay ZMQ messages frame-by-frame.

    Pipeline:
      Checkpoints + PCA artifacts + ZMQ pickle
          → OnlineFeatureProjector (neuron-ID alignment → denoise → PCA → frame-stack)
          → per-frame ensemble inference → binary actions
          → save predictions CSV + summary JSON

    Args:
        input_pkl: Path to pickled ZMQ message stream
        run_dir: Directory containing config.json, pca_*.npy, and checkpoint directory
        train_h5_path: H5 used to derive offline neuron-ID order

    --- Output paths (auto-generated if None) ---
        output_csv: Path for per-frame prediction CSV
        output_summary_json: Path for summary JSON

    --- Replay settings ---
        signal_source: H5 data_loader source table (None → read from run_dir/config.json)
        channel_index: Which fluorescence channel column to use (default 0)
        action_threshold: Ensemble mean p(action=1) threshold (default 0.5)
        num_agents: How many ensemble agents to load (None → from config)
        fill_policy: "carry" | "mean" | "zero" — how to fill missing offline neurons

        checkpoint_subdir: run_dir subdirectory containing agent_XX.pt files.
            Use "checkpoints_best_hard_lift" to replay the primary best policy.

    --- Hardware ---
        device: "auto" | "cpu" | "cuda:0"

    --- Online denoising (rolling-buffer Median+SG per frame) ---
        denoise_enabled: If True, apply rolling-buffer batch denoising per frame
        denoise_median_kernel: Median filter kernel size
        denoise_savgol_window: Savitzky-Golay window length
        denoise_savgol_polyorder: Savitzky-Golay polynomial order

    Returns a summary dict (also written to output_summary_json).
    """
    # ---- 参数校验与路径解析 ----
    device = resolve_device(device)
    input_pkl = resolve_input_path(input_pkl, "input pickle")
    run_dir = resolve_input_path(run_dir, "run dir")
    train_h5_path = resolve_input_path(train_h5_path, "train h5")

    if output_csv is None:
        output_csv = resolve_output_path(Path(f"outputs/{input_pkl.stem}_replay_predictions.csv"))
    if output_summary_json is None:
        output_summary_json = resolve_output_path(Path(f"outputs/{input_pkl.stem}_replay_summary.json"))
    output_csv = resolve_output_path(output_csv)
    output_summary_json = resolve_output_path(output_summary_json)

    # ---- 1. 加载训练好的 ensemble checkpoints ----
    agents, agent_meta = load_ensemble_agents(
        run_dir,
        num_agents,
        device,
        checkpoint_subdir=checkpoint_subdir,
    )
    signal_source = signal_source or agent_meta.get("signal_source", DEFAULT_TRAIN_CONFIG.signal_source)
    if signal_source not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")

    # ---- 2. 加载 ZMQ 消息 + 离线 PCA 参数 + 离线 neuron ID 顺序 ----
    messages = load_pickled_messages(input_pkl)
    offline_ids = load_offline_neuron_ids(str(train_h5_path), signal_source=signal_source)
    pca_components = np.load(run_dir / "pca_components.npy").astype(np.float32)
    pca_mean = np.load(run_dir / "pca_mean.npy").astype(np.float32).reshape(-1)

    # ---- 3. 构建在线特征投影器 (neuron-ID 对齐 + 降噪 + PCA + 帧堆叠) ----
    projector = OnlineFeatureProjector(
        offline_neuron_ids=offline_ids, pca_components=pca_components,
        pca_mean=pca_mean, stack_frames=int(agent_meta["stack_frames"]),
        channel_index=channel_index, fill_policy=fill_policy,
        denoise_enabled=denoise_enabled, denoise_median_kernel=denoise_median_kernel,
        denoise_savgol_window=denoise_savgol_window,
        denoise_savgol_polyorder=denoise_savgol_polyorder,
    )

    # ---- 4. 逐帧在线推理 ----
    rows: List[Dict[str, Any]] = []
    action_sum = 0
    ready_count = 0
    coverage_values: List[float] = []

    for i, message in enumerate(messages):
        volume_name = str(message.get("volume_name", "<unknown>"))
        frame_index = extract_frame_index(message, fallback=i)

        # 4a. 在线帧 → 对齐投影 → state (首几帧 state=None, 帧堆叠不足)
        state, map_stats = projector.frame_to_state(message)

        # 4b. ensemble 投票 → binary action
        if state is None:
            action, p_action1, state_ready = 0, 0.0, False
        else:
            action, p_action1 = ensemble_action(agents, state, threshold=float(action_threshold))
            state_ready = True
            ready_count += 1

        action_sum += action
        coverage_values.append(float(map_stats["coverage_ratio"]))

        rows.append({
            "seq_idx": int(i), "volume_name": volume_name,
            "frame_index": int(frame_index),
            "state_ready": int(1 if state_ready else 0),
            "action": int(action), "p_action1": float(p_action1),
            "matched_offline_neurons": int(map_stats["matched_offline_neurons"]),
            "offline_neuron_count": int(map_stats["offline_neuron_count"]),
            "online_neuron_count": int(map_stats["online_neuron_count"]),
            "coverage_ratio": float(map_stats["coverage_ratio"]),
        })

    # ---- 5. 输出 CSV + JSON ----
    ensure_parent(output_csv)
    with output_csv.open("w", encoding="utf-8", newline="") as writer:
        fieldnames = [
            "seq_idx", "volume_name", "frame_index", "state_ready",
            "action", "p_action1", "matched_offline_neurons",
            "offline_neuron_count", "online_neuron_count", "coverage_ratio",
        ]
        csv_writer = csv.DictWriter(writer, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    ensure_parent(output_summary_json)
    summary = {
        "input_pkl": str(input_pkl), "run_dir": str(run_dir),
        "train_h5_path": str(train_h5_path),
        "output_csv": str(output_csv),
        "num_frames": int(len(rows)), "num_state_ready": int(ready_count),
        "num_action1": int(action_sum),
        "action1_ratio_over_all_frames": float(action_sum / max(1, len(rows))),
        "action1_ratio_over_ready_frames": float(action_sum / max(1, ready_count)),
        "mean_coverage_ratio": float(np.mean(coverage_values) if coverage_values else 0.0),
        "median_coverage_ratio": float(np.median(coverage_values) if coverage_values else 0.0),
        "device": device, "signal_source": signal_source,
        "channel_index": int(channel_index), "action_threshold": float(action_threshold),
        "fill_policy": str(fill_policy), "agent_meta": agent_meta,
        "neuron_id_alignment_note": (
            "Online messages are aligned to offline feature order by neuron ID mapping, "
            "not by row index. Missing offline ids are filled per fill_policy."
        ),
    }
    with output_summary_json.open("w", encoding="utf-8") as writer:
        json.dump(summary, writer, ensure_ascii=False, indent=2)

    print(f"[DONE] frames={len(rows)}, ready={ready_count}, action1={action_sum}")
    print(f"[DONE] csv={output_csv}")
    print(f"[DONE] summary={output_summary_json}")
    return summary


# ============================================================
# Minimal test entry point (no argparse)
# ============================================================

if __name__ == "__main__":
    summary = run_train_zmq_split(
        h5_path=Path("data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5"),
        out_dir=Path("outputs/mainline_replay_test"),
        limit_frames=0,
    )
    print(f"Done. Summary keys: {list(summary.keys())}")
