import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

try:
    from .config import TrainConfig, add_train_args, set_seed, train_config_from_args
    from .data_utils import (
        build_offline_replay,
        build_states,
        compute_neuron_zscore,
        compute_reward_signal,
        load_h5,
        load_offline_neuron_ids,
        resolve_neuron_column,
        select_target,
    )
    from .sac_agent import FastReplay, VectorizedSACEnsemble
except ImportError:
    from config import TrainConfig, add_train_args, set_seed, train_config_from_args
    from data_utils import (
        build_offline_replay,
        build_states,
        compute_neuron_zscore,
        compute_reward_signal,
        load_h5,
        load_offline_neuron_ids,
        resolve_neuron_column,
        select_target,
    )
    from sac_agent import FastReplay, VectorizedSACEnsemble

try:
    from utils.filter import batch_denoise_median_sg
    from utils.best_checkpoints import (
        BestCheckpointSpec,
        BestCheckpointTracker,
        build_best_checkpoint_index,
        json_safe,
        write_json,
    )
except ImportError:
    # 直接运行时，将项目根目录加入 sys.path
    _project_root = str(Path(__file__).resolve().parents[1])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from utils.filter import batch_denoise_median_sg
    from utils.best_checkpoints import (
        BestCheckpointSpec,
        BestCheckpointTracker,
        build_best_checkpoint_index,
        json_safe,
        write_json,
    )


def print_cuda_debug_info() -> None:
    torch_cuda = str(torch.version.cuda) if torch.version.cuda is not None else "None"
    cuda_ok = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_ok else 0
    print(
        "[device-debug] "
        f"torch={torch.__version__}, torch_cuda={torch_cuda}, "
        f"cuda_available={cuda_ok}, device_count={device_count}"
    )
    if cuda_ok:
        for i in range(device_count):
            try:
                print(f"[device-debug] cuda:{i} -> {torch.cuda.get_device_name(i)}")
            except Exception as ex:
                print(f"[device-debug] cuda:{i} name query failed: {ex}")


def resolve_device(device_arg: str) -> str:
    """Resolve training device with safe fallback."""
    d = device_arg.lower()
    if d == "cpu":
        return "cpu"
    if d == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if d.startswith("cuda"):
        if torch.cuda.is_available():
            return device_arg
        print(f"[device] CUDA not available, fallback to CPU (requested={device_arg})")
        return "cpu"
    print(f"[device] Unknown device '{device_arg}', fallback to CPU")
    return "cpu"


def compute_convergence_metrics(
    eval_history,
    window: int,
    target_entropy: float,
    rel_improve_tol: float,
    critic_cv_tol: float,
    entropy_tol: float,
):
    window = max(int(window), 1)
    entropy_scale = max(abs(float(target_entropy)), 1e-6)

    critic_vals = np.asarray([x["critic_loss"] for x in eval_history], dtype=np.float32)
    entropy_gap_vals = np.asarray([x["entropy_gap"] for x in eval_history], dtype=np.float32)

    critic_rel_improve = float("nan")
    critic_cv = float("nan")
    entropy_gap_ma = float("nan")
    converged_now = False

    if len(eval_history) >= window:
        recent_critic = critic_vals[-window:]
        recent_entropy_gap = entropy_gap_vals[-window:]
        critic_mean = float(recent_critic.mean())
        critic_cv = float(recent_critic.std() / (abs(critic_mean) + 1e-8))
        entropy_gap_ma = float(recent_entropy_gap.mean())

        if len(eval_history) >= 2 * window:
            prev_critic_mean = float(critic_vals[-2 * window : -window].mean())
            critic_rel_improve = max(prev_critic_mean - critic_mean, 0.0) / (abs(prev_critic_mean) + 1e-8)
            converged_now = (
                critic_rel_improve < rel_improve_tol and critic_cv < critic_cv_tol and entropy_gap_ma < entropy_tol
            )

    convergence_score = float("nan")
    if not np.isnan(critic_rel_improve) and not np.isnan(critic_cv) and not np.isnan(entropy_gap_ma):
        convergence_score = critic_rel_improve + critic_cv + (entropy_gap_ma / entropy_scale)

    return {
        "critic_rel_improve": float(critic_rel_improve),
        "critic_cv": float(critic_cv),
        "entropy_gap_ma": float(entropy_gap_ma),
        "convergence_score": float(convergence_score),
        "converged_now": bool(converged_now),
    }


TRAIN_EVAL_METRIC_KEYS = (
    "q1_loss",
    "q2_loss",
    "actor_loss",
    "alpha",
    "entropy",
    "critic_loss",
    "entropy_gap",
    "mean_prob_action1",
    "pseudo_reward_soft_raw",
    "pseudo_reward_hard_raw",
    "pseudo_reward_soft_lift",
    "pseudo_reward_hard_lift",
    "pseudo_reward_hard_raw_sum",
    "pseudo_reward_hard_lift_sum",
    "pseudo_reward_action1_ratio",
    "pseudo_reward_action1_count",
    "pseudo_reward_conditional_raw_mean",
    "pseudo_reward_conditional_lift_mean",
    "pseudo_reward_positive_pick_ratio",
    "pseudo_reward_raw_mean",
    "pseudo_reward_raw_std",
    "pseudo_reward_threshold",
    "critic_rel_improve",
    "critic_cv",
    "entropy_gap_ma",
    "convergence_score",
)

TRAIN_EVAL_RANGE_KEYS = (
    "mean_prob_action1",
    "pseudo_reward_hard_lift",
    "pseudo_reward_soft_lift",
    "pseudo_reward_action1_ratio",
    "pseudo_reward_positive_pick_ratio",
    "convergence_score",
    "critic_loss",
    "critic_cv",
)


def _finite_metric_values(records, key: str) -> np.ndarray:
    values = []
    for record in records:
        value = record.get(key)
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value_f):
            values.append(value_f)
    return np.asarray(values, dtype=np.float32)


def summarize_train_eval_step(
    records,
    *,
    step: int,
    ensemble_n: int,
    active_agents_before: int,
    active_agents_after: int,
    early_stopped_total: int,
) -> dict:
    """Build the compact train_log.jsonl row for one evaluation step."""
    summary = {
        "record_type": "train_summary",
        "schema_version": 1,
        "step": int(step),
        "ensemble_n": int(ensemble_n),
        "eval_agents": int(len(records)),
        "active_agents_before": int(active_agents_before),
        "active_agents_after": int(active_agents_after),
        "early_stopped_total": int(early_stopped_total),
        "converged_now_count": int(sum(1 for item in records if bool(item.get("converged_now")))),
        "converged_streak_max": int(max([int(item.get("converged_streak", 0)) for item in records] or [0])),
    }
    for key in TRAIN_EVAL_METRIC_KEYS:
        values = _finite_metric_values(records, key)
        summary[key] = float(values.mean()) if values.size else float("nan")
    for key in TRAIN_EVAL_RANGE_KEYS:
        values = _finite_metric_values(records, key)
        if values.size:
            summary[f"{key}_min"] = float(values.min())
            summary[f"{key}_max"] = float(values.max())
        else:
            summary[f"{key}_min"] = float("nan")
            summary[f"{key}_max"] = float("nan")
    return summary


def append_jsonl(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_pseudo_reward_eval(
    states_t: np.ndarray,
    target: np.ndarray,
    *,
    distance_mode: str = "euclidean",
    distance_state_index: int | None = None,
):
    """Build a replay-aligned offline evaluation window for policy pseudo reward.

    奖励计算统一使用 data_utils.compute_reward_signal()。
    修改 reward 逻辑（如 horizon、normalize 策略）只需改那一个地方。
    """
    states = np.asarray(states_t, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32).reshape(-1)

    raw, stats = compute_reward_signal(
        states,
        target=target,
        action_mask=None,
        normalize=False,  # 不归一化，保留原始 reward 用于伪奖励评估
        clip=0.0,
        distance_mode=distance_mode,
        distance_state_index=distance_state_index,
    )

    start = int(stats["start_index"])
    end = int(stats["end_index_exclusive"])
    horizon = int(stats["horizon"])

    # 过滤掉 NaN 奖励对应的无效状态对（保持原有行为）
    valid_pairs = ~np.isnan(raw)
    eval_states = states[start:end][valid_pairs].astype(np.float32)
    future_states = states[start + horizon : end + horizon][valid_pairs].astype(np.float32)
    indices = np.arange(start, end, dtype=np.int64)[valid_pairs]
    raw_valid = raw[valid_pairs]

    raw_mean = float(np.nanmean(raw_valid))
    centered = (raw_valid - raw_mean).astype(np.float32)

    return {
        "states": eval_states,
        "indices": indices,
        "raw": raw_valid,
        "centered": centered,
        "start_index": int(start),
        "end_index_exclusive": int(end),
        "eval_steps": int(eval_states.shape[0]),
        "raw_mean": raw_mean,
        "raw_std": float(np.nanstd(raw_valid)),
        "raw_positive_ratio": float((raw_valid > 0).mean()),
        "raw_sum": float(np.nansum(raw_valid)),
    }


def compute_pseudo_reward_metrics(
    prob_action1: np.ndarray,
    raw_reward: np.ndarray,
    centered_reward: np.ndarray,
    threshold: float = 0.5,
    prefix: str = "pseudo_reward",
):
    """Score a policy by weighting replay-style reward with its action-1 choices."""
    p1 = np.asarray(prob_action1, dtype=np.float32).reshape(-1)
    raw = np.asarray(raw_reward, dtype=np.float32).reshape(-1)
    centered = np.asarray(centered_reward, dtype=np.float32).reshape(-1)
    if not (p1.shape[0] == raw.shape[0] == centered.shape[0]):
        raise ValueError(
            f"Pseudo reward shape mismatch: p1={p1.shape}, raw={raw.shape}, centered={centered.shape}"
        )

    hard = (p1 > float(threshold)).astype(np.float32)
    picked = hard > 0.5
    action_count = int(picked.sum())
    if action_count:
        conditional_raw = float(raw[picked].mean())
        conditional_lift = float(centered[picked].mean())
        positive_pick_ratio = float((raw[picked] > 0).mean())
    else:
        conditional_raw = float("nan")
        conditional_lift = float("nan")
        positive_pick_ratio = float("nan")

    return {
        f"{prefix}_soft_raw": float(np.mean(raw * p1)),
        f"{prefix}_hard_raw": float(np.mean(raw * hard)),
        f"{prefix}_soft_lift": float(np.mean(centered * p1)),
        f"{prefix}_hard_lift": float(np.mean(centered * hard)),
        f"{prefix}_hard_raw_sum": float(np.sum(raw * hard)),
        f"{prefix}_hard_lift_sum": float(np.sum(centered * hard)),
        f"{prefix}_action1_ratio": float(hard.mean()),
        f"{prefix}_action1_count": action_count,
        f"{prefix}_conditional_raw_mean": conditional_raw,
        f"{prefix}_conditional_lift_mean": conditional_lift,
        f"{prefix}_positive_pick_ratio": positive_pick_ratio,
        f"{prefix}_raw_mean": float(raw.mean()),
        f"{prefix}_raw_std": float(raw.std()),
        f"{prefix}_threshold": float(threshold),
    }


def update_best_pseudo_reward_summary(summary_item, eval_history) -> None:
    for key in (
        "pseudo_reward_soft_lift",
        "pseudo_reward_hard_lift",
        "pseudo_reward_soft_raw",
        "pseudo_reward_hard_raw",
    ):
        valid = [x for x in eval_history if np.isfinite(float(x.get(key, float("nan"))))]
        if not valid:
            continue
        best = max(valid, key=lambda x: float(x[key]))
        summary_item[f"best_{key}"] = float(best[key])
        summary_item[f"best_{key}_step"] = int(best["step"])


BEST_CHECKPOINT_SPECS = (
    BestCheckpointSpec(
        tag="best_hard_lift",
        metric="pseudo_reward_hard_lift",
        direction="max",
        checkpoint_dir="checkpoints_best_hard_lift",
        description=(
            "Primary offline-SAC policy checkpoint: highest hard-threshold "
            "pseudo reward lift on the fixed offline evaluation set."
        ),
    ),
    BestCheckpointSpec(
        tag="best_soft_lift",
        metric="pseudo_reward_soft_lift",
        direction="max",
        checkpoint_dir="checkpoints_best_soft_lift",
        description=(
            "Smooth offline-SAC policy checkpoint: highest probability-weighted "
            "pseudo reward lift on the fixed offline evaluation set."
        ),
    ),
    BestCheckpointSpec(
        tag="best_convergence",
        metric="convergence_score",
        direction="min",
        checkpoint_dir="checkpoints_best_convergence",
        description=(
            "Training-stability checkpoint: lowest convergence score "
            "(critic relative improvement + critic CV + entropy gap scale)."
        ),
    ),
)


def _checkpoint_path_for_agent(out_dir: str, spec: BestCheckpointSpec, agent_idx: int) -> str:
    return os.path.join(out_dir, str(spec.checkpoint_dir), f"agent_{agent_idx:02d}.pt")


def _write_best_checkpoint_index(out_dir: str, best_records) -> None:
    write_json(
        os.path.join(out_dir, "best_checkpoints.json"),
        build_best_checkpoint_index(
            BEST_CHECKPOINT_SPECS,
            best_records,
            records_key="agents",
        ),
    )


def _save_best_agent_checkpoints(
    ensemble: VectorizedSACEnsemble,
    agent_idx: int,
    rec: dict,
    out_dir: str,
    tracker: BestCheckpointTracker,
) -> list:
    spec_by_tag = {spec.tag: spec for spec in BEST_CHECKPOINT_SPECS}
    updates = tracker.update(
        rec,
        step=int(rec["step"]),
        path_for=lambda spec: _checkpoint_path_for_agent(out_dir, spec, agent_idx),
        eval_metrics=rec,
        extra_record={"agent": int(agent_idx)},
    )
    saved = []
    for record in updates:
        spec = spec_by_tag[record["tag"]]
        checkpoint_path = record["path"]
        ensemble.save_agent(agent_idx, checkpoint_path)
        meta = {
            "agent": int(agent_idx),
            "step": int(rec["step"]),
            "checkpoint_kind": spec.tag,
            "selection": record,
            "eval_metrics": rec,
        }
        write_json(os.path.splitext(checkpoint_path)[0] + ".json", meta)
        saved.append(checkpoint_path)
    return saved


def save_agent_convergence_plot(
    out_dir: str,
    agent_idx: int,
    eval_history,
    target_entropy: float,
    score_threshold: float,
    stop_step: int,
    early_stopped: bool,
):
    if len(eval_history) == 0:
        return None

    try:
        import matplotlib.pyplot as plt
    except Exception as ex:
        print(f"[plot] Skip agent {agent_idx}: matplotlib unavailable ({ex})")
        return None

    steps = np.asarray([x["step"] for x in eval_history], dtype=np.int32)
    q1 = np.asarray([x["q1_loss"] for x in eval_history], dtype=np.float32)
    q2 = np.asarray([x["q2_loss"] for x in eval_history], dtype=np.float32)
    actor_abs = np.asarray([abs(x["actor_loss"]) for x in eval_history], dtype=np.float32)
    entropy = np.asarray([x["entropy"] for x in eval_history], dtype=np.float32)
    score = np.asarray([x["convergence_score"] for x in eval_history], dtype=np.float32)
    converged = np.asarray([1.0 if x["converged_now"] else 0.0 for x in eval_history], dtype=np.float32)
    pseudo_soft_lift = np.asarray([x.get("pseudo_reward_soft_lift", np.nan) for x in eval_history], dtype=np.float32)
    pseudo_hard_lift = np.asarray([x.get("pseudo_reward_hard_lift", np.nan) for x in eval_history], dtype=np.float32)

    fig, axes = plt.subplots(4, 1, figsize=(10, 13), sharex=True)
    ax0, ax1, ax2, ax3 = axes

    ax0.plot(steps, q1, label="q1_loss", color="#1f77b4", linewidth=1.8)
    ax0.plot(steps, q2, label="q2_loss", color="#ff7f0e", linewidth=1.8)
    ax0.plot(steps, actor_abs, label="|actor_loss|", color="#2ca02c", linewidth=1.8)
    ax0.set_ylabel("Loss")
    ax0.grid(alpha=0.3, linestyle="--")
    ax0.legend(loc="best")

    ax1.plot(steps, entropy, label="entropy", color="#9467bd", linewidth=1.8)
    ax1.axhline(float(target_entropy), color="#8c564b", linestyle="--", linewidth=1.5, label="target_entropy")
    ax1.set_ylabel("Entropy")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="best")

    ax2.plot(steps, score, label="convergence_score", color="#d62728", linewidth=2.0)
    ax2.axhline(float(score_threshold), color="#17becf", linestyle="--", linewidth=1.5, label="score_threshold")
    ax2.scatter(steps, np.where(converged > 0.5, score, np.nan), color="#111111", s=24, label="converged_eval")
    ax2.set_ylabel("Score (lower is better)")
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(loc="best")

    ax3.plot(steps, pseudo_soft_lift, label="pseudo_reward_soft_lift", color="#2ca02c", linewidth=1.8)
    ax3.plot(steps, pseudo_hard_lift, label="pseudo_reward_hard_lift", color="#ff7f0e", linewidth=1.5)
    ax3.axhline(0.0, color="#777777", linestyle="--", linewidth=1.0)
    ax3.set_xlabel("Training Step")
    ax3.set_ylabel("Pseudo Reward")
    ax3.grid(alpha=0.3, linestyle="--")
    ax3.legend(loc="best")

    for ax in axes:
        ax.axvline(stop_step, color="#444444", linestyle=":", linewidth=1.2)

    mode = "early_stop" if early_stopped else "full_run"
    fig.suptitle(f"Agent {agent_idx:02d} Convergence ({mode}, stop_step={stop_step})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    plot_dir = os.path.join(out_dir, "convergence_plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, f"agent_{agent_idx:02d}_convergence.png")
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    return plot_path


def train_sac_from_arrays(
    ratio: np.ndarray,
    e: np.ndarray,
    cfg: TrainConfig,
    *,
    neuron_ids: np.ndarray | None = None,
    write_config: bool = True,
):
    """Train the existing offline SAC pipeline from in-memory activity/action arrays."""
    if cfg.target_mode == "post_light_mean":
        raise ValueError(
            "target_mode=post_light_mean has been removed from core SAC training. "
            "Use target_mode=ava for new runs, or scripts/legacy_* for historical analyses."
        )
    if cfg.target_mode == "ava":
        cfg.distance_mode = "target_neuron"
        if cfg.ava_id is None:
            raise ValueError("target_mode=ava requires --ava_id")
    elif cfg.distance_mode == "target_neuron":
        cfg.distance_mode = "euclidean"
    os.makedirs(cfg.out_dir, exist_ok=True)
    if write_config:
        with open(os.path.join(cfg.out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    set_seed(cfg.seed)

    # ---- 可选：对每个神经元的信号做 Median+SG 去噪 ----
    if cfg.denoise_enabled:
        print(f"[denoise] applying batch_denoise_median_sg (median_kernel={cfg.denoise_median_kernel}, "
              f"savgol_window={cfg.denoise_savgol_window}, polyorder={cfg.denoise_savgol_polyorder})")
        ratio = batch_denoise_median_sg(
            ratio,
            median_kernel=cfg.denoise_median_kernel,
            savgol_window=cfg.denoise_savgol_window,
            savgol_polyorder=cfg.denoise_savgol_polyorder,
        )
        print(f"[denoise] done, ratio shape={ratio.shape}")

    target_neuron_z = None
    target_neuron_stats = None
    distance_state_index = None
    frame_dim = int(cfg.pca_dim)
    if cfg.ava_id is not None:
        if neuron_ids is None:
            neuron_ids = load_offline_neuron_ids(cfg.h5_path, signal_source=cfg.signal_source)
        target_neuron_col = resolve_neuron_column(neuron_ids, int(cfg.ava_id))
        target_neuron_z, target_neuron_stats = compute_neuron_zscore(ratio, target_neuron_col)
        frame_dim = int(cfg.pca_dim) + 1
        distance_state_index = int((int(cfg.stack_frames) - 1) * frame_dim)

    states, pca = build_states(
        ratio,
        pca_dim=cfg.pca_dim,
        stack_frames=cfg.stack_frames,
        extra_frame_feature=target_neuron_z,
    )
    target = select_target(
        states,
        cfg.target_mode,
        cfg.target_index,
        cfg.target_file,
        e_t=e,
        post_light_frames=cfg.target_post_light_frames,
        target_neuron_z=target_neuron_z,
        target_quantile=cfg.target_quantile,
    )

    np.save(os.path.join(cfg.out_dir, "target_state.npy"), target.astype(np.float32))
    np.save(os.path.join(cfg.out_dir, "pca_components.npy"), pca.components_.astype(np.float32))
    np.save(os.path.join(cfg.out_dir, "pca_mean.npy"), pca.mean_.astype(np.float32))
    np.save(
        os.path.join(cfg.out_dir, "pca_score_scale.npy"),
        np.asarray(getattr(pca, "score_scale_", np.ones((cfg.pca_dim,), dtype=np.float32)), dtype=np.float32),
    )
    np.save(os.path.join(cfg.out_dir, "pca_explained_variance_ratio.npy"),
            pca.explained_variance_ratio_.astype(np.float32))
    if target_neuron_stats is not None:
        target_neuron_stats.update(
            {
                "ava_id": int(cfg.ava_id),
                "target_quantile": float(cfg.target_quantile),
                "target_value_z": float(target.reshape(-1)[0]),
                "state_frame_dim": int(frame_dim),
                "distance_state_index": int(distance_state_index),
            }
        )
        with open(os.path.join(cfg.out_dir, "target_neuron_stats.json"), "w", encoding="utf-8") as f:
            json.dump(target_neuron_stats, f, ensure_ascii=False, indent=2)

    replay, stats = build_offline_replay(
        states,
        e,
        target=target,
        reward_on_action_only=cfg.reward_on_action_only,
        reward_clip=cfg.reward_clip,
        replay_size=cfg.replay_size,
        action_penalty_lambda=cfg.action_penalty_lambda,
        distance_mode=cfg.distance_mode,
        distance_state_index=distance_state_index,
    )
    pseudo_eval = build_pseudo_reward_eval(
        states,
        target,
        distance_mode=cfg.distance_mode,
        distance_state_index=distance_state_index,
    )
    recorded_actions = (e[pseudo_eval["indices"]] > 0.5).astype(np.float32)
    pseudo_reference = {
        "eval_start": int(pseudo_eval["start_index"]),
        "eval_end_exclusive": int(pseudo_eval["end_index_exclusive"]),
        "eval_steps": int(pseudo_eval["eval_steps"]),
        "raw_mean": float(pseudo_eval["raw_mean"]),
        "raw_std": float(pseudo_eval["raw_std"]),
        "raw_positive_ratio": float(pseudo_eval["raw_positive_ratio"]),
        "raw_sum": float(pseudo_eval["raw_sum"]),
    }
    pseudo_reference.update(
        compute_pseudo_reward_metrics(
            recorded_actions,
            pseudo_eval["raw"],
            pseudo_eval["centered"],
            threshold=0.5,
            prefix="recorded_pseudo_reward",
        )
    )
    stats["pseudo_reward_eval"] = pseudo_reference
    with open(os.path.join(cfg.out_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    with open(os.path.join(cfg.out_dir, "pseudo_reward_reference.json"), "w", encoding="utf-8") as f:
        json.dump(pseudo_reference, f, ensure_ascii=False, indent=2)

    state_dim = states.shape[1]

    if len(replay) <= 0:
        raise ValueError("No transitions in replay; check input data and stack_frames.")
    if len(replay) < cfg.warmup_samples:
        cfg.warmup_samples = int(len(replay))

    # 将 replay buffer 一次性搬到 GPU
    device = torch.device(cfg.device)
    fast_replay = FastReplay.from_replay(replay, device)
    del replay  # 释放 CPU 副本

    # 创建向量化 ensemble：N 个 agent 共享一次前向/反向
    ensemble = VectorizedSACEnsemble(
        n_agents=cfg.ensemble_n,
        state_dim=state_dim,
        act_dim=2,
        hidden=cfg.hidden,
        lr_actor=cfg.lr_actor,
        lr_critic=cfg.lr_critic,
        lr_alpha=cfg.lr_alpha,
        gamma=cfg.gamma,
        tau=cfg.tau,
        target_entropy=cfg.target_entropy,
        device=cfg.device,
    )

    log_path = os.path.join(cfg.out_dir, "train_log.jsonl")
    agent_log_path = os.path.join(cfg.out_dir, "train_agent_log.jsonl")
    with open(log_path, "w", encoding="utf-8") as _:
        pass
    with open(agent_log_path, "w", encoding="utf-8") as _:
        pass

    eval_every = max(int(cfg.eval_every), 1)
    entropy_scale = max(abs(float(cfg.target_entropy)), 1e-6)
    score_threshold = cfg.es_rel_improve_tol + cfg.es_critic_cv_tol + (cfg.es_entropy_tol / entropy_scale)

    valid_states = states[~np.isnan(states).any(axis=1)]
    if valid_states.shape[0] == 0:
        raise ValueError("No valid states after NaN filtering.")

    # 每个 agent 独立跟踪收敛状态
    n_agents = cfg.ensemble_n
    per_agent = {
        "eval_history": [[] for _ in range(n_agents)],
        "converged_streak": [0] * n_agents,
        "early_stopped": [False] * n_agents,
        "stop_step": [cfg.updates] * n_agents,
        "best_checkpoint_trackers": [
            BestCheckpointTracker(BEST_CHECKPOINT_SPECS) for _ in range(n_agents)
        ],
    }
    active_mask = torch.ones(n_agents, dtype=torch.bool, device=device)

    pbar = trange(cfg.updates, desc="ensemble", leave=True)
    for step in pbar:
        # 一次采集 N 个不同的 batch，一次 update 处理所有 agent
        batch = fast_replay.sample_multi_agent(n_agents, cfg.batch_size)
        avg_m, per_m = ensemble.update(batch, active_mask)

        # 进度条显示平均指标
        if (step + 1) % 200 == 0:
            n_active = max(int(active_mask.sum().item()), 1)
            pbar.set_postfix(
                q1=f"{avg_m['q1_loss']:.3f}",
                act=f"{avg_m['actor_loss']:.3f}",
                active=f"{n_active}/{n_agents}",
            )

        # ---- 评估与收敛检测 ----
        if (step + 1) % eval_every == 0:
            # 所有 agent 同时推理 [N, V, 2]
            all_probs = ensemble.act_prob_per_agent(pseudo_eval["states"])  # [N, V, 2]
            eval_records = []
            active_agents_before = int(active_mask.sum().item())

            for agent_idx in range(n_agents):
                if not active_mask[agent_idx]:
                    continue

                p1 = all_probs[agent_idx, :, 1]
                mean_p1 = float(p1.mean()) if p1.shape[0] else 0.0

                rec = {
                    "agent": agent_idx,
                    "step": step + 1,
                    "q1_loss": float(per_m["q1_loss"][agent_idx].item()),
                    "q2_loss": float(per_m["q2_loss"][agent_idx].item()),
                    "actor_loss": float(per_m["actor_loss"][agent_idx].item()),
                    "alpha": float(per_m["alpha"][agent_idx].item()),
                    "entropy": float(per_m["entropy"][agent_idx].item()),
                    "critic_loss": float(0.5 * (per_m["q1_loss"][agent_idx].item() + per_m["q2_loss"][agent_idx].item())),
                    "entropy_gap": float(abs(per_m["entropy"][agent_idx].item() - cfg.target_entropy)),
                    "mean_prob_action1": mean_p1,
                }
                rec.update(compute_pseudo_reward_metrics(p1, pseudo_eval["raw"], pseudo_eval["centered"]))
                per_agent["eval_history"][agent_idx].append(rec)

                conv = compute_convergence_metrics(
                    eval_history=per_agent["eval_history"][agent_idx],
                    window=cfg.es_window,
                    target_entropy=cfg.target_entropy,
                    rel_improve_tol=cfg.es_rel_improve_tol,
                    critic_cv_tol=cfg.es_critic_cv_tol,
                    entropy_tol=cfg.es_entropy_tol,
                )
                rec.update(conv)

                saved_best = _save_best_agent_checkpoints(
                    ensemble=ensemble,
                    agent_idx=agent_idx,
                    rec=rec,
                    out_dir=cfg.out_dir,
                    tracker=per_agent["best_checkpoint_trackers"][agent_idx],
                )
                if saved_best:
                    _write_best_checkpoint_index(
                        cfg.out_dir,
                        [tracker.as_dict() for tracker in per_agent["best_checkpoint_trackers"]],
                    )

                if rec["converged_now"]:
                    per_agent["converged_streak"][agent_idx] += 1
                else:
                    per_agent["converged_streak"][agent_idx] = 0
                rec["converged_streak"] = int(per_agent["converged_streak"][agent_idx])

                agent_rec = dict(rec)
                agent_rec["record_type"] = "agent_eval"
                agent_rec["schema_version"] = 1
                eval_records.append(agent_rec)
                append_jsonl(agent_log_path, agent_rec)

                if (cfg.early_stop and (step + 1) >= cfg.es_min_steps
                        and per_agent["converged_streak"][agent_idx] >= cfg.es_patience):
                    per_agent["early_stopped"][agent_idx] = True
                    per_agent["stop_step"][agent_idx] = step + 1
                    active_mask[agent_idx] = False
                    print(
                        f"[early-stop] agent {agent_idx} at step={step + 1} "
                        f"(score={rec['convergence_score']:.4f}, "
                        f"streak={per_agent['converged_streak'][agent_idx]})"
                    )

            append_jsonl(
                log_path,
                summarize_train_eval_step(
                    eval_records,
                    step=step + 1,
                    ensemble_n=n_agents,
                    active_agents_before=active_agents_before,
                    active_agents_after=int(active_mask.sum().item()),
                    early_stopped_total=int(sum(per_agent["early_stopped"])),
                ),
            )

            # 所有 agent 都已收敛则提前结束
            if not active_mask.any():
                print(f"[early-stop] all agents converged at step {step + 1}")
                break

    # ---- 保存 checkpoint 与收敛图 ----
    agent_summaries = []
    for agent_idx in range(n_agents):
        stop_step = per_agent["stop_step"][agent_idx]
        early = per_agent["early_stopped"][agent_idx]
        ensemble.save_agent(agent_idx, os.path.join(cfg.out_dir, "checkpoints", f"agent_{agent_idx:02d}.pt"))

        plot_path = save_agent_convergence_plot(
            out_dir=cfg.out_dir,
            agent_idx=agent_idx,
            eval_history=per_agent["eval_history"][agent_idx],
            target_entropy=cfg.target_entropy,
            score_threshold=score_threshold,
            stop_step=stop_step,
            early_stopped=early,
        )
        if plot_path is not None:
            print(f"[plot] Agent {agent_idx:02d} convergence figure: {plot_path}")

        summary_item = {
            "agent": agent_idx,
            "early_stopped": bool(early),
            "stop_step": int(stop_step),
            "eval_points": int(len(per_agent["eval_history"][agent_idx])),
            "score_threshold": float(score_threshold),
            "plot_path": plot_path,
            "best_checkpoints": per_agent["best_checkpoint_trackers"][agent_idx].as_dict(),
        }
        h = per_agent["eval_history"][agent_idx]
        if len(h):
            summary_item["last_eval"] = h[-1]
            update_best_pseudo_reward_summary(summary_item, h)
        agent_summaries.append(summary_item)

    _write_best_checkpoint_index(
        cfg.out_dir,
        [tracker.as_dict() for tracker in per_agent["best_checkpoint_trackers"]],
    )

    with open(os.path.join(cfg.out_dir, "agent_stop_summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(agent_summaries), f, ensure_ascii=False, indent=2)

    # ---- 集成评估 ----
    p = ensemble.act_prob(pseudo_eval["states"])
    if p.shape[0]:
        vote = (p[:, 1] > 0.5).astype(np.int64)
        summary = {
            "ensemble_mean_prob_action1": float(p[:, 1].mean()),
            "ensemble_vote_action1_ratio": float(vote.mean()),
            "valid_states": int(valid_states.shape[0]),
            "pseudo_reward_eval_steps": int(p.shape[0]),
            "best_checkpoint_dirs": {
                spec.tag: spec.checkpoint_dir for spec in BEST_CHECKPOINT_SPECS
            },
        }
        summary.update(compute_pseudo_reward_metrics(p[:, 1], pseudo_eval["raw"], pseudo_eval["centered"]))
    else:
        summary = {"ensemble_mean_prob_action1": 0.0, "ensemble_vote_action1_ratio": 0.0, "valid_states": 0}
    summary.setdefault(
        "best_checkpoint_dirs",
        {spec.tag: spec.checkpoint_dir for spec in BEST_CHECKPOINT_SPECS},
    )

    with open(os.path.join(cfg.out_dir, "ensemble_summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)

    print("Training finished. Output dir:", cfg.out_dir)
    print("Ensemble summary:", summary)
    return {
        "ensemble": ensemble,
        "states": states,
        "pca": pca,
        "target": target,
        "dataset_stats": stats,
        "pseudo_reference": pseudo_reference,
        "agent_summaries": agent_summaries,
        "ensemble_summary": summary,
        "out_dir": cfg.out_dir,
        "train_log_path": log_path,
        "train_agent_log_path": agent_log_path,
    }


def main():
    ap = argparse.ArgumentParser()
    add_train_args(ap)
    args = ap.parse_args()
    cfg = train_config_from_args(args)
    print_cuda_debug_info()
    cfg.device = resolve_device(cfg.device)

    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(torch.device(cfg.device))
        print(f"[device] Use GPU: {cfg.device} ({gpu_name})")
    else:
        print("[device] Use CPU")

    ratio, e = load_h5(cfg.h5_path, signal_source=cfg.signal_source)
    neuron_ids = None
    if cfg.ava_id is not None:
        neuron_ids = load_offline_neuron_ids(cfg.h5_path, signal_source=cfg.signal_source)
    train_sac_from_arrays(ratio, e, cfg, neuron_ids=neuron_ids)


if __name__ == "__main__":
    main()
