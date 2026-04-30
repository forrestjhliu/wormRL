import argparse
import json
import os
import warnings
from typing import Any, Optional

import numpy as np

try:
    from .config import SIGNAL_SOURCE_CHOICES, TARGET_MODE_CHOICES, TrainConfig
    from .data_utils import build_states, compute_reward_signal, load_h5, select_target
except ImportError:
    from config import SIGNAL_SOURCE_CHOICES, TARGET_MODE_CHOICES, TrainConfig
    from data_utils import build_states, compute_reward_signal, load_h5, select_target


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

    direction = float(np.sign(diff[neuron_idx]))
    if direction == 0.0:
        direction = 1.0 if effect[neuron_idx] >= 0.0 else -1.0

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
        "light_effect_direction": int(1 if direction > 0 else -1),
        "light_on_samples": int(on_mask.sum()),
        "light_off_samples": int(off_mask.sum()),
        "top_responsive_neurons": top_list,
    }


def estimate_light_effect_for_neuron(ratio: np.ndarray, e: np.ndarray, neuron_index: int) -> dict[str, Any]:
    """Estimate light effect direction and size for a specific neuron index."""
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

    direction = 1 if diff >= 0 else -1
    return {
        "neuron_index": int(neuron_index),
        "effect_size": effect,
        "delta_on_minus_off": diff,
        "light_effect_direction": direction,
        "light_on_samples": int((a == 1).sum()),
        "light_off_samples": int((a == 0).sum()),
    }


def decide_actions(
    neuron_trace: np.ndarray,
    target_value: float,
    light_effect_direction: int,
    deadband: float,
    cooldown_steps: int,
) -> np.ndarray:
    """
    Naive policy:
    - If light tends to increase this neuron: light on when value < target - deadband.
    - If light tends to decrease this neuron: light on when value > target + deadband.
    - Optional cooldown suppresses dense consecutive lights.
    """
    actions = np.zeros(neuron_trace.shape[0], dtype=np.int64)
    cooldown = 0

    for t, v in enumerate(neuron_trace):
        if not np.isfinite(v):
            if cooldown > 0:
                cooldown -= 1
            continue

        err = target_value - float(v)
        if abs(err) <= deadband:
            raw_action = 0
        else:
            if light_effect_direction >= 0:
                raw_action = 1 if err > 0 else 0
            else:
                raw_action = 1 if err < 0 else 0

        if cooldown > 0:
            actions[t] = 0
            cooldown -= 1
        else:
            actions[t] = raw_action
            if raw_action == 1 and cooldown_steps > 0:
                cooldown = cooldown_steps

    return actions


def finite_mean(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size > 0 else float("nan")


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
    raw, _stats = compute_reward_signal(
        states,
        target=np.asarray(target_state, dtype=np.float32).reshape(-1),
        action_mask=None,
        normalize=False,
        clip=0.0,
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
    raw_reward, _ = compute_reward_signal(
        states,
        target=np.asarray(target_state, dtype=np.float32).reshape(-1),
        action_mask=None,
        normalize=False,
        clip=0.0,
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

    ap.add_argument("--pca_dim", type=int, default=defaults.pca_dim)
    ap.add_argument("--stack_frames", type=int, default=defaults.stack_frames)
    ap.add_argument("--target_mode", type=str, default=defaults.target_mode, choices=TARGET_MODE_CHOICES)
    ap.add_argument("--target_index", type=int, default=defaults.target_index)
    ap.add_argument("--target_file", type=str, default=defaults.target_file)
    ap.add_argument(
        "--reward_on_action_only",
        action=argparse.BooleanOptionalAction,
        default=defaults.reward_on_action_only,
        help="Use reward gating by action (same as RL training).",
    )

    ap.add_argument("--neuron_index", type=int, default=None, help="Force selected neuron index; skip auto-search.")
    ap.add_argument(
        "--target_value",
        type=float,
        default=None,
        help="Target value for selected neuron. If omitted, uses mean of last --target_last_k steps.",
    )
    ap.add_argument("--target_last_k", type=int, default=50, help="Window size for auto target value.")

    ap.add_argument(
        "--deadband",
        type=float,
        default=None,
        help="Absolute deadband around target. If omitted, uses deadband_scale * std(selected neuron).",
    )
    ap.add_argument("--deadband_scale", type=float, default=0.1, help="Scale for auto deadband.")
    ap.add_argument("--cooldown_steps", type=int, default=0, help="Suppress immediate repeated lights.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ratio, e = load_h5(args.h5_path, signal_source=args.signal_source)
    states, _ = build_states(ratio, pca_dim=args.pca_dim, stack_frames=args.stack_frames)
    cfg_defaults = TrainConfig()
    target_state = select_target(
        states,
        args.target_mode,
        args.target_index,
        args.target_file,
        e_t=e,
        post_light_frames=cfg_defaults.target_post_light_frames,
    )

    responsive = find_most_light_responsive_neuron(ratio, e)
    selected_idx = int(responsive["neuron_index"])
    if args.neuron_index is not None:
        selected_idx = int(args.neuron_index)
        if selected_idx < 0 or selected_idx >= ratio.shape[1]:
            raise ValueError(f"--neuron_index out of range: {selected_idx}, valid=[0, {ratio.shape[1]-1}]")
        selected_effect = estimate_light_effect_for_neuron(ratio, e, selected_idx)
    else:
        selected_effect = estimate_light_effect_for_neuron(ratio, e, selected_idx)

    selected_trace = ratio[:, selected_idx]
    finite_trace = selected_trace[np.isfinite(selected_trace)]
    if finite_trace.size == 0:
        raise ValueError(f"Selected neuron {selected_idx} has no finite values.")

    if args.target_value is None:
        finite_idx = np.flatnonzero(np.isfinite(selected_trace))
        k = max(1, min(int(args.target_last_k), finite_idx.shape[0]))
        target_value = finite_mean(selected_trace[finite_idx[-k:]])
    else:
        target_value = float(args.target_value)

    if args.deadband is None:
        trace_std = float(np.nanstd(selected_trace))
        if not np.isfinite(trace_std) or trace_std <= 0:
            trace_std = 1.0
        deadband = float(args.deadband_scale) * trace_std
    else:
        deadband = float(args.deadband)

    actions_pred = decide_actions(
        neuron_trace=selected_trace,
        target_value=target_value,
        light_effect_direction=int(selected_effect["light_effect_direction"]),
        deadband=deadband,
        cooldown_steps=int(args.cooldown_steps),
    )

    metrics = compute_offline_metrics(
        ratio=ratio,
        e=e,
        selected_idx=selected_idx,
        target_value=target_value,
        actions_pred=actions_pred,
        states=states,
        target_state=target_state,
        reward_on_action_only=bool(args.reward_on_action_only),
    )

    plot_path = save_diagnostics_plot(
        out_dir=args.out_dir,
        ratio=ratio,
        e=e,
        selected_idx=selected_idx,
        target_value=target_value,
        actions_pred=actions_pred,
        metrics=metrics,
        states=states,
        target_state=target_state,
        reward_on_action_only=bool(args.reward_on_action_only),
    )

    np.save(os.path.join(args.out_dir, "naive_policy_actions.npy"), actions_pred.astype(np.int64))

    summary = {
        "h5_path": args.h5_path,
        "out_dir": args.out_dir,
        "pca_dim": int(args.pca_dim),
        "stack_frames": int(args.stack_frames),
        "target_mode": args.target_mode,
        "target_index": args.target_index,
        "target_file": args.target_file,
        "reward_on_action_only": bool(args.reward_on_action_only),
        "selected_neuron_index": int(selected_idx),
        "selected_neuron_target_value": float(target_value),
        "deadband": float(deadband),
        "cooldown_steps": int(args.cooldown_steps),
        "responsive_neuron_search": responsive,
        "selected_neuron_effect": selected_effect,
        "metrics": metrics,
        "diagnostics_plot": plot_path,
    }

    with open(os.path.join(args.out_dir, "naive_policy_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Naive policy baseline finished.")
    print(f"Output dir: {args.out_dir}")
    print(f"Selected neuron index: {selected_idx}")
    print(f"Target value: {target_value:.6f}")
    print(f"Deadband: {deadband:.6f}")
    print(f"Pseudo reward mean (naive): {metrics['pseudo_reward_mean_pred']:.6f}")
    print(f"Pseudo reward mean (recorded): {metrics['pseudo_reward_mean_recorded']:.6f}")
    print(f"Pseudo reward lift mean (naive): {metrics['pseudo_reward_lift_mean_pred']:.6f}")
    print(f"Pseudo reward lift mean (recorded): {metrics['pseudo_reward_lift_mean_recorded']:.6f}")
    if plot_path is not None:
        print(f"Diagnostics figure: {plot_path}")


if __name__ == "__main__":
    main()
