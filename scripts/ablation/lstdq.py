"""Linear LSTDQ-style offline policy evaluation for trained SAC runs.

The evaluator fits an action-block linear Q function to the replay generated
from a run directory, then estimates the fixed policy value under that same
replay reward. It is intentionally lightweight: one linear solve instead of a
neural FQE training loop.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sac.data_utils import build_offline_replay  # noqa: E402
from sac.train_sac import resolve_device  # noqa: E402
from scripts.fqe import (  # noqa: E402
    compare_stored_replay_stats,
    discounted_return,
    jsonable,
    load_policy_agents,
    load_train_config,
    load_training_arrays,
    replay_arrays,
    resolve_path,
    resolve_replay_distance_kwargs,
    support_diagnostics,
    policy_probs,
)


def _finite_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def standardize_reference(states: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    states = np.asarray(states, dtype=np.float32)
    mean = np.nanmean(states, axis=0).astype(np.float32)
    std = np.nanstd(states, axis=0).astype(np.float32)
    std = np.where(np.isfinite(std) & (std > float(eps)), std, 1.0).astype(np.float32)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    return mean, std


def base_features(states: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float32)
    z = (states - mean.reshape(1, -1)) / std.reshape(1, -1)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ones = np.ones((z.shape[0], 1), dtype=np.float32)
    return np.concatenate([ones, z], axis=1).astype(np.float32)


def action_block_features(base: np.ndarray, actions: np.ndarray, act_dim: int = 2) -> np.ndarray:
    base = np.asarray(base, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.int64).reshape(-1)
    out = np.zeros((base.shape[0], int(act_dim) * base.shape[1]), dtype=np.float32)
    for action in range(int(act_dim)):
        mask = actions == action
        if bool(mask.any()):
            start = action * base.shape[1]
            out[mask, start : start + base.shape[1]] = base[mask]
    return out


def expected_action_features(base: np.ndarray, action_probs: np.ndarray) -> np.ndarray:
    base = np.asarray(base, dtype=np.float32)
    probs = np.asarray(action_probs, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[0] != base.shape[0]:
        raise ValueError(f"action_probs shape mismatch: base={base.shape}, probs={probs.shape}")
    out = np.zeros((base.shape[0], probs.shape[1] * base.shape[1]), dtype=np.float32)
    for action in range(probs.shape[1]):
        start = action * base.shape[1]
        out[:, start : start + base.shape[1]] = base * probs[:, action : action + 1]
    return out


@torch.no_grad()
def policy_probabilities(
    agents: Iterable[Any],
    states: np.ndarray,
    device: str,
    batch_size: int,
) -> np.ndarray:
    states_np = np.asarray(states, dtype=np.float32)
    batches = []
    for start in range(0, states_np.shape[0], int(batch_size)):
        chunk = states_np[start : start + int(batch_size)]
        states_t = torch.from_numpy(chunk).to(device)
        batches.append(policy_probs(agents, states_t).detach().cpu().numpy())
    return np.concatenate(batches, axis=0).astype(np.float32) if batches else np.zeros((0, 2), dtype=np.float32)


def fit_lstdq(
    data: Dict[str, np.ndarray],
    action_probs_next: np.ndarray,
    *,
    gamma: float,
    ridge: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    mean, std = standardize_reference(data["s"])
    phi = action_block_features(base_features(data["s"], mean, std), data["a"], act_dim=2)
    next_expected = expected_action_features(base_features(data["sp"], mean, std), action_probs_next)
    done = np.asarray(data["done"], dtype=np.float32).reshape(-1, 1)
    delta = phi - float(gamma) * (1.0 - done) * next_expected

    n = max(int(phi.shape[0]), 1)
    a_mat = (phi.T @ delta) / float(n)
    b_vec = (phi.T @ np.asarray(data["r"], dtype=np.float32).reshape(-1)) / float(n)
    if float(ridge) > 0:
        a_mat = a_mat + float(ridge) * np.eye(a_mat.shape[0], dtype=np.float32)

    solve_method = "solve"
    try:
        theta = np.linalg.solve(a_mat.astype(np.float64), b_vec.astype(np.float64)).astype(np.float32)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(a_mat.astype(np.float64), b_vec.astype(np.float64), rcond=None)[0].astype(np.float32)
        solve_method = "lstsq"

    pred = phi @ theta
    target = data["r"] + float(gamma) * (1.0 - data["done"]) * (next_expected @ theta)
    residual = pred - target
    condition_number = _finite_float(np.linalg.cond(a_mat.astype(np.float64)))
    metrics = {
        "feature_dim": int(phi.shape[1]),
        "base_feature_dim": int(phi.shape[1] // 2),
        "samples": int(n),
        "gamma": float(gamma),
        "ridge": float(ridge),
        "solve_method": solve_method,
        "condition_number": condition_number,
        "bellman_mse": float(np.mean(np.square(residual))),
        "bellman_mae": float(np.mean(np.abs(residual))),
        "theta_l2": float(np.linalg.norm(theta)),
        "state_feature_mean": mean,
        "state_feature_std": std,
    }
    return theta, metrics


def estimate_lstdq_values(
    theta: np.ndarray,
    states: np.ndarray,
    action_probs: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> Dict[str, Any]:
    base = base_features(states, mean, std)
    expected = expected_action_features(base, action_probs)
    values = expected @ theta
    q0 = action_block_features(base, np.zeros((base.shape[0],), dtype=np.int64)) @ theta
    q1 = action_block_features(base, np.ones((base.shape[0],), dtype=np.int64)) @ theta
    return {
        "value_mean": float(np.mean(values)),
        "value_std_over_states": float(np.std(values)),
        "q_action0_mean": float(np.mean(q0)),
        "q_action1_mean": float(np.mean(q1)),
        "q_action1_minus_action0_mean": float(np.mean(q1 - q0)),
    }


def run_lstdq(args: argparse.Namespace) -> Dict[str, Any]:
    run_dir = resolve_path(args.run_dir)
    cfg, raw_config = load_train_config(run_dir)
    device = resolve_device(str(args.device or cfg.device))
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    states, actions, data_meta = load_training_arrays(
        run_dir,
        cfg,
        Path(args.states_npy) if args.states_npy else None,
        Path(args.actions_npy) if args.actions_npy else None,
    )
    target = np.load(run_dir / "target_state.npy").astype(np.float32)
    action_penalty_lambda = (
        float(raw_config["action_penalty_lambda"])
        if "action_penalty_lambda" in raw_config
        else 0.0
    )
    replay_distance_kwargs = resolve_replay_distance_kwargs(run_dir, cfg, target, states)
    replay, replay_stats = build_offline_replay(
        states,
        actions,
        target=target,
        reward_on_action_only=bool(cfg.reward_on_action_only),
        reward_clip=float(cfg.reward_clip),
        replay_size=max(int(cfg.replay_size), int(states.shape[0]) + 1),
        action_penalty_lambda=action_penalty_lambda,
        **replay_distance_kwargs,
    )
    replay_comparison = compare_stored_replay_stats(run_dir, replay_stats)
    data = replay_arrays(replay)
    state_dim = int(data["s"].shape[1])
    agents, policy_meta = load_policy_agents(
        run_dir,
        checkpoint_subdir=str(args.checkpoint_subdir),
        state_dim=state_dim,
        hidden=int(cfg.hidden),
        gamma=float(cfg.gamma),
        tau=float(cfg.tau),
        device=device,
        max_agents=int(args.max_agents) if args.max_agents is not None else int(cfg.ensemble_n),
    )

    probs_s = policy_probabilities(agents, data["s"], device, int(args.policy_batch_size))
    probs_sp = policy_probabilities(agents, data["sp"], device, int(args.policy_batch_size))
    theta, fit_metrics = fit_lstdq(
        data,
        probs_sp,
        gamma=float(cfg.gamma),
        ridge=float(args.ridge),
    )
    mean = np.asarray(fit_metrics.pop("state_feature_mean"), dtype=np.float32)
    std = np.asarray(fit_metrics.pop("state_feature_std"), dtype=np.float32)
    dataset_values = estimate_lstdq_values(theta, data["s"], probs_s, mean, std)
    init_n = min(int(args.initial_state_count), int(data["s"].shape[0]))
    initial_probs = probs_s[:init_n]
    initial_values = estimate_lstdq_values(theta, data["s"][:init_n], initial_probs, mean, std)
    support = support_diagnostics(data, agents, device)

    payload = {
        "run_dir": str(run_dir),
        "method": "linear_lstdq",
        "device": device,
        "data": data_meta,
        "policy": policy_meta,
        "config": {
            "pca_dim": int(cfg.pca_dim),
            "stack_frames": int(cfg.stack_frames),
            "state_dim": state_dim,
            "gamma": float(cfg.gamma),
            "reward_on_action_only": bool(cfg.reward_on_action_only),
            "reward_clip": float(cfg.reward_clip),
            "action_penalty_lambda": float(action_penalty_lambda),
            "distance_mode": str(replay_distance_kwargs["distance_mode"]),
            "distance_state_index": replay_distance_kwargs["distance_state_index"],
        },
        "replay": {
            **replay_stats,
            "samples": int(data["s"].shape[0]),
            "recorded_discounted_return_normalized": discounted_return(data["r"], cfg.gamma),
            "recorded_average_reward_normalized": float(np.mean(data["r"])),
            "stored_dataset_stats_comparison": replay_comparison,
        },
        "lstdq": {
            "reward_scale": "normalized replay reward",
            "feature_map": "action_block_linear_state_with_bias",
            "fit": fit_metrics,
            "dataset_state_distribution": dataset_values,
            "initial_state_window": {
                "count": int(init_n),
                **initial_values,
            },
        },
        "support": support,
        "notes": [
            "LSTDQ is a linear OPE approximation, not a biological causal estimate by itself.",
            "The target policy is the saved SAC actor ensemble; SAC entropy terms are not included.",
            "Support diagnostics should be read before comparing values across ablation jobs.",
        ],
    }

    output_json = resolve_path(args.output_json) if args.output_json else (run_dir / "lstdq_summary.json")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as writer:
        json.dump(jsonable(payload), writer, ensure_ascii=False, indent=2)
    payload["output_json"] = str(output_json)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run linear LSTDQ OPE on a trained SAC policy.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint-subdir", default="auto")
    parser.add_argument("--states-npy", default=None)
    parser.add_argument("--actions-npy", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-agents", type=int, default=None)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--policy-batch-size", type=int, default=4096)
    parser.add_argument("--initial-state-count", type=int, default=128)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_lstdq(args)
    lstdq = payload["lstdq"]
    support = payload["support"]
    print(f"[lstdq] wrote {payload['output_json']}")
    print(
        "[lstdq] dataset_value_mean="
        f"{lstdq['dataset_state_distribution']['value_mean']:.4f}, "
        "initial_value_mean="
        f"{lstdq['initial_state_window']['value_mean']:.4f}"
    )
    print(
        "[lstdq] support: recorded_action1="
        f"{support['recorded_action1_ratio']:.4f}, "
        "target_hard_action1="
        f"{support['target_hard_action1_ratio']:.4f}, "
        "p(recorded_action)="
        f"{support['target_prob_recorded_action_mean']:.4f}"
    )
    for warning in support["support_warnings"]:
        print(f"[lstdq][warning] {warning}")


if __name__ == "__main__":
    main()
