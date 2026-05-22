"""Offline policy evaluation with Fitted Q Evaluation.

This script evaluates a fixed SAC policy on the same replay-style reward used
for offline training. It intentionally trains a fresh evaluator critic instead
of reading the SAC critic, because a training critic is not an independent OPE
estimate.

Example:
    python scripts/fqe.py --run-dir outputs/runs_discrete_sac

For runs whose exact training states cannot be reconstructed from config.json,
export arrays and pass:
    python scripts/fqe.py --run-dir RUN --states-npy states.npy --actions-npy actions.npy
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from sac.config import TrainConfig
    from sac.data_utils import build_offline_replay, load_h5, project_states_with_pca
    from sac.sac_agent import DiscreteSACAgent, MLP
    from sac.train_sac import resolve_device
except ImportError:
    from config import TrainConfig
    from data_utils import build_offline_replay, load_h5, project_states_with_pca
    from sac_agent import DiscreteSACAgent, MLP
    from train_sac import resolve_device

try:
    from utils.filter import batch_denoise_median_sg
except ImportError:
    import sys as _sys

    _project_root = str(Path(__file__).resolve().parents[1])
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)
    from utils.filter import batch_denoise_median_sg


class SavedPCA:
    """Minimal PCA-like object for project_states_with_pca()."""

    def __init__(
        self,
        components: np.ndarray,
        mean: np.ndarray,
        score_scale: Optional[np.ndarray] = None,
    ):
        self.components_ = np.asarray(components, dtype=np.float32)
        self.mean_ = np.asarray(mean, dtype=np.float32).reshape(-1)
        self.n_components_ = int(self.components_.shape[0])
        if score_scale is None:
            score_scale = np.ones((self.n_components_,), dtype=np.float32)
        self.score_scale_ = np.asarray(score_scale, dtype=np.float32).reshape(-1)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return np.matmul(x - self.mean_.reshape(1, -1), self.components_.T)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def resolve_path(path: str | Path, *, base: Path = PROJECT_ROOT) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def load_train_config(run_dir: Path) -> Tuple[TrainConfig, Dict[str, Any]]:
    defaults = asdict(TrainConfig())
    loaded: Dict[str, Any] = {}
    config_path = run_dir / "config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as reader:
            loaded = json.load(reader)
        valid_names = {f.name for f in fields(TrainConfig)}
        defaults.update({k: v for k, v in loaded.items() if k in valid_names})
    return TrainConfig(**defaults), loaded


def load_training_arrays(
    run_dir: Path,
    cfg: TrainConfig,
    states_npy: Optional[Path],
    actions_npy: Optional[Path],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if states_npy is not None or actions_npy is not None:
        if states_npy is None or actions_npy is None:
            raise ValueError("--states-npy and --actions-npy must be provided together.")
        states = np.load(resolve_path(states_npy)).astype(np.float32)
        actions = np.load(resolve_path(actions_npy)).astype(np.float32).reshape(-1)
        return states, actions, {
            "source": "arrays",
            "states_npy": str(resolve_path(states_npy)),
            "actions_npy": str(resolve_path(actions_npy)),
        }

    h5_path = resolve_path(cfg.h5_path)
    ratio, actions = load_h5(str(h5_path), signal_source=cfg.signal_source)
    if bool(getattr(cfg, "denoise_enabled", False)):
        ratio = batch_denoise_median_sg(
            ratio,
            median_kernel=int(getattr(cfg, "denoise_median_kernel", 7)),
            savgol_window=int(getattr(cfg, "denoise_savgol_window", 11)),
            savgol_polyorder=int(getattr(cfg, "denoise_savgol_polyorder", 3)),
        )

    components = np.load(run_dir / "pca_components.npy").astype(np.float32)
    pca_mean = np.load(run_dir / "pca_mean.npy").astype(np.float32)
    score_scale_path = run_dir / "pca_score_scale.npy"
    score_scale = np.load(score_scale_path).astype(np.float32) if score_scale_path.exists() else None

    extra_frame_feature = None
    target_stats_path = run_dir / "target_neuron_stats.json"
    if target_stats_path.exists():
        with target_stats_path.open("r", encoding="utf-8") as reader:
            target_stats = json.load(reader)
        required = ("target_neuron_col", "target_neuron_mean", "target_neuron_std")
        if all(key in target_stats for key in required):
            target_col = int(target_stats["target_neuron_col"])
            target_mean = float(target_stats["target_neuron_mean"])
            target_std = float(target_stats["target_neuron_std"])
            if not math.isfinite(target_std) or target_std <= 1e-8:
                target_std = 1.0
            extra_frame_feature = ((ratio[:, target_col] - target_mean) / target_std).astype(np.float32)

    states = project_states_with_pca(
        ratio,
        SavedPCA(components, pca_mean, score_scale),
        cfg.stack_frames,
        extra_frame_feature=extra_frame_feature,
    )
    return states, actions.astype(np.float32), {
        "source": "h5",
        "h5_path": str(h5_path),
        "signal_source": cfg.signal_source,
        "denoise_enabled": bool(getattr(cfg, "denoise_enabled", False)),
        "ava_extra_feature_reconstructed": extra_frame_feature is not None,
    }


def checkpoint_dir_for(run_dir: Path, requested: str) -> Path:
    if requested != "auto":
        return run_dir / requested
    preferred = run_dir / "checkpoints_best_hard_lift"
    if preferred.exists():
        return preferred
    return run_dir / "checkpoints"


def load_policy_agents(
    run_dir: Path,
    checkpoint_subdir: str,
    state_dim: int,
    hidden: int,
    gamma: float,
    tau: float,
    device: str,
    max_agents: Optional[int],
) -> Tuple[List[DiscreteSACAgent], Dict[str, Any]]:
    ckpt_dir = checkpoint_dir_for(run_dir, checkpoint_subdir)
    all_ckpts = sorted(ckpt_dir.glob("agent_*.pt"))
    ckpts = all_ckpts
    if max_agents is not None:
        ckpts = ckpts[: int(max_agents)]
    if not ckpts:
        raise FileNotFoundError(f"No agent_*.pt checkpoints found under {ckpt_dir}")

    agents: List[DiscreteSACAgent] = []
    for ckpt_path in ckpts:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        agent = DiscreteSACAgent(
            state_dim=state_dim,
            act_dim=2,
            hidden=int(hidden),
            gamma=float(gamma),
            tau=float(tau),
            device=device,
        )
        agent.actor.load_state_dict(ckpt["actor"])
        agent.actor.eval()
        agents.append(agent)

    return agents, {
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_count": int(len(ckpts)),
        "checkpoint_files_available": int(len(all_ckpts)),
        "max_agents": None if max_agents is None else int(max_agents),
        "checkpoints": [str(p) for p in ckpts],
    }


@torch.no_grad()
def policy_probs(agents: Iterable[DiscreteSACAgent], states: torch.Tensor) -> torch.Tensor:
    probs = []
    for agent in agents:
        logits = agent.actor(states)
        probs.append(torch.softmax(logits, dim=-1))
    return torch.stack(probs, dim=0).mean(dim=0)


def replay_arrays(replay: Any) -> Dict[str, np.ndarray]:
    n = len(replay)
    return {
        "s": replay.s[:n].astype(np.float32),
        "a": replay.a[:n].astype(np.int64),
        "r": replay.r[:n].astype(np.float32),
        "sp": replay.sp[:n].astype(np.float32),
        "done": replay.done[:n].astype(np.float32),
    }


def train_one_fqe(
    data: Dict[str, np.ndarray],
    agents: List[DiscreteSACAgent],
    *,
    state_dim: int,
    hidden: int,
    gamma: float,
    lr: float,
    batch_size: int,
    updates: int,
    tau: float,
    seed: int,
    val_fraction: float,
    device: str,
) -> Tuple[MLP, Dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    n = int(data["s"].shape[0])
    indices = np.arange(n, dtype=np.int64)
    rng.shuffle(indices)
    val_n = int(np.clip(round(n * float(val_fraction)), 1, max(1, n - 1)))
    val_idx = indices[:val_n]
    train_idx = indices[val_n:]
    if train_idx.shape[0] == 0:
        train_idx = indices

    s = torch.from_numpy(data["s"]).to(device)
    a = torch.from_numpy(data["a"]).to(device).long()
    r = torch.from_numpy(data["r"]).to(device)
    sp = torch.from_numpy(data["sp"]).to(device)
    done = torch.from_numpy(data["done"]).to(device)

    q = MLP(state_dim, 2, hidden).to(device)
    q_target = copy.deepcopy(q).to(device)
    opt = torch.optim.Adam(q.parameters(), lr=float(lr))

    train_idx_t = torch.from_numpy(train_idx).to(device).long()
    val_idx_t = torch.from_numpy(val_idx).to(device).long()
    loss_history: List[float] = []
    val_history: List[float] = []

    pbar = trange(int(updates), desc=f"fqe seed={seed}", leave=False)
    for step in pbar:
        batch_pos = torch.randint(0, train_idx_t.shape[0], (int(batch_size),), device=device)
        idx = train_idx_t[batch_pos]

        q_sa = q(s[idx]).gather(1, a[idx].view(-1, 1)).squeeze(1)
        with torch.no_grad():
            pi_sp = policy_probs(agents, sp[idx])
            v_sp = (pi_sp * q_target(sp[idx])).sum(dim=1)
            y = r[idx] + float(gamma) * (1.0 - done[idx]) * v_sp

        loss = F.mse_loss(q_sa, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            for p, pt in zip(q.parameters(), q_target.parameters()):
                pt.data.mul_(1.0 - float(tau)).add_(float(tau) * p.data)

        if (step + 1) % max(1, int(updates) // 20) == 0 or step == 0:
            train_loss = float(loss.detach().cpu().item())
            val_loss = bellman_mse(q, q_target, agents, s, a, r, sp, done, val_idx_t, gamma)
            loss_history.append(train_loss)
            val_history.append(val_loss)
            pbar.set_postfix(loss=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

    metrics = {
        "train_samples": int(train_idx.shape[0]),
        "val_samples": int(val_idx.shape[0]),
        "final_train_bellman_mse": float(loss_history[-1]) if loss_history else None,
        "final_val_bellman_mse": float(val_history[-1]) if val_history else None,
        "train_loss_history": loss_history,
        "val_loss_history": val_history,
    }
    return q, metrics


@torch.no_grad()
def bellman_mse(
    q: MLP,
    q_target: MLP,
    agents: List[DiscreteSACAgent],
    s: torch.Tensor,
    a: torch.Tensor,
    r: torch.Tensor,
    sp: torch.Tensor,
    done: torch.Tensor,
    idx: torch.Tensor,
    gamma: float,
) -> float:
    q_sa = q(s[idx]).gather(1, a[idx].view(-1, 1)).squeeze(1)
    pi_sp = policy_probs(agents, sp[idx])
    y = r[idx] + float(gamma) * (1.0 - done[idx]) * (pi_sp * q_target(sp[idx])).sum(dim=1)
    return float(F.mse_loss(q_sa, y).detach().cpu().item())


@torch.no_grad()
def estimate_values(
    q_models: List[MLP],
    agents: List[DiscreteSACAgent],
    states_np: np.ndarray,
    device: str,
) -> Dict[str, Any]:
    states = torch.from_numpy(states_np.astype(np.float32)).to(device)
    pi = policy_probs(agents, states)
    values = []
    for q in q_models:
        q.eval()
        values.append((pi * q(states)).sum(dim=1).detach().cpu().numpy())
    arr = np.stack(values, axis=0)
    mean_by_model = arr.mean(axis=1)
    return {
        "value_mean": float(arr.mean()),
        "value_std_over_states": float(arr.mean(axis=0).std()),
        "value_std_over_estimators": float(mean_by_model.std()) if arr.shape[0] > 1 else 0.0,
        "per_estimator_value_mean": [float(x) for x in mean_by_model.tolist()],
    }


@torch.no_grad()
def support_diagnostics(
    data: Dict[str, np.ndarray],
    agents: List[DiscreteSACAgent],
    device: str,
) -> Dict[str, Any]:
    s = torch.from_numpy(data["s"]).to(device)
    probs = policy_probs(agents, s).detach().cpu().numpy()
    p1 = probs[:, 1]
    recorded = data["a"].astype(np.int64)
    target_hard = (p1 >= 0.5).astype(np.int64)
    p_recorded = probs[np.arange(recorded.shape[0]), recorded]

    rec_a1 = float((recorded == 1).mean())
    tgt_a1 = float(target_hard.mean())
    warnings: List[str] = []
    if rec_a1 < 0.05:
        warnings.append("recorded action=1 support is below 5%; FQE action=1 values may extrapolate.")
    if tgt_a1 > max(0.05, rec_a1 * 2.0):
        warnings.append("target policy uses action=1 much more often than the replay data.")
    if float(p_recorded.mean()) < 0.75:
        warnings.append("target policy has limited agreement with recorded actions; OPE uncertainty is higher.")

    return {
        "recorded_action1_ratio": rec_a1,
        "target_hard_action1_ratio": tgt_a1,
        "target_mean_prob_action1": float(p1.mean()),
        "target_prob_recorded_action_mean": float(p_recorded.mean()),
        "target_prob_recorded_action_p10": float(np.percentile(p_recorded, 10)),
        "target_recorded_disagreement_rate": float((target_hard != recorded).mean()),
        "support_warnings": warnings,
    }


def discounted_return(rewards: np.ndarray, gamma: float) -> float:
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    discounts = np.power(float(gamma), np.arange(r.shape[0], dtype=np.float64))
    return float(np.sum(discounts * r))


def compare_stored_replay_stats(run_dir: Path, replay_stats: Dict[str, Any]) -> Dict[str, Any]:
    stats_path = run_dir / "dataset_stats.json"
    if not stats_path.exists():
        return {"available": False, "warnings": []}
    with stats_path.open("r", encoding="utf-8") as reader:
        stored = json.load(reader)

    keys = ("transitions", "start_index", "end_index_exclusive", "reward_mean", "reward_std")
    diffs: Dict[str, Any] = {}
    warnings: List[str] = []
    for key in keys:
        if key not in stored or key not in replay_stats:
            continue
        stored_value = float(stored[key])
        current_value = float(replay_stats[key])
        diff = current_value - stored_value
        diffs[key] = {
            "stored": stored_value,
            "current": current_value,
            "diff": diff,
        }
        tol = 0.5 if key in {"transitions", "start_index", "end_index_exclusive"} else 1e-4
        if abs(diff) > tol:
            warnings.append(
                f"reconstructed {key} differs from dataset_stats.json; use explicit states/actions for exact FQE."
            )
    return {"available": True, "diffs": diffs, "warnings": warnings}


def resolve_replay_distance_kwargs(
    run_dir: Path,
    cfg: TrainConfig,
    target: np.ndarray,
    states: np.ndarray,
) -> Dict[str, Any]:
    target_flat = np.asarray(target, dtype=np.float32).reshape(-1)
    if target_flat.shape[0] != 1:
        return {"distance_mode": "euclidean", "distance_state_index": None}

    stats_path = run_dir / "target_neuron_stats.json"
    distance_state_index = None
    if stats_path.exists():
        with stats_path.open("r", encoding="utf-8") as reader:
            stats = json.load(reader)
        if stats.get("distance_state_index") is not None:
            distance_state_index = int(stats["distance_state_index"])

    if distance_state_index is None:
        stack_frames = int(cfg.stack_frames)
        if stack_frames < 1 or int(states.shape[1]) % stack_frames != 0:
            raise ValueError(
                "Scalar target FQE requires target_neuron_stats.json with distance_state_index, "
                "or a state dimension divisible by stack_frames for AVA index inference."
            )
        frame_dim = int(states.shape[1]) // stack_frames
        distance_state_index = int((stack_frames - 1) * frame_dim)

    return {
        "distance_mode": "target_neuron",
        "distance_state_index": int(distance_state_index),
    }


def run_fqe(args: argparse.Namespace) -> Dict[str, Any]:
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

    q_models: List[MLP] = []
    estimator_metrics: List[Dict[str, Any]] = []
    for est_idx in range(int(args.n_estimators)):
        q, metrics = train_one_fqe(
            data,
            agents,
            state_dim=state_dim,
            hidden=int(args.hidden or cfg.hidden),
            gamma=float(cfg.gamma),
            lr=float(args.lr),
            batch_size=int(args.batch_size),
            updates=int(args.updates),
            tau=float(args.tau),
            seed=int(args.seed) + est_idx,
            val_fraction=float(args.val_fraction),
            device=device,
        )
        q_models.append(q)
        metrics["estimator"] = int(est_idx)
        estimator_metrics.append(metrics)

    dataset_values = estimate_values(q_models, agents, data["s"], device)
    init_n = min(int(args.initial_state_count), int(data["s"].shape[0]))
    initial_values = estimate_values(q_models, agents, data["s"][:init_n], device)
    support = support_diagnostics(data, agents, device)

    payload = {
        "run_dir": str(run_dir),
        "method": "fitted_q_evaluation",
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
            "action_penalty_lambda_source": (
                "config" if "action_penalty_lambda" in raw_config else "missing_in_config_assume_legacy_zero"
            ),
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
        "fqe": {
            "reward_scale": "normalized replay reward",
            "n_estimators": int(args.n_estimators),
            "updates": int(args.updates),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "target_tau": float(args.tau),
            "dataset_state_distribution": dataset_values,
            "initial_state_window": {
                "count": int(init_n),
                **initial_values,
            },
            "estimators": estimator_metrics,
        },
        "support": support,
        "notes": [
            "FQE estimates the fixed target policy value under the replay reward, not biological causality by itself.",
            "The evaluator target uses E_a~pi Q(s,a) without SAC entropy terms.",
            "Low action=1 support or large target-policy/action mismatch should be treated as high OPE risk.",
        ],
    }

    output_json = resolve_path(args.output_json) if args.output_json else (run_dir / "fqe_summary.json")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as writer:
        json.dump(jsonable(payload), writer, ensure_ascii=False, indent=2)
    payload["output_json"] = str(output_json)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FQE on a trained offline SAC policy.")
    parser.add_argument("--run-dir", required=True, help="Training output directory.")
    parser.add_argument(
        "--checkpoint-subdir",
        default="auto",
        help="Checkpoint subdir to evaluate. 'auto' prefers checkpoints_best_hard_lift, then checkpoints.",
    )
    parser.add_argument("--states-npy", default=None, help="Optional explicit states array [T,D].")
    parser.add_argument("--actions-npy", default=None, help="Optional explicit binary action array [T].")
    parser.add_argument("--output-json", default=None, help="Output JSON path. Defaults to RUN/fqe_summary.json.")
    parser.add_argument("--device", default="auto", help="cpu, cuda:0, or auto.")
    parser.add_argument("--max-agents", type=int, default=None, help="Evaluate only the first N policy agents.")
    parser.add_argument("--n-estimators", type=int, default=3, help="Independent FQE estimators for uncertainty.")
    parser.add_argument("--updates", type=int, default=8000, help="Gradient updates per estimator.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=0.01, help="Soft update rate for evaluator target net.")
    parser.add_argument("--hidden", type=int, default=None, help="Evaluator hidden size. Defaults to training hidden.")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--initial-state-count", type=int, default=128)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_fqe(args)
    fqe = payload["fqe"]
    support = payload["support"]
    print(f"[fqe] wrote {payload['output_json']}")
    print(
        "[fqe] dataset_value_mean="
        f"{fqe['dataset_state_distribution']['value_mean']:.4f}, "
        "initial_value_mean="
        f"{fqe['initial_state_window']['value_mean']:.4f}"
    )
    print(
        "[fqe] support: recorded_action1="
        f"{support['recorded_action1_ratio']:.4f}, "
        "target_hard_action1="
        f"{support['target_hard_action1_ratio']:.4f}, "
        "p(recorded_action)="
        f"{support['target_prob_recorded_action_mean']:.4f}"
    )
    for warning in support["support_warnings"]:
        print(f"[fqe][warning] {warning}")
    comparison = payload["replay"].get("stored_dataset_stats_comparison", {})
    for warning in comparison.get("warnings", []):
        print(f"[fqe][warning] {warning}")


if __name__ == "__main__":
    main()
