import argparse
import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

TARGET_MODE_CHOICES = ("mean_last", "from_index", "from_file")
SIGNAL_SOURCE_CHOICES = ("green", "red", "ratio")
DEFAULT_SIGNAL_SOURCE = "green"
if DEFAULT_SIGNAL_SOURCE not in SIGNAL_SOURCE_CHOICES:
    raise ValueError(f"DEFAULT_SIGNAL_SOURCE must be one of {SIGNAL_SOURCE_CHOICES}")


def set_seed(seed: int) -> None:
    """Set random seed for numpy and torch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    """
    Single source of truth for all experiment parameters.
    Edit defaults here to try different training hyperparameters.
    """

    h5_path: str = os.path.join("data", "Raw Data", "20260311", "data_loader_saved.h5")
    # Change this one value to choose the default neural signal channel everywhere.
    signal_source: str = DEFAULT_SIGNAL_SOURCE
    out_dir: str = os.path.join("outputs", "runs_discrete_sac")
    device: str = "auto"
    seed: int = 0

    pca_dim: int = 6
    stack_frames: int = 5

    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 128
    updates: int = 10000
    warmup_samples: int = 1024
    replay_size: int = 200000

    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    hidden: int = 64
    target_entropy: float = float(-math.log(1.0 / 2.0) * 0.98)

    reward_on_action_only: bool = True
    reward_clip: float = 5.0

    ensemble_n: int = 10
    eval_every: int = 2000

    early_stop: bool = True
    es_min_steps: int = 4000
    es_window: int = 3
    es_patience: int = 2
    es_rel_improve_tol: float = 0.03
    es_critic_cv_tol: float = 0.12
    es_entropy_tol: float = 0.03

    target_mode: str = "mean_last"
    target_index: Optional[int] = None
    target_file: Optional[str] = None


def add_train_args(ap: argparse.ArgumentParser, defaults: Optional[TrainConfig] = None) -> None:
    """
    Build CLI from TrainConfig defaults.
    This keeps parser defaults aligned with config.py.
    """
    cfg = defaults or TrainConfig()

    ap.add_argument("--h5_path", type=str, default=cfg.h5_path)
    ap.add_argument("--signal_source", "--signal-source", type=str, default=cfg.signal_source, choices=SIGNAL_SOURCE_CHOICES)
    ap.add_argument("--out_dir", type=str, default=cfg.out_dir)
    ap.add_argument("--device", type=str, default=cfg.device)
    ap.add_argument("--seed", type=int, default=cfg.seed)

    ap.add_argument("--pca_dim", type=int, default=cfg.pca_dim)
    ap.add_argument("--stack_frames", type=int, default=cfg.stack_frames)

    ap.add_argument("--gamma", type=float, default=cfg.gamma)
    ap.add_argument("--tau", type=float, default=cfg.tau)
    ap.add_argument("--batch_size", type=int, default=cfg.batch_size)
    ap.add_argument("--updates", type=int, default=cfg.updates)
    ap.add_argument("--warmup_samples", type=int, default=cfg.warmup_samples)
    ap.add_argument("--replay_size", type=int, default=cfg.replay_size)

    ap.add_argument("--lr_actor", type=float, default=cfg.lr_actor)
    ap.add_argument("--lr_critic", type=float, default=cfg.lr_critic)
    ap.add_argument("--lr_alpha", type=float, default=cfg.lr_alpha)
    ap.add_argument("--hidden", type=int, default=cfg.hidden)
    ap.add_argument("--target_entropy", type=float, default=cfg.target_entropy)

    ap.add_argument("--reward_on_action_only", action=argparse.BooleanOptionalAction, default=cfg.reward_on_action_only)
    ap.add_argument("--reward_clip", type=float, default=cfg.reward_clip)

    ap.add_argument("--ensemble_n", type=int, default=cfg.ensemble_n)
    ap.add_argument("--eval_every", type=int, default=cfg.eval_every)

    ap.add_argument("--early_stop", action=argparse.BooleanOptionalAction, default=cfg.early_stop)
    ap.add_argument("--es_min_steps", type=int, default=cfg.es_min_steps)
    ap.add_argument("--es_window", type=int, default=cfg.es_window)
    ap.add_argument("--es_patience", type=int, default=cfg.es_patience)
    ap.add_argument("--es_rel_improve_tol", type=float, default=cfg.es_rel_improve_tol)
    ap.add_argument("--es_critic_cv_tol", type=float, default=cfg.es_critic_cv_tol)
    ap.add_argument("--es_entropy_tol", type=float, default=cfg.es_entropy_tol)

    ap.add_argument("--target_mode", type=str, default=cfg.target_mode, choices=TARGET_MODE_CHOICES)
    ap.add_argument("--target_index", type=int, default=cfg.target_index)
    ap.add_argument("--target_file", type=str, default=cfg.target_file)


def train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Convert argparse args to TrainConfig."""
    return TrainConfig(**vars(args))
