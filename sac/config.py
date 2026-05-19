import argparse
import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


DEFAULT_TARGET_MODE: str = "post_light_mean"
TARGET_MODE_CHOICES = (DEFAULT_TARGET_MODE, "mean_last", "from_index", "from_file", "ava")
DISTANCE_MODE_CHOICES = ("euclidean", "target_neuron")
SIGNAL_SOURCE_CHOICES = ("green", "red", "ratio")
DEFAULT_SIGNAL_SOURCE = "green"
RAW_SIGNAL_FIELD = "all_raw_signals"
SIGNAL_FIELD_CHOICES = (RAW_SIGNAL_FIELD,)
DEFAULT_CHANNEL_INDEX: int = 1

fps: float = 1.0

# post_light_mean averages frames at offsets relative to each light event end.
# 0 = the final light-on frame; 1 = the first frame after the light turns off.
DEFAULT_TARGET_POST_LIGHT_FRAME_START: int = int(6 * fps)
DEFAULT_TARGET_POST_LIGHT_FRAME_END: int = int(12 * fps)
# Legacy alias: old code used 1..DEFAULT_TARGET_POST_LIGHT_FRAMES.
DEFAULT_TARGET_POST_LIGHT_FRAMES: int = DEFAULT_TARGET_POST_LIGHT_FRAME_END

DEFAULT_TARGET_ENTROPY: float = 0.4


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

    h5_path: str = r"E:\Ikrma\20260519_closedloop_wormRL\realtime_results\post_analyze_train_20260519_17-39-46\data_loader_saved.h5"
    signal_source: str = DEFAULT_SIGNAL_SOURCE
    channel_index: int = DEFAULT_CHANNEL_INDEX
    out_dir: str = os.path.join("outputs", "runs_discrete_sac")
    device: str = "auto"
    seed: int = 0
    fps: float = fps

    pca_dim: int = 10
    stack_frames: int = int(3 * fps)

    gamma: float = 0.99 ** (1 / fps)
    tau: float = 0.005
    batch_size: int = 128
    updates: int = 16000


    warmup_samples: int = 1024
    replay_size: int = 200000

    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    hidden: int = 64
    target_entropy: float = DEFAULT_TARGET_ENTROPY

    reward_on_action_only: bool = True
    reward_clip: float = 5.0
    action_penalty_lambda: float = 0.05

    ensemble_n: int = 20
    eval_every: int = 500

    early_stop: bool = True
    es_min_steps: int = 4000
    es_window: int = 3
    es_patience: int = 2
    es_rel_improve_tol: float = 0.03
    es_critic_cv_tol: float = 0.12
    es_entropy_tol: float = 0.03

    target_mode: str = DEFAULT_TARGET_MODE
    target_index: Optional[int] = None
    target_file: Optional[str] = None
    ava_id: Optional[int] = None
    target_quantile: float = 0.95
    distance_mode: str = "euclidean"
    target_post_light_frames: int = DEFAULT_TARGET_POST_LIGHT_FRAMES
    analysis_event_before_frames: int = int(3 * fps)
    analysis_event_after_frames: int = int(5 * fps)

    denoise_enabled: bool = False
    denoise_median_kernel: int = int(7 * fps)
    denoise_savgol_window: int = int(11 * fps)
    denoise_savgol_polyorder: int = 3

    inference_guard_enabled: bool = True
    light_pulse_ms: int = int(1000 / fps)
    inference_duty_window_frames: int = int(60 * fps)
    inference_max_duty_cycle: float = 1.0


DEFAULT_TRAIN_CONFIG = TrainConfig()


def add_train_args(ap: argparse.ArgumentParser, defaults: Optional[TrainConfig] = None) -> None:
    """
    Build CLI from TrainConfig defaults.
    This keeps parser defaults aligned with config.py.
    """
    cfg = defaults or DEFAULT_TRAIN_CONFIG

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
    ap.add_argument("--action_penalty_lambda", type=float, default=cfg.action_penalty_lambda)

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
    ap.add_argument("--ava_id", type=int, default=cfg.ava_id)
    ap.add_argument("--target_quantile", type=float, default=cfg.target_quantile)
    ap.add_argument("--distance_mode", type=str, default=cfg.distance_mode, choices=DISTANCE_MODE_CHOICES)
    ap.add_argument("--analysis_event_before_frames", type=int, default=cfg.analysis_event_before_frames)
    ap.add_argument("--analysis_event_after_frames", type=int, default=cfg.analysis_event_after_frames)
    ap.add_argument("--denoise_enabled", action=argparse.BooleanOptionalAction, default=cfg.denoise_enabled)
    ap.add_argument("--denoise_median_kernel", type=int, default=cfg.denoise_median_kernel)
    ap.add_argument("--denoise_savgol_window", type=int, default=cfg.denoise_savgol_window)
    ap.add_argument("--denoise_savgol_polyorder", type=int, default=cfg.denoise_savgol_polyorder)


def train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Convert argparse args to TrainConfig."""
    return TrainConfig(**vars(args))
