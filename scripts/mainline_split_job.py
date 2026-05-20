"""CLI wrapper for sac.mainline_replay.run_mainline_split.

This keeps ablation orchestration in scripts/ without adding an argparse
surface to the core replay module.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sac.config import (
    DEFAULT_TRAIN_CONFIG,
    DISTANCE_MODE_CHOICES,
    RAW_SIGNAL_FIELD,
    SIGNAL_FIELD_CHOICES,
    SIGNAL_SOURCE_CHOICES,
    TARGET_MODE_CHOICES,
)
from sac.mainline_replay import run_mainline_split


def build_parser() -> argparse.ArgumentParser:
    cfg = DEFAULT_TRAIN_CONFIG
    parser = argparse.ArgumentParser(description="Run one train/validation mainline split job.")
    parser.add_argument("--h5_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--signal_source", default=cfg.signal_source, choices=SIGNAL_SOURCE_CHOICES)
    parser.add_argument("--signal_field", default=RAW_SIGNAL_FIELD, choices=SIGNAL_FIELD_CHOICES)
    parser.add_argument("--output_channel_sources", default=None)
    parser.add_argument("--fill_missing", default="nan", choices=("nan", "zero", "ffill"))
    parser.add_argument("--limit_frames", type=int, default=0)
    parser.add_argument("--split_ratio", type=float, default=0.70)
    parser.add_argument("--channel_index", type=int, default=cfg.channel_index)
    parser.add_argument("--action_threshold", type=float, default=0.5)

    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--pca_dim", type=int, default=cfg.pca_dim)
    parser.add_argument("--action_penalty_lambda", type=float, default=cfg.action_penalty_lambda)
    parser.add_argument("--stack_frames", type=int, default=cfg.stack_frames)
    parser.add_argument("--gamma", type=float, default=cfg.gamma)
    parser.add_argument("--tau", type=float, default=cfg.tau)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--updates", type=int, default=cfg.updates)
    parser.add_argument("--warmup_samples", type=int, default=cfg.warmup_samples)
    parser.add_argument("--replay_size", type=int, default=cfg.replay_size)
    parser.add_argument("--lr_actor", type=float, default=cfg.lr_actor)
    parser.add_argument("--lr_critic", type=float, default=cfg.lr_critic)
    parser.add_argument("--lr_alpha", type=float, default=cfg.lr_alpha)
    parser.add_argument("--hidden", type=int, default=cfg.hidden)
    parser.add_argument("--target_entropy", type=float, default=cfg.target_entropy)
    parser.add_argument("--reward_on_action_only", action=argparse.BooleanOptionalAction, default=cfg.reward_on_action_only)
    parser.add_argument("--reward_clip", type=float, default=cfg.reward_clip)
    parser.add_argument("--ensemble_n", type=int, default=3)
    parser.add_argument("--eval_every", type=int, default=cfg.eval_every)
    parser.add_argument("--early_stop", action=argparse.BooleanOptionalAction, default=cfg.early_stop)
    parser.add_argument("--es_min_steps", type=int, default=cfg.es_min_steps)
    parser.add_argument("--es_window", type=int, default=cfg.es_window)
    parser.add_argument("--es_patience", type=int, default=cfg.es_patience)
    parser.add_argument("--es_rel_improve_tol", type=float, default=cfg.es_rel_improve_tol)
    parser.add_argument("--es_critic_cv_tol", type=float, default=cfg.es_critic_cv_tol)
    parser.add_argument("--es_entropy_tol", type=float, default=cfg.es_entropy_tol)
    parser.add_argument("--target_mode", default=cfg.target_mode, choices=TARGET_MODE_CHOICES)
    parser.add_argument("--target_index", type=int, default=cfg.target_index)
    parser.add_argument("--target_file", default=cfg.target_file)
    parser.add_argument("--ava_id", type=int, default=cfg.ava_id)
    parser.add_argument("--target_quantile", type=float, default=cfg.target_quantile)
    parser.add_argument("--distance_mode", default=cfg.distance_mode, choices=DISTANCE_MODE_CHOICES)
    parser.add_argument("--denoise_enabled", action=argparse.BooleanOptionalAction, default=cfg.denoise_enabled)
    parser.add_argument("--denoise_median_kernel", type=int, default=cfg.denoise_median_kernel)
    parser.add_argument("--denoise_savgol_window", type=int, default=cfg.denoise_savgol_window)
    parser.add_argument("--denoise_savgol_polyorder", type=int, default=cfg.denoise_savgol_polyorder)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_mainline_split(
        h5_path=Path(args.h5_path),
        out_dir=Path(args.out_dir),
        signal_source=args.signal_source,
        signal_field=args.signal_field,
        output_channel_sources=args.output_channel_sources,
        fill_missing=args.fill_missing,
        limit_frames=args.limit_frames,
        split_ratio=args.split_ratio,
        channel_index=args.channel_index,
        denoise_enabled=args.denoise_enabled,
        denoise_median_kernel=args.denoise_median_kernel,
        denoise_savgol_window=args.denoise_savgol_window,
        denoise_savgol_polyorder=args.denoise_savgol_polyorder,
        device=args.device,
        seed=args.seed,
        pca_dim=args.pca_dim,
        stack_frames=args.stack_frames,
        updates=args.updates,
        batch_size=args.batch_size,
        warmup_samples=args.warmup_samples,
        replay_size=args.replay_size,
        ensemble_n=args.ensemble_n,
        eval_every=args.eval_every,
        hidden=args.hidden,
        gamma=args.gamma,
        tau=args.tau,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        lr_alpha=args.lr_alpha,
        target_entropy=args.target_entropy,
        reward_on_action_only=args.reward_on_action_only,
        reward_clip=args.reward_clip,
        action_penalty_lambda=args.action_penalty_lambda,
        target_mode=args.target_mode,
        target_index=args.target_index,
        target_file=args.target_file,
        ava_id=args.ava_id,
        target_quantile=args.target_quantile,
        distance_mode=args.distance_mode,
        action_threshold=args.action_threshold,
    )


if __name__ == "__main__":
    main()
