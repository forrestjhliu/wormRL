"""Preset CLI for the AVA denoise ablation.

Default behavior is plan-only. Pass --run to execute training jobs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sac.config import DEFAULT_TRAIN_CONFIG  # noqa: E402
from scripts.ablation import ablation as core  # noqa: E402


DEFAULT_H5_PATH = Path("data") / "Raw_Data" / "20260316_immobile_OptoAct_AWCON" / "w4" / "data_loader_saved.h5"
DEFAULT_OUT_ROOT = Path("outputs") / "runs" / "ablation" / "denoise_ava_mainline"
DEFAULT_AVA_ID = 47
DEFAULT_SEEDS = "0,1,2"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plan or run the thesis AVA denoise ablation. The fixed baseline is "
            "pca_dim=10, stack_frames=3, action_penalty_lambda=0.3, denoise=false."
        )
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute jobs. Omit this flag to write the plan and print commands only.",
    )
    parser.add_argument("--device", default=DEFAULT_TRAIN_CONFIG.device)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--h5-path", type=Path, default=DEFAULT_H5_PATH)
    parser.add_argument("--ava-id", type=int, default=DEFAULT_AVA_ID)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-lstdq",
        action="store_true",
        help="Do not run the lightweight LSTDQ evaluator after each training job.",
    )
    return parser


def build_core_argv(args: argparse.Namespace) -> List[str]:
    cfg = DEFAULT_TRAIN_CONFIG
    argv = [
        "--workflow",
        "mainline_split",
        "--no-default-axes",
        "--axis",
        "denoise_enabled=true",
        "--h5-path",
        str(args.h5_path),
        "--out-root",
        str(args.out_root),
        "--device",
        str(args.device),
        "--seeds",
        str(args.seeds),
        "--max-workers",
        str(args.max_workers),
        "--pca-dim",
        "10",
        "--stack-frames",
        "3",
        "--action-penalty-lambda",
        "0.3",
        "--target-mode",
        "ava",
        "--ava-id",
        str(args.ava_id),
        "--target-quantile",
        "0.95",
        "--distance-mode",
        "target_neuron",
        "--no-denoise-enabled",
        "--ensemble-n",
        str(cfg.ensemble_n),
        "--signal-source",
        cfg.signal_source,
        "--channel-index",
        str(cfg.channel_index),
        "--split-ratio",
        "0.70",
        "--fill-missing",
        "nan",
        "--no-run-fqe",
    ]
    if not args.no_lstdq:
        argv.append("--run-lstdq")
    if not args.run:
        argv.append("--dry-run")
    if args.overwrite:
        argv.append("--overwrite")
    return argv


def experiment_metadata(args: argparse.Namespace) -> dict:
    return {
        "name": "denoise_ava_mainline",
        "purpose": "Compare the raw-feature baseline against the same AVA SAC setup with denoising enabled.",
        "target_contract": {
            "target_mode": "ava",
            "ava_id": int(args.ava_id),
            "target_quantile": 0.95,
            "distance_mode": "target_neuron",
            "primary_online_metric": "Delta_i_AVA in closed-loop analysis",
            "offline_proxy_metric": "LSTDQ dataset_value_mean on normalized replay reward",
        },
        "fixed_baseline": {
            "pca_dim": 10,
            "stack_frames": 3,
            "action_penalty_lambda": 0.3,
            "denoise_enabled": False,
            "ensemble_n": int(DEFAULT_TRAIN_CONFIG.ensemble_n),
        },
        "ablation_axis": {"denoise_enabled": [False, True]},
        "paths": {
            "h5_path": str(args.h5_path),
            "out_root": str(args.out_root),
            "plan_json": str(Path(args.out_root) / "ablation_plan.json"),
            "summary_csv": str(Path(args.out_root) / "ablation_summary.csv"),
            "job_outputs": str(Path(args.out_root) / "<job_name>"),
        },
        "primary_summary_columns": [
            "name",
            "seed",
            "denoise_enabled",
            "train_pseudo_reward_hard_lift",
            "train_pseudo_reward_action1_ratio",
            "lstdq_dataset_value_mean",
            "lstdq_fit_bellman_mse",
            "lstdq_support_target_prob_recorded_action_mean",
        ],
        "notes": [
            "This preset does not claim biological causal control from offline OPE alone.",
            "Use closed-loop AVA analysis to report Delta_i_AVA when real closed-loop output is available.",
        ],
    }


def main() -> None:
    args = build_parser().parse_args()
    core_parser = core.build_parser()
    core_args = core_parser.parse_args(build_core_argv(args))
    core_args.experiment_metadata = experiment_metadata(args)
    core.run_ablation(core_args)


if __name__ == "__main__":
    main()
