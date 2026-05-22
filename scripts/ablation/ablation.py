"""Run one-factor-at-a-time ablations for offline SAC.

The script runs one baseline and then varies each requested hyperparameter
independently. This avoids a full grid while still producing a tidy comparison
table with one row per run and one column per important hyperparameter.

Examples:
    pixi run python -m scripts.ablation.ablation --device cuda:0 --max-workers 3

    pixi run python -m scripts.ablation.ablation ^
      --pca-dims 3,4,6,8 ^
      --penalty-lambdas 0,2,4,8 ^
      --axis stack_frames=3,5,7 ^
      --axis target_entropy=0.2,0.4,0.8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sac.config import (  # noqa: E402
    DEFAULT_TRAIN_CONFIG,
    DISTANCE_MODE_CHOICES,
    RAW_SIGNAL_FIELD,
    SIGNAL_FIELD_CHOICES,
    SIGNAL_SOURCE_CHOICES,
    TARGET_MODE_CHOICES,
)


DEFAULT_PCA_DIMS = "3,4,6,8"
DEFAULT_PENALTY_LAMBDAS = "0,2,4,8"
DEFAULT_OUT_ROOT = Path("outputs") / "ablation_ofat"
WORKFLOW_CHOICES = ("train_sac", "mainline_split")

TRAIN_VALUE_KEYS = (
    "pca_dim",
    "action_penalty_lambda",
    "stack_frames",
    "gamma",
    "tau",
    "batch_size",
    "updates",
    "warmup_samples",
    "replay_size",
    "lr_actor",
    "lr_critic",
    "lr_alpha",
    "hidden",
    "target_entropy",
    "reward_clip",
    "ensemble_n",
    "eval_every",
    "es_min_steps",
    "es_window",
    "es_patience",
    "es_rel_improve_tol",
    "es_critic_cv_tol",
    "es_entropy_tol",
    "denoise_median_kernel",
    "denoise_savgol_window",
    "denoise_savgol_polyorder",
)

TRAIN_BOOL_KEYS = (
    "reward_on_action_only",
    "early_stop",
    "denoise_enabled",
)

SUMMARY_PARAM_KEYS = (
    "pca_dim",
    "action_penalty_lambda",
    "stack_frames",
    "gamma",
    "target_entropy",
    "reward_clip",
    "batch_size",
    "updates",
    "hidden",
    "ensemble_n",
    "eval_every",
    "early_stop",
    "denoise_enabled",
)

PARAM_ALIASES = {
    "pca_dim": "pc",
    "action_penalty_lambda": "lambda",
    "stack_frames": "stack",
    "target_entropy": "entropy",
    "reward_clip": "clip",
    "batch_size": "batch",
    "updates": "updates",
    "hidden": "hidden",
    "ensemble_n": "ensemble",
}


@dataclass(frozen=True)
class AxisSpec:
    name: str
    values: Tuple[Any, ...]


@dataclass(frozen=True)
class AblationJob:
    name: str
    ablation_param: str
    ablation_value: str
    axis_index: int
    seed: int
    out_dir: str
    train_params: Dict[str, Any]


def parse_int_list(raw: str) -> List[int]:
    values: List[int] = []
    for token in str(raw).replace(",", " ").split():
        value = int(token)
        if value <= 0:
            raise argparse.ArgumentTypeError(f"integer values must be > 0, got {value}")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return values


def parse_float_list(raw: str) -> List[float]:
    values: List[float] = []
    for token in str(raw).replace(",", " ").split():
        value = float(token)
        if not math.isfinite(value):
            raise argparse.ArgumentTypeError(f"non-finite value: {token}")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("expected at least one float")
    return values


def parse_seed_list(raw: str) -> List[int]:
    values = [int(token) for token in str(raw).replace(",", " ").split()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one seed")
    return values


def parse_bool(raw: str) -> bool:
    value = str(raw).strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected boolean value, got {raw!r}")


def parse_typed_value(raw: str, baseline: Any) -> Any:
    if isinstance(baseline, bool):
        return parse_bool(raw)
    if isinstance(baseline, int) and not isinstance(baseline, bool):
        value = int(raw)
        if value <= 0:
            raise argparse.ArgumentTypeError(f"integer values must be > 0, got {value}")
        return value
    if isinstance(baseline, float):
        value = float(raw)
        if not math.isfinite(value):
            raise argparse.ArgumentTypeError(f"non-finite value: {raw}")
        return value
    return str(raw)


def parse_axis(raw: str, baseline_params: Dict[str, Any]) -> AxisSpec:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            f"axis must look like name=v1,v2,...; got {raw!r}"
        )
    name_raw, values_raw = raw.split("=", 1)
    name = name_raw.strip().lstrip("-").replace("-", "_")
    if name not in baseline_params:
        allowed = ", ".join(sorted(baseline_params.keys()))
        raise argparse.ArgumentTypeError(f"unknown ablation axis {name!r}; allowed: {allowed}")
    tokens = [token for token in values_raw.replace(",", " ").split() if token]
    if not tokens:
        raise argparse.ArgumentTypeError(f"axis {name!r} has no values")
    values = tuple(parse_typed_value(token, baseline_params[name]) for token in tokens)
    return AxisSpec(name=name, values=values)


def resolve_project_path(path: Path | str) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def value_slug(value: Any) -> str:
    return (
        format_value(value)
        .replace("-", "m")
        .replace("+", "")
        .replace(".", "p")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "")
    )


def param_label(name: str) -> str:
    return PARAM_ALIASES.get(name, name)


def values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-12
    return left == right


def json_load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as reader:
        return json.load(reader)


def json_dump(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as writer:
        json.dump(payload, writer, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as writer:
        writer.write(json.dumps(payload, ensure_ascii=False) + "\n")


def cmd_to_text(cmd: Sequence[str]) -> str:
    return subprocess.list2cmdline([str(x) for x in cmd])


def split_extra_args(raw: str) -> List[str]:
    return shlex.split(str(raw), posix=True) if str(raw).strip() else []


def bool_flag(name: str, value: bool) -> str:
    return f"--{name}" if bool(value) else f"--no-{name}"


def base_train_params(args: argparse.Namespace) -> Dict[str, Any]:
    params = {key: getattr(args, key) for key in TRAIN_VALUE_KEYS}
    params.update({key: getattr(args, key) for key in TRAIN_BOOL_KEYS})
    return params


def build_axes(args: argparse.Namespace, baseline_params: Dict[str, Any]) -> List[AxisSpec]:
    axes: List[AxisSpec] = []
    if not args.no_default_axes:
        axes.append(AxisSpec("pca_dim", tuple(parse_int_list(args.pca_dims))))
        axes.append(
            AxisSpec(
                "action_penalty_lambda",
                tuple(parse_float_list(args.penalty_lambdas)),
            )
        )
    for raw_axis in args.axis:
        axes.append(parse_axis(raw_axis, baseline_params))
    return axes


def build_job_name(
    ablation_param: str,
    ablation_value: Any,
    seed: int,
    include_seed: bool,
) -> str:
    if ablation_param == "baseline":
        name = "baseline"
    else:
        name = f"{param_label(ablation_param)}_{value_slug(ablation_value)}"
    if include_seed:
        name += f"_seed{int(seed)}"
    return name


def build_jobs(args: argparse.Namespace) -> Tuple[List[AblationJob], List[AxisSpec]]:
    baseline_params = base_train_params(args)
    axes = build_axes(args, baseline_params)
    seeds = parse_seed_list(args.seeds)
    out_root = resolve_project_path(args.out_root)
    include_seed = len(seeds) > 1

    jobs: List[AblationJob] = []
    seen_out_dirs = set()

    for seed in seeds:
        if args.include_baseline:
            params = dict(baseline_params)
            name = build_job_name("baseline", "baseline", seed, include_seed)
            out_dir = str((out_root / name).resolve())
            jobs.append(
                AblationJob(
                    name=name,
                    ablation_param="baseline",
                    ablation_value="baseline",
                    axis_index=-1,
                    seed=int(seed),
                    out_dir=out_dir,
                    train_params=params,
                )
            )
            seen_out_dirs.add(out_dir)

        for axis_index, axis in enumerate(axes):
            baseline_value = baseline_params[axis.name]
            for value in axis.values:
                if args.include_baseline and values_equal(value, baseline_value):
                    continue

                params = dict(baseline_params)
                params[axis.name] = value
                name = build_job_name(axis.name, value, seed, include_seed)
                out_dir = str((out_root / name).resolve())
                if out_dir in seen_out_dirs:
                    continue
                seen_out_dirs.add(out_dir)
                jobs.append(
                    AblationJob(
                        name=name,
                        ablation_param=axis.name,
                        ablation_value=format_value(value),
                        axis_index=int(axis_index),
                        seed=int(seed),
                        out_dir=out_dir,
                        train_params=params,
                    )
                )
    return jobs, axes


def build_train_command(job: AblationJob, args: argparse.Namespace) -> List[str]:
    p = job.train_params
    if args.workflow == "mainline_split":
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "mainline_split_job.py"),
            "--h5_path",
            str(resolve_project_path(args.h5_path)),
            "--signal_source",
            str(args.signal_source),
            "--out_dir",
            str(job.out_dir),
            "--device",
            str(args.device),
            "--seed",
            str(job.seed),
            "--split_ratio",
            str(args.split_ratio),
            "--channel_index",
            str(args.channel_index),
            "--signal_field",
            str(args.signal_field),
            "--fill_missing",
            str(args.fill_missing),
            "--limit_frames",
            str(args.limit_frames),
            "--action_threshold",
            str(args.action_threshold),
        ]
        if args.output_channel_sources:
            cmd.extend(["--output_channel_sources", str(args.output_channel_sources)])
    else:
        cmd = [
            sys.executable,
            "-m",
            "sac.train_sac",
            "--h5_path",
            str(resolve_project_path(args.h5_path)),
            "--signal_source",
            str(args.signal_source),
            "--out_dir",
            str(job.out_dir),
            "--device",
            str(args.device),
            "--seed",
            str(job.seed),
        ]
    for key in TRAIN_VALUE_KEYS:
        cmd.extend([f"--{key}", str(p[key])])
    for key in TRAIN_BOOL_KEYS:
        cmd.append(bool_flag(key, bool(p[key])))
    cmd.extend(["--target_mode", str(args.target_mode)])
    if args.target_index is not None:
        cmd.extend(["--target_index", str(args.target_index)])
    if args.target_file:
        cmd.extend(["--target_file", str(resolve_project_path(args.target_file))])
    if args.ava_id is not None:
        cmd.extend(["--ava_id", str(args.ava_id)])
    cmd.extend(["--target_quantile", str(args.target_quantile)])
    cmd.extend(["--distance_mode", str(args.distance_mode)])
    cmd.extend(split_extra_args(args.train_extra_args))
    return cmd


def build_fqe_command(job: AblationJob, args: argparse.Namespace) -> List[str]:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "fqe.py"),
        "--run-dir",
        str(job.out_dir),
        "--checkpoint-subdir",
        str(args.fqe_checkpoint_subdir),
        "--output-json",
        str(Path(job.out_dir) / "fqe_summary.json"),
        "--device",
        str(args.fqe_device or args.device),
        "--max-agents",
        str(int(job.train_params["ensemble_n"])),
        "--n-estimators",
        str(args.fqe_estimators),
        "--updates",
        str(args.fqe_updates),
        "--batch-size",
        str(args.fqe_batch_size),
        "--lr",
        str(args.fqe_lr),
        "--tau",
        str(args.fqe_tau),
        "--val-fraction",
        str(args.fqe_val_fraction),
        "--seed",
        str(int(args.fqe_seed_offset) + int(job.seed)),
        "--initial-state-count",
        str(args.fqe_initial_state_count),
    ]
    if args.fqe_hidden is not None:
        cmd.extend(["--hidden", str(args.fqe_hidden)])
    cmd.extend(split_extra_args(args.fqe_extra_args))
    return cmd


def build_lstdq_command(job: AblationJob, args: argparse.Namespace) -> List[str]:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "ablation" / "lstdq.py"),
        "--run-dir",
        str(job.out_dir),
        "--checkpoint-subdir",
        str(args.lstdq_checkpoint_subdir),
        "--output-json",
        str(Path(job.out_dir) / "lstdq_summary.json"),
        "--device",
        str(args.lstdq_device or args.device),
        "--max-agents",
        str(int(job.train_params["ensemble_n"])),
        "--ridge",
        str(args.lstdq_ridge),
        "--policy-batch-size",
        str(args.lstdq_policy_batch_size),
        "--initial-state-count",
        str(args.lstdq_initial_state_count),
    ]
    cmd.extend(split_extra_args(args.lstdq_extra_args))
    return cmd


def run_subprocess(cmd: Sequence[str], log_path: Path) -> Dict[str, Any]:
    started = time.monotonic()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("$ " + cmd_to_text(cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(
            [str(x) for x in cmd],
            cwd=str(PROJECT_ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    elapsed = time.monotonic() - started
    return {
        "returncode": int(proc.returncode),
        "seconds": float(elapsed),
        "log_path": str(log_path),
        "command": [str(x) for x in cmd],
    }


def add_flat(row: Dict[str, Any], prefix: str, data: Optional[Dict[str, Any]], keys: Iterable[str]) -> None:
    if not data:
        return
    for key in keys:
        value = data.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            row[f"{prefix}{key}"] = value


def aggregate_job(job: AblationJob, status: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = Path(job.out_dir)
    ensemble = json_load(out_dir / "ensemble_summary.json")
    dataset = json_load(out_dir / "dataset_stats.json")
    split_summary = json_load(out_dir / "summary.json")
    fqe = json_load(out_dir / "fqe_summary.json")
    lstdq = json_load(out_dir / "lstdq_summary.json")

    row: Dict[str, Any] = {
        "name": job.name,
        "ablation_param": job.ablation_param,
        "ablation_value": job.ablation_value,
        "axis_index": int(job.axis_index),
        "seed": int(job.seed),
        "out_dir": str(out_dir),
        "status": status.get("status"),
        "train_status": status.get("train_status"),
        "fqe_status": status.get("fqe_status"),
        "lstdq_status": status.get("lstdq_status"),
        "train_returncode": status.get("train", {}).get("returncode"),
        "fqe_returncode": status.get("fqe", {}).get("returncode"),
        "lstdq_returncode": status.get("lstdq", {}).get("returncode"),
        "train_seconds": status.get("train", {}).get("seconds"),
        "fqe_seconds": status.get("fqe", {}).get("seconds"),
        "lstdq_seconds": status.get("lstdq", {}).get("seconds"),
        "train_log": status.get("train", {}).get("log_path"),
        "fqe_log": status.get("fqe", {}).get("log_path"),
        "lstdq_log": status.get("lstdq", {}).get("log_path"),
    }
    for key in SUMMARY_PARAM_KEYS:
        row[key] = job.train_params.get(key)
    if isinstance(split_summary, dict):
        prediction = split_summary.get("prediction", {})
        validation_frequency = split_summary.get("validation_frequency", {})
        add_flat(
            row,
            "split_",
            split_summary,
            [
                "total_frames",
                "train_frames",
                "test_frames",
                "split_ratio",
                "train_recorded_light_on_ratio",
                "test_recorded_light_on_ratio",
                "mean_message_coverage",
                "median_message_coverage",
            ],
        )
        add_flat(
            row,
            "val_",
            prediction,
            [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "pred_light_on_ratio",
                "recorded_light_on_ratio",
                "mean_p_light_on",
                "test_frames",
                "test_ready_frames",
            ],
        )
        add_flat(
            row,
            "valfreq_",
            validation_frequency,
            [
                "pred_light_frame_ratio",
                "pred_light_duration_ratio",
                "pred_light_frames",
                "frames",
            ],
        )
        ensemble = split_summary.get("train", ensemble)
        dataset = split_summary.get("replay", dataset)

    add_flat(
        row,
        "train_",
        ensemble,
        [
            "ensemble_mean_prob_action1",
            "ensemble_vote_action1_ratio",
            "valid_states",
            "pseudo_reward_eval_steps",
            "pseudo_reward_soft_raw",
            "pseudo_reward_hard_raw",
            "pseudo_reward_soft_lift",
            "pseudo_reward_hard_lift",
            "pseudo_reward_action1_ratio",
            "pseudo_reward_action1_count",
            "pseudo_reward_conditional_raw_mean",
            "pseudo_reward_conditional_lift_mean",
            "pseudo_reward_positive_pick_ratio",
            "pseudo_reward_raw_mean",
            "pseudo_reward_raw_std",
        ],
    )
    add_flat(
        row,
        "replay_",
        dataset,
        [
            "transitions",
            "reward_mean",
            "reward_std",
            "reward_norm_mean",
            "reward_norm_std",
            "start_index",
            "end_index_exclusive",
            "horizon",
        ],
    )
    pseudo_ref = dataset.get("pseudo_reward_eval", {}) if isinstance(dataset, dict) else {}
    add_flat(
        row,
        "recorded_",
        pseudo_ref,
        [
            "recorded_pseudo_reward_soft_lift",
            "recorded_pseudo_reward_hard_lift",
            "recorded_pseudo_reward_action1_ratio",
            "recorded_pseudo_reward_action1_count",
            "recorded_pseudo_reward_positive_pick_ratio",
        ],
    )

    if isinstance(fqe, dict):
        fqe_block = fqe.get("fqe", {})
        support = fqe.get("support", {})
        replay = fqe.get("replay", {})
        dataset_values = fqe_block.get("dataset_state_distribution", {})
        initial_values = fqe_block.get("initial_state_window", {})
        add_flat(
            row,
            "fqe_dataset_",
            dataset_values,
            ["value_mean", "value_std_over_states", "value_std_over_estimators"],
        )
        add_flat(
            row,
            "fqe_initial_",
            initial_values,
            ["count", "value_mean", "value_std_over_states", "value_std_over_estimators"],
        )
        add_flat(
            row,
            "fqe_support_",
            support,
            [
                "recorded_action1_ratio",
                "target_hard_action1_ratio",
                "target_mean_prob_action1",
                "target_prob_recorded_action_mean",
                "target_prob_recorded_action_p10",
                "target_recorded_disagreement_rate",
            ],
        )
        add_flat(
            row,
            "fqe_replay_",
            replay,
            [
                "recorded_discounted_return_normalized",
                "recorded_average_reward_normalized",
                "samples",
            ],
        )
        warnings = support.get("support_warnings", [])
        if isinstance(warnings, list):
            row["fqe_support_warning_count"] = len(warnings)
            row["fqe_support_warnings"] = " | ".join(str(x) for x in warnings)
    if isinstance(lstdq, dict):
        lstdq_block = lstdq.get("lstdq", {})
        support = lstdq.get("support", {})
        replay = lstdq.get("replay", {})
        dataset_values = lstdq_block.get("dataset_state_distribution", {})
        initial_values = lstdq_block.get("initial_state_window", {})
        fit = lstdq_block.get("fit", {})
        add_flat(
            row,
            "lstdq_dataset_",
            dataset_values,
            [
                "value_mean",
                "value_std_over_states",
                "q_action0_mean",
                "q_action1_mean",
                "q_action1_minus_action0_mean",
            ],
        )
        add_flat(
            row,
            "lstdq_initial_",
            initial_values,
            [
                "count",
                "value_mean",
                "value_std_over_states",
                "q_action0_mean",
                "q_action1_mean",
                "q_action1_minus_action0_mean",
            ],
        )
        add_flat(
            row,
            "lstdq_fit_",
            fit,
            ["feature_dim", "condition_number", "bellman_mse", "bellman_mae", "theta_l2"],
        )
        add_flat(
            row,
            "lstdq_support_",
            support,
            [
                "recorded_action1_ratio",
                "target_hard_action1_ratio",
                "target_mean_prob_action1",
                "target_prob_recorded_action_mean",
                "target_prob_recorded_action_p10",
                "target_recorded_disagreement_rate",
            ],
        )
        add_flat(
            row,
            "lstdq_replay_",
            replay,
            [
                "recorded_discounted_return_normalized",
                "recorded_average_reward_normalized",
                "samples",
            ],
        )
        warnings = support.get("support_warnings", [])
        if isinstance(warnings, list):
            row["lstdq_support_warning_count"] = len(warnings)
            row["lstdq_support_warnings"] = " | ".join(str(x) for x in warnings)
    return row


def write_summary_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preferred = [
        "name",
        "ablation_param",
        "ablation_value",
        "seed",
        "status",
        "train_status",
        "fqe_status",
        "lstdq_status",
        *SUMMARY_PARAM_KEYS,
        "train_pseudo_reward_hard_lift",
        "train_pseudo_reward_soft_lift",
        "train_ensemble_vote_action1_ratio",
        "train_ensemble_mean_prob_action1",
        "val_f1",
        "val_accuracy",
        "val_pred_light_on_ratio",
        "val_recorded_light_on_ratio",
        "valfreq_pred_light_duration_ratio",
        "recorded_recorded_pseudo_reward_hard_lift",
        "recorded_recorded_pseudo_reward_action1_ratio",
        "fqe_dataset_value_mean",
        "fqe_initial_value_mean",
        "fqe_dataset_value_std_over_estimators",
        "fqe_support_recorded_action1_ratio",
        "fqe_support_target_hard_action1_ratio",
        "fqe_support_target_prob_recorded_action_mean",
        "fqe_support_warning_count",
        "lstdq_dataset_value_mean",
        "lstdq_initial_value_mean",
        "lstdq_dataset_q_action1_minus_action0_mean",
        "lstdq_fit_bellman_mse",
        "lstdq_fit_condition_number",
        "lstdq_support_recorded_action1_ratio",
        "lstdq_support_target_hard_action1_ratio",
        "lstdq_support_target_prob_recorded_action_mean",
        "lstdq_support_warning_count",
        "out_dir",
        "train_log",
        "fqe_log",
        "lstdq_log",
    ]
    all_keys = {key for row in rows for key in row.keys()}
    fieldnames = [key for key in preferred if key in all_keys]
    fieldnames.extend(sorted(all_keys.difference(fieldnames)))
    with path.open("w", encoding="utf-8", newline="") as writer:
        csv_writer = csv.DictWriter(writer, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def run_one_job(job: AblationJob, args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(job.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status: Dict[str, Any] = {
        "job": asdict(job),
        "status": "started",
        "train_status": "pending",
        "fqe_status": "disabled" if not args.run_fqe else "pending",
        "lstdq_status": "disabled" if not args.run_lstdq else "pending",
    }

    train_summary = out_dir / "ensemble_summary.json"
    fqe_summary = out_dir / "fqe_summary.json"
    lstdq_summary = out_dir / "lstdq_summary.json"

    try:
        if train_summary.exists() and not args.overwrite:
            status["train_status"] = "skipped_existing"
        else:
            train_cmd = build_train_command(job, args)
            train_result = run_subprocess(train_cmd, out_dir / "train.log")
            status["train"] = train_result
            status["train_status"] = "ok" if train_result["returncode"] == 0 else "failed"
            if train_result["returncode"] != 0:
                status["status"] = "failed_train"
                json_dump(out_dir / "ablation_job_status.json", status)
                return status

        if args.run_fqe:
            if fqe_summary.exists() and not args.overwrite:
                status["fqe_status"] = "skipped_existing"
            else:
                fqe_cmd = build_fqe_command(job, args)
                fqe_result = run_subprocess(fqe_cmd, out_dir / "fqe.log")
                status["fqe"] = fqe_result
                status["fqe_status"] = "ok" if fqe_result["returncode"] == 0 else "failed"
                if fqe_result["returncode"] != 0:
                    status["status"] = "failed_fqe"
                    json_dump(out_dir / "ablation_job_status.json", status)
                    return status

        if args.run_lstdq:
            if lstdq_summary.exists() and not args.overwrite:
                status["lstdq_status"] = "skipped_existing"
            else:
                lstdq_cmd = build_lstdq_command(job, args)
                lstdq_result = run_subprocess(lstdq_cmd, out_dir / "lstdq.log")
                status["lstdq"] = lstdq_result
                status["lstdq_status"] = "ok" if lstdq_result["returncode"] == 0 else "failed"
                if lstdq_result["returncode"] != 0:
                    status["status"] = "failed_lstdq"
                    json_dump(out_dir / "ablation_job_status.json", status)
                    return status

        status["status"] = "ok"
        json_dump(out_dir / "ablation_job_status.json", status)
        return status
    except Exception as exc:
        status["status"] = "error"
        status["error"] = repr(exc)
        json_dump(out_dir / "ablation_job_status.json", status)
        return status


def build_parser() -> argparse.ArgumentParser:
    defaults = DEFAULT_TRAIN_CONFIG
    parser = argparse.ArgumentParser(
        description="Run one-factor-at-a-time ablations for offline SAC.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--pca-dims", default=DEFAULT_PCA_DIMS, help="PCA dim column values.")
    parser.add_argument("--penalty-lambdas", default=DEFAULT_PENALTY_LAMBDAS, help="Penalty lambda column values.")
    parser.add_argument(
        "--axis",
        action="append",
        default=[],
        help="Additional one-factor axis, e.g. stack_frames=3,5,7. Repeatable.",
    )
    parser.add_argument("--no-default-axes", action="store_true", help="Use only axes passed by --axis.")
    parser.add_argument("--seeds", default=str(defaults.seed), help="Comma/space separated training seeds.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--workflow", default="train_sac", choices=WORKFLOW_CHOICES)
    parser.add_argument("--split-ratio", type=float, default=0.70)
    parser.add_argument("--channel-index", type=int, default=defaults.channel_index)
    parser.add_argument("--signal-field", default=RAW_SIGNAL_FIELD, choices=SIGNAL_FIELD_CHOICES)
    parser.add_argument("--output-channel-sources", default=None)
    parser.add_argument("--fill-missing", default="nan", choices=("nan", "zero", "ffill"))
    parser.add_argument("--limit-frames", type=int, default=0)
    parser.add_argument("--action-threshold", type=float, default=0.5)
    parser.add_argument("--max-workers", type=int, default=3, help="Parallel jobs. Use 1 if GPU memory is tight.")
    parser.add_argument("--ensemble-n", type=int, default=3, help="Vectorized SAC ensemble size per run.")
    parser.add_argument("--include-baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Write the plan and print commands without running.")
    parser.add_argument("--overwrite", action="store_true", help="Rerun jobs even if summary files already exist.")

    parser.add_argument("--h5-path", type=Path, default=Path(defaults.h5_path))
    parser.add_argument("--signal-source", default=defaults.signal_source, choices=SIGNAL_SOURCE_CHOICES)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--pca-dim", type=int, default=defaults.pca_dim, help="Baseline PCA dimension.")
    parser.add_argument(
        "--action-penalty-lambda",
        type=float,
        default=defaults.action_penalty_lambda,
        help="Baseline action penalty lambda.",
    )
    parser.add_argument("--stack-frames", type=int, default=defaults.stack_frames)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--tau", type=float, default=defaults.tau)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--updates", type=int, default=defaults.updates)
    parser.add_argument("--warmup-samples", type=int, default=defaults.warmup_samples)
    parser.add_argument("--replay-size", type=int, default=defaults.replay_size)
    parser.add_argument("--lr-actor", type=float, default=defaults.lr_actor)
    parser.add_argument("--lr-critic", type=float, default=defaults.lr_critic)
    parser.add_argument("--lr-alpha", type=float, default=defaults.lr_alpha)
    parser.add_argument("--hidden", type=int, default=defaults.hidden)
    parser.add_argument("--target-entropy", type=float, default=defaults.target_entropy)
    parser.add_argument(
        "--reward-on-action-only",
        action=argparse.BooleanOptionalAction,
        default=defaults.reward_on_action_only,
    )
    parser.add_argument("--reward-clip", type=float, default=defaults.reward_clip)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=defaults.early_stop)
    parser.add_argument("--es-min-steps", type=int, default=defaults.es_min_steps)
    parser.add_argument("--es-window", type=int, default=defaults.es_window)
    parser.add_argument("--es-patience", type=int, default=defaults.es_patience)
    parser.add_argument("--es-rel-improve-tol", type=float, default=defaults.es_rel_improve_tol)
    parser.add_argument("--es-critic-cv-tol", type=float, default=defaults.es_critic_cv_tol)
    parser.add_argument("--es-entropy-tol", type=float, default=defaults.es_entropy_tol)
    parser.add_argument("--target-mode", default=defaults.target_mode, choices=TARGET_MODE_CHOICES)
    parser.add_argument("--target-index", type=int, default=defaults.target_index)
    parser.add_argument("--target-file", type=Path, default=defaults.target_file)
    parser.add_argument("--ava-id", type=int, default=defaults.ava_id)
    parser.add_argument("--target-quantile", type=float, default=defaults.target_quantile)
    parser.add_argument("--distance-mode", default=defaults.distance_mode, choices=DISTANCE_MODE_CHOICES)
    parser.add_argument("--denoise-enabled", action=argparse.BooleanOptionalAction, default=defaults.denoise_enabled)
    parser.add_argument("--denoise-median-kernel", type=int, default=defaults.denoise_median_kernel)
    parser.add_argument("--denoise-savgol-window", type=int, default=defaults.denoise_savgol_window)
    parser.add_argument("--denoise-savgol-polyorder", type=int, default=defaults.denoise_savgol_polyorder)
    parser.add_argument(
        "--train-extra-args",
        default="",
        help='Extra raw args appended to each sac.train_sac command, e.g. "--eval_every 250".',
    )

    parser.add_argument("--run-fqe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fqe-device", default=None, help="Defaults to --device.")
    parser.add_argument("--fqe-checkpoint-subdir", default="auto")
    parser.add_argument("--fqe-estimators", type=int, default=3)
    parser.add_argument("--fqe-updates", type=int, default=8000)
    parser.add_argument("--fqe-batch-size", type=int, default=256)
    parser.add_argument("--fqe-lr", type=float, default=3e-4)
    parser.add_argument("--fqe-tau", type=float, default=0.01)
    parser.add_argument("--fqe-hidden", type=int, default=None)
    parser.add_argument("--fqe-val-fraction", type=float, default=0.2)
    parser.add_argument("--fqe-seed-offset", type=int, default=123)
    parser.add_argument("--fqe-initial-state-count", type=int, default=128)
    parser.add_argument("--fqe-extra-args", default="", help="Extra raw args appended to each scripts/fqe.py command.")
    parser.add_argument("--run-lstdq", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lstdq-device", default=None, help="Defaults to --device.")
    parser.add_argument("--lstdq-checkpoint-subdir", default="auto")
    parser.add_argument("--lstdq-ridge", type=float, default=1e-4)
    parser.add_argument("--lstdq-policy-batch-size", type=int, default=4096)
    parser.add_argument("--lstdq-initial-state-count", type=int, default=128)
    parser.add_argument("--lstdq-extra-args", default="", help="Extra raw args appended to scripts/ablation/lstdq.py.")
    return parser


def run_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    try:
        jobs, axes = build_jobs(args)
    except argparse.ArgumentTypeError as exc:
        raise ValueError(str(exc)) from exc

    out_root = resolve_project_path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    plan = {
        "project_root": str(PROJECT_ROOT),
        "out_root": str(out_root),
        "mode": "one_factor_at_a_time",
        "workflow": args.workflow,
        "baseline": base_train_params(args),
        "axes": [{"name": axis.name, "values": [format_value(v) for v in axis.values]} for axis in axes],
        "seeds": parse_seed_list(args.seeds),
        "max_workers": int(args.max_workers),
        "run_fqe": bool(args.run_fqe),
        "run_lstdq": bool(args.run_lstdq),
        "jobs": [asdict(job) for job in jobs],
    }
    experiment_metadata = getattr(args, "experiment_metadata", None)
    if experiment_metadata:
        plan["experiment"] = experiment_metadata
    json_dump(out_root / "ablation_plan.json", plan)

    print(
        f"[ablation] mode=ofat jobs={len(jobs)}, axes={len(axes)}, "
        f"max_workers={args.max_workers}, out_root={out_root}"
    )

    if args.dry_run:
        for job in jobs:
            print(f"\n[train] {job.name} ({job.ablation_param}={job.ablation_value})")
            print(cmd_to_text(build_train_command(job, args)))
            if args.run_fqe:
                print(f"[fqe] {job.name}")
                print(cmd_to_text(build_fqe_command(job, args)))
            if args.run_lstdq:
                print(f"[lstdq] {job.name}")
                print(cmd_to_text(build_lstdq_command(job, args)))
        print(f"\n[ablation] dry run only; wrote {out_root / 'ablation_plan.json'}")
        return {"out_root": str(out_root), "plan_path": str(out_root / "ablation_plan.json"), "dry_run": True}

    statuses: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    jsonl_path = out_root / "ablation_results.jsonl"
    if jsonl_path.exists() and args.overwrite:
        jsonl_path.unlink()

    max_workers = max(1, min(int(args.max_workers), len(jobs)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_one_job, job, args): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            status = future.result()
            statuses.append(status)
            row = aggregate_job(job, status)
            rows.append(row)
            append_jsonl(jsonl_path, row)
            print(
                f"[ablation] {job.name}: status={row.get('status')} "
                f"train={row.get('train_status')} fqe={row.get('fqe_status')} "
                f"lstdq={row.get('lstdq_status')}"
            )

    rows.sort(key=lambda r: (int(r["axis_index"]), str(r["ablation_param"]), str(r["ablation_value"]), int(r["seed"])))
    write_summary_csv(out_root / "ablation_summary.csv", rows)
    json_dump(out_root / "ablation_status.json", {"jobs": statuses})
    print(f"[ablation] wrote {out_root / 'ablation_summary.csv'}")
    return {
        "out_root": str(out_root),
        "plan_path": str(out_root / "ablation_plan.json"),
        "summary_csv": str(out_root / "ablation_summary.csv"),
        "dry_run": False,
        "rows": rows,
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_ablation(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
