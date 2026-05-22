"""Offline mainline split workflow for model-parameter testing.

This module is intentionally H5-only: it loads a complete H5 file, trains on an
early time split, evaluates on the remaining frames, and writes validation
artifacts. ZMQ is not part of this workflow.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from .config import DEFAULT_TRAIN_CONFIG, RAW_SIGNAL_FIELD, SIGNAL_SOURCE_CHOICES
    from .data_utils import project_states_with_pca, resolve_neuron_column
    from .h5_to_feature import (
        compute_binary_metrics,
        load_h5_frame_data,
        make_train_config,
    )
    from .plot_html import (
        _decision_frequency_stats,
        _project_frame_pcs,
        save_pc_policy_distribution_html,
        save_validation_prediction_html,
    )
    from .train_sac import resolve_device, train_sac_from_arrays
except ImportError:
    from config import DEFAULT_TRAIN_CONFIG, RAW_SIGNAL_FIELD, SIGNAL_SOURCE_CHOICES
    from data_utils import project_states_with_pca, resolve_neuron_column
    from h5_to_feature import (
        compute_binary_metrics,
        load_h5_frame_data,
        make_train_config,
    )
    from sac.plot_html import (
        _decision_frequency_stats,
        _project_frame_pcs,
        save_pc_policy_distribution_html,
        save_validation_prediction_html,
    )
    from train_sac import resolve_device, train_sac_from_arrays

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


def build_test_prediction_rows(
    ensemble: Any,
    states: np.ndarray,
    frame_times: np.ndarray,
    light: np.ndarray,
    split_idx: int,
    threshold: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    test_indices = np.arange(int(split_idx), int(states.shape[0]), dtype=np.int64)
    ready_mask = np.isfinite(states[test_indices]).all(axis=1)
    ready_indices = test_indices[ready_mask]

    p_action1 = np.zeros(test_indices.shape[0], dtype=np.float32)
    pred_action = np.zeros(test_indices.shape[0], dtype=np.int64)
    if ready_indices.shape[0] > 0:
        probs = ensemble.act_prob(states[ready_indices].astype(np.float32))
        ready_p = probs[:, 1].astype(np.float32)
        p_action1[ready_mask] = ready_p
        pred_action[ready_mask] = (ready_p >= float(threshold)).astype(np.int64)

    frame_times = np.asarray(frame_times, dtype=np.float32).reshape(-1)
    for local_idx, seq_idx in enumerate(test_indices.tolist()):
        recorded = int(1 if float(light[seq_idx]) > 0.5 else 0)
        predicted = int(pred_action[local_idx])
        rows.append(
            {
                "seq_idx": int(seq_idx),
                "volume_name": f"volume_{seq_idx + 1:08d}",
                "frame_index": int(seq_idx + 1),
                "frame_time": float(frame_times[seq_idx]) if seq_idx < frame_times.shape[0] else float("nan"),
                "split": "test",
                "state_ready": int(1 if ready_mask[local_idx] else 0),
                "pred_light_on": predicted,
                "p_light_on": float(p_action1[local_idx]),
                "recorded_light_on": recorded,
                "correct": int(1 if predicted == recorded else 0) if ready_mask[local_idx] else "",
            }
        )

    if ready_indices.shape[0] > 0:
        truth_ready = (light[ready_indices] > 0.5).astype(np.int64)
        pred_ready = pred_action[ready_mask]
        metrics = compute_binary_metrics(pred_ready, truth_ready)
        metrics.update(
            {
                "test_frames": int(test_indices.shape[0]),
                "test_ready_frames": int(ready_indices.shape[0]),
                "pred_light_on_ratio": float(pred_ready.mean()) if pred_ready.size else 0.0,
                "recorded_light_on_ratio": float(truth_ready.mean()) if truth_ready.size else 0.0,
                "mean_p_light_on": float(p_action1[ready_mask].mean()) if ready_indices.shape[0] else 0.0,
            }
        )
    else:
        metrics = {
            "test_frames": int(test_indices.shape[0]),
            "test_ready_frames": 0,
            "pred_light_on_ratio": 0.0,
            "recorded_light_on_ratio": 0.0,
            "mean_p_light_on": 0.0,
        }
    return rows, metrics


def run_mainline_split(
    h5_path: Path,
    out_dir: Path,
    *,
    signal_source: str = DEFAULT_TRAIN_CONFIG.signal_source,
    signal_field: str = RAW_SIGNAL_FIELD,
    output_channel_sources: Optional[str] = None,
    fill_missing: str = "nan",
    limit_frames: int = 0,
    split_ratio: float = 0.70,
    channel_index: int = DEFAULT_TRAIN_CONFIG.channel_index,
    output_csv: Optional[Path] = None,
    output_summary_json: Optional[Path] = None,
    output_validation_html: Optional[Path] = None,
    output_pc_policy_html: Optional[Path] = None,
    denoise_enabled: bool = DEFAULT_TRAIN_CONFIG.denoise_enabled,
    denoise_median_kernel: int = DEFAULT_TRAIN_CONFIG.denoise_median_kernel,
    denoise_savgol_window: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_window,
    denoise_savgol_polyorder: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_polyorder,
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
    ava_id: Optional[int] = DEFAULT_TRAIN_CONFIG.ava_id,
    target_quantile: float = DEFAULT_TRAIN_CONFIG.target_quantile,
    distance_mode: str = DEFAULT_TRAIN_CONFIG.distance_mode,
    target_post_light_frames: int = DEFAULT_TRAIN_CONFIG.target_post_light_frames,
    action_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Train on the early H5 time split and predict light decisions on the rest."""
    device = resolve_device(device)
    if signal_source not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")
    if not (0.0 < float(split_ratio) < 1.0):
        raise ValueError(f"split_ratio must be between 0 and 1, got {split_ratio}")

    h5_path = resolve_input_path(h5_path, "h5")
    out_dir = resolve_output_path(out_dir)
    if output_csv is None:
        output_csv = out_dir / "test_light_predictions.csv"
    if output_summary_json is None:
        output_summary_json = out_dir / "summary.json"
    if output_validation_html is None:
        output_validation_html = out_dir / "validation_light_predictions.html"
    if output_pc_policy_html is None:
        output_pc_policy_html = out_dir / "pc_policy_distribution.html"
    output_csv = resolve_output_path(output_csv)
    output_summary_json = resolve_output_path(output_summary_json)
    output_validation_html = resolve_output_path(output_validation_html)
    output_pc_policy_html = resolve_output_path(output_pc_policy_html)

    print(f"[mainline] loading H5 features: {h5_path}")
    frame_data = load_h5_frame_data(
        h5_path=h5_path,
        signal_source=signal_source,
        signal_field=signal_field,
        output_channel_sources=output_channel_sources,
        channel_index=int(channel_index),
        fill_missing=fill_missing,
        limit_frames=int(limit_frames),
    )
    features = frame_data.features
    light = frame_data.light
    frame_times = frame_data.frame_times
    neuron_ids = frame_data.neuron_ids
    coverage = frame_data.coverage
    if features.shape[0] < 10:
        raise ValueError(f"Too few H5 frames: {features.shape[0]}")
    if target_mode == "ava" and ava_id is None:
        raise ValueError("target_mode=ava requires ava_id for mainline split validation.")
    print(
        f"[mainline] frames={features.shape[0]}, neurons={features.shape[1]}, "
        f"selected_source={frame_data.meta['selected_output_source']}, channel={channel_index}"
    )

    if denoise_enabled:
        print(
            f"[denoise] applying batch_denoise_median_sg on full features ({features.shape}) "
            f"median_kernel={denoise_median_kernel}, savgol_window={denoise_savgol_window}"
        )
        features = batch_denoise_median_sg(
            features,
            median_kernel=denoise_median_kernel,
            savgol_window=denoise_savgol_window,
            savgol_polyorder=denoise_savgol_polyorder,
        )
        print("[denoise] done")

    total_frames = int(features.shape[0])
    split_idx = int(np.floor(total_frames * float(split_ratio)))
    min_train_end = int(stack_frames) + 5
    if split_idx < min_train_end or split_idx >= total_frames:
        raise ValueError(
            f"Invalid train split: split_idx={split_idx}, total_frames={total_frames}, "
            f"minimum_train_end={min_train_end}"
        )

    train_cfg = make_train_config(
        h5_path=h5_path,
        signal_source=signal_source,
        out_dir=out_dir,
        device=device,
        seed=seed,
        pca_dim=pca_dim,
        stack_frames=stack_frames,
        updates=updates,
        batch_size=batch_size,
        warmup_samples=warmup_samples,
        replay_size=replay_size,
        ensemble_n=ensemble_n,
        eval_every=eval_every,
        hidden=hidden,
        gamma=gamma,
        tau=tau,
        lr_actor=lr_actor,
        lr_critic=lr_critic,
        lr_alpha=lr_alpha,
        target_entropy=target_entropy,
        reward_on_action_only=reward_on_action_only,
        reward_clip=reward_clip,
        action_penalty_lambda=action_penalty_lambda,
        target_mode=target_mode,
        target_index=target_index,
        target_file=target_file,
        ava_id=ava_id,
        target_quantile=target_quantile,
        distance_mode=distance_mode,
        target_post_light_frames=target_post_light_frames,
        channel_index=int(channel_index),
    )
    train_result = train_sac_from_arrays(features[:split_idx], light[:split_idx], train_cfg, neuron_ids=neuron_ids)
    ensemble = train_result["ensemble"]
    pca = train_result["pca"]

    extra_frame_feature = None
    target_neuron_projection = None
    if target_mode == "ava":
        target_col = resolve_neuron_column(neuron_ids, int(ava_id))
        stats_path = out_dir / "target_neuron_stats.json"
        if stats_path.exists():
            with stats_path.open("r", encoding="utf-8") as reader:
                target_stats = json.load(reader)
            target_mean = float(target_stats["target_neuron_mean"])
            target_std = float(target_stats["target_neuron_std"])
        else:
            train_trace = features[:split_idx, target_col]
            finite = train_trace[np.isfinite(train_trace)]
            if finite.size == 0:
                raise ValueError(f"AVA neuron id {ava_id} has no finite training values.")
            target_mean = float(np.nanmean(finite))
            target_std = float(np.nanstd(finite))
            if not np.isfinite(target_std) or target_std <= 1e-8:
                target_std = 1.0
        extra_frame_feature = ((features[:, target_col] - target_mean) / target_std).astype(np.float32)
        target_neuron_projection = {
            "ava_id": int(ava_id),
            "target_neuron_col": int(target_col),
            "target_neuron_mean": float(target_mean),
            "target_neuron_std": float(target_std),
        }

    states = project_states_with_pca(
        features,
        pca,
        stack_frames=int(stack_frames),
        extra_frame_feature=extra_frame_feature,
    )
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

    rows, prediction_stats = build_test_prediction_rows(
        ensemble=ensemble,
        states=states,
        frame_times=frame_times,
        light=light,
        split_idx=split_idx,
        threshold=float(action_threshold),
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

    ensure_parent(output_csv)
    fieldnames = [
        "seq_idx",
        "volume_name",
        "frame_index",
        "frame_time",
        "split",
        "state_ready",
        "pred_light_on",
        "p_light_on",
        "recorded_light_on",
        "correct",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as writer:
        csv_writer = csv.DictWriter(writer, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    summary = {
        "mode": "mainline-split",
        "h5_path": str(h5_path),
        "out_dir": str(out_dir),
        "output_csv": str(output_csv),
        "output_validation_html": str(validation_html_path),
        "output_pc_policy_html": str(pc_policy_html_path),
        "total_frames": int(total_frames),
        "train_frames": int(split_idx),
        "test_frames": int(total_frames - split_idx),
        "split_ratio": float(split_ratio),
        "split_frame_time": float(frame_times[split_idx]) if split_idx < frame_times.shape[0] else None,
        "signal_source": signal_source,
        "signal_field": signal_field,
        "channel_index": int(channel_index),
        "selected_output_source": frame_data.meta["selected_output_source"],
        "fill_missing": fill_missing,
        "light_interval_count": int(frame_data.light_intervals.shape[0]),
        "train_recorded_light_on_ratio": float((light[:split_idx] > 0.5).mean()) if split_idx > 0 else 0.0,
        "test_recorded_light_on_ratio": float((light[split_idx:] > 0.5).mean()) if split_idx < len(light) else 0.0,
        "mean_message_coverage": float(np.mean(coverage)) if coverage.size else 0.0,
        "median_message_coverage": float(np.median(coverage)) if coverage.size else 0.0,
        "h5_frame_data": frame_data.meta,
        "pca": pca_meta,
        "target_neuron_projection": target_neuron_projection,
        "replay": train_result["dataset_stats"],
        "pseudo_reference": train_result["pseudo_reference"],
        "train": train_result["ensemble_summary"],
        "agent_summaries": train_result["agent_summaries"],
        "prediction": prediction_stats,
        "validation_frequency": validation_frequency,
        "action_threshold": float(action_threshold),
        "device": device,
        "note": (
            "Training and validation features are loaded directly from the H5 file. "
            "The same channel extraction and missing-value fill policy as the old "
            "H5-to-ZMQ-like path are used, but no ZMQ input or output is involved."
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


def run_train_zmq_split(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Compatibility wrapper for the old function name.

    The implementation is now H5-direct split mode. Any old output_zmq_pkl
    argument is ignored because this workflow no longer writes ZMQ pickle data.
    """
    kwargs.pop("output_zmq_pkl", None)
    return run_mainline_split(*args, **kwargs)


if __name__ == "__main__":
    summary = run_mainline_split(
        h5_path=Path("data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5"),
        out_dir=Path("outputs/mainline_replay_test"),
        limit_frames=0,
    )
    print(f"Done. Summary keys: {list(summary.keys())}")
