"""在线推理 Worker: 训练 SAC 后订阅 ZMQ PUB 逐帧推理。

两种模式:
  dummy — 70% 训练, 30% 自发布 ZMQ, 对比 ground truth
  real  — 100% 训练, 订阅外部 ZMQ, 无限循环输出动作
"""

import json
import time
import multiprocessing as mp
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import zmq

# ---- sac-package imports ----
try:
    from .config import DEFAULT_TRAIN_CONFIG, RAW_SIGNAL_FIELD
    from .data_utils import OnlineFeatureProjector
    from .h5_to_feature import (
        compute_binary_metrics,
        ensemble_action,
        extract_frame_index,
        generate_messages_from_h5,
        load_h5_frame_data,
        load_ensemble_agents,
        make_train_config,
    )
    from .inference_logging import (
        build_inference_log_metadata,
        extract_frame_time_info,
        write_inference_log_jsonl,
    )
    from .train_sac import resolve_device, train_sac_from_arrays
    from .naive_baseline import (
        DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
        decide_action_for_value,
        extract_online_neuron_value,
        run_naive_online_inference,
        select_naive_policy_parameters,
    )
except ImportError:
    from config import DEFAULT_TRAIN_CONFIG, RAW_SIGNAL_FIELD
    from data_utils import OnlineFeatureProjector
    from h5_to_feature import (
        compute_binary_metrics,
        ensemble_action,
        extract_frame_index,
        generate_messages_from_h5,
        load_h5_frame_data,
        load_ensemble_agents,
        make_train_config,
    )
    from inference_logging import (
        build_inference_log_metadata,
        extract_frame_time_info,
        write_inference_log_jsonl,
    )
    from train_sac import resolve_device, train_sac_from_arrays
    from naive_baseline import (
        DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
        decide_action_for_value,
        extract_online_neuron_value,
        run_naive_online_inference,
        select_naive_policy_parameters,
    )

# ---- utils imports ----
try:
    from utils.filter import batch_denoise_median_sg
    from utils.path_utils import ensure_parent, resolve_input_path, resolve_output_path
except ImportError:
    import sys as _sys
    _root = str(Path(__file__).resolve().parents[1])
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from utils.filter import batch_denoise_median_sg
    from utils.path_utils import ensure_parent, resolve_input_path, resolve_output_path


def _coerce_ava_id(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def _extract_summary_ava_id(result: Dict[str, Any], fallback: Optional[int] = None) -> Optional[int]:
    for value in (result.get("ava_id"), fallback):
        coerced = _coerce_ava_id(value)
        if coerced is not None:
            return coerced

    policy = result.get("policy")
    if isinstance(policy, dict):
        return _coerce_ava_id(policy.get("ava_id"))
    return None


# ============================================================
# 主入口
# ============================================================

def run_online_workflow(
    h5_path: Path,
    out_dir: Path,
    *,
    mode: str = "dummy",
    controller: str = "sac",
    ava_id: Optional[int] = None,
    zmq_host: str = "127.0.0.1",
    zmq_port: int = 33091,
    # data / split
    signal_source: str = DEFAULT_TRAIN_CONFIG.signal_source,
    split_ratio: float = 0.70,
    limit_frames: int = 0,
    # training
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
    target_quantile: float = DEFAULT_TRAIN_CONFIG.target_quantile,
    distance_mode: str = DEFAULT_TRAIN_CONFIG.distance_mode,
    target_post_light_frames: int = DEFAULT_TRAIN_CONFIG.target_post_light_frames,
    # inference
    action_threshold: float = 0.5,
    checkpoint_subdir: str = "checkpoints",
    fill_policy: str = "carry",
    channel_index: int = DEFAULT_TRAIN_CONFIG.channel_index,
    denoise_enabled: bool = DEFAULT_TRAIN_CONFIG.denoise_enabled,
    denoise_median_kernel: int = DEFAULT_TRAIN_CONFIG.denoise_median_kernel,
    denoise_savgol_window: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_window,
    denoise_savgol_polyorder: int = DEFAULT_TRAIN_CONFIG.denoise_savgol_polyorder,
    inference_guard_enabled: bool = DEFAULT_TRAIN_CONFIG.inference_guard_enabled,
    inference_duty_window_frames: int = DEFAULT_TRAIN_CONFIG.inference_duty_window_frames,
    inference_max_duty_cycle: float = DEFAULT_TRAIN_CONFIG.inference_max_duty_cycle,
    # real mode
    max_frames: int = 0,
    labjack_enabled: bool = False,
    # naive baseline controller
    naive_duration_sec: float = 300.0,
    naive_neuron_index: Optional[int] = None,
    naive_target_value: Optional[float] = None,
    naive_target_last_k: int = 50,
    naive_deadband: Optional[float] = None,
    naive_deadband_scale: float = DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
    naive_signed_error_threshold: float = DEFAULT_NAIVE_SIGNED_ERROR_THRESHOLD,
    naive_ava_z_threshold: Optional[float] = None,
    naive_cooldown_steps: int = 0,
    # post-analysis
    analyze_h5: Optional[str] = None,
    analyze_rl_start_frame: Optional[float] = None,
) -> Dict[str, Any]:
    """在线推理工作流。

    Args:
        h5_path: 训练用 H5 文件
        out_dir: 输出目录 (checkpoints, PCA, 结果)
        mode: "dummy" — 自发布+订阅+评估 | "real" — 订阅外部 ZMQ
        controller: "sac" — 使用 SAC 控制器 | "naive" — 使用简单阈值控制器
        zmq_host / zmq_port: ZMQ PUB 地址
        split_ratio: dummy 模式训练占比 (default 0.70)
        limit_frames: 限制 H5 总帧数 (0=全部)
        max_frames: real 模式最大推理帧数 (0=无限)

    训练参数: 同 train_sac_from_arrays
    推理参数: 同 OnlineFeatureProjector + ensemble_action
    analyze_h5: 闭环实验 H5 路径 (default None = 使用 h5_path), 用于后分析
    analyze_rl_start_frame: RL 开始帧 (default None = 自动检测)
    """
    if mode not in ("dummy", "real"):
        raise ValueError(f"mode must be 'dummy' or 'real', got {mode!r}")
    if controller not in ("sac", "naive"):
        raise ValueError(f"controller must be 'sac' or 'naive', got {controller!r}")

    t0 = time.time()
    device = resolve_device(device)
    h5_path = resolve_input_path(h5_path, "h5")
    out_dir = resolve_output_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    printed_ava_id = False
    ava_id = _coerce_ava_id(ava_id)

    if target_mode == "post_light_mean":
        raise ValueError(
            "target_mode=post_light_mean has been removed from the core closed-loop path. "
            "Use target_mode=ava for new runs, or legacy scripts for historical analyses."
        )
    if (controller == "sac" and target_mode == "ava" and ava_id is None) or (
        controller == "naive" and ava_id is None
    ):
        raise ValueError("AVA closed-loop controllers require ava_id; it is saved in summaries as ava_id.")

    configured_ava_id = ava_id
    if controller == "sac" and configured_ava_id is not None:
        print(
            f"[online] ava_id={configured_ava_id} "
            f"(target_mode={target_mode}, target_quantile={target_quantile}, "
            f"stack_frames={stack_frames}, action_penalty_lambda={action_penalty_lambda})"
        )
        printed_ava_id = True
    elif controller == "naive" and configured_ava_id is not None:
        print(f"[online] ava_id={configured_ava_id}")
        printed_ava_id = True

    if controller == "naive" and mode == "real":
        print("[online] Running naive baseline controller; SAC training is skipped.")
        result = run_naive_online_inference(
            h5_path=str(h5_path),
            signal_source=signal_source,
            out_dir=str(out_dir),
            zmq_host=zmq_host,
            zmq_port=int(zmq_port),
            channel_index=int(channel_index),
            duration_sec=float(naive_duration_sec),
            labjack_enabled=bool(labjack_enabled),
            signal_field=RAW_SIGNAL_FIELD,
            output_channel_sources="red,green,ratio",
            fill_missing="nan",
            limit_frames=int(limit_frames),
            denoise_enabled=bool(denoise_enabled),
            denoise_median_kernel=int(denoise_median_kernel),
            denoise_savgol_window=int(denoise_savgol_window),
            denoise_savgol_polyorder=int(denoise_savgol_polyorder),
            neuron_index=naive_neuron_index,
            ava_id=ava_id,
            target_value_arg=naive_target_value,
            target_last_k=int(naive_target_last_k),
            deadband_arg=naive_deadband,
            deadband_scale=float(naive_deadband_scale),
            signed_error_threshold=float(naive_signed_error_threshold),
            ava_z_threshold_arg=naive_ava_z_threshold,
            cooldown_steps=int(naive_cooldown_steps),
        )
        result["ava_id"] = _extract_summary_ava_id(result, configured_ava_id)
        if result["ava_id"] is not None and not printed_ava_id:
            print(f"[online] ava_id={result['ava_id']}")
            printed_ava_id = True
        result["controller"] = "naive"
        result["mode"] = mode
        result["out_dir"] = str(out_dir)
        result["timeline"] = {
            "t_workflow_start_utc": float(t0),
            "t_workflow_end_utc": float(time.time()),
            "naive_t_start_utc": result.get("online", {}).get("t_start_utc"),
            "naive_t_end_utc": result.get("online", {}).get("t_end_utc"),
            "naive_elapsed_sec": result.get("online", {}).get("elapsed_sec"),
        }
        result_path = out_dir / "online_naive_result.json"
        ensure_parent(result_path)
        with result_path.open("w", encoding="utf-8") as writer:
            json.dump(result, writer, ensure_ascii=False, indent=2)
        print(f"[online] Naive baseline result saved to {result_path}")
        return result

    # ---- 1. Load direct H5 features for training ----
    print(f"[online] Loading H5 training features: {h5_path}")
    # Keep the same H5 channel extraction and missing-value policy as dummy messages.
    signal_field = RAW_SIGNAL_FIELD
    output_channel_sources = "red,green,ratio"
    fill_missing = "nan"
    frame_data = load_h5_frame_data(
        h5_path=h5_path,
        signal_source=signal_source,
        signal_field=signal_field,
        output_channel_sources=output_channel_sources,
        channel_index=int(channel_index),
        fill_missing=fill_missing,
        limit_frames=limit_frames,
    )
    features = frame_data.features
    light = frame_data.light
    neuron_ids = frame_data.neuron_ids

    # channel_index selects the same source that online ZMQ fluorescence will use.
    print(
        f"[online] feature matrix: {features.shape}, light_on={int(light.sum())}, "
        f"selected_source={frame_data.meta['selected_output_source']}, channel={channel_index}"
    )
    np.save(out_dir / "neuron_ids.npy", neuron_ids.astype(np.int64))

    # ---- 2. 训练准备 ----
    total_frames = len(features)
    if mode == "dummy":
        split_idx = int(np.floor(total_frames * split_ratio))
        train_features = features[:split_idx]
        train_light = light[:split_idx]
        test_light = light[split_idx:]
        all_messages, _ = generate_messages_from_h5(
            h5_path=h5_path,
            signal_source=signal_source,
            signal_field=signal_field,
            output_channel_sources=output_channel_sources,
            fill_missing=fill_missing,
            limit_frames=limit_frames,
        )
        test_messages = all_messages[split_idx:]
        print(f"[online] dummy split: train={len(train_features)}, test={len(test_light)}")
    else:
        split_idx = total_frames
        train_features = features
        train_light = light
        test_light = None
        test_messages = None
        print(f"[online] real mode: train on all {len(train_features)} frames")

    # Optional denoising is applied after H5 loading and before SAC training.
    if denoise_enabled:
        print(f"[online] denoising train features …")
        train_features = batch_denoise_median_sg(
            train_features.copy(),
            median_kernel=denoise_median_kernel,
            savgol_window=denoise_savgol_window,
            savgol_polyorder=denoise_savgol_polyorder,
        )

    # ---- 3. 训练 SAC ----
    # Naive dummy uses the H5 training split to pick policy parameters,
    # then tests on the held-out H5-generated ZMQ stream.
    if controller == "naive":
        policy = select_naive_policy_parameters(
            train_features,
            train_light,
            neuron_ids,
            neuron_index=naive_neuron_index,
            ava_id=ava_id,
            target_value_arg=naive_target_value,
            target_last_k=int(naive_target_last_k),
            deadband_arg=naive_deadband,
            deadband_scale=float(naive_deadband_scale),
            signed_error_threshold=float(naive_signed_error_threshold),
            ava_z_threshold_arg=naive_ava_z_threshold,
        )
        result = _run_dummy_inference(
            out_dir=out_dir,
            test_messages=test_messages,
            test_light=test_light,
            agents=[],
            projector=None,
            action_threshold=action_threshold,
            controller="naive",
            action_fn=_make_naive_action_fn(
                policy=policy,
                channel_index=int(channel_index),
                cooldown_steps=int(naive_cooldown_steps),
            ),
            zmq_host=zmq_host,
            zmq_port=zmq_port,
            labjack_enabled=labjack_enabled,
            inference_guard_enabled=inference_guard_enabled,
            inference_duty_window_frames=inference_duty_window_frames,
            inference_max_duty_cycle=inference_max_duty_cycle,
            ava_id=policy["ava_id"],
            result_filename=None,
            subscriber_start_delay=0.2,
        )
        result["policy"] = policy
        result["ava_id"] = _extract_summary_ava_id(result, configured_ava_id)
        if not printed_ava_id:
            print(f"[online] ava_id={result['ava_id']}")
            printed_ava_id = True
        result["controller"] = "naive"
        result["mode"] = mode
        result["out_dir"] = str(out_dir)
        result["training_data"] = frame_data.meta
        result["train_frames"] = int(len(train_features))
        result["test_frames"] = int(len(test_light))
        result["timeline"] = {
            "t_workflow_start_utc": float(t0),
            "t_workflow_end_utc": float(time.time()),
            "naive_t_start_utc": result.get("t_start_utc"),
            "naive_t_end_utc": result.get("t_end_utc"),
            "naive_elapsed_sec": result.get("elapsed_sec"),
        }
        result_path = out_dir / "online_naive_dummy_result.json"
        ensure_parent(result_path)
        with result_path.open("w", encoding="utf-8") as writer:
            json.dump(result, writer, ensure_ascii=False, indent=2)
        print(f"[online] Naive dummy result saved to {result_path}")
        return result

    # SAC controller trains an ensemble before entering dummy/real inference.
    cfg = make_train_config(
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
    print(f"[online] Training SAC ensemble ({ensemble_n} agents, {updates} steps, device={device})...")
    train_result = train_sac_from_arrays(train_features, train_light, cfg, neuron_ids=neuron_ids)
    print(f"[online] Training done. Ensemble summary: {json.dumps(train_result['ensemble_summary'], indent=2)}")

    # ---- 4. 重载 checkpoint + 构建 OnlineFeatureProjector ----
    agents, agent_meta = load_ensemble_agents(
        out_dir,
        ensemble_n,
        device,
        checkpoint_subdir=checkpoint_subdir,
    )
    offline_ids = neuron_ids
    pca_components = np.load(out_dir / "pca_components.npy").astype(np.float32)
    pca_mean = np.load(out_dir / "pca_mean.npy").astype(np.float32).reshape(-1)
    pca_score_scale_path = out_dir / "pca_score_scale.npy"
    pca_score_scale = (
        np.load(pca_score_scale_path).astype(np.float32).reshape(-1)
        if pca_score_scale_path.exists()
        else None
    )
    target_state = np.load(out_dir / "target_state.npy").astype(np.float32).reshape(-1)
    target_neuron_stats = {}
    target_neuron_stats_path = out_dir / "target_neuron_stats.json"
    if target_neuron_stats_path.exists():
        with target_neuron_stats_path.open("r", encoding="utf-8") as reader:
            target_neuron_stats = json.load(reader)
    result_ava_id = _coerce_ava_id(target_neuron_stats.get("ava_id"))
    if result_ava_id is None:
        result_ava_id = configured_ava_id

    projector = OnlineFeatureProjector(
        offline_neuron_ids=offline_ids,
        pca_components=pca_components,
        pca_mean=pca_mean,
        stack_frames=int(agent_meta["stack_frames"]),
        pca_score_scale=pca_score_scale,
        channel_index=channel_index,
        fill_policy=fill_policy,
        ava_id=result_ava_id,
        target_neuron_mean=target_neuron_stats.get("target_neuron_mean"),
        target_neuron_std=target_neuron_stats.get("target_neuron_std"),
        denoise_enabled=denoise_enabled,
        denoise_median_kernel=denoise_median_kernel,
        denoise_savgol_window=denoise_savgol_window,
        denoise_savgol_polyorder=denoise_savgol_polyorder,
    )

    # ---- 5. 在线推理 ----
    if mode == "dummy":
        result = _run_dummy_inference(
            out_dir=out_dir,
            test_messages=test_messages,
            test_light=test_light,
            agents=agents,
            projector=projector,
            action_threshold=action_threshold,
            zmq_host=zmq_host,
            zmq_port=zmq_port,
            labjack_enabled=labjack_enabled,
            inference_guard_enabled=inference_guard_enabled,
            inference_duty_window_frames=inference_duty_window_frames,
            inference_max_duty_cycle=inference_max_duty_cycle,
            target_state=target_state,
            ava_id=result_ava_id,
        )
    else:
        result = _run_real_inference(
            out_dir=out_dir,
            agents=agents,
            projector=projector,
            action_threshold=action_threshold,
            zmq_host=zmq_host,
            zmq_port=zmq_port,
            max_frames=max_frames,
            labjack_enabled=labjack_enabled,
            inference_guard_enabled=inference_guard_enabled,
            inference_duty_window_frames=inference_duty_window_frames,
            inference_max_duty_cycle=inference_max_duty_cycle,
            target_state=target_state,
            ava_id=result_ava_id,
        )

    result["controller"] = controller
    result["mode"] = mode
    result["out_dir"] = str(out_dir)
    result["ava_id"] = _extract_summary_ava_id(result, result_ava_id)
    result["training_data"] = frame_data.meta

    # 构建时间线摘要
    timeline = {
        "t_workflow_start_utc": t0,
        "t_workflow_end_utc": time.time(),
    }
    if "t_start_utc" in result:
        timeline["sac_t_start_utc"] = result["t_start_utc"]
        timeline["sac_t_end_utc"] = result["t_end_utc"]
        timeline["sac_elapsed_sec"] = result["elapsed_sec"]
    result["timeline"] = timeline
    print(f"[online] Timeline: {json.dumps(timeline, ensure_ascii=False, indent=2)}")

    # 保存推理结果到磁盘
    result_file = "online_dummy_result.json" if mode == "dummy" else "online_real_result.json"
    result_path = out_dir / result_file
    ensure_parent(result_path)
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[online] Result saved to {result_path}")

    # ---- 6. 闭环实验后分析 ----
    if target_mode == "ava":
        print("[online] Legacy vector-target post-analysis skipped: target_mode=ava uses scalar AVA distance.")
    else:
        _run_post_analysis(
            out_dir=out_dir,
            h5_path=h5_path,
            analyze_h5=analyze_h5,
            rl_start_frame=analyze_rl_start_frame,
            signal_source=signal_source,
        )

    return result


# ============================================================
# Dummy mode: 自发布 + 订阅 + 评估
# ============================================================

class InferenceActionGuard:
    """Hard inference-time light safety limits applied after policy voting."""

    def __init__(
        self,
        *,
        enabled: bool,
        duty_window_frames: int,
        max_duty_cycle: float,
    ) -> None:
        self.enabled = bool(enabled)
        self.duty_window_frames = max(int(duty_window_frames), 0)
        self.max_duty_cycle = float(max_duty_cycle)
        self.history = deque(maxlen=self.duty_window_frames or None)
        self.blocked_by_reason: Dict[str, int] = {
            "duty_cap": 0,
        }

    def filter(self, raw_action: int, frame_index: int) -> Tuple[int, Optional[str]]:
        final_action = int(raw_action)
        reason: Optional[str] = None

        if self.enabled and raw_action == 1:
            if self._would_exceed_duty_cap():
                final_action = 0
                reason = "duty_cap"

        if reason is not None:
            self.blocked_by_reason[reason] += 1

        self._record(final_action, frame_index)
        return final_action, reason

    def _would_exceed_duty_cap(self) -> bool:
        if self.duty_window_frames <= 0 or self.max_duty_cycle < 0:
            return False
        existing_on = int(sum(self.history))
        if len(self.history) == self.duty_window_frames and self.history:
            existing_on -= int(self.history[0])
        projected_on = existing_on + 1
        return (projected_on / float(self.duty_window_frames)) > self.max_duty_cycle

    def _record(self, final_action: int, frame_index: int) -> None:
        is_on = int(final_action == 1)
        if self.duty_window_frames > 0:
            self.history.append(is_on)

    def summary(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "duty_window_frames": self.duty_window_frames,
            "max_duty_cycle": self.max_duty_cycle,
            "blocked_by_reason": dict(self.blocked_by_reason),
            "blocked_total": int(sum(self.blocked_by_reason.values())),
        }


def _make_naive_action_fn(
    policy: Dict[str, Any],
    channel_index: int,
    cooldown_steps: int,
):
    policy_ava_id = int(policy["ava_id"])
    signed_error_threshold = float(policy["signed_error_threshold"])
    target_value = float(policy["target_value"])
    light_effect_direction = int(policy["light_effect_direction"])
    trace_mean = float(policy["trace_mean"])
    trace_std = float(policy["trace_std"])
    cooldown = 0

    def action_fn(msg: dict) -> Tuple[int, float, Dict[str, Any]]:
        nonlocal cooldown
        value = extract_online_neuron_value(msg, policy_ava_id, int(channel_index))
        raw_action = decide_action_for_value(
            value=value,
            trace_std=trace_std,
            target_value=target_value,
            light_effect_direction=light_effect_direction,
            signed_error_threshold=signed_error_threshold,
        )
        if cooldown > 0:
            raw_action = 0
            cooldown -= 1
        elif raw_action == 1 and int(cooldown_steps) > 0:
            cooldown = int(cooldown_steps)
        value_z = None
        standardized_correctable_error = None
        if np.isfinite(value) and trace_std > 0:
            value_z = (float(value) - trace_mean) / trace_std
            standardized_correctable_error = (
                light_effect_direction * (target_value - float(value)) / trace_std
            )
        return int(raw_action), float(raw_action), {
            "coverage_ratio": float(np.isfinite(value)),
            "selected_value": float(value),
            "target_neuron_value": float(value),
            "target_neuron_z": None if value_z is None else float(value_z),
            "standardized_correctable_error": (
                None
                if standardized_correctable_error is None
                else float(standardized_correctable_error)
            ),
        }

    return action_fn


def _run_dummy_inference(
    out_dir: Path,
    test_messages: List[dict],
    test_light: np.ndarray,
    agents: List[Any],
    projector: Optional[OnlineFeatureProjector],
    action_threshold: float,
    zmq_host: str,
    zmq_port: int,
    controller: str = "sac",
    action_fn: Optional[Any] = None,
    labjack_enabled: bool = False,
    inference_guard_enabled: bool = DEFAULT_TRAIN_CONFIG.inference_guard_enabled,
    inference_duty_window_frames: int = DEFAULT_TRAIN_CONFIG.inference_duty_window_frames,
    inference_max_duty_cycle: float = DEFAULT_TRAIN_CONFIG.inference_max_duty_cycle,
    result_filename: Optional[str] = "online_dummy_result.json",
    subscriber_start_delay: float = 1.5,
    target_state: Optional[np.ndarray] = None,
    ava_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Dummy 模式: 将测试集发布到 ZMQ, 同时订阅推理, 对比 ground truth。

    test_messages 由调用方预先从同一批 h5 file中切分好,
    保证训练和推理使用完全一致的数据源。
    """
    print(f"[dummy] Test messages to publish: {len(test_messages)}")

    # ---- 启动发布进程 ----
    print(f"[dummy] Starting ZMQ publisher on tcp://{zmq_host}:{zmq_port} ...")
    publisher_proc = mp.Process(
        target=_publish_zmq_process,
        args=(test_messages, zmq_host, zmq_port),
        name="zmq-publisher",
    )
    publisher_proc.start()
    try:
        time.sleep(float(subscriber_start_delay))

        # ---- 订阅推理 ----
        print(f"[dummy] Starting ZMQ subscriber...")
        t_start_utc = time.time()
        t_start_mono = time.monotonic()
        predictions, guard_stats, frame_diagnostics = _subscribe_and_infer(
            agents=agents, projector=projector,
            action_threshold=action_threshold,
            action_fn=action_fn,
            zmq_host=zmq_host, zmq_port=zmq_port,
            expected_frames=len(test_messages),
            timeout_extra_sec=10,
            verbose=True,
            labjack_enabled=labjack_enabled,
            inference_guard_enabled=inference_guard_enabled,
            inference_duty_window_frames=inference_duty_window_frames,
            inference_max_duty_cycle=inference_max_duty_cycle,
            target_state=target_state,
        )
        t_end_utc = time.time()
        elapsed_sec = float(time.monotonic() - t_start_mono)

    finally:
        publisher_proc.join(timeout=1)
        if publisher_proc.is_alive():
            publisher_proc.terminate()
            publisher_proc.join(timeout=5)

    # ---- 评估 ----
    n = min(len(predictions), len(test_light))
    pred = np.array(predictions[:n], dtype=np.float32)
    truth = test_light[:n]

    # 跳过投影器预热帧 (首 stack_frames-1 帧无 state)
    valid_mask = np.array([p >= 0 for p in predictions[:n]])
    if valid_mask.any():
        metrics = compute_binary_metrics(pred[valid_mask] > 0.5, truth[valid_mask])
    else:
        metrics = {"accuracy": None, "precision": None, "recall": None, "f1": None}

    metrics["test_frames"] = n
    metrics["valid_predictions"] = int(valid_mask.sum())
    metrics["pred_action1_ratio"] = float((pred[valid_mask] > 0.5).mean()) if valid_mask.any() else 0.0
    metrics["truth_action1_ratio"] = float(truth.mean())

    print(f"[dummy] Evaluation: acc={metrics.get('accuracy', 'N/A')}, "
          f"prec={metrics.get('precision', 'N/A')}, "
          f"rec={metrics.get('recall', 'N/A')}, "
          f"f1={metrics.get('f1', 'N/A')}")

    # 保存
    controller_name = str(controller).lower()
    inference_log_path = out_dir / f"{controller_name}_dummy_inference_log.jsonl"
    result_ava_id = _coerce_ava_id(ava_id)
    log_extra = None if result_ava_id is None else {"ava_id": result_ava_id}
    inference_log_metadata = build_inference_log_metadata(
        controller=controller_name,
        mode="dummy",
        frame_records=frame_diagnostics,
        t_start_utc=float(t_start_utc),
        t_end_utc=float(t_end_utc),
        elapsed_sec=elapsed_sec,
        interrupted=bool(guard_stats.get("interrupted", False)),
        extra=log_extra,
    )
    write_inference_log_jsonl(
        inference_log_path,
        metadata=inference_log_metadata,
        frame_records=frame_diagnostics,
    )
    print(f"[dummy] Inference log saved to {inference_log_path}")
    if int(inference_log_metadata["frame_time_missing_count"]) > 0:
        print(
            "[dummy] WARNING: "
            f"{inference_log_metadata['frame_time_missing_count']} inference frames "
            "did not include frame_time."
        )
    if int(inference_log_metadata["frame_time_fallback_count"]) > 0:
        print(
            "[dummy] WARNING: "
            f"{inference_log_metadata['frame_time_fallback_count']} inference frames "
            "used frame_index as frame_time fallback."
        )

    result = {
        "t_start_utc": float(t_start_utc),
        "t_end_utc": float(t_end_utc),
        "elapsed_sec": elapsed_sec,
        "ava_id": result_ava_id,
        "inference_log": inference_log_metadata,
        "inference_log_path": str(inference_log_path),
        "predictions": [int(p) for p in predictions],
        "evaluation": metrics,
        "frame_diagnostics": frame_diagnostics,
        "inference_guard": guard_stats,
    }
    if result_filename is not None:
        result_path = out_dir / result_filename
        ensure_parent(result_path)
        with result_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[dummy] Result saved to {result_path}")
    return result


# ============================================================
# Real mode: 订阅外部 ZMQ, 无限循环
# ============================================================

def _run_real_inference(
    out_dir: Path,
    agents: List[Any],
    projector: OnlineFeatureProjector,
    action_threshold: float,
    zmq_host: str,
    zmq_port: int,
    max_frames: int,
    labjack_enabled: bool = False,
    inference_guard_enabled: bool = DEFAULT_TRAIN_CONFIG.inference_guard_enabled,
    inference_duty_window_frames: int = DEFAULT_TRAIN_CONFIG.inference_duty_window_frames,
    inference_max_duty_cycle: float = DEFAULT_TRAIN_CONFIG.inference_max_duty_cycle,
    target_state: Optional[np.ndarray] = None,
    ava_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Real 模式: 订阅外部 ZMQ, 无限循环推理直到 max_frames。"""
    print(f"[real] Connecting to ZMQ PUB at tcp://{zmq_host}:{zmq_port} ...")
    print(f"[real] max_frames={'∞' if max_frames <= 0 else max_frames}, labjack={labjack_enabled}")

    t_start_utc = time.time()
    t_start_mono = time.monotonic()
    actions, guard_stats, frame_diagnostics = _subscribe_and_infer(
        agents=agents, projector=projector,
        action_threshold=action_threshold,
        zmq_host=zmq_host, zmq_port=zmq_port,
        expected_frames=max_frames if max_frames > 0 else None,
        timeout_extra_sec=None if max_frames <= 0 else 10,
        verbose=True,
        labjack_enabled=labjack_enabled,
        inference_guard_enabled=inference_guard_enabled,
        inference_duty_window_frames=inference_duty_window_frames,
        inference_max_duty_cycle=inference_max_duty_cycle,
        target_state=target_state,
    )
    t_end_utc = time.time()
    elapsed_sec = float(time.monotonic() - t_start_mono)

    inference_log_path = out_dir / "sac_inference_log.jsonl"
    result_ava_id = _coerce_ava_id(ava_id)
    log_extra = None if result_ava_id is None else {"ava_id": result_ava_id}
    inference_log_metadata = build_inference_log_metadata(
        controller="sac",
        mode="real",
        frame_records=frame_diagnostics,
        t_start_utc=float(t_start_utc),
        t_end_utc=float(t_end_utc),
        elapsed_sec=elapsed_sec,
        interrupted=bool(guard_stats.get("interrupted", False)),
        extra=log_extra,
    )
    write_inference_log_jsonl(
        inference_log_path,
        metadata=inference_log_metadata,
        frame_records=frame_diagnostics,
    )
    print(f"[real] Inference log saved to {inference_log_path}")
    if int(inference_log_metadata["frame_time_missing_count"]) > 0:
        print(
            "[real] WARNING: "
            f"{inference_log_metadata['frame_time_missing_count']} inference frames "
            "did not include frame_time."
        )
    if int(inference_log_metadata["frame_time_fallback_count"]) > 0:
        print(
            "[real] WARNING: "
            f"{inference_log_metadata['frame_time_fallback_count']} inference frames "
            "used frame_index as frame_time fallback."
        )

    return {
        "t_start_utc": float(t_start_utc),
        "t_end_utc": float(t_end_utc),
        "elapsed_sec": elapsed_sec,
        "ava_id": result_ava_id,
        "inference_log": inference_log_metadata,
        "inference_log_path": str(inference_log_path),
        "num_actions": len(actions),
        "action1_count": int(sum(1 for a in actions if a == 1)),
        "actions": actions,
        "frame_diagnostics": frame_diagnostics,
        "inference_guard": guard_stats,
    }


# ============================================================
# ZMQ 发布进程 (dummy mode)
# ============================================================

def _publish_zmq_process(messages: List[dict], host: str, port: int) -> None:
    """子进程入口: 逐条发布 ZMQ 消息, 发完后发一条 None 作为结束信号。"""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    try:
        sock.bind(f"tcp://{host}:{port}")
        time.sleep(1.0)  # 等待订阅者连接 (ZMQ slow-joiner)

        for i, msg in enumerate(messages):
            sock.send_pyobj(msg)
            if i % 100 == 0:
                print(f"[publisher] sent {i + 1}/{len(messages)}")
            time.sleep(1.0 / DEFAULT_TRAIN_CONFIG.fps)

        # 发送结束信号
        sock.send_pyobj(None)
        time.sleep(0.5)
        print(f"[publisher] Done. Sent {len(messages)} messages.")
    except KeyboardInterrupt:
        print("[publisher] Interrupted.")
    finally:
        sock.close(linger=0)
        ctx.term()


# ============================================================
# ZMQ 订阅推理循环
# ============================================================

def _finalize_frame_diagnostics(
    frame_diagnostics: List[Dict[str, Any]],
    *,
    horizon: int = 3,
) -> None:
    distances = [item.get("distance_to_target") for item in frame_diagnostics]
    for idx, item in enumerate(frame_diagnostics):
        reward = None
        future_idx = idx + int(horizon)
        if future_idx < len(distances):
            current = distances[idx]
            future = distances[future_idx]
            if current is not None and future is not None:
                reward = float(current) - float(future)
        item["reward_horizon"] = reward
        item["reward_horizon_frames"] = int(horizon)


def _subscribe_and_infer(
    agents: List[Any],
    projector: Optional[OnlineFeatureProjector],
    action_threshold: float,
    zmq_host: str,
    zmq_port: int,
    action_fn: Optional[Any] = None,
    expected_frames: Optional[int] = None,
    timeout_extra_sec: float = 10,
    verbose: bool = False,
    labjack_enabled: bool = True,
    inference_guard_enabled: bool = DEFAULT_TRAIN_CONFIG.inference_guard_enabled,
    inference_duty_window_frames: int = DEFAULT_TRAIN_CONFIG.inference_duty_window_frames,
    inference_max_duty_cycle: float = DEFAULT_TRAIN_CONFIG.inference_max_duty_cycle,
    target_state: Optional[np.ndarray] = None,
) -> Tuple[List[int], Dict[str, Any], List[Dict[str, Any]]]:
    """ZMQ SUB 循环: 逐帧接收 → OnlineFeatureProjector → ensemble 投票。

    Args:
        expected_frames: 期望接收的帧数 (None=无限)
        timeout_extra_sec: 接收完最后一帧后额外等待的超时秒数
        verbose: 是否打印每帧结果
        labjack_enabled: 是否在 action=1 时通过 LabJack 发送光刺激命令

    Returns:
        actions: 每帧的预测动作列表 (-1 表示 state 未就绪, 0=off, 1=on)
    """
    # ---- LabJack 光刺激输出 (仅 real 模式) ----
    labjack_sender = None
    if labjack_enabled:
        from utils.send_labjack_protocol import LabJackProtocolSender
        labjack_sender = LabJackProtocolSender()
        labjack_sender.connect()
        labjack_sender.send_operations([labjack_sender.make_operation(0, [0, 0, 0, 0, 0, 0, 0, 0])])
        print(f"[subscriber] LabJack output enabled → {labjack_sender.endpoint}")

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt_string(zmq.SUBSCRIBE, "")
    sock.connect(f"tcp://{zmq_host}:{zmq_port}")

    # 为期望帧数估算超时; 无限模式使用阻塞接收
    timeout_deadline = None
    if expected_frames:
        extra_sec = 0.0 if timeout_extra_sec is None else float(timeout_extra_sec)
        timeout_deadline = time.monotonic() + expected_frames / float(DEFAULT_TRAIN_CONFIG.fps) + extra_sec
    sock.setsockopt(zmq.RCVTIMEO, 1000)

    action_guard = InferenceActionGuard(
        enabled=inference_guard_enabled,
        duty_window_frames=inference_duty_window_frames,
        max_duty_cycle=inference_max_duty_cycle,
    )
    actions: List[int] = []
    raw_actions: List[int] = []
    frame_diagnostics: List[Dict[str, Any]] = []
    target = None if target_state is None else np.asarray(target_state, dtype=np.float32).reshape(-1)
    frame_count = 0
    state_ready_count = 0
    interrupted = False

    print(f"[subscriber] Listening on tcp://{zmq_host}:{zmq_port} ...")
    print(f"[subscriber] inference guard: {json.dumps(action_guard.summary(), ensure_ascii=False)}")
    try:
        while True:
            if expected_frames and frame_count >= expected_frames:
                break

            try:
                msg = sock.recv_pyobj()
            except zmq.Again:
                if timeout_deadline is not None and time.monotonic() >= timeout_deadline:
                    print(f"[subscriber] Timeout after {frame_count} frames. Stopping.")
                    break
                continue

            if msg is None:
                print(f"[subscriber] Received stop signal. Total frames: {frame_count}")
                break

            if not isinstance(msg, dict):
                continue

            frame_count += 1
            source_frame_index = extract_frame_index(msg, frame_count)
            frame_time_info = extract_frame_time_info(msg, source_frame_index)
            state = None
            if action_fn is None:
                if projector is None:
                    raise ValueError("projector is required when action_fn is not provided.")
                state, stats = projector.frame_to_state(msg)

                if state is None:
                    raw_action = -1
                    p_action1 = 0.0
                else:
                    state_ready_count += 1
                    raw_action, p_action1 = ensemble_action(agents, state, threshold=float(action_threshold))
            else:
                state_ready_count += 1
                raw_action, p_action1, stats = action_fn(msg)

            action, block_reason = action_guard.filter(raw_action, frame_count)
            state_norm = None
            distance_to_target = None
            distance_definition = None
            target_neuron_distance = None
            target_neuron_z = stats.get("target_neuron_z")
            if target is not None and target.shape[0] == 1 and target_neuron_z is not None:
                target_neuron_distance = float(abs(float(target_neuron_z) - float(target[0])))
                distance_to_target = target_neuron_distance
                distance_definition = "target_neuron_abs_z_error"
            if state is not None:
                state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
                if np.isfinite(state_arr).all():
                    state_norm = float(np.linalg.norm(state_arr))
                    if target is not None and target.shape[0] == state_arr.shape[0]:
                        # Legacy full-vector target diagnostics only. AVA scalar targets use the branch above.
                        distance_to_target = float(np.linalg.norm(state_arr - target))
                        distance_definition = "state_vector_euclidean_legacy"

            raw_actions.append(raw_action)
            actions.append(action)
            frame_diagnostics.append(
                {
                    "frame": int(frame_count),
                    "source_frame_index": int(source_frame_index),
                    "frame_time": frame_time_info["frame_time"],
                    "frame_time_source": frame_time_info["frame_time_source"],
                    "frame_time_fallback": bool(frame_time_info["frame_time_fallback"]),
                    "raw_action": int(raw_action),
                    "action": int(action),
                    "p_action1": float(p_action1),
                    "coverage_ratio": float(stats.get("coverage_ratio", 0.0)),
                    "selected_value": (
                        None if stats.get("selected_value") is None else float(stats.get("selected_value"))
                    ),
                    "state_ready": bool(state is not None),
                    "state_norm": state_norm,
                    "distance_to_target": distance_to_target,
                    "distance_definition": distance_definition,
                    "target_neuron_value": (
                        None if stats.get("target_neuron_value") is None else float(stats.get("target_neuron_value"))
                    ),
                    "target_neuron_z": None if target_neuron_z is None else float(target_neuron_z),
                    "target_neuron_distance": target_neuron_distance,
                    "block_reason": block_reason,
                }
            )

            # LabJack 输出: 每个 action=1 独立发送指令
            if labjack_sender is not None and action == 1:
                labjack_sender.send_operations([
                    labjack_sender.make_operation(DEFAULT_TRAIN_CONFIG.light_pulse_ms, [0, 0, 0, 0, 0, 0, 0, 1]),
                    labjack_sender.make_operation(0, [0, 0, 0, 0, 0, 0, 0, 0]),
                ])
                print(
                    f"[subscriber] frame={frame_count:5d}  "
                    f">>> LIGHT ON (channel 7, {DEFAULT_TRAIN_CONFIG.light_pulse_ms}ms) <<<"
                )

            if verbose and (state is not None or action_fn is not None):
                guard_suffix = f"  blocked={block_reason}" if block_reason else ""
                print(f"[subscriber] frame={frame_count:5d}  "
                    f"p(light)={p_action1:.4f}  raw_action={raw_action}  "
                    f"action={action}{guard_suffix}  coverage={stats['coverage_ratio']:.2f}")

            if frame_count % 100 == 0 and not verbose:
                print(f"[subscriber] {frame_count} frames received, "
                    f"{state_ready_count} state-ready, "
                    f"raw_action1_ratio={sum(1 for a in raw_actions if a == 1) / max(1, len(raw_actions)):.3f}, "
                    f"action1_ratio={sum(1 for a in actions if a == 1) / max(1, len(actions)):.3f}")

    except KeyboardInterrupt:
        interrupted = True
        print(f"[subscriber] Interrupted after {frame_count} frames. Stopping.")
    finally:
        sock.close(linger=0)
        if labjack_sender is not None:
            labjack_sender.send_operations([
                labjack_sender.make_operation(0, [0, 0, 0, 0, 0, 0, 0, 0]),
            ])
            labjack_sender.close()
    guard_stats = action_guard.summary()
    guard_stats.update(
        {
            "raw_action1_count": int(sum(1 for a in raw_actions if a == 1)),
            "final_action1_count": int(sum(1 for a in actions if a == 1)),
            "raw_action1_ratio": float(sum(1 for a in raw_actions if a == 1) / max(1, len(raw_actions))),
            "final_action1_ratio": float(sum(1 for a in actions if a == 1) / max(1, len(actions))),
            "interrupted": bool(interrupted),
        }
    )
    _finalize_frame_diagnostics(frame_diagnostics, horizon=3)
    print(f"[subscriber] Done. {frame_count} frames, {state_ready_count} state-ready, "
          f"raw_action1_count={guard_stats['raw_action1_count']}, "
          f"action1_count={guard_stats['final_action1_count']}, "
          f"blocked={guard_stats['blocked_total']}")
    return actions, guard_stats, frame_diagnostics


# ============================================================
# 闭环实验后分析
# ============================================================

def _run_post_analysis(
    out_dir: Path,
    h5_path: Path,
    analyze_h5: Optional[str],
    rl_start_frame: Optional[float],
    signal_source: str,
) -> None:
    """调用 scripts.analyze_closed_loop 生成 HTML + JSON 分析报告。"""
    closed_loop_h5 = Path(analyze_h5) if analyze_h5 else h5_path
    if not closed_loop_h5.exists():
        print(f"[online] Post-analysis skipped: H5 not found ({closed_loop_h5})")
        return

    try:
        from sac.analyze_closed_loop import analyze_closed_loop
    except ImportError:
        print("[online] Post-analysis skipped: cannot import analyze_closed_loop")
        return

    print(f"[online] Running post-analysis on {closed_loop_h5} ...")
    try:
        html_path = analyze_closed_loop(
            out_dir=out_dir,
            closed_loop_h5=closed_loop_h5,
            output_dir=out_dir / "analysis",
            rl_start_frame=rl_start_frame,
            signal_source=signal_source,
        )
        print(f"[online] Post-analysis complete: {html_path}")
    except Exception as exc:
        print(f"[online] Post-analysis failed (non-fatal): {exc}")


# ============================================================
# 最小测试入口
# ============================================================

if __name__ == "__main__":
    summary = run_online_workflow(
        h5_path=Path(DEFAULT_TRAIN_CONFIG.h5_path),
        out_dir=Path(r"E:\Ikrma\20260519_closedloop_wormRL\realtime_results\post_analyze_train_20260519_23-35-01"),
        mode="real",
        controller="sac",
        zmq_host="127.0.0.1",
        zmq_port=33091,
        signal_source=DEFAULT_TRAIN_CONFIG.signal_source,
        channel_index=DEFAULT_TRAIN_CONFIG.channel_index,
        max_frames=0,
        labjack_enabled = True,
        updates=DEFAULT_TRAIN_CONFIG.updates,
        ensemble_n=DEFAULT_TRAIN_CONFIG.ensemble_n,
        device=DEFAULT_TRAIN_CONFIG.device,
        analyze_h5=None,
        ava_id=1,
    )
    print(f"Done. Summary keys: {sorted(summary.keys())}")
