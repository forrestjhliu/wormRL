from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import h5py
import numpy as np
from sklearn.decomposition import PCA

try:
    from .config import (
        DEFAULT_SIGNAL_SOURCE,
        DEFAULT_CHANNEL_INDEX,
        DEFAULT_TARGET_POST_LIGHT_FRAME_START,
        DEFAULT_TARGET_POST_LIGHT_FRAMES,
        SIGNAL_SOURCE_CHOICES,
        fps,
    )
    from .sac_agent import Replay
except ImportError:
    from config import (
        DEFAULT_SIGNAL_SOURCE,
        DEFAULT_CHANNEL_INDEX,
        DEFAULT_TARGET_POST_LIGHT_FRAME_START,
        DEFAULT_TARGET_POST_LIGHT_FRAMES,
        SIGNAL_SOURCE_CHOICES,
        fps,
    )
    from sac_agent import Replay

try:
    from utils.filter import batch_denoise_median_sg
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _project_root = str(_Path(__file__).resolve().parents[1])
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)
    from utils.filter import batch_denoise_median_sg

DEFAULT_REWARD_HORIZON = int(3 * fps)

def to_np(x: np.ndarray) -> np.ndarray:
    return np.asarray(x)


def resolve_neuron_column(neuron_ids: np.ndarray, neuron_id: int) -> int:
    """Map a stable neuron ID to the feature column used by the training matrix."""
    ids = np.asarray(neuron_ids, dtype=np.int64).reshape(-1)
    matches = np.flatnonzero(ids == int(neuron_id))
    if matches.size == 0:
        raise ValueError(f"ava_id not found in training neuron IDs: {neuron_id}")
    return int(matches[0])


def compute_neuron_zscore(
    signal_tn: np.ndarray,
    neuron_col: int,
    mean: Optional[float] = None,
    std: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Return one neuron's z-scored trace and the normalization stats."""
    signal = np.asarray(signal_tn, dtype=np.float32)
    col = int(neuron_col)
    if signal.ndim != 2:
        raise ValueError(f"signal_tn must be 2D, got shape={signal.shape}")
    if col < 0 or col >= signal.shape[1]:
        raise ValueError(f"neuron_col out of range: {col}, valid=[0,{signal.shape[1] - 1}]")

    trace = signal[:, col].astype(np.float32)
    finite = trace[np.isfinite(trace)]
    if finite.size == 0:
        raise ValueError(f"target neuron column {col} has no finite values")

    mu = float(np.nanmean(trace)) if mean is None else float(mean)
    sigma = float(np.nanstd(trace)) if std is None else float(std)
    if not np.isfinite(sigma) or sigma <= 1e-8:
        sigma = 1.0

    z = ((trace - mu) / sigma).astype(np.float32)
    return z, {
        "target_neuron_col": float(col),
        "target_neuron_mean": float(mu),
        "target_neuron_std": float(sigma),
    }


def normalize_signal_source(signal_source: str) -> str:
    """Normalize the H5 signal source used as the neural activity matrix."""
    value = str(signal_source).strip().lower()
    if value not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")
    return value


def ensure_time_major(x: np.ndarray, expected_feat: Optional[int] = None) -> np.ndarray:
    """确保 ratio 数据为 (T, F) 格式（T=时间步数，F=特征维度）。"""
    x = to_np(x)
    if x.ndim != 2:
        raise ValueError(f"D/ratio 期望为2维数组，得到 shape={x.shape}")
    if expected_feat is not None:
        # 兼容旧数据：显式用 expected_feat 做定向判断
        if x.shape[1] == expected_feat:
            return x
        if x.shape[0] == expected_feat:
            return x.T
    # 启发式：通常 (F, T) 会让 T 远大于 F，因此把“更大的维度”当作时间维
    if x.shape[0] >= x.shape[1]:
        # (T, F) 更像
        return x
    return x.T


def load_h5(h5_path: str, signal_source: str = DEFAULT_SIGNAL_SOURCE) -> Tuple[np.ndarray, np.ndarray]:
    """Read neural activity and light signal from processed_data.h5 or data_loader_saved.h5."""
    signal_source = normalize_signal_source(signal_source)

    with h5py.File(h5_path, "r") as f:
        top_level_keys = list(f.keys())

        # 检查是否是 data_loader_saved.h5 格式
        if "data_loader" in top_level_keys:
            return load_h5_data_loader(f, signal_source=signal_source)

        # 原有的 processed_data.h5 格式
        D_exists = "D" in f
        E_exists = "E" in f
        D_keys = list(f["D"].keys()) if D_exists else []
        ratio_exists = D_exists and "ratio" in f["D"]
        signal_exists = D_exists and signal_source in f["D"]

        signal_raw = None
        e_raw = None

        # --- locate neural signal ---
        if D_exists and signal_exists:
            signal_raw = f["D"][signal_source][()]
        else:
            if "D_dsos_signal_dict" not in f:
                raise KeyError(
                    f"Neither D/{signal_source} nor D_dsos_signal_dict exists. "
                    f"top_level_keys={top_level_keys}"
                )

            d_group = f["D_dsos_signal_dict"]
            if signal_source not in d_group:
                raise KeyError(
                    f"Missing D_dsos_signal_dict/{signal_source} group. "
                    f"available={list(d_group.keys())}"
                )

            signal_obj = d_group[signal_source]
            if isinstance(signal_obj, h5py.Dataset):
                signal_raw = signal_obj[()]
            else:
                signal_keys = list(signal_obj.keys())
                signal_keys = sorted(signal_keys, key=lambda k: int(k))
                vectors = [to_np(signal_obj[k][()]) for k in signal_keys]
                signal_raw = np.stack(vectors, axis=0)  # (F, T)

        ratio = ensure_time_major(signal_raw)

        # --- locate E ---
        if E_exists:
            e_raw = to_np(f["E"][()]).reshape(-1)
        else:
            if "E_light_on_interval" not in f:
                raise KeyError(f"Neither E nor E_light_on_interval exists. top_level_keys={top_level_keys}")

            intervals = to_np(f["E_light_on_interval"][()])
            intervals = np.asarray(intervals)
            if intervals.ndim != 2 or intervals.shape[1] != 2:
                raise ValueError(f"E_light_on_interval 期望 shape=(N,2)，实际 shape={intervals.shape}")

            T = ratio.shape[0]
            times = np.arange(T, dtype=np.float32)
            e_raw = np.zeros(T, dtype=np.float32)
            for s, e_end in intervals:
                s_f = float(s)
                e_f = float(e_end)
                mask = (times >= s_f) & (times <= e_f)
                e_raw[mask] = 1.0

        e = to_np(e_raw)
    e = e.reshape(-1)
    if len(e) != ratio.shape[0]:
        # 有些数据会多一维或长度略不一致，尽量对齐
        t = min(len(e), ratio.shape[0])
        ratio = ratio[:t]
        e = e[:t]
    return ratio.astype(np.float32), e.astype(np.float32)


def build_states(
    ratio_t116: np.ndarray,
    pca_dim: int = 4,
    stack_frames: int = int(3 * fps),
    extra_frame_feature: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, PCA]:
    """对单帧 116 维做 PCA，然后堆叠前 stack_frames 帧，得到 20 维状态。"""
    # 单帧 PCA: 116 -> 4
    ratio_t116 = np.asarray(ratio_t116, dtype=np.float32)
    empty_frame_mask = ~np.isfinite(ratio_t116).any(axis=1)
    bad_mask = ~np.isfinite(ratio_t116)
    bad_count = int(bad_mask.sum())
    if bad_count > 0:
        # Fill missing values column-wise before PCA to avoid hard failure.
        x = ratio_t116.copy()
        x[bad_mask] = np.nan
        col_mean = np.nanmean(x, axis=0)
        col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0).astype(np.float32)
        row_idx, col_idx = np.where(np.isnan(x))
        x[row_idx, col_idx] = col_mean[col_idx]
        ratio_t116 = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        print(
            f"[build_states] invalid values before PCA: {bad_count} "
            f"({bad_count / ratio_t116.size:.2%}); applied column-mean imputation"
        )

    pca = PCA(n_components=pca_dim, random_state=0)
    z_t4 = pca.fit_transform(ratio_t116).astype(np.float32)  # (T, 4)
    if extra_frame_feature is not None:
        score_scale = np.sqrt(np.asarray(pca.explained_variance_, dtype=np.float32)).reshape(1, -1)
        score_scale = np.where(np.isfinite(score_scale) & (score_scale > 1e-8), score_scale, 1.0)
        z_t4 = (z_t4 / score_scale).astype(np.float32)
        pca.score_scale_ = score_scale.reshape(-1).astype(np.float32)
    else:
        pca.score_scale_ = np.ones((int(pca_dim),), dtype=np.float32)
    z_t4[empty_frame_mask] = np.nan

    if extra_frame_feature is not None:
        extra = np.asarray(extra_frame_feature, dtype=np.float32).reshape(-1, 1)
        if extra.shape[0] != z_t4.shape[0]:
            raise ValueError(
                f"extra_frame_feature length mismatch: {extra.shape[0]} vs {z_t4.shape[0]}"
            )
        z_t4 = np.concatenate([extra, z_t4.astype(np.float32)], axis=1)

    # 堆叠前 stack_frames 帧：形成 (T, 20)，t<stack_frames-1 用 NaN 占位后续丢弃
    t = z_t4.shape[0]
    frame_dim = int(z_t4.shape[1])
    state_dim = frame_dim * stack_frames
    states = np.full((t, state_dim), np.nan, dtype=np.float32)
    for i in range(stack_frames - 1, t):
        window = z_t4[i - stack_frames + 1 : i + 1].reshape(-1)
        states[i] = window.astype(np.float32)
    return states, pca


def project_states_with_pca(
    ratio_t116: np.ndarray,
    pca: PCA,
    stack_frames: int = int(3 * fps),
    extra_frame_feature: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project new time-major features with an existing PCA, then stack frames."""
    ratio_t116 = np.asarray(ratio_t116, dtype=np.float32)
    if ratio_t116.ndim != 2:
        raise ValueError(f"ratio_t116 must be 2D, got shape={ratio_t116.shape}")

    pca_mean = np.asarray(pca.mean_, dtype=np.float32).reshape(-1)
    if ratio_t116.shape[1] != pca_mean.shape[0]:
        raise ValueError(f"PCA feature dim mismatch: ratio={ratio_t116.shape[1]}, pca={pca_mean.shape[0]}")

    empty_frame_mask = ~np.isfinite(ratio_t116).any(axis=1)
    bad_mask = ~np.isfinite(ratio_t116)
    if bool(bad_mask.any()):
        x = ratio_t116.copy()
        row_idx, col_idx = np.where(bad_mask)
        x[row_idx, col_idx] = pca_mean[col_idx]
        ratio_t116 = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    z_t = pca.transform(ratio_t116).astype(np.float32)
    score_scale = getattr(pca, "score_scale_", None)
    if score_scale is not None:
        score_scale = np.asarray(score_scale, dtype=np.float32).reshape(1, -1)
        score_scale = np.where(np.isfinite(score_scale) & (score_scale > 1e-8), score_scale, 1.0)
        z_t = (z_t / score_scale).astype(np.float32)
    z_t[empty_frame_mask] = np.nan
    if extra_frame_feature is not None:
        extra = np.asarray(extra_frame_feature, dtype=np.float32).reshape(-1, 1)
        if extra.shape[0] != z_t.shape[0]:
            raise ValueError(f"extra_frame_feature length mismatch: {extra.shape[0]} vs {z_t.shape[0]}")
        z_t = np.concatenate([extra, z_t], axis=1)
    t, pca_dim = z_t.shape
    state_dim = pca_dim * int(stack_frames)
    states = np.full((t, state_dim), np.nan, dtype=np.float32)
    for i in range(int(stack_frames) - 1, t):
        states[i] = z_t[i - int(stack_frames) + 1 : i + 1].reshape(-1).astype(np.float32)
    return states


def resolve_post_light_frame_offsets(
    post_light_frames: int = DEFAULT_TARGET_POST_LIGHT_FRAMES,
    post_light_frame_start: int = DEFAULT_TARGET_POST_LIGHT_FRAME_START,
) -> Tuple[int, int, np.ndarray]:
    """Resolve the inclusive post-light frame offset range.

    Offsets are relative to each light event end: 0 is the final light-on frame,
    1 is the first frame after the light turns off, and so on.
    """
    start = int(post_light_frame_start)
    end = int(post_light_frames)
    if start < 0:
        raise ValueError(f"post_light_frame_start must be >= 0, got {start}")
    if end < start:
        raise ValueError(
            "post_light_frame_end must be >= post_light_frame_start, "
            f"got start={start}, end={end}"
        )
    offsets = np.arange(start, end + 1, dtype=np.int64)
    return start, end, offsets


def light_event_end_indices(e_t: np.ndarray) -> np.ndarray:
    """Return the final frame index of each contiguous light-on event."""
    light_on = np.asarray(e_t, dtype=np.float32).reshape(-1) > 0.5
    if light_on.shape[0] == 0:
        return np.asarray([], dtype=np.int64)

    padded = np.concatenate([[False], light_on, [False]])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    return ends.astype(np.int64)


def select_target(
    states_t20: np.ndarray,
    mode: str,
    index: Optional[int],
    file_path: Optional[str],
    e_t: Optional[np.ndarray] = None,
    post_light_frames: int = DEFAULT_TARGET_POST_LIGHT_FRAMES,
    target_neuron_z: Optional[np.ndarray] = None,
    target_quantile: float = 0.95,
) -> np.ndarray:
    """根据不同模式选择 20 维目标状态。"""
    states = np.asarray(states_t20, dtype=np.float32)
    valid_mask = ~np.isnan(states).any(axis=1)
    valid = states[valid_mask]
    if valid.shape[0] == 0:
        raise ValueError("没有可用 state（可能数据太短或堆叠参数不合理）")

    if mode == "post_light_mean":
        if e_t is None:
            raise ValueError("mode=post_light_mean requires e_t light labels")
        e = np.asarray(e_t, dtype=np.float32).reshape(-1)
        t = min(int(e.shape[0]), int(states.shape[0]))
        if t <= 0:
            raise ValueError("empty states/e_t for mode=post_light_mean")
        states = states[:t]
        valid_mask = valid_mask[:t]
        e = e[:t]

        _start, _end, offsets = resolve_post_light_frame_offsets(post_light_frames=post_light_frames)
        light_idx = light_event_end_indices(e)
        if light_idx.shape[0] == 0:
            raise ValueError("mode=post_light_mean found no light-on frames in e_t")

        candidate_idx = (light_idx[:, None].astype(np.int64) + offsets[None, :]).reshape(-1)
        candidate_idx = np.unique(candidate_idx[(candidate_idx >= 0) & (candidate_idx < t)])
        candidate_idx = candidate_idx[valid_mask[candidate_idx]]
        if candidate_idx.shape[0] == 0:
            raise ValueError("mode=post_light_mean found no valid post-light states")
        return states[candidate_idx].mean(axis=0).astype(np.float32)

    if mode == "mean_last":
        k = min(5, valid.shape[0])
        return valid[-k:].mean(axis=0)
    if mode == "from_index":
        if index is None:
            raise ValueError("mode=from_index 需要 --target_index")
        idx = int(np.clip(index, 0, valid.shape[0] - 1))
        return valid[idx].copy()
    if mode == "from_file":
        if not file_path:
            raise ValueError("mode=from_file 需要 --target_file")
        x = np.load(file_path)
        x = x.reshape(-1).astype(np.float32)
        if x.shape[0] != valid.shape[1]:
            raise ValueError(f"target 维度不匹配：期望 {valid.shape[1]}，得到 {x.shape[0]}")
        return x
    if mode == "ava":
        if target_neuron_z is None:
            raise ValueError("mode=ava requires target_neuron_z")
        z = np.asarray(target_neuron_z, dtype=np.float32).reshape(-1)
        finite = z[np.isfinite(z)]
        if finite.size == 0:
            raise ValueError("mode=ava found no finite target-neuron z values")
        q = float(target_quantile)
        if not (0.0 < q < 1.0):
            raise ValueError(f"target_quantile must be in (0,1), got {q}")
        return np.asarray([float(np.nanquantile(finite, q))], dtype=np.float32)
    raise ValueError(f"未知 target_mode: {mode}")


def compute_reward_signal(
    states: np.ndarray,
    target: np.ndarray,
    action_mask: Optional[np.ndarray] = None,
    horizon: int = DEFAULT_REWARD_HORIZON,
    normalize: bool = False,
    clip: float = 0.0,
    action_penalty_lambda: float = 0.0,
    distance_mode: str = "euclidean",
    distance_state_index: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    统一的距离改进奖励信号计算。

    reward = d(t) - d(t + horizon)

    若 action_penalty_lambda > 0，则对 action=1 的帧减去 lambda，
    即 r = d(t) - d(t+H) - lambda * a，抑制不必要的打光。

    Parameters
    ----------
    ...
    action_penalty_lambda : float
        打光惩罚系数。对 action=1 的帧在原始奖励中减去此值。
        在 normalize 之前施加，单位与原始距离改进量一致。
    """
    states = np.asarray(states, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    # 丢弃含 NaN 的前几帧
    valid_mask = ~np.isnan(states).any(axis=1)
    if not bool(valid_mask.any()):
        raise ValueError("No finite states for reward computation.")
    first_valid = int(np.argmax(valid_mask))
    t = states.shape[0]
    end = t - horizon

    if end <= first_valid:
        raise ValueError(
            f"Not enough valid states for horizon={horizon}: "
            f"first_valid={first_valid}, end={end}"
        )

    start = max(first_valid, 0)

    # d(t) - d(t+horizon)
    if distance_mode == "target_neuron":
        if distance_state_index is None:
            raise ValueError("distance_mode=target_neuron requires distance_state_index")
        idx = int(distance_state_index)
        if idx < 0 or idx >= states.shape[1]:
            raise ValueError(f"distance_state_index out of range: {idx}, state_dim={states.shape[1]}")
        target_scalar = float(target.reshape(-1)[0])

        def dist(x: np.ndarray) -> np.ndarray:
            return np.abs(x[:, idx] - target_scalar)

    elif distance_mode == "euclidean":
        dist = lambda x: np.linalg.norm(x - target, axis=-1)
    else:
        raise ValueError(f"unknown distance_mode: {distance_mode}")
    d_t = dist(states[start:end])
    d_t3 = dist(states[start + horizon : end + horizon])
    r = d_t - d_t3

    if action_mask is not None:
        a = np.asarray(action_mask, dtype=np.float32).reshape(-1)
        if a.shape[0] == r.shape[0]:
            pass
        elif a.shape[0] >= end:
            a = a[start:end]
        else:
            raise ValueError(
                f"action_mask has incompatible length: len={a.shape[0]}, "
                f"expected {r.shape[0]} or at least {end}"
            )
        r = r * a

    if action_penalty_lambda > 0 and action_mask is not None:
        a_slice = a if a.shape[0] == r.shape[0] else a[start:end]
        r = r - action_penalty_lambda * a_slice

    # 使用 nanmean/nanstd，确保 NaN 不污染统计量
    r_mean = float(np.nanmean(r))
    r_std = float(np.nanstd(r) + 1e-8)
    r_out = r.copy()

    if normalize:
        r_out = (r_out - r_mean) / r_std
        if clip > 0:
            r_out = np.clip(r_out, -clip, clip)

    stats = {
        "transitions": float(end - start),
        "reward_mean": r_mean,
        "reward_std": r_std,
        "reward_norm_mean": float(np.nanmean(r_out)),
        "reward_norm_std": float(np.nanstd(r_out)),
        "start_index": float(start),
        "end_index_exclusive": float(end),
        "horizon": int(horizon),
        "distance_mode": str(distance_mode),
        "distance_state_index": None if distance_state_index is None else int(distance_state_index),
    }
    return r_out, stats


def build_offline_replay(
    states_t20: np.ndarray,
    e_t: np.ndarray,
    target: np.ndarray,
    reward_on_action_only: bool,
    reward_clip: float,
    replay_size: int,
    action_penalty_lambda: float = 0.0,
    distance_mode: str = "euclidean",
    distance_state_index: Optional[int] = None,
) -> Tuple[Replay, Dict[str, float]]:
    """基于离线轨迹构建经验回放，并完成 reward 归一化。"""
    states = states_t20
    state_dim = states.shape[1]

    # 构建动作掩码：e_t > 0.5 → 1，否则 0
    a_full = (np.asarray(e_t, dtype=np.float32).reshape(-1) > 0.5).astype(np.float32)

    # 计算奖励信号（统一函数）
    action_mask = a_full if reward_on_action_only else None
    r_norm, stats = compute_reward_signal(
        states,
        target=np.asarray(target, dtype=np.float32).reshape(-1),
        action_mask=action_mask,
        normalize=True,
        clip=reward_clip if reward_clip > 0 else 0.0,
        action_penalty_lambda=action_penalty_lambda,
        distance_mode=distance_mode,
        distance_state_index=distance_state_index,
    )

    # 重新获取有效的 start/end（compute_reward_signal 中已计算）
    start = int(stats["start_index"])
    end = int(stats["end_index_exclusive"])
    n = int(stats["transitions"])

    # 用原始未归一化的奖励（r_norm 已是归一化后的）构建 buffer
    buf = Replay(replay_size, state_dim)
    added = 0
    dropped = 0
    for i in range(n):
        si = states[start + i]
        spi = states[start + i + 1]
        if not (np.isfinite(si).all() and np.isfinite(spi).all() and np.isfinite(r_norm[i])):
            dropped += 1
            continue
        ai = int(a_full[start + i] > 0.5)
        buf.add(si, ai, float(r_norm[i]), spi, False)
        added += 1

    stats["replay_transitions"] = float(added)
    stats["dropped_missing_replay_transitions"] = float(dropped)

    return buf, stats


def load_h5_data_loader(f, signal_source: str = DEFAULT_SIGNAL_SOURCE) -> Tuple[np.ndarray, np.ndarray]:
    """Read neural activity and light signal from data_loader_saved.h5 format."""
    signal_source = normalize_signal_source(signal_source)
    table_key = f"data_loader/dataframes/{signal_source}/ori_dataframe/table"
    if table_key not in f:
        raise KeyError(f"Missing data_loader signal table: {table_key}")
    table = f[table_key][:]

    time_col = table["time"]
    id_col = table["id"]
    signal_col = table["all_raw_signals"]

    unique_times = np.unique(time_col)
    T = len(unique_times)
    time_to_idx = {t: i for i, t in enumerate(unique_times)}

    # Keep only finite signal rows first, then validate ids.
    signal_valid_mask = np.isfinite(signal_col)
    times = np.asarray(time_col[signal_valid_mask])
    ids_raw = np.asarray(id_col[signal_valid_mask], dtype=np.float64)
    signals = np.asarray(signal_col[signal_valid_mask], dtype=np.float32)

    id_finite_mask = np.isfinite(ids_raw)
    id_int_mask = np.isclose(ids_raw, np.round(ids_raw))
    id_nonneg_mask = ids_raw >= 0
    valid_row_mask = id_finite_mask & id_int_mask & id_nonneg_mask

    times = times[valid_row_mask]
    ids = np.round(ids_raw[valid_row_mask]).astype(np.int64)
    signals = signals[valid_row_mask]

    unique_ids = np.unique(ids)
    n_neurons = int(unique_ids.shape[0])
    if n_neurons <= 0:
        raise ValueError(f"No valid neuron ids found in data_loader {signal_source} table.")

    # Map arbitrary neuron ids to contiguous feature columns [0..n_neurons-1].
    id_to_col = {int(neuron_id): col for col, neuron_id in enumerate(unique_ids.tolist())}

    signal = np.full((T, n_neurons), np.nan, dtype=np.float32)
    skipped_time_rows = 0
    for i in range(len(signals)):
        time_key = times[i]
        if time_key not in time_to_idx:
            skipped_time_rows += 1
            continue
        t_idx = int(time_to_idx[time_key])
        neuron_col = id_to_col[int(ids[i])]
        signal[t_idx, neuron_col] = signals[i]

    light_intervals = f["data_loader/highlight_data/light_on_interval_in_volume"][:]
    e = np.zeros(T, dtype=np.float32)
    for s, e_end in light_intervals:
        mask = (unique_times >= s) & (unique_times <= e_end)
        e[mask] = 1.0

    signal_nan = int(np.isnan(signal).sum())
    dropped_rows = int(signal_valid_mask.sum()) - int(len(signals))
    id_min = int(unique_ids.min())
    id_max = int(unique_ids.max())
    print(
        f"[load_h5_data_loader] source={signal_source}, signal shape: {signal.shape}, e sum: {int(e.sum())}, "
        f"signal_nan: {signal_nan} ({signal_nan / signal.size:.2%}), "
        f"neuron_ids: n={n_neurons}, min={id_min}, max={id_max}, "
        f"dropped_rows={dropped_rows}, skipped_time_rows={skipped_time_rows}"
    )
    return signal, e


# ---- 在线特征投影 ----

def load_offline_neuron_ids(train_h5_path: str, signal_source: str = DEFAULT_SIGNAL_SOURCE) -> np.ndarray:
    """从训练 H5 重建离线神经元 ID 顺序: sorted(unique(valid ids))。"""
    if not Path(train_h5_path).exists():
        raise FileNotFoundError(f"train h5 not found: {train_h5_path}")
    if signal_source not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")

    table_key = f"data_loader/dataframes/{signal_source}/ori_dataframe/table"
    with h5py.File(train_h5_path, "r") as h5f:
        if table_key not in h5f:
            raise KeyError(f"missing key in train h5: {table_key}")
        table = h5f[table_key][:]

    ids_raw = np.asarray(table["id"], dtype=np.float64)
    valid = np.isfinite(ids_raw) & np.isclose(ids_raw, np.round(ids_raw)) & (ids_raw >= 0)
    ids = np.round(ids_raw[valid]).astype(np.int64)
    unique_ids = np.unique(ids)
    if unique_ids.size <= 0:
        raise ValueError(f"no valid neuron ids from train h5 source={signal_source}")
    return unique_ids


class OnlineFeatureProjector:
    """将在线 ZMQ 帧 (id-indexed sparse vector) 对齐到离线 PCA 特征空间。

    按神经元 ID 匹配 (非位置索引), 缺失 ID 按 fill_policy 填充,
    滚动缓冲区批量降噪, PCA 投影并帧堆叠得到 state。
    """

    def __init__(
        self,
        offline_neuron_ids: np.ndarray,
        pca_components: np.ndarray,
        pca_mean: np.ndarray,
        stack_frames: int,
        pca_score_scale: Optional[np.ndarray] = None,
        channel_index: int = DEFAULT_CHANNEL_INDEX,
        fill_policy: str = "carry",
        ava_id: Optional[int] = None,
        target_neuron_mean: Optional[float] = None,
        target_neuron_std: Optional[float] = None,
        denoise_enabled: bool = False,
        denoise_median_kernel: int = 7,
        denoise_savgol_window: int = 11,
        denoise_savgol_polyorder: int = 3,
    ) -> None:
        self.offline_neuron_ids = np.asarray(offline_neuron_ids, dtype=np.int64).reshape(-1)
        self.id_to_col = {int(nid): idx for idx, nid in enumerate(self.offline_neuron_ids.tolist())}

        self.pca_components = np.asarray(pca_components, dtype=np.float32)
        self.pca_mean = np.asarray(pca_mean, dtype=np.float32).reshape(-1)
        if pca_score_scale is None:
            self.pca_score_scale = np.ones((self.pca_components.shape[0],), dtype=np.float32)
        else:
            scale = np.asarray(pca_score_scale, dtype=np.float32).reshape(-1)
            if scale.shape[0] != self.pca_components.shape[0]:
                raise ValueError(
                    "pca_score_scale length mismatch: "
                    f"{scale.shape[0]} vs {self.pca_components.shape[0]}"
                )
            self.pca_score_scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0).astype(np.float32)
        self.stack_frames = int(stack_frames)
        self.channel_index = int(channel_index)
        self.fill_policy = str(fill_policy)
        self.ava_id = None if ava_id is None else int(ava_id)
        self.target_neuron_mean = None if target_neuron_mean is None else float(target_neuron_mean)
        self.target_neuron_std = None if target_neuron_std is None else float(target_neuron_std)
        if self.target_neuron_std is not None and (
            not np.isfinite(self.target_neuron_std) or self.target_neuron_std <= 1e-8
        ):
            self.target_neuron_std = 1.0

        self.feature_dim = int(self.pca_mean.shape[0])
        if self.offline_neuron_ids.shape[0] != self.feature_dim:
            raise ValueError(
                "offline neuron id count and PCA feature dim mismatch: "
                f"{self.offline_neuron_ids.shape[0]} vs {self.feature_dim}"
            )
        if self.pca_components.ndim != 2 or self.pca_components.shape[1] != self.feature_dim:
            raise ValueError(
                "invalid pca_components shape, expected [pca_dim, feature_dim], got "
                f"{self.pca_components.shape}"
            )
        self.target_neuron_col = None
        if self.ava_id is not None:
            self.target_neuron_col = resolve_neuron_column(self.offline_neuron_ids, self.ava_id)
            if self.target_neuron_mean is None or self.target_neuron_std is None:
                raise ValueError("target_neuron_mean/std are required when ava_id is set")

        self.last_feature = self.pca_mean.copy()
        self.z_history: Deque[np.ndarray] = deque(maxlen=self.stack_frames)

        self.denoise_enabled = bool(denoise_enabled)
        if self.denoise_enabled:
            self._denoise_k = int(denoise_median_kernel)
            self._denoise_sg = int(denoise_savgol_window)
            self._denoise_poly = int(denoise_savgol_polyorder)
            self._denoise_max_len = max(self._denoise_sg, self._denoise_k) + 20
            self._denoise_buffer: List[np.ndarray] = []
        else:
            self._denoise_buffer = None

    def _fill_missing(self, values: np.ndarray) -> np.ndarray:
        filled = values.copy()
        missing = ~np.isfinite(filled)

        if self.fill_policy == "mean":
            filled[missing] = self.pca_mean[missing]
        elif self.fill_policy == "zero":
            filled[missing] = 0.0
        else:
            carry_values = self.last_feature
            replace = carry_values.copy()
            replace[~np.isfinite(replace)] = self.pca_mean[~np.isfinite(replace)]
            filled[missing] = replace[missing]
        return filled

    def _batch_denoise(self, feature: np.ndarray) -> np.ndarray:
        """滚动缓冲区批量降噪。

        新帧加入缓冲区 → 全缓冲区做 Median+SG 滤波。
        返回整个降噪后的矩阵 [n, F] (n≥3), 或原始帧 (n<3, ndim=1)。
        调用方必须用返回的降噪值重建 z_history, 因为历史帧也被滤波修正了。
        """
        self._denoise_buffer.append(feature.copy())
        if len(self._denoise_buffer) > self._denoise_max_len * 2:
            self._denoise_buffer = self._denoise_buffer[-self._denoise_max_len:]

        n = len(self._denoise_buffer)
        if n < 3:
            return feature  # 1D, 未降噪

        raw = np.stack(self._denoise_buffer, axis=0)
        denoised = batch_denoise_median_sg(
            raw,
            median_kernel=self._denoise_k,
            savgol_window=self._denoise_sg,
            savgol_polyorder=self._denoise_poly,
        )
        return denoised  # [n, F], n≥3

    def _project_frame_feature(self, feature: np.ndarray) -> np.ndarray:
        pca_z = np.matmul(feature - self.pca_mean, self.pca_components.T).astype(np.float32)
        pca_z = (pca_z / self.pca_score_scale).astype(np.float32)
        if self.target_neuron_col is None:
            return pca_z
        raw_value = float(feature[int(self.target_neuron_col)])
        target_z = (raw_value - float(self.target_neuron_mean)) / float(self.target_neuron_std)
        return np.concatenate([[np.float32(target_z)], pca_z], axis=0).astype(np.float32)

    def frame_to_state(self, message: dict) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        fluorescence = np.asarray(message.get("fluorescence"), dtype=np.float32)
        online_ids = np.asarray(message.get("neuron_pred_ids", []), dtype=np.float64).reshape(-1)
        if fluorescence.size == 0 or online_ids.size == 0:
            return None, {
                "matched_offline_neurons": 0.0,
                "offline_neuron_count": float(self.feature_dim),
                "online_neuron_count": float(online_ids.shape[0]),
                "coverage_ratio": 0.0,
                "state_ready": 0.0,
            }
        if fluorescence.ndim < 2:
            raise ValueError(f"unexpected fluorescence shape: {fluorescence.shape}")
        if self.channel_index < 0 or self.channel_index >= fluorescence.shape[1]:
            raise ValueError(
                f"channel_index out of range: {self.channel_index}, "
                f"available=[0,{fluorescence.shape[1] - 1}]"
            )
        if fluorescence.shape[0] != online_ids.shape[0]:
            raise ValueError(
                "fluorescence row count and neuron id count mismatch: "
                f"{fluorescence.shape[0]} vs {online_ids.shape[0]}"
            )

        feature = np.full((self.feature_dim,), np.nan, dtype=np.float32)
        matched = 0
        for row_idx in range(online_ids.shape[0]):
            raw_id = online_ids[row_idx]
            if not (np.isfinite(raw_id) and np.isclose(raw_id, round(raw_id)) and raw_id >= 0):
                continue
            neuron_id = int(round(float(raw_id)))
            col_idx = self.id_to_col.get(neuron_id, None)
            if col_idx is None:
                continue
            value = float(fluorescence[row_idx, self.channel_index])
            if np.isfinite(value):
                feature[col_idx] = value
                matched += 1

        coverage_ratio = float(matched / max(1, self.feature_dim))
        if matched == 0:
            stats = {
                "matched_offline_neurons": 0.0,
                "offline_neuron_count": float(self.feature_dim),
                "online_neuron_count": float(online_ids.shape[0]),
                "coverage_ratio": coverage_ratio,
                "state_ready": 0.0,
            }
            return None, stats

        feature = self._fill_missing(feature)
        self.last_feature = feature

        if self.denoise_enabled:
            denoised_all = self._batch_denoise(feature)  # [n, F] or 1D
            if denoised_all.ndim == 2:
                # 降噪修正了缓冲区中所有历史帧, 用最后 stack_frames 帧的
                # 降噪修正值重新 PCA 投影, 重建 z_history
                n_z = min(self.stack_frames, denoised_all.shape[0])
                self.z_history.clear()
                for i in range(n_z):
                    idx = denoised_all.shape[0] - n_z + i
                    z = self._project_frame_feature(denoised_all[idx])
                    self.z_history.append(z)
            else:
                # 缓冲区不足3帧, 未降噪, 直接投影当前帧
                z = self._project_frame_feature(feature)
                self.z_history.append(z)
        else:
            z = self._project_frame_feature(feature)
            self.z_history.append(z)

        ready = len(self.z_history) >= self.stack_frames
        state = None
        if ready:
            state = np.concatenate(list(self.z_history), axis=0).astype(np.float32)

        stats = {
            "matched_offline_neurons": float(matched),
            "offline_neuron_count": float(self.feature_dim),
            "online_neuron_count": float(online_ids.shape[0]),
            "coverage_ratio": coverage_ratio,
            "state_ready": float(1 if ready else 0),
            "ava_id": None if self.ava_id is None else int(self.ava_id),
            "target_neuron_value": (
                None if self.target_neuron_col is None else float(feature[int(self.target_neuron_col)])
            ),
            "target_neuron_z": (
                None
                if self.target_neuron_col is None
                else float((feature[int(self.target_neuron_col)] - float(self.target_neuron_mean)) / float(self.target_neuron_std))
            ),
        }
        return state, stats
