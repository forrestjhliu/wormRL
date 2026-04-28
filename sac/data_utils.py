from typing import Dict, Optional, Tuple

import h5py
import numpy as np
from sklearn.decomposition import PCA
import os

try:
    from .config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
    from .sac_agent import Replay
except ImportError:
    from config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
    from sac_agent import Replay

import json
import time

def to_np(x: np.ndarray) -> np.ndarray:
    return np.asarray(x)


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
    # 固定写入到本文件目录，避免运行时工作目录不一致导致日志找不到
    log_dir = os.path.join("outputs", "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "debug-474700.log")
    #region agent log (debug-474700) H0
    try:
        print(
            f"[debug-474700] load_h5 called: h5_path={h5_path}, "
            f"signal_source={signal_source}, log_path={log_path}"
        )
        payload = {
            "sessionId": "474700",
            "runId": "pre-fix",
            "hypothesisId": "H0_load_h5_called",
            "location": "data_utils.py:load_h5",
            "message": "entered load_h5()",
            "data": {
                "h5_path": h5_path,
                "abs_h5_path": os.path.abspath(h5_path),
                "signal_source": signal_source,
            },
            "timestamp": int(time.time() * 1000),
        }
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass
    #endregion

    with h5py.File(h5_path, "r") as f:
        top_level_keys = list(f.keys())
        abs_h5_path = os.path.abspath(h5_path)

        # 检查是否是 data_loader_saved.h5 格式
        if "data_loader" in top_level_keys:
            return load_h5_data_loader(f, signal_source=signal_source)

        # 原有的 processed_data.h5 格式
        D_exists = "D" in f
        E_exists = "E" in f
        D_keys = list(f["D"].keys()) if D_exists else []
        ratio_exists = D_exists and "ratio" in f["D"]
        signal_exists = D_exists and signal_source in f["D"]
        ratio_shape = tuple(f["D"]["ratio"].shape) if ratio_exists else None

        #region agent log (debug-474700) H1
        try:
            payload = {
                "sessionId": "474700",
                "runId": "pre-fix",
                "hypothesisId": "H1",
                "location": "data_utils.py:load_h5",
                "message": "opened h5; captured top-level keys and paths",
                "data": {
                    "h5_path": h5_path,
                    "abs_h5_path": abs_h5_path,
                    "exists": os.path.exists(abs_h5_path),
                    "top_level_keys": top_level_keys,
                },
                "timestamp": int(time.time() * 1000),
            }
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
        #endregion

        #region agent log (debug-474700) H2
        try:
            payload = {
                "sessionId": "474700",
                "runId": "pre-fix",
                "hypothesisId": "H2",
                "location": "data_utils.py:load_h5",
                "message": "checked existence of groups D and E",
                "data": {
                    "D_exists": D_exists,
                    "E_exists": E_exists,
                    "D_keys": D_keys,
                    "signal_source": signal_source,
                    "signal_exists": signal_exists,
                },
                "timestamp": int(time.time() * 1000),
            }
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
        #endregion

        #region agent log (debug-474700) H3
        try:
            payload = {
                "sessionId": "474700",
                "runId": "pre-fix",
                "hypothesisId": "H3",
                "location": "data_utils.py:load_h5",
                "message": "checked existence of requested D signal and ratio metadata",
                "data": {
                    "signal_source": signal_source,
                    "signal_exists": signal_exists,
                    "ratio_exists": ratio_exists,
                    "ratio_shape": ratio_shape,
                },
                "timestamp": int(time.time() * 1000),
            }
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
        #endregion

        # region agent log
        try:
            payload = {
                "sessionId": "c83e8f",
                "runId": "pre-fix",
                "hypothesisId": "H1",
                "location": "data_utils.py:load_h5",
                "message": "inspect h5 top-level keys before reading requested D signal",
                "data": {"h5_path": h5_path, "keys": list(f.keys())},
                "timestamp": int(time.time() * 1000),
            }
            with open(os.path.join(log_dir, "debug-c83e8f.log"), "a", encoding="utf-8") as lf:
                lf.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
        # endregion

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
                # observed structure:
                # D_dsos_signal_dict/{source} is a Group where each numeric key (e.g. "0","1",...)
                # stores one vector of length T.
                signal_keys = list(signal_obj.keys())
                signal_keys = sorted(signal_keys, key=lambda k: int(k))
                vectors = [to_np(signal_obj[k][()]) for k in signal_keys]
                signal_raw = np.stack(vectors, axis=0)  # (F, T)
                print(
                    f"[debug-474700] stacked {signal_source} group: "
                    f"n_keys={len(signal_keys)}, signal_raw_shape={signal_raw.shape}"
                )

                try:
                    payload = {
                        "sessionId": "474700",
                        "runId": "pre-fix",
                        "hypothesisId": "H4_signal_stack_group",
                        "location": "data_utils.py:load_h5",
                        "message": "stacked signal vectors from D_dsos_signal_dict group",
                        "data": {
                            "signal_source": signal_source,
                            "signal_keys_first_last": [str(signal_keys[0]), str(signal_keys[-1])] if signal_keys else [],
                            "signal_raw_shape": tuple(signal_raw.shape),
                        },
                        "timestamp": int(time.time() * 1000),
                    }
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(payload, ensure_ascii=False) + "\n")
                except Exception:
                    pass

        ratio = ensure_time_major(signal_raw)
        print(f"[debug-474700] {signal_source} ensured to time-major shape={ratio.shape}")

        # --- locate E ---
        if E_exists:
            # 兼容旧格式：E 直接是长度为 T 的序列
            e_raw = to_np(f["E"][()]).reshape(-1)
        else:
            if "E_light_on_interval" not in f:
                raise KeyError(f"Neither E nor E_light_on_interval exists. top_level_keys={top_level_keys}")

            intervals = to_np(f["E_light_on_interval"][()])
            intervals = np.asarray(intervals)
            if intervals.ndim != 2 or intervals.shape[1] != 2:
                raise ValueError(f"E_light_on_interval 期望 shape=(N,2)，实际 shape={intervals.shape}")

            # observed structure:
            # E_light_on_interval gives (start, end) bounds in the same index coordinate system
            # as the ratio time axis.
            T = ratio.shape[0]
            times = np.arange(T, dtype=np.float32)
            e_raw = np.zeros(T, dtype=np.float32)
            for s, e_end in intervals:
                s_f = float(s)
                e_f = float(e_end)
                mask = (times >= s_f) & (times <= e_f)
                e_raw[mask] = 1.0

            print(f"[debug-474700] expanded E intervals to e_raw shape={e_raw.shape}, e_sum={float(e_raw.sum())}")

            try:
                payload = {
                    "sessionId": "474700",
                    "runId": "pre-fix",
                    "hypothesisId": "H8_expand_E_intervals",
                    "location": "data_utils.py:load_h5",
                    "message": "expanded E_light_on_interval to binary time series",
                    "data": {"intervals_shape": tuple(intervals.shape), "T": int(T), "e_sum": float(e_raw.sum())},
                    "timestamp": int(time.time() * 1000),
                }
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(payload, ensure_ascii=False) + "\n")
            except Exception:
                pass

        e = to_np(e_raw)
    e = e.reshape(-1)
    if len(e) != ratio.shape[0]:
        # 有些数据会多一维或长度略不一致，尽量对齐
        t = min(len(e), ratio.shape[0])
        ratio = ratio[:t]
        e = e[:t]
    return ratio.astype(np.float32), e.astype(np.float32)


def build_states(
    ratio_t116: np.ndarray, pca_dim: int = 4, stack_frames: int = 5
) -> Tuple[np.ndarray, PCA]:
    """对单帧 116 维做 PCA，然后堆叠前 stack_frames 帧，得到 20 维状态。"""
    # 单帧 PCA: 116 -> 4
    ratio_t116 = np.asarray(ratio_t116, dtype=np.float32)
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
    z_t4 = pca.fit_transform(ratio_t116)  # (T, 4)

    # 堆叠前 stack_frames 帧：形成 (T, 20)，t<stack_frames-1 用 NaN 占位后续丢弃
    t = z_t4.shape[0]
    state_dim = pca_dim * stack_frames
    states = np.full((t, state_dim), np.nan, dtype=np.float32)
    for i in range(stack_frames - 1, t):
        window = z_t4[i - stack_frames + 1 : i + 1].reshape(-1)
        states[i] = window.astype(np.float32)
    return states, pca


def project_states_with_pca(
    ratio_t116: np.ndarray,
    pca: PCA,
    stack_frames: int = 5,
) -> np.ndarray:
    """Project new time-major features with an existing PCA, then stack frames."""
    ratio_t116 = np.asarray(ratio_t116, dtype=np.float32)
    if ratio_t116.ndim != 2:
        raise ValueError(f"ratio_t116 must be 2D, got shape={ratio_t116.shape}")

    pca_mean = np.asarray(pca.mean_, dtype=np.float32).reshape(-1)
    if ratio_t116.shape[1] != pca_mean.shape[0]:
        raise ValueError(f"PCA feature dim mismatch: ratio={ratio_t116.shape[1]}, pca={pca_mean.shape[0]}")

    bad_mask = ~np.isfinite(ratio_t116)
    if bool(bad_mask.any()):
        x = ratio_t116.copy()
        row_idx, col_idx = np.where(bad_mask)
        x[row_idx, col_idx] = pca_mean[col_idx]
        ratio_t116 = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    z_t = pca.transform(ratio_t116).astype(np.float32)
    t, pca_dim = z_t.shape
    state_dim = pca_dim * int(stack_frames)
    states = np.full((t, state_dim), np.nan, dtype=np.float32)
    for i in range(int(stack_frames) - 1, t):
        states[i] = z_t[i - int(stack_frames) + 1 : i + 1].reshape(-1).astype(np.float32)
    return states


def select_target(
    states_t20: np.ndarray, mode: str, index: Optional[int], file_path: Optional[str]
) -> np.ndarray:
    """根据不同模式选择 20 维目标状态。"""
    valid = states_t20[~np.isnan(states_t20).any(axis=1)]
    if valid.shape[0] == 0:
        raise ValueError("没有可用 state（可能数据太短或堆叠参数不合理）")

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
    raise ValueError(f"未知 target_mode: {mode}")


def build_offline_replay(
    states_t20: np.ndarray,
    e_t: np.ndarray,
    target: np.ndarray,
    reward_on_action_only: bool,
    reward_clip: float,
    replay_size: int,
) -> Tuple[Replay, Dict[str, float]]:
    """基于离线轨迹构建经验回放，并完成 reward 归一化。"""
    # 丢弃含 NaN 的前几帧
    valid_mask = ~np.isnan(states_t20).any(axis=1)
    first_valid = int(np.argmax(valid_mask))
    states = states_t20
    t = states.shape[0]

    # 需要 t+1 和 t+3 都存在
    end = t - 4
    start = max(first_valid, 0)

    # 计算 distance(t) 与 distance(t+3)
    def dist(x):
        return np.linalg.norm(x - target, axis=-1)

    d_t = dist(states[start:end])
    d_t3 = dist(states[start + 3 : end + 3])
    r = d_t - d_t3  # readme 定义

    # 只在动作发生(=打光)时给 reward（否则 reward 与动作无关会学不动）
    a = (e_t[start:end] > 0.5).astype(np.int64)
    if reward_on_action_only:
        r = r * a.astype(np.float32)

    # reward 归一化缩放
    r_mean = float(r.mean())
    r_std = float(r.std() + 1e-8)
    r_norm = (r - r_mean) / r_std
    if reward_clip > 0:
        r_norm = np.clip(r_norm, -reward_clip, reward_clip)

    state_dim = states.shape[1]
    buf = Replay(replay_size, state_dim)
    n = end - start
    for i in range(n):
        si = states[start + i]
        spi = states[start + i + 1]
        buf.add(si, int(a[i]), float(r_norm[i]), spi, False)

    stats = {
        "transitions": float(n),
        "reward_mean": r_mean,
        "reward_std": r_std,
        "reward_norm_mean": float(r_norm.mean()),
        "reward_norm_std": float(r_norm.std()),
        "start_index": float(start),
        "end_index_exclusive": float(end),
    }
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
