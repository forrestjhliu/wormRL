"""Analyze a full closed-loop H5 recording against the trained AVA target.

This is the AVA-target companion to ``utils/analyze_closed_loop.py``.
It keeps the same report structure, but all distance/improvement metrics are
computed from the scalar AVA z-score target saved during training.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import h5py

import numpy as np

try:
    import cupy as cp
except Exception:
    cp = None  # type: ignore[assignment]

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

try:
    from sac.config import DEFAULT_TRAIN_CONFIG as _train_cfg
except ImportError:
    import sys as _sys
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in _sys.path:
        _sys.path.insert(0, str(PROJECT_ROOT))
    from sac.config import DEFAULT_TRAIN_CONFIG as _train_cfg

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# w4 1397.0, 2009.0
# w5 1270.0, 1770.0

_EXPERIMENT_PATH = PROJECT_ROOT / r"outputs\closed_loop_data\post_analyze_full_20260519_21-59-46\data_loader_saved.h5"
_MODEL_ARTIFACTS_DIR = PROJECT_ROOT / r"outputs\closed_loop_data\post_analyze_train_20260519_21-59-46"
_ALLOW_LOCAL_TARGET_FALLBACK = True  # Match analyze_closed_loop.py behavior when no trained AVA scalar target exists.
_AVA_ID = 3  # Set manually, e.g. 47. Must match the stable neuron ID used for target_mode=ava.
_TRAIN_CUTOFF_TIME = 1209
_RL_INFERENCE_START_TIME = 2516
_RL_INFERENCE_END_TIME = 3329  # None means the final frame in the H5 file.
_NAIVE_BASELINE_START_TIME = 3985
_NAIVE_BASELINE_END_TIME = 4073

# Analysis-specific constants (not in TrainConfig)
_SIGNAL_FIELD = "smoothed_signals"
_MODEL_SIGNAL_FIELD = "all_raw_signals"
_REWARD_HORIZON = int(3 * _train_cfg.fps)
_DIST_ROLLING_WINDOW = int(25 * _train_cfg.fps)
_EVENT_BEFORE_FRAMES = int(_train_cfg.analysis_event_before_frames)
_EVENT_AFTER_FRAMES = int(_train_cfg.analysis_event_after_frames)
_LAG_SWEEP_MAX_FRAMES = int(60 * _train_cfg.fps)
_LIGHT_END_PC_WINDOW = int(30 * _train_cfg.fps)

PC_COLORS = ("#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#f59e0b", "#0891b2")
PHASE_LABELS = {
    "train/pre-RL": "data collection",
    "gap": "gap",
    "RL test": "RL inference",
    "naive baseline": "naive baseline",
}
PHASE_COLORS = {
    "train/pre-RL": "#d97706",
    "gap": "#475569",
    "RL test": "#b91c1c",
    "naive baseline": "#047857",
}
PHASE_LINE_COLORS = {
    "train/pre-RL": "#7c2d12",
    "gap": "#1e293b",
    "RL test": "#7f1d1d",
    "naive baseline": "#064e3b",
}

PHASE_ORDER = ("train/pre-RL", "gap", "RL test", "naive baseline")
LAG_SWEEP_PHASES = ("train/pre-RL", "RL test", "naive baseline")
POLICY_PHASES = {
    "rl": "RL test",
    "naive": "naive baseline",
}


def gpu_available() -> bool:
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


_GPU_AVAILABLE = gpu_available()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value_f = float(value)
        return value_f if np.isfinite(value_f) else None
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    return value


def find_input_html(folder: Path) -> Path:
    preferred = folder / "green_waterfall_plot_smoothed.html"
    if preferred.exists():
        return preferred

    html_files = sorted(folder.glob("*.html"))
    if not html_files:
        raise FileNotFoundError(f"No HTML file found in {folder}")
    smoothed = [path for path in html_files if "smoothed" in path.name]
    return smoothed[0] if smoothed else html_files[0]


def find_h5_for_folder(folder: Path) -> Path:
    preferred = folder / "data_loader_saved.h5"
    if preferred.exists():
        return preferred

    h5_files = sorted(folder.glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No H5 file found in {folder}")
    return max(h5_files, key=lambda p: p.stat().st_size)


class ArtifactPCA:
    def __init__(
        self,
        components: np.ndarray,
        mean: np.ndarray,
        explained_variance_ratio: np.ndarray,
    ) -> None:
        self.components_ = np.asarray(components, dtype=np.float32)
        self.mean_ = np.asarray(mean, dtype=np.float32).reshape(-1)
        self.explained_variance_ratio_ = np.asarray(
            explained_variance_ratio, dtype=np.float32
        ).reshape(-1)

    def transform(self, signal: np.ndarray) -> np.ndarray:
        centered = np.asarray(signal, dtype=np.float32) - self.mean_
        return np.stack(
            [np.sum(centered * component.reshape(1, -1), axis=1) for component in self.components_],
            axis=1,
        ).astype(np.float32)


def has_model_artifacts(folder: Path) -> bool:
    required = (
        "pca_components.npy",
        "pca_mean.npy",
        "target_state.npy",
        "neuron_ids.npy",
    )
    return all((folder / name).exists() for name in required)


def resolve_model_artifact_dir(out_dir: Path) -> Path | None:
    if _MODEL_ARTIFACTS_DIR is not None:
        artifact_dir = Path(_MODEL_ARTIFACTS_DIR)
        if not artifact_dir.is_absolute():
            artifact_dir = PROJECT_ROOT / artifact_dir
        return artifact_dir if has_model_artifacts(artifact_dir) else None

    if has_model_artifacts(out_dir):
        return out_dir

    sibling_candidates = [
        path for path in out_dir.parent.iterdir()
        if path.is_dir() and has_model_artifacts(path)
    ]
    return sibling_candidates[0] if len(sibling_candidates) == 1 else None


def load_model_artifacts(artifact_dir: Path) -> dict[str, Any]:
    components = np.load(artifact_dir / "pca_components.npy").astype(np.float32)
    mean = np.load(artifact_dir / "pca_mean.npy").astype(np.float32).reshape(-1)
    target = np.load(artifact_dir / "target_state.npy").astype(np.float32).reshape(-1)
    neuron_ids = np.load(artifact_dir / "neuron_ids.npy").astype(np.int64).reshape(-1)
    variance_path = artifact_dir / "pca_explained_variance_ratio.npy"
    explained = (
        np.load(variance_path).astype(np.float32).reshape(-1)
        if variance_path.exists()
        else np.full((components.shape[0],), np.nan, dtype=np.float32)
    )
    return {
        "artifact_dir": artifact_dir,
        "pca": ArtifactPCA(components, mean, explained),
        "target": target,
        "neuron_ids": neuron_ids,
    }


def align_signal_to_neuron_ids(
    signal: np.ndarray,
    ids: np.ndarray,
    target_ids: np.ndarray,
    fill_values: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    target_ids = np.asarray(target_ids, dtype=np.int64).reshape(-1)
    fill_values = np.asarray(fill_values, dtype=np.float32).reshape(-1)
    id_to_col = {int(neuron_id): idx for idx, neuron_id in enumerate(ids.tolist())}
    aligned = np.empty((signal.shape[0], target_ids.shape[0]), dtype=np.float32)
    missing: list[int] = []
    for out_col, neuron_id in enumerate(target_ids.tolist()):
        in_col = id_to_col.get(int(neuron_id))
        if in_col is None:
            aligned[:, out_col] = fill_values[out_col]
            missing.append(int(neuron_id))
        else:
            aligned[:, out_col] = signal[:, in_col]
    bad_mask = ~np.isfinite(aligned)
    bad_count = int(bad_mask.sum())
    if bad_count:
        row_idx, col_idx = np.where(bad_mask)
        aligned[row_idx, col_idx] = fill_values[col_idx]
    metadata = {
        "requested_neurons": int(target_ids.shape[0]),
        "source_neurons": int(ids.shape[0]),
        "matched_neurons": int(target_ids.shape[0] - len(missing)),
        "missing_neuron_ids": missing,
        "filled_nonfinite_values": bad_count,
    }
    return aligned, metadata


def resolve_ava_column(ids: np.ndarray, ava_id: int) -> int:
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    matches = np.flatnonzero(ids == int(ava_id))
    if matches.size == 0:
        raise ValueError(f"_AVA_ID={ava_id} was not found in neuron_ids.")
    return int(matches[0])


def load_target_neuron_stats(artifact_dir: Path | None) -> dict[str, Any] | None:
    if artifact_dir is None:
        return None
    stats_path = artifact_dir / "target_neuron_stats.json"
    if not stats_path.exists():
        return None
    return json.loads(stats_path.read_text(encoding="utf-8"))


def ava_zscore_series(
    signal: np.ndarray,
    ava_col: int,
    training_frames: int,
    stats: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    trace = np.asarray(signal[:, int(ava_col)], dtype=np.float32).reshape(-1)
    finite = trace[np.isfinite(trace)]
    if finite.size == 0:
        raise ValueError(f"AVA column {ava_col} has no finite values.")

    stats = dict(stats or {})
    if "target_neuron_mean" in stats and "target_neuron_std" in stats:
        mean = float(stats["target_neuron_mean"])
        std = float(stats["target_neuron_std"])
        source = "target_neuron_stats.json"
    else:
        train_trace = trace[: int(training_frames)]
        train_finite = train_trace[np.isfinite(train_trace)]
        if train_finite.size == 0:
            raise ValueError("Training window has no finite AVA values for z-scoring.")
        mean = float(np.nanmean(train_trace))
        std = float(np.nanstd(train_trace))
        source = "analysis_training_window"
    if not np.isfinite(std) or std <= 1e-8:
        std = 1.0

    ava_z = ((trace - mean) / std).astype(np.float32)
    metadata = {
        **stats,
        "target_neuron_col": int(ava_col),
        "target_neuron_mean": float(mean),
        "target_neuron_std": float(std),
        "zscore_source": source,
    }
    return ava_z, metadata


def load_ava_target_value(
    artifact_dir: Path | None,
    ava_z: np.ndarray,
    training_frames: int,
) -> tuple[float, dict[str, Any]]:
    if artifact_dir is not None and (artifact_dir / "target_state.npy").exists():
        target = np.load(artifact_dir / "target_state.npy").astype(np.float32).reshape(-1)
        if target.shape[0] == 1:
            return float(target[0]), {
                "target_mode": "ava",
                "target_source": "model_artifacts",
                "target_artifact": artifact_dir / "target_state.npy",
                "target_value_z": float(target[0]),
                "target_sample_count": None,
            }
        if not _ALLOW_LOCAL_TARGET_FALLBACK:
            raise ValueError(
                "AVA analysis requires a scalar target_state.npy saved from target_mode=ava; "
                f"got shape={target.shape}."
            )

    if not _ALLOW_LOCAL_TARGET_FALLBACK:
        raise FileNotFoundError(
            "AVA analysis is configured to preserve the trained target, but no scalar "
            "target_state.npy artifact was found. Set _MODEL_ARTIFACTS_DIR to the SAC "
            "training output directory, or set _ALLOW_LOCAL_TARGET_FALLBACK=True to "
            "recompute an analysis-only quantile target."
        )

    train_z = np.asarray(ava_z[: int(training_frames)], dtype=np.float32)
    finite = train_z[np.isfinite(train_z)]
    if finite.size == 0:
        raise ValueError("Cannot compute fallback AVA target: no finite training AVA z values.")
    target_value = float(np.nanquantile(finite, float(_train_cfg.target_quantile)))
    return target_value, {
        "target_mode": "ava",
        "target_source": "analysis_training_quantile_fallback",
        "target_quantile": float(_train_cfg.target_quantile),
        "target_value_z": float(target_value),
        "target_sample_count": int(finite.size),
    }


def ava_distance_to_target(ava_z: np.ndarray, target_value: float) -> np.ndarray:
    values = np.asarray(ava_z, dtype=np.float32).reshape(-1)
    dist = np.full(values.shape[0], np.nan, dtype=np.float32)
    finite = np.isfinite(values)
    dist[finite] = np.abs(values[finite] - float(target_value)).astype(np.float32)
    return dist


def finite_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float32).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(finite.sum()) < 2:
        return float("nan")
    x_sel = x_arr[finite]
    y_sel = y_arr[finite]
    x_centered = x_sel - float(np.nanmean(x_sel))
    y_centered = y_sel - float(np.nanmean(y_sel))
    denom = float(np.sqrt(np.sum(x_centered * x_centered) * np.sum(y_centered * y_centered)))
    if denom <= 1e-8:
        return float("nan")
    return float(np.sum(x_centered * y_centered) / denom)


def ava_pc_diagnostics(
    pca: PCA,
    ava_col: int,
    ava_z: np.ndarray,
    pc_scores: np.ndarray,
    pca_variance_percent: np.ndarray,
    full_data_pca_variance_percent: np.ndarray,
) -> list[dict[str, Any]]:
    components = np.asarray(pca.components_, dtype=np.float32)
    diagnostics: list[dict[str, Any]] = []
    for pc_idx in range(min(_train_cfg.pca_dim, components.shape[0], pc_scores.shape[1])):
        weights = components[pc_idx].astype(np.float32)
        denom = float(np.sum(np.square(weights)))
        ava_pct = (
            float((float(weights[int(ava_col)]) ** 2) / denom * 100.0)
            if denom > 0.0 and int(ava_col) < weights.shape[0]
            else float("nan")
        )
        diagnostics.append(
            {
                "pc": int(pc_idx + 1),
                "training_variance_percent": float(pca_variance_percent[pc_idx]),
                "full_data_variance_percent": float(full_data_pca_variance_percent[pc_idx]),
                "ava_loading_percentage": ava_pct,
                "ava_pc_correlation_full": finite_corr(ava_z, pc_scores[:, pc_idx]),
            }
        )
    return diagnostics


def pc_diagnostic_legend(pc_idx: int, diagnostics: list[dict[str, Any]]) -> str:
    if pc_idx >= len(diagnostics):
        return f"PC{pc_idx + 1}"
    row = diagnostics[pc_idx]
    return (
        f"PC{pc_idx + 1} "
        f"(train={row['training_variance_percent']:.1f}%, "
        f"full={row['full_data_variance_percent']:.1f}%, "
        f"AVA%={row['ava_loading_percentage']:.1f}%, "
        f"corrAVA={row['ava_pc_correlation_full']:.2f})"
    )


def parse_number(value: Any) -> float | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.reshape(-1)[0]
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return None
    return value_f if np.isfinite(value_f) else None


def optional_boundary(value: Any, default: float | None = None) -> float | None:
    parsed = parse_number(value)
    return default if parsed is None else parsed


def validate_time_boundary(name: str, value: float, times: np.ndarray) -> None:
    if value < float(times[0]) or value > float(times[-1]):
        raise ValueError(
            f"{name}={value} is outside the recording time range "
            f"[{float(times[0])}, {float(times[-1])}]."
        )


def manual_boundaries(
    times: np.ndarray,
    train_cutoff_time: float,
    rl_start_time: float,
    rl_end_time: float | None,
    naive_start_time: float | None,
    naive_end_time: float | None,
    stack_frames: int,
) -> tuple[int, float, float, float, float | None, float | None, dict[str, Any]]:
    train_cutoff_frame = parse_number(train_cutoff_time)
    rl_start_frame = parse_number(rl_start_time)
    if train_cutoff_frame is None:
        raise ValueError("Please set _TRAIN_CUTOFF_TIME at the top of this file.")
    if rl_start_frame is None:
        raise ValueError("Please set _RL_INFERENCE_START_TIME at the top of this file.")
    rl_end_frame = optional_boundary(rl_end_time, default=float(times[-1]))
    if rl_end_frame is None:
        raise ValueError("Please set _RL_INFERENCE_END_TIME or leave it as None.")
    if rl_start_frame < train_cutoff_frame:
        raise ValueError(
            "_RL_INFERENCE_START_TIME must be greater than or equal to _TRAIN_CUTOFF_TIME."
        )
    if rl_end_frame < rl_start_frame:
        raise ValueError(
            "_RL_INFERENCE_END_TIME must be greater than or equal to _RL_INFERENCE_START_TIME."
        )
    validate_time_boundary("_TRAIN_CUTOFF_TIME", float(train_cutoff_frame), times)
    validate_time_boundary("_RL_INFERENCE_START_TIME", float(rl_start_frame), times)
    validate_time_boundary("_RL_INFERENCE_END_TIME", float(rl_end_frame), times)

    naive_start_frame = parse_number(naive_start_time)
    naive_end_frame = parse_number(naive_end_time)
    if (naive_start_frame is None) != (naive_end_frame is None):
        raise ValueError(
            "Please set both _NAIVE_BASELINE_START_TIME and _NAIVE_BASELINE_END_TIME, "
            "or leave both as None to skip naive baseline metrics."
        )
    if naive_start_frame is not None and naive_end_frame is not None:
        if naive_start_frame < train_cutoff_frame:
            raise ValueError(
                "_NAIVE_BASELINE_START_TIME must be greater than or equal to _TRAIN_CUTOFF_TIME."
            )
        if naive_end_frame < naive_start_frame:
            raise ValueError(
                "_NAIVE_BASELINE_END_TIME must be greater than or equal to "
                "_NAIVE_BASELINE_START_TIME."
            )
        validate_time_boundary("_NAIVE_BASELINE_START_TIME", float(naive_start_frame), times)
        validate_time_boundary("_NAIVE_BASELINE_END_TIME", float(naive_end_frame), times)
        if max(float(rl_start_frame), float(naive_start_frame)) <= min(
            float(rl_end_frame),
            float(naive_end_frame),
        ):
            raise ValueError("RL inference and naive baseline windows must not overlap.")

    training_frames = int(np.searchsorted(times, train_cutoff_frame, side="right"))
    if training_frames < stack_frames + 1:
        raise ValueError(
            f"_TRAIN_CUTOFF_TIME={train_cutoff_frame} leaves only {training_frames} "
            f"training frames; need at least {stack_frames + 1}."
        )
    metadata = {
        "boundary_source": "manual_constants",
        "manual_train_cutoff_time": float(train_cutoff_frame),
        "manual_rl_inference_start_time": float(rl_start_frame),
        "manual_rl_inference_end_time": (
            None if parse_number(rl_end_time) is None else float(rl_end_frame)
        ),
        "resolved_rl_inference_end_time": float(rl_end_frame),
        "manual_naive_baseline_start_time": (
            None if naive_start_frame is None else float(naive_start_frame)
        ),
        "manual_naive_baseline_end_time": (
            None if naive_end_frame is None else float(naive_end_frame)
        ),
    }
    return (
        training_frames,
        float(train_cutoff_frame),
        float(rl_start_frame),
        float(rl_end_frame),
        None if naive_start_frame is None else float(naive_start_frame),
        None if naive_end_frame is None else float(naive_end_frame),
        metadata,
    )


def load_signal_matrix(
    h5_path: Path,
    source: str = "green",
    signal_field: str = "smoothed_signals",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pivot_key = f"data_loader/dataframes/{source}/pivots/{signal_field}"
    table_key = f"data_loader/dataframes/{source}/ori_dataframe/table"
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"

    with h5py.File(h5_path, "r") as h5f:
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)
        if pivot_key in h5f:
            pivot = h5f[pivot_key]
            times = np.asarray(pivot["axis1"][:], dtype=np.float32)
            signal = np.asarray(pivot["block0_values"][:], dtype=np.float32)
            ids = np.asarray(pivot["block0_items_level1"][:], dtype=np.int64)
            return times, ids, forward_fill_columns(signal), intervals

        table = h5f[table_key]
        if table.dtype.names is None or signal_field not in table.dtype.names:
            available = list(table.dtype.names or ())
            raise KeyError(f"Missing signal field {signal_field!r} in {table_key}. available={available}")
        times_col = np.asarray(table["time"][:], dtype=np.float64)
        ids_col = np.asarray(table["id"][:], dtype=np.float64)
        signal_col = np.asarray(table[signal_field][:], dtype=np.float32)

    finite_time = np.isfinite(times_col)
    valid_id = np.isfinite(ids_col) & np.isclose(ids_col, np.round(ids_col))
    unique_times = np.unique(times_col[finite_time]).astype(np.float32)
    unique_ids = np.unique(np.round(ids_col[valid_id]).astype(np.int64))

    signal = np.full((unique_times.shape[0], unique_ids.shape[0]), np.nan, dtype=np.float32)
    rows = finite_time & valid_id & np.isfinite(signal_col)
    row_times = times_col[rows].astype(np.float32)
    row_ids = np.round(ids_col[rows]).astype(np.int64)
    row_values = signal_col[rows].astype(np.float32)

    time_idx = np.searchsorted(unique_times, row_times)
    id_idx = np.searchsorted(unique_ids, row_ids)
    in_bounds = (
        (time_idx >= 0)
        & (time_idx < unique_times.shape[0])
        & (id_idx >= 0)
        & (id_idx < unique_ids.shape[0])
    )
    valid_lookup = (
        in_bounds
        & np.isclose(unique_times[np.clip(time_idx, 0, unique_times.shape[0] - 1)], row_times)
        & (unique_ids[np.clip(id_idx, 0, unique_ids.shape[0] - 1)] == row_ids)
    )
    signal[time_idx[valid_lookup], id_idx[valid_lookup]] = row_values[valid_lookup]
    return unique_times, unique_ids, forward_fill_columns(signal), intervals


def forward_fill_columns(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        finite_idx = np.flatnonzero(np.isfinite(col))
        if finite_idx.size == 0:
            col[:] = 0.0
            continue
        first = int(finite_idx[0])
        col[:first] = 0.0
        last_seen = np.maximum.accumulate(
            np.where(np.isfinite(col), np.arange(col.shape[0]), first)
        )
        col[:] = col[last_seen]
    return out


def build_light_vector(times: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    light = np.zeros(times.shape[0], dtype=np.float32)
    for start, end in np.asarray(intervals, dtype=np.float32):
        light[(times >= float(start)) & (times <= float(end))] = 1.0
    return light


def build_stacked_states(z: np.ndarray, stack_frames: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    states = np.full((z.shape[0], z.shape[1] * stack_frames), np.nan, dtype=np.float32)
    for idx in range(stack_frames - 1, z.shape[0]):
        states[idx] = z[idx - stack_frames + 1 : idx + 1].reshape(-1)
    return states


def choose_post_light_mean_target(
    train_times: np.ndarray,
    train_states: np.ndarray,
    train_light: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    target_post_light_frames = int(3 * _train_cfg.fps)  # Current analysis version uses legacy 1..N; comment out when using data_utils target mode.
    limit = min(train_states.shape[0], train_light.shape[0], train_times.shape[0])
    states = train_states[:limit]
    light = train_light[:limit]
    valid_mask = np.isfinite(states).all(axis=1)

    # Keep the legacy analysis target behavior for this version.
    # This ignores config.py target_post_light_* and uses local offsets 1..N.
    # TODO: replace this local target selection with sac.data_utils.select_target()
    # so training and analysis share the same target_mode implementation.
    light_idx = np.flatnonzero(light > 0.5)
    if light_idx.size == 0:
        raise ValueError("target_mode=post_light_mean found no light-on frames in training data.")

    offsets = np.arange(1, target_post_light_frames + 1, dtype=np.int64)
    target_indices = (light_idx[:, None] + offsets[None, :]).reshape(-1)
    target_indices = np.unique(target_indices[(target_indices >= 0) & (target_indices < limit)])
    target_indices = target_indices[valid_mask[target_indices]]
    if target_indices.size == 0:
        raise ValueError("target_mode=post_light_mean found no valid post-light states.")

    metadata = {
        "target_mode": _train_cfg.target_mode,
        "target_description": (
            "Mean of valid stacked training states "
            f"1..{target_post_light_frames} frames after light-on frames."
        ),
        "target_post_light_frames": target_post_light_frames,
        "target_indices": target_indices.astype(int).tolist(),
        "target_frame_times": train_times[target_indices].astype(float).tolist(),
        "target_sample_count": int(target_indices.shape[0]),
        "target_stack_frame_time_span": [
            float(train_times[max(0, int(target_indices[0]) - _train_cfg.stack_frames + 1)]),
            float(train_times[int(target_indices[-1])]),
        ],
        "light_on_training_frames": int(light_idx.shape[0]),
    }
    return states[target_indices].mean(axis=0).astype(np.float32), metadata


def distance_to_target(states: np.ndarray, target: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float32).reshape(1, -1)
    finite = np.isfinite(states).all(axis=1)
    dist = np.full(states.shape[0], np.nan, dtype=np.float32)
    if _GPU_AVAILABLE and finite.any():
        try:
            states_gpu = cp.asarray(states[finite], dtype=cp.float32)
            target_gpu = cp.asarray(target, dtype=cp.float32)
            dist[finite] = cp.asnumpy(cp.linalg.norm(states_gpu - target_gpu, axis=1)).astype(np.float32)
            return dist
        except Exception:
            pass
    dist[finite] = np.linalg.norm(states[finite] - target, axis=1)
    return dist


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    if _GPU_AVAILABLE:
        try:
            x_gpu = cp.asarray(x, dtype=cp.float32)
            finite_gpu = cp.isfinite(x_gpu)
            filled_gpu = cp.where(finite_gpu, x_gpu, 0.0).astype(cp.float64)
            counts_gpu = finite_gpu.astype(cp.int64)
            csum_gpu = cp.concatenate([cp.asarray([0.0], dtype=cp.float64), cp.cumsum(filled_gpu)])
            ccount_gpu = cp.concatenate([cp.asarray([0], dtype=cp.int64), cp.cumsum(counts_gpu)])
            idx_gpu = cp.arange(x_gpu.shape[0], dtype=cp.int64)
            lo_gpu = cp.maximum(0, idx_gpu - int(window) + 1)
            hi_gpu = idx_gpu + 1
            sums_gpu = csum_gpu[hi_gpu] - csum_gpu[lo_gpu]
            nums_gpu = ccount_gpu[hi_gpu] - ccount_gpu[lo_gpu]

            out_gpu = cp.full(x_gpu.shape[0], cp.nan, dtype=cp.float32)
            valid_gpu = nums_gpu > 0
            out_gpu[valid_gpu] = (sums_gpu[valid_gpu] / nums_gpu[valid_gpu]).astype(cp.float32)
            return cp.asnumpy(out_gpu)
        except Exception:
            pass

    finite = np.isfinite(x)
    filled = np.where(finite, x, 0.0).astype(np.float64)
    counts = finite.astype(np.int64)
    csum = np.concatenate([[0.0], np.cumsum(filled)])
    ccount = np.concatenate([[0], np.cumsum(counts)])
    idx = np.arange(x.shape[0], dtype=np.int64)
    lo = np.maximum(0, idx - int(window) + 1)
    hi = idx + 1
    sums = csum[hi] - csum[lo]
    nums = ccount[hi] - ccount[lo]

    out = np.full(x.shape[0], np.nan, dtype=np.float32)
    valid = nums > 0
    out[valid] = (sums[valid] / nums[valid]).astype(np.float32)
    return out


def reward_like_improvement(dist: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(dist.shape[0], np.nan, dtype=np.float32)
    if horizon > 0 and dist.shape[0] > horizon:
        out[:-horizon] = dist[:-horizon] - dist[horizon:]
    return out


def full_data_variance_explained_by_pcs(
    signal: np.ndarray,
    pc_scores: np.ndarray,
    pca_mean: np.ndarray,
) -> np.ndarray:
    centered = np.asarray(signal, dtype=np.float32) - np.asarray(pca_mean, dtype=np.float32).reshape(1, -1)
    finite = np.isfinite(centered).all(axis=1) & np.isfinite(pc_scores).all(axis=1)
    out = np.full(pc_scores.shape[1], np.nan, dtype=np.float32)
    if not finite.any():
        return out
    total_var = float(np.var(centered[finite], axis=0).sum())
    if not np.isfinite(total_var) or total_var <= 0.0:
        return out
    out[:] = (np.var(pc_scores[finite], axis=0) / total_var * 100.0).astype(np.float32)
    return out


def format_variance_percent(values: np.ndarray) -> str:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    return " | ".join(
        f"PC{i + 1}={float(v):.1f}%" if np.isfinite(v) else f"PC{i + 1}=N/A"
        for i, v in enumerate(values)
    )


def phase_for_time(
    value: float,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None = None,
    naive_end_frame: float | None = None,
) -> str:
    if value <= train_cutoff_frame:
        return "train/pre-RL"
    if rl_start_frame <= value <= rl_end_frame:
        return "RL test"
    if (
        naive_start_frame is not None
        and naive_end_frame is not None
        and naive_start_frame <= value <= naive_end_frame
    ):
        return "naive baseline"
    return "gap"


def phase_array(
    times: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None = None,
    naive_end_frame: float | None = None,
) -> np.ndarray:
    phase = np.full(times.shape[0], "gap", dtype=object)
    phase[times <= train_cutoff_frame] = "train/pre-RL"
    phase[(times >= rl_start_frame) & (times <= rl_end_frame)] = "RL test"
    if naive_start_frame is not None and naive_end_frame is not None:
        phase[(times >= naive_start_frame) & (times <= naive_end_frame)] = "naive baseline"
    return phase


def window_mean(values: np.ndarray, indices: range) -> float:
    selected = np.asarray([values[i] for i in indices if 0 <= i < values.shape[0]], dtype=np.float32)
    selected = selected[np.isfinite(selected)]
    return float(selected.mean()) if selected.size else float("nan")


def event_effect_table(
    times: np.ndarray,
    intervals: np.ndarray,
    dist: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None = None,
    naive_end_frame: float | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event_idx, (start, end) in enumerate(np.asarray(intervals, dtype=np.float32)):
        start_f = float(start)
        phase = phase_for_time(
            start_f,
            train_cutoff_frame,
            rl_start_frame,
            rl_end_frame,
            naive_start_frame,
            naive_end_frame,
        )
        start_idx = int(np.searchsorted(times, start_f, side="left"))
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)

        before = window_mean(dist, range(start_idx - _EVENT_BEFORE_FRAMES, start_idx))
        during = window_mean(dist, range(start_idx, end_idx + 1))
        after = window_mean(dist, range(end_idx + 1, end_idx + 1 + _EVENT_AFTER_FRAMES))
        during_values = dist[start_idx : end_idx + 1] if start_idx <= end_idx else np.asarray([])
        finite_during = during_values[np.isfinite(during_values)]
        min_during = float(finite_during.min()) if finite_during.size else float("nan")

        rows.append(
            {
                "event_index": int(event_idx),
                "start": start_f,
                "end": float(end),
                "duration": float(end - start),
                "phase": phase,
                "start_idx": int(start_idx),
                "end_idx": int(end_idx),
                "distance_before": before,
                "distance_during_mean": during,
                "distance_after": after,
                "distance_min_during": min_during,
                "improvement_before_to_after": (
                    before - after if np.isfinite(before) and np.isfinite(after) else float("nan")
                ),
                "improvement_before_to_min": (
                    before - min_during
                    if np.isfinite(before) and np.isfinite(min_during)
                    else float("nan")
                ),
            }
        )
    return rows


def lag_sweep_by_phase(
    times: np.ndarray,
    intervals: np.ndarray,
    dist: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None = None,
    naive_end_frame: float | None = None,
) -> dict[str, Any]:
    lags = np.arange(0, _LAG_SWEEP_MAX_FRAMES + 1, dtype=np.int64)
    phases = LAG_SWEEP_PHASES
    raw = {
        phase: {
            "distance": [[] for _ in lags],
            "improvement_from_before": [[] for _ in lags],
        }
        for phase in phases
    }

    for start, _end in np.asarray(intervals, dtype=np.float32):
        phase = phase_for_time(
            float(start),
            train_cutoff_frame,
            rl_start_frame,
            rl_end_frame,
            naive_start_frame,
            naive_end_frame,
        )
        if phase not in raw:
            continue
        start_idx = int(np.searchsorted(times, float(start), side="left"))
        before = window_mean(dist, range(start_idx - _EVENT_BEFORE_FRAMES, start_idx))
        for lag_idx, lag in enumerate(lags.tolist()):
            idx = start_idx + int(lag)
            if 0 <= idx < dist.shape[0] and np.isfinite(dist[idx]):
                distance = float(dist[idx])
                raw[phase]["distance"][lag_idx].append(distance)
                if np.isfinite(before):
                    raw[phase]["improvement_from_before"][lag_idx].append(float(before - distance))

    result: dict[str, Any] = {
        "reference": "light_start_plus_lag",
        "max_lag": _LAG_SWEEP_MAX_FRAMES,
        "lags": lags.astype(int).tolist(),
        "phases": {},
    }
    for phase in phases:
        distance_mean = []
        improvement_mean = []
        counts = []
        for dist_values, improvement_values in zip(
            raw[phase]["distance"], raw[phase]["improvement_from_before"]
        ):
            dist_arr = np.asarray(dist_values, dtype=np.float32)
            improvement_arr = np.asarray(improvement_values, dtype=np.float32)
            counts.append(int(dist_arr.size))
            distance_mean.append(float(np.mean(dist_arr)) if dist_arr.size else float("nan"))
            improvement_mean.append(
                float(np.mean(improvement_arr)) if improvement_arr.size else float("nan")
            )

        d_arr = np.asarray(distance_mean, dtype=np.float32)
        i_arr = np.asarray(improvement_mean, dtype=np.float32)
        best_d_idx = int(np.nanargmin(d_arr)) if np.isfinite(d_arr).any() else -1
        best_i_idx = int(np.nanargmax(i_arr)) if np.isfinite(i_arr).any() else -1
        result["phases"][phase] = {
            "event_count": int(max(counts)) if counts else 0,
            "counts": counts,
            "mean_distance": distance_mean,
            "mean_improvement_from_before": improvement_mean,
            "best_lag_distance": int(lags[best_d_idx]) if best_d_idx >= 0 else None,
            "best_lag_improvement": int(lags[best_i_idx]) if best_i_idx >= 0 else None,
            "best_min_distance": float(d_arr[best_d_idx]) if best_d_idx >= 0 else None,
            "best_max_improvement": float(i_arr[best_i_idx]) if best_i_idx >= 0 else None,
        }
    return result


def build_pc_waterfall(
    pc_scores: np.ndarray,
    target_current: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    values = np.asarray(pc_scores, dtype=np.float32)
    n_pc = values.shape[1]
    centers = np.zeros(n_pc, dtype=np.float32)
    robust_ranges: list[float] = []
    centered = values.copy()
    for pc_idx in range(n_pc):
        col = values[:, pc_idx]
        finite = col[np.isfinite(col)]
        if finite.size:
            centers[pc_idx] = float(np.median(finite))
            q05, q95 = np.percentile(finite, [5, 95])
            robust_ranges.append(float(max(q95 - q05, 1e-6)))
        centered[:, pc_idx] = col - centers[pc_idx]

    offset = float(max(np.median(robust_ranges) * 1.6, 1.0)) if robust_ranges else 1.0
    offsets = np.arange(n_pc - 1, -1, -1, dtype=np.float32) * offset
    shifted = centered + offsets.reshape(1, -1)
    target_shifted = target_current.reshape(-1)[:n_pc] - centers + offsets
    return shifted.astype(np.float32), target_shifted.astype(np.float32), centers, offsets, offset


def build_light_end_pc_windows(
    times: np.ndarray,
    pc_shifted: np.ndarray,
    intervals: np.ndarray,
    pc_offsets: np.ndarray | None = None,
    window: int = _LIGHT_END_PC_WINDOW,
) -> dict[str, Any]:
    rel = np.arange(-int(window), int(window) + 1, dtype=np.int64)
    zero_rel_idx = int(np.flatnonzero(rel == 0)[0])
    if pc_offsets is None:
        baseline_offsets = np.zeros(pc_shifted.shape[1], dtype=np.float32)
    else:
        baseline_offsets = np.asarray(pc_offsets, dtype=np.float32).reshape(-1)
        if baseline_offsets.shape[0] != pc_shifted.shape[1]:
            raise ValueError("pc_offsets must have one value per PC dimension")

    event_end_indices: list[int] = []
    event_end_times: list[float] = []
    traces: list[np.ndarray] = []
    for _start, end in np.asarray(intervals, dtype=np.float32):
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)
        idx = end_idx + rel
        if end_idx < 0 or idx[0] < 0 or idx[-1] >= pc_shifted.shape[0]:
            continue
        event_end_indices.append(end_idx)
        event_end_times.append(float(times[end_idx]))
        trace = pc_shifted[idx].astype(np.float32, copy=True)
        trace = trace - trace[zero_rel_idx].reshape(1, -1) + baseline_offsets.reshape(1, -1)
        traces.append(trace)

    if traces:
        trace_arr = np.stack(traces, axis=0).astype(np.float32)
        mean = np.nanmean(trace_arr, axis=0).astype(np.float32)
        std = np.nanstd(trace_arr, axis=0).astype(np.float32)
    else:
        trace_arr = np.empty((0, rel.shape[0], pc_shifted.shape[1]), dtype=np.float32)
        mean = np.full((rel.shape[0], pc_shifted.shape[1]), np.nan, dtype=np.float32)
        std = np.full((rel.shape[0], pc_shifted.shape[1]), np.nan, dtype=np.float32)

    return {
        "relative_frames": rel.astype(int),
        "event_end_indices": event_end_indices,
        "event_end_times": event_end_times,
        "traces": trace_arr,
        "mean": mean,
        "std": std,
        "event_count": int(trace_arr.shape[0]),
        "zero_aligned_relative_frame": int(rel[zero_rel_idx]),
    }


def build_target_aligned_ava_waterfall(
    times: np.ndarray,
    ava_z: np.ndarray,
    intervals: np.ndarray,
    ava_target_value: float,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None = None,
    naive_end_frame: float | None = None,
    window: int = _LIGHT_END_PC_WINDOW,
) -> dict[str, Any]:
    """Build event-aligned AVA scores where positive means moving toward target."""
    values = np.asarray(ava_z, dtype=np.float32).reshape(-1)
    target = float(ava_target_value)
    rel = np.arange(-int(window), int(window) + 1, dtype=np.int64)

    event_indices: list[int] = []
    event_start_times: list[float] = []
    event_end_times: list[float] = []
    phases: list[str] = []
    scores: list[np.ndarray] = []

    for event_idx, (start, end) in enumerate(np.asarray(intervals, dtype=np.float32)):
        end_idx = int(np.searchsorted(times, float(end), side="right") - 1)
        idx = end_idx + rel
        if end_idx < 0 or idx[0] < 0 or idx[-1] >= values.shape[0]:
            continue

        baseline = float(values[end_idx])
        direction = float(np.sign(target - baseline))
        if not np.isfinite(baseline) or direction == 0.0:
            aligned = np.full(rel.shape, np.nan, dtype=np.float32)
        else:
            aligned = ((values[idx] - baseline) * direction).astype(np.float32)

        event_indices.append(int(event_idx))
        event_start_times.append(float(start))
        event_end_times.append(float(times[end_idx]))
        phases.append(
            phase_for_time(
                float(start),
                train_cutoff_frame,
                rl_start_frame,
                rl_end_frame,
                naive_start_frame,
                naive_end_frame,
            )
        )
        scores.append(aligned)

    if scores:
        score_arr = np.stack(scores, axis=0).astype(np.float32)
    else:
        score_arr = np.empty((0, rel.shape[0]), dtype=np.float32)

    return {
        "relative_frames": rel.astype(int),
        "event_indices": event_indices,
        "event_start_times": event_start_times,
        "event_end_times": event_end_times,
        "phases": phases,
        "scores": score_arr,
        "event_count": int(score_arr.shape[0]),
        "definition": "sign(AVA_target - AVA_light_end) * (AVA_t - AVA_light_end); positive means toward AVA target",
    }


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    value = hex_color.lstrip("#")
    r = int(value[0:2], 16)
    g = int(value[2:4], 16)
    b = int(value[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def axis_ref(axis_name: str) -> str:
    return axis_name.replace("axis", "")


def subplot_axis_refs(fig: go.Figure, row: int) -> tuple[str, str]:
    subplot = fig.get_subplot(row, 1)
    return axis_ref(subplot.xaxis._plotly_name), axis_ref(subplot.yaxis._plotly_name)


def add_phase_vline(
    fig: go.Figure,
    x: float,
    row: int,
    label: str,
    color: str = "#dc2626",
) -> None:
    xref, yref = subplot_axis_refs(fig, row)
    fig.add_shape(
        type="line",
        x0=x,
        x1=x,
        y0=0,
        y1=1,
        xref=xref,
        yref=f"{yref} domain",
        line={"color": color, "width": 1.5, "dash": "dash"},
    )
    fig.add_annotation(
        x=x,
        y=0.96,
        xref=xref,
        yref=f"{yref} domain",
        text=label,
        showarrow=False,
        yanchor="top",
        xshift=8,
        bgcolor="rgba(255,255,255,0.82)",
        bordercolor=color,
        borderwidth=1,
        font={"size": 12, "color": color},
    )


def add_light_rectangles(
    fig: go.Figure,
    intervals: np.ndarray,
    row: int,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None = None,
    naive_end_frame: float | None = None,
) -> None:
    xref, yref = subplot_axis_refs(fig, row)
    for start, end in np.asarray(intervals, dtype=np.float32):
        phase = phase_for_time(
            float(start),
            train_cutoff_frame,
            rl_start_frame,
            rl_end_frame,
            naive_start_frame,
            naive_end_frame,
        )
        if phase == "train/pre-RL":
            color = "rgba(245, 158, 11, 0.16)"
        elif phase == "RL test":
            color = "rgba(220, 38, 38, 0.13)"
        elif phase == "naive baseline":
            color = "rgba(5, 150, 105, 0.13)"
        else:
            color = "rgba(100, 116, 139, 0.08)"
        fig.add_shape(
            type="rect",
            x0=float(start),
            x1=float(end),
            y0=0,
            y1=1,
            xref=xref,
            yref=f"{yref} domain",
            fillcolor=color,
            line_width=0,
            layer="below",
        )


def add_zero_line(fig: go.Figure, row: int) -> None:
    xref, yref = subplot_axis_refs(fig, row)
    fig.add_shape(
        type="line",
        x0=0,
        x1=1,
        y0=0,
        y1=0,
        xref=f"{xref} domain",
        yref=yref,
        line={"color": "#64748b", "width": 1, "dash": "dash"},
    )


def legend_name_for_row(row: int) -> str:
    return "legend" if row == 1 else f"legend{row}"


def subplot_y_center(fig: go.Figure, row: int) -> float:
    subplot = fig.get_subplot(row, 1)
    if hasattr(subplot, "domain"):
        domain = subplot.domain.to_plotly_json()
        y0, y1 = domain["y"]
    else:
        y0, y1 = fig.layout[subplot.yaxis._plotly_name].to_plotly_json()["domain"]
    return float((y0 + y1) / 2.0)


def configure_per_subplot_legends(fig: go.Figure) -> dict[str, Any]:
    axis_to_row = {}
    for row in (1, 3, 4, 5, 6, 7, 8, 9):
        xref, _yref = subplot_axis_refs(fig, row)
        axis_to_row[xref] = row

    for trace in fig.data:
        scene_ref = getattr(trace, "scene", None)
        if scene_ref:
            trace.legend = legend_name_for_row(2)
            continue

        xaxis_ref = getattr(trace, "xaxis", None) or "x"
        row = axis_to_row.get(xaxis_ref, 1)
        trace.legend = legend_name_for_row(row)

    base_layout = {
        "orientation": "v",
        "x": 1.01,
        "xanchor": "left",
        "yanchor": "middle",
        "bgcolor": "rgba(255,255,255,0.88)",
        "bordercolor": "#cbd5e1",
        "borderwidth": 1,
        "font": {"size": 11, "color": "#0f172a"},
        "itemsizing": "constant",
        "tracegroupgap": 3,
    }
    return {
        legend_name_for_row(row): {**base_layout, "y": subplot_y_center(fig, row)}
        for row in range(1, 10)
    }


def metric_values(event_rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "definition": "Delta_i_AVA = abs(AVA_before - AVA_target) - abs(AVA_after - AVA_target)",
    }
    for prefix, phase in POLICY_PHASES.items():
        delta = np.asarray(
            [
                row["improvement_before_to_after"]
                for row in event_rows
                if row.get("phase") == phase
            ],
            dtype=np.float32,
        )
        delta = delta[np.isfinite(delta)]
        metrics[f"{prefix}_event_count"] = int(delta.size)
        if delta.size == 0:
            metrics[f"{prefix}_mean_improvement"] = None
            metrics[f"{prefix}_positive_improvement_ratio"] = None
            metrics[f"{prefix}_improvement_std"] = None
            continue
        metrics[f"{prefix}_mean_improvement"] = float(np.mean(delta))
        metrics[f"{prefix}_positive_improvement_ratio"] = float(np.mean(delta > 0))
        metrics[f"{prefix}_improvement_std"] = float(np.std(delta))
    return metrics


def add_discounted_returns_to_metrics(
    metrics: dict[str, Any],
    phases: np.ndarray,
    improvement_h: np.ndarray,
    light: np.ndarray,
) -> None:
    gated_reward = np.where(
        (light > 0.5) & np.isfinite(improvement_h), improvement_h, 0.0
    )
    for prefix, phase in POLICY_PHASES.items():
        idx = np.flatnonzero((phases == phase) & np.isfinite(gated_reward))
        if idx.size > 0:
            t0 = int(idx[0])
            discounts = np.power(_train_cfg.gamma, (idx - t0).astype(np.float64))
            discounted_return = float(np.sum(gated_reward[idx] * discounts))
            discounted_return_avg = discounted_return / float(idx.size)
        else:
            discounted_return = 0.0
            discounted_return_avg = 0.0
        metrics[f"{prefix}_discounted_return"] = discounted_return
        metrics[f"{prefix}_discounted_return_avg"] = discounted_return_avg
        metrics[f"{prefix}_discounted_return_frames"] = int(idx.size)


def metric_line(metrics: dict[str, Any]) -> str:
    mean_improvement = metrics.get("rl_mean_improvement")
    positive_ratio = metrics.get("rl_positive_improvement_ratio")
    disc_return = metrics.get("rl_discounted_return")
    parts: list[str] = []
    if mean_improvement is None or positive_ratio is None:
        parts.append("RL positive improvement ratio=N/A; RL mean improvement=N/A")
    else:
        parts.extend(
            [
                f"RL positive improvement ratio={positive_ratio:.1%}",
                f"RL mean improvement={mean_improvement:.4f}",
            ]
        )
    if disc_return is not None:
        parts.append(f"RL discounted return={disc_return:.4f}")
    naive_mean = metrics.get("naive_mean_improvement")
    naive_positive = metrics.get("naive_positive_improvement_ratio")
    naive_disc = metrics.get("naive_discounted_return")
    if naive_mean is not None and naive_positive is not None:
        parts.append(f"naive positive improvement ratio={naive_positive:.1%}")
        parts.append(f"naive mean improvement={naive_mean:.4f}")
    elif int(metrics.get("naive_event_count") or 0) == 0:
        parts.append("naive metrics=N/A")
    if naive_disc is not None and int(metrics.get("naive_discounted_return_frames") or 0) > 0:
        parts.append(f"naive discounted return={naive_disc:.4f}")
    return "; ".join(parts)


def metric_title_lines(metrics: dict[str, Any]) -> str:
    mean_improvement = metrics.get("rl_mean_improvement")
    positive_ratio = metrics.get("rl_positive_improvement_ratio")
    disc_return = metrics.get("rl_discounted_return")
    disc_return_avg = metrics.get("rl_discounted_return_avg")
    lines: list[str] = []
    if mean_improvement is not None:
        lines.append(f"RL improvement mean: {mean_improvement:.4f}")
    if positive_ratio is not None:
        lines.append(f"RL positive improvement ratio: {positive_ratio:.1%}")
    if disc_return is not None and disc_return_avg is not None:
        lines.append(
            f"RL discounted return: {disc_return:.4f}  |  "
            f"avg: {disc_return_avg:.4f}"
        )
    naive_mean = metrics.get("naive_mean_improvement")
    naive_positive = metrics.get("naive_positive_improvement_ratio")
    naive_disc = metrics.get("naive_discounted_return")
    naive_disc_avg = metrics.get("naive_discounted_return_avg")
    if naive_mean is not None:
        lines.append(f"Naive improvement mean: {naive_mean:.4f}")
    if naive_positive is not None:
        lines.append(f"Naive positive improvement ratio: {naive_positive:.1%}")
    if (
        naive_disc is not None
        and naive_disc_avg is not None
        and int(metrics.get("naive_discounted_return_frames") or 0) > 0
    ):
        lines.append(
            f"Naive discounted return: {naive_disc:.4f}  |  "
            f"avg: {naive_disc_avg:.4f}"
        )
    if not lines:
        return "RL improvement mean: N/A<br>RL positive improvement ratio: N/A"
    return "<br>".join(lines)


def policy_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "rl": {
            "phase": "RL test",
            "event_count": metrics.get("rl_event_count"),
            "mean_improvement": metrics.get("rl_mean_improvement"),
            "positive_improvement_ratio": metrics.get("rl_positive_improvement_ratio"),
            "improvement_std": metrics.get("rl_improvement_std"),
            "discounted_return": metrics.get("rl_discounted_return"),
            "discounted_return_avg": metrics.get("rl_discounted_return_avg"),
            "discounted_return_frames": metrics.get("rl_discounted_return_frames"),
        },
        "naive": {
            "phase": "naive baseline",
            "event_count": metrics.get("naive_event_count"),
            "mean_improvement": metrics.get("naive_mean_improvement"),
            "positive_improvement_ratio": metrics.get("naive_positive_improvement_ratio"),
            "improvement_std": metrics.get("naive_improvement_std"),
            "discounted_return": metrics.get("naive_discounted_return"),
            "discounted_return_avg": metrics.get("naive_discounted_return_avg"),
            "discounted_return_frames": metrics.get("naive_discounted_return_frames"),
        },
    }


def format_policy_windows(
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None,
    naive_end_frame: float | None,
) -> str:
    parts = [f"RL inference frames {rl_start_frame:.0f}-{rl_end_frame:.0f}"]
    if naive_start_frame is not None and naive_end_frame is not None:
        parts.append(f"naive baseline frames {naive_start_frame:.0f}-{naive_end_frame:.0f}")
    return "; ".join(parts)


def build_summary(
    input_html: Path,
    h5_path: Path,
    html_out: Path,
    json_out: Path,
    times: np.ndarray,
    ids: np.ndarray,
    pca: PCA,
    target_metadata: dict[str, Any],
    training_frames: int,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None,
    naive_end_frame: float | None,
    boundary_metadata: dict[str, Any],
    event_rows: list[dict[str, Any]],
    lag_data: dict[str, Any],
    metrics: dict[str, Any],
    analysis_metadata: dict[str, Any],
    ava_z: np.ndarray,
    ava_metadata: dict[str, Any],
    pc_diagnostics: list[dict[str, Any]],
    dist: np.ndarray,
    improvement_h: np.ndarray,
    light: np.ndarray,
) -> dict[str, Any]:
    phases = phase_array(
        times,
        train_cutoff_frame,
        rl_start_frame,
        rl_end_frame,
        naive_start_frame,
        naive_end_frame,
    )
    events_by_phase: dict[str, Any] = {}
    for phase in PHASE_ORDER:
        rows = [row for row in event_rows if row["phase"] == phase]
        improvements = np.asarray(
            [row["improvement_before_to_after"] for row in rows], dtype=np.float32
        )
        improvements = improvements[np.isfinite(improvements)]
        events_by_phase[phase] = {
            "count": len(rows),
            "improvement_mean": float(np.mean(improvements)) if improvements.size else None,
            "positive_improvement_ratio": (
                float(np.mean(improvements > 0)) if improvements.size else None
            ),
        }

    distance_by_phase: dict[str, Any] = {}
    for phase in PHASE_ORDER:
        values = dist[phases == phase]
        values = values[np.isfinite(values)]
        distance_by_phase[phase] = {
            "count": int(values.size),
            "mean": float(np.mean(values)) if values.size else None,
            "min": float(np.min(values)) if values.size else None,
            "max": float(np.max(values)) if values.size else None,
        }

    improvement_values = improvement_h[np.isfinite(improvement_h)]
    policy_metric_values = policy_metrics(metrics)

    return {
        "summary": {
            "input_html": input_html,
            "source_h5": h5_path,
            "output_html": html_out,
            "summary_json": json_out,
            "signal_source": _train_cfg.signal_source,
            "signal_field": analysis_metadata.get("signal_field", _SIGNAL_FIELD),
            "analysis_space": analysis_metadata,
            "target_mode": "ava",
            "pca_dim": _train_cfg.pca_dim,
            "stack_frames": _train_cfg.stack_frames,
            "training_frames": int(training_frames),
            "train_cutoff_frame": float(train_cutoff_frame),
            "rl_test_start_frame": float(rl_start_frame),
            "rl_test_end_frame": float(rl_end_frame),
            "rl_inference_start_frame": float(rl_start_frame),
            "rl_inference_end_frame": float(rl_end_frame),
            "naive_baseline_start_frame": naive_start_frame,
            "naive_baseline_end_frame": naive_end_frame,
            "closed_loop_frames": int(times.shape[0]),
            "time_range": [float(times[0]), float(times[-1])],
            "neurons": int(ids.shape[0]),
            "neuron_ids": ids.astype(int).tolist(),
            "target_sample_count": target_metadata.get("target_sample_count"),
            "key_metrics": metrics,
            "policy_metrics": policy_metric_values,
            "boundary_metadata": boundary_metadata,
            "events": events_by_phase,
            "distance": distance_by_phase,
            "reward_like_improvement": {
                "definition": f"distance[t] - distance[t + {_REWARD_HORIZON}]",
                "mean": float(np.mean(improvement_values)) if improvement_values.size else None,
            },
            "discounted_return": {
                "definition": f"G = sum gamma^t * r_t, gamma={_train_cfg.gamma}, action-gated",
                "cumulative": metrics.get("rl_discounted_return"),
                "average_per_frame": metrics.get("rl_discounted_return_avg"),
                "rl_test_frames": metrics.get("rl_discounted_return_frames"),
                "by_policy": {
                    key: {
                        "cumulative": value.get("discounted_return"),
                        "average_per_frame": value.get("discounted_return_avg"),
                        "frames": value.get("discounted_return_frames"),
                    }
                    for key, value in policy_metric_values.items()
                },
            },
            "pca_explained_variance_percent": (
                pca.explained_variance_ratio_[:_train_cfg.pca_dim].astype(np.float32) * 100.0
            ).astype(float).tolist(),
            "ava": ava_metadata,
            "ava_series": {
                "definition": "Full-recording AVA z-score series using training target-neuron normalization.",
                "mean": float(np.nanmean(ava_z)) if np.isfinite(ava_z).any() else None,
                "std": float(np.nanstd(ava_z)) if np.isfinite(ava_z).any() else None,
                "min": float(np.nanmin(ava_z)) if np.isfinite(ava_z).any() else None,
                "max": float(np.nanmax(ava_z)) if np.isfinite(ava_z).any() else None,
            },
            "pc_ava_diagnostics": pc_diagnostics,
            **target_metadata,
        },
        "event_effects": event_rows,
        "lag_sweep": lag_data,
        "notes": [
            "Delta_i_AVA is abs(AVA_before - AVA_target) - abs(AVA_after - AVA_target) for each light event.",
            "RL mean improvement is the average Delta_i_AVA over RL test events.",
            "Naive mean improvement is the average Delta_i_AVA over naive baseline events.",
            "RL positive improvement ratio is the fraction of RL test events with Delta_i_AVA > 0.",
            "Naive positive improvement ratio is the fraction of naive baseline events with Delta_i_AVA > 0.",
            "AVA loading percentage in each PC is loading(AVA)^2 / sum_j loading_j^2.",
            "AVA-PC correlation is computed over the full recording.",
            "Training data is the first training_frames frames of the same full-flow H5 file.",
            "When model artifacts are available, the scalar AVA target and AVA z-score normalization are loaded from the training run.",
        ],
    }


def build_html(
    html_out: Path,
    times: np.ndarray,
    pc_scores: np.ndarray,
    pc_shifted: np.ndarray,
    pc_reference_current: np.ndarray,
    pc_reference_shifted: np.ndarray,
    pc_offsets: np.ndarray,
    pca_variance_percent: np.ndarray,
    full_data_pca_variance_percent: np.ndarray,
    ava_z: np.ndarray,
    ava_target_value: float,
    pc_diagnostics: list[dict[str, Any]],
    light: np.ndarray,
    pop_mean: np.ndarray,
    dist: np.ndarray,
    dist_ma: np.ndarray,
    improvement_h: np.ndarray,
    intervals: np.ndarray,
    train_cutoff_frame: float,
    rl_start_frame: float,
    rl_end_frame: float,
    naive_start_frame: float | None,
    naive_end_frame: float | None,
    event_rows: list[dict[str, Any]],
    lag_data: dict[str, Any],
    metrics: dict[str, Any],
    light_end_pc: dict[str, Any],
    target_aligned_ava: dict[str, Any],
) -> None:
    row_heights = [0.14, 0.12, 0.085, 0.085, 0.105, 0.09, 0.08, 0.08, 0.105, 0.12]
    fig = make_subplots(
        rows=10,
        cols=1,
        specs=[
            [{"type": "xy"}],
            [{"type": "scene"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
        ],
        subplot_titles=[
            "Smoothed activity projected onto PC1-PC6",
            "Trajectory in PCA space",
            "Lag sweep: mean AVA distance to target after light start",
            "Lag sweep: AVA improvement from pre-light baseline",
            "AVA distance to target over time",
            "Per-event improvement by policy window",
            "Before vs after event distance",
            "Population activity, AVA series, and light intervals",
            "Light-end aligned delta PC score trajectories",
            "AVA target-aligned event waterfall: positive is movement toward AVA target",
        ],
        vertical_spacing=0.028,
        row_heights=row_heights,
    )

    for row in (1, 5, 6, 8):
        add_light_rectangles(
            fig,
            intervals,
            row,
            train_cutoff_frame,
            rl_start_frame,
            rl_end_frame,
            naive_start_frame,
            naive_end_frame,
        )
        add_phase_vline(fig, train_cutoff_frame, row, "training end", "#f59e0b")
        add_phase_vline(fig, rl_start_frame, row, "RL start", "#dc2626")
        add_phase_vline(fig, rl_end_frame, row, "RL end", "#dc2626")
        if naive_start_frame is not None and naive_end_frame is not None:
            add_phase_vline(fig, naive_start_frame, row, "naive start", "#059669")
            add_phase_vline(fig, naive_end_frame, row, "naive end", "#059669")

    for pc_idx in range(_train_cfg.pca_dim):
        color = PC_COLORS[pc_idx % len(PC_COLORS)]
        pc_name = f"PC{pc_idx + 1}"
        customdata = np.column_stack(
            [
                pc_scores[:, pc_idx],
                np.full(times.shape[0], pc_reference_current[pc_idx], dtype=np.float32),
                np.full(times.shape[0], pca_variance_percent[pc_idx], dtype=np.float32),
                np.full(
                    times.shape[0],
                    pc_diagnostics[pc_idx]["full_data_variance_percent"]
                    if pc_idx < len(pc_diagnostics)
                    else np.nan,
                    dtype=np.float32,
                ),
                np.full(
                    times.shape[0],
                    pc_diagnostics[pc_idx]["ava_loading_percentage"]
                    if pc_idx < len(pc_diagnostics)
                    else np.nan,
                    dtype=np.float32,
                ),
                np.full(
                    times.shape[0],
                    pc_diagnostics[pc_idx]["ava_pc_correlation_full"]
                    if pc_idx < len(pc_diagnostics)
                    else np.nan,
                    dtype=np.float32,
                ),
            ]
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=pc_shifted[:, pc_idx],
                mode="lines",
                line={"color": color, "width": 1.6},
                name=pc_diagnostic_legend(pc_idx, pc_diagnostics),
                customdata=customdata,
                hovertemplate=(
                    f"frame=%{{x:.0f}}<br>{pc_name} score=%{{customdata[0]:.4f}}"
                    "<br>training PC mean=%{customdata[1]:.4f}"
                    "<br>training variance=%{customdata[2]:.2f}%"
                    "<br>full-data variance=%{customdata[3]:.2f}%"
                    "<br>AVA loading percentage=%{customdata[4]:.2f}%"
                    "<br>corr(AVA, PC) full=%{customdata[5]:.3f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[times[0], times[-1]],
                y=[pc_reference_shifted[pc_idx], pc_reference_shifted[pc_idx]],
                mode="lines",
                line={"color": color, "width": 1.2, "dash": "dash"},
                name="training PC mean line",
                legendgroup="target_pc",
                showlegend=pc_idx == 0,
                hovertemplate=f"{pc_name} training mean=%{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    pc_y = np.concatenate([pc_shifted[np.isfinite(pc_shifted)], pc_reference_shifted])
    if pc_y.size:
        fig.update_yaxes(
            range=[float(pc_y.min() - 1.0), float(pc_y.max() + 1.0)],
            tickmode="array",
            tickvals=pc_offsets.astype(float).tolist(),
            ticktext=[f"PC{i + 1}" for i in range(_train_cfg.pca_dim)],
            row=1,
            col=1,
        )

    phases = phase_array(
        times,
        train_cutoff_frame,
        rl_start_frame,
        rl_end_frame,
        naive_start_frame,
        naive_end_frame,
    )
    for phase, color, size in [
        ("train/pre-RL", "#d97706", 3),
        ("gap", "#475569", 3),
        ("RL test", "#b91c1c", 4),
        ("naive baseline", "#047857", 4),
    ]:
        mask = phases == phase
        if not mask.any():
            continue
        fig.add_trace(
            go.Scatter3d(
                x=pc_scores[mask, 0],
                y=pc_scores[mask, 1],
                z=pc_scores[mask, 2],
                mode="markers",
                marker={"size": size, "color": color, "opacity": 0.65},
                name=f"trajectory {PHASE_LABELS[phase]}",
                customdata=times[mask],
                hovertemplate=(
                    f"{PHASE_LABELS[phase]}<br>frame=%{{customdata:.0f}}"
                    "<br>PC1=%{x:.4f}<br>PC2=%{y:.4f}<br>PC3=%{z:.4f}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
    fig.add_trace(
        go.Scatter3d(
            x=[pc_reference_current[0]],
            y=[pc_reference_current[1]],
            z=[pc_reference_current[2]],
            mode="markers",
            marker={"size": 8, "color": "#111827", "symbol": "diamond"},
            name="training PC mean",
            hovertemplate="training PC mean reference<extra></extra>",
        ),
        row=2,
        col=1,
    )

    lags = np.asarray(lag_data["lags"], dtype=np.float32)
    for phase, color in [
        ("train/pre-RL", "#d97706"),
        ("RL test", "#b91c1c"),
        ("naive baseline", "#047857"),
    ]:
        phase_data = lag_data["phases"][phase]
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=phase_data["mean_distance"],
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 4},
                name=f"{PHASE_LABELS[phase]} lag distance",
                hovertemplate=(
                    f"{PHASE_LABELS[phase]}<br>lag=%{{x:.0f}}"
                    "<br>distance=%{y:.4f}<extra></extra>"
                ),
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=lags,
                y=phase_data["mean_improvement_from_before"],
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 4},
                name=f"{PHASE_LABELS[phase]} lag improvement",
                hovertemplate=(
                    f"{PHASE_LABELS[phase]}<br>lag=%{{x:.0f}}"
                    "<br>improvement=%{y:.4f}<extra></extra>"
                ),
            ),
            row=4,
            col=1,
        )
    add_zero_line(fig, 4)

    fig.add_trace(
        go.Scatter(
            x=times,
            y=dist,
            mode="lines",
            line={"color": "#94a3b8", "width": 0.8},
            name="distance",
            hovertemplate="frame=%{x:.0f}<br>distance=%{y:.4f}<extra></extra>",
        ),
        row=5,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=dist_ma,
            mode="lines",
            line={"color": "#0f172a", "width": 2.1},
            name=f"distance rolling mean ({_DIST_ROLLING_WINDOW})",
            hovertemplate="frame=%{x:.0f}<br>rolling distance=%{y:.4f}<extra></extra>",
        ),
        row=5,
        col=1,
    )

    event_colors = [PHASE_COLORS[row["phase"]] for row in event_rows]
    for phase in PHASE_ORDER:
        phase_rows = [row for row in event_rows if row["phase"] == phase]
        if not phase_rows:
            continue
        fig.add_trace(
            go.Bar(
                x=[row["start"] for row in phase_rows],
                y=[row["improvement_before_to_after"] for row in phase_rows],
                width=[
                    max(3.0, min(8.0, float(row["duration"]) if np.isfinite(row["duration"]) else 3.0))
                    for row in phase_rows
                ],
                marker={
                    "color": PHASE_COLORS[phase],
                    "opacity": 0.95,
                    "line": {"color": PHASE_LINE_COLORS[phase], "width": 1.3},
                },
                name=f"{PHASE_LABELS[phase]} event improvement",
                customdata=np.asarray(
                    [
                        [row["event_index"], PHASE_LABELS[phase], row["distance_before"], row["distance_after"]]
                        for row in phase_rows
                    ],
                    dtype=object,
                ),
                hovertemplate=(
                    "event=%{customdata[0]}<br>phase=%{customdata[1]}"
                    "<br>before=%{customdata[2]:.4f}<br>after=%{customdata[3]:.4f}"
                    "<br>Delta_i_AVA=%{y:.4f}<extra></extra>"
                ),
            ),
            row=6,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[row["start"] for row in phase_rows],
                y=[row["improvement_before_to_after"] for row in phase_rows],
                mode="markers",
                marker={
                    "color": PHASE_LINE_COLORS[phase],
                    "size": 6,
                    "line": {"color": "#ffffff", "width": 0.8},
                },
                name=f"{PHASE_LABELS[phase]} improvement marker",
                showlegend=False,
                hoverinfo="skip",
            ),
            row=6,
            col=1,
        )
    add_zero_line(fig, 6)

    before = [row["distance_before"] for row in event_rows]
    after = [row["distance_after"] for row in event_rows]
    fig.add_trace(
        go.Scatter(
            x=before,
            y=after,
            mode="markers",
            marker={
                "color": event_colors,
                "size": 9,
                "opacity": 0.9,
                "line": {"color": "#111827", "width": 0.6},
            },
            name="event before vs after",
            customdata=np.asarray(
                [[row["event_index"], PHASE_LABELS[row["phase"]]] for row in event_rows],
                dtype=object,
            ),
            hovertemplate=(
                "event=%{customdata[0]}<br>phase=%{customdata[1]}"
                "<br>before=%{x:.4f}<br>after=%{y:.4f}<extra></extra>"
            ),
        ),
        row=7,
        col=1,
    )
    finite_ba = np.asarray(before + after, dtype=np.float32)
    finite_ba = finite_ba[np.isfinite(finite_ba)]
    if finite_ba.size:
        lo = float(finite_ba.min())
        hi = float(finite_ba.max())
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line={"color": "#64748b", "width": 1, "dash": "dash"},
                name="no change",
                showlegend=False,
            ),
            row=7,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=times,
            y=pop_mean,
            mode="lines",
            line={"color": "#16a34a", "width": 1.4},
            name="population mean",
            hovertemplate="frame=%{x:.0f}<br>population mean=%{y:.4f}<extra></extra>",
        ),
        row=8,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=ava_z,
            mode="lines",
            line={"color": "#0f172a", "width": 1.7},
            name="AVA z series",
            hovertemplate="frame=%{x:.0f}<br>AVA z=%{y:.4f}<extra></extra>",
        ),
        row=8,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[times[0], times[-1]],
            y=[ava_target_value, ava_target_value],
            mode="lines",
            line={"color": "#111827", "width": 1.4, "dash": "dash"},
            name=f"AVA target z={float(ava_target_value):.3f}",
            hovertemplate="AVA target z=%{y:.4f}<extra></extra>",
        ),
        row=8,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=light * float(np.nanmax(pop_mean) if np.isfinite(pop_mean).any() else 1.0),
            mode="lines",
            line={"color": "#dc2626", "width": 1.1},
            name="light on",
            hovertemplate="frame=%{x:.0f}<br>light=%{customdata:.0f}<extra></extra>",
            customdata=light,
        ),
        row=8,
        col=1,
    )

    rel_frames = np.asarray(light_end_pc["relative_frames"], dtype=np.int64)
    aligned_traces = np.asarray(light_end_pc["traces"], dtype=np.float32)
    aligned_mean = np.asarray(light_end_pc["mean"], dtype=np.float32)
    aligned_std = np.asarray(light_end_pc["std"], dtype=np.float32)
    event_count = int(light_end_pc["event_count"])
    for pc_idx in range(_train_cfg.pca_dim):
        color = PC_COLORS[pc_idx % len(PC_COLORS)]
        pc_name = f"PC{pc_idx + 1}"
        if event_count:
            for event_idx in range(event_count):
                fig.add_trace(
                    go.Scatter(
                        x=rel_frames,
                        y=aligned_traces[event_idx, :, pc_idx],
                        mode="lines",
                        line={"color": color, "width": 0.8, "dash": "dash"},
                        opacity=0.16,
                        name=f"{pc_name} individual",
                        showlegend=False,
                        customdata=aligned_traces[event_idx, :, pc_idx] - pc_offsets[pc_idx],
                        hovertemplate=(
                            f"{pc_name} event {event_idx}<br>"
                            "relative frame=%{x:.0f}<br>"
                            "delta from frame 0=%{customdata:.4f}<extra></extra>"
                        ),
                    ),
                    row=9,
                    col=1,
                )

            upper = aligned_mean[:, pc_idx] + aligned_std[:, pc_idx]
            lower = aligned_mean[:, pc_idx] - aligned_std[:, pc_idx]
            fig.add_trace(
                go.Scatter(
                    x=rel_frames,
                    y=upper,
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=9,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=rel_frames,
                    y=lower,
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor=hex_to_rgba(color, 0.12),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=9,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=rel_frames,
                    y=aligned_mean[:, pc_idx],
                    mode="lines",
                    line={"color": color, "width": 2.2},
                    name=f"{pc_name} mean +/- std (n={event_count})",
                    customdata=aligned_mean[:, pc_idx] - pc_offsets[pc_idx],
                    hovertemplate=(
                        f"{pc_name}<br>relative frame=%{{x:.0f}}"
                        "<br>mean delta from frame 0=%{customdata:.4f}<extra></extra>"
                    ),
                ),
                row=9,
                col=1,
            )

    xref9, yref9 = subplot_axis_refs(fig, 9)
    fig.add_shape(
        type="line",
        x0=0,
        x1=0,
        y0=0,
        y1=1,
        xref=xref9,
        yref=f"{yref9} domain",
        line={"color": "#111827", "width": 1.4, "dash": "dot"},
    )
    fig.add_annotation(
        x=0,
        y=0.96,
        xref=xref9,
        yref=f"{yref9} domain",
        text="light end",
        showarrow=False,
        yanchor="top",
        xshift=8,
        bgcolor="rgba(255,255,255,0.82)",
        bordercolor="#111827",
        borderwidth=1,
        font={"size": 12, "color": "#111827"},
    )
    if rel_frames.size:
        fig.update_xaxes(range=[float(rel_frames[0]), float(rel_frames[-1])], row=9, col=1)
    fig.update_yaxes(
        tickmode="array",
        tickvals=pc_offsets.astype(float).tolist(),
        ticktext=[f"PC{i + 1}" for i in range(_train_cfg.pca_dim)],
        row=9,
        col=1,
    )

    target_rel = np.asarray(target_aligned_ava["relative_frames"], dtype=np.int64)
    target_scores = np.asarray(target_aligned_ava["scores"], dtype=np.float32)
    target_event_count = int(target_aligned_ava["event_count"])
    if target_event_count > 0 and target_rel.size > 0:
        event_y = np.arange(target_event_count, dtype=np.int64)
        finite_target = target_scores[np.isfinite(target_scores)]
        if finite_target.size:
            z_abs = float(max(np.percentile(np.abs(finite_target), 98), 1e-6))
        else:
            z_abs = 1.0

        customdata = np.empty(target_scores.shape + (4,), dtype=object)
        event_indices = list(target_aligned_ava["event_indices"])
        event_start_times = list(target_aligned_ava["event_start_times"])
        event_end_times = list(target_aligned_ava["event_end_times"])
        event_phases = list(target_aligned_ava["phases"])
        for row_idx in range(target_event_count):
            customdata[row_idx, :, 0] = event_indices[row_idx]
            customdata[row_idx, :, 1] = event_start_times[row_idx]
            customdata[row_idx, :, 2] = event_end_times[row_idx]
            customdata[row_idx, :, 3] = PHASE_LABELS.get(event_phases[row_idx], event_phases[row_idx])

        fig.add_trace(
            go.Heatmap(
                x=target_rel,
                y=event_y,
                z=target_scores,
                zmid=0.0,
                zmin=-z_abs,
                zmax=z_abs,
                colorscale=[
                    [0.0, "#2563eb"],
                    [0.5, "#f8fafc"],
                    [1.0, "#dc2626"],
                ],
                colorbar={
                    "title": "AVA target-aligned<br>delta z",
                    "len": 0.16,
                    "y": 0.075,
                    "yanchor": "middle",
                },
                name="AVA target-aligned event waterfall",
                customdata=customdata,
                hovertemplate=(
                    "event=%{customdata[0]}<br>phase=%{customdata[3]}"
                    "<br>light start=%{customdata[1]:.0f}<br>light end=%{customdata[2]:.0f}"
                    "<br>relative frame=%{x:.0f}<br>AVA target-aligned delta=%{z:.4f}<extra></extra>"
                ),
            ),
            row=10,
            col=1,
        )

        xref10, yref10 = subplot_axis_refs(fig, 10)
        fig.add_shape(
            type="line",
            x0=0,
            x1=0,
            y0=0,
            y1=1,
            xref=xref10,
            yref=f"{yref10} domain",
            line={"color": "#111827", "width": 1.4, "dash": "dot"},
        )
        fig.add_annotation(
            x=0,
            y=0.96,
            xref=xref10,
            yref=f"{yref10} domain",
            text="light end",
            showarrow=False,
            yanchor="top",
            xshift=8,
            bgcolor="rgba(255,255,255,0.82)",
            bordercolor="#111827",
            borderwidth=1,
            font={"size": 12, "color": "#111827"},
        )

        boundaries = [
            idx for idx in range(1, target_event_count)
            if event_phases[idx] != event_phases[idx - 1]
        ]
        for boundary in boundaries:
            fig.add_shape(
                type="line",
                x0=float(target_rel[0]),
                x1=float(target_rel[-1]),
                y0=float(boundary) - 0.5,
                y1=float(boundary) - 0.5,
                xref=xref10,
                yref=yref10,
                line={"color": "#111827", "width": 1.0, "dash": "dash"},
            )

        if target_event_count > 1:
            y_tick_step = max(1, int(np.ceil(target_event_count / 12)))
            y_ticks = event_y[::y_tick_step]
            fig.update_yaxes(
                tickmode="array",
                tickvals=y_ticks.astype(float).tolist(),
                ticktext=[str(int(v)) for v in y_ticks],
                autorange="reversed",
                row=10,
                col=1,
            )
    else:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="x10 domain",
            yref="y10 domain",
            text="No valid AVA target-aligned event windows",
            showarrow=False,
            font={"size": 14, "color": "#64748b"},
        )

    variance_line = (
        "Training variance explained by training PCs: "
        f"{format_variance_percent(pca_variance_percent)}"
        f" (sum={float(np.nansum(pca_variance_percent)):.1f}%)"
        "<br>Full-data variance captured by same training PCs: "
        f"{format_variance_percent(full_data_pca_variance_percent)}"
        f" (sum={float(np.nansum(full_data_pca_variance_percent)):.1f}%)"
        "<br>PC legend includes AVA loading percentage and full-recording corr(AVA, PC)."
    )
    fig.add_annotation(
        x=float(times[0]),
        y=1.0,
        xref="x",
        yref="y domain",
        text=variance_line,
        showarrow=False,
        xanchor="left",
        yanchor="top",
        bgcolor="rgba(255,255,255,0.82)",
        bordercolor="#cbd5e1",
        borderwidth=1,
        font={"size": 13, "color": "#0f172a"},
    )

    legend_layout = configure_per_subplot_legends(fig)
    fig.update_layout(
        title={
            "text": (
                "Closed-loop AVA-target and policy-effect report<br>"
                f"<sup>{metric_title_lines(metrics)}</sup><br>"
                f"<sup>target=AVA z {float(ava_target_value):.3f}; PCA={_train_cfg.pca_dim}; stack={_train_cfg.stack_frames}; "
                f"{format_policy_windows(rl_start_frame, rl_end_frame, naive_start_frame, naive_end_frame)}</sup>"
            ),
            "x": 0.02,
            "xanchor": "left",
            "y": 0.99,
            "yanchor": "top",
            "font": {"size": 22},
        },
        template="plotly_white",
        font={"size": 14},
        hoverlabel={"font_size": 13},
        height=4900,
        width=1720,
        margin={"l": 88, "r": 390, "t": 310, "b": 90},
        **legend_layout,
        scene={
            "xaxis_title": "PC1",
            "yaxis_title": "PC2",
            "zaxis_title": "PC3",
            "camera": {"eye": {"x": 1.6, "y": 1.4, "z": 1.1}},
        },
    )

    fig.update_xaxes(title_text="Frame", row=1, col=1)
    fig.update_yaxes(title_text="PC score (offset)", row=1, col=1)
    fig.update_xaxes(title_text="Lag after light start (frames)", row=3, col=1)
    fig.update_yaxes(title_text="Mean distance", row=3, col=1)
    fig.update_xaxes(title_text="Lag after light start (frames)", row=4, col=1)
    fig.update_yaxes(title_text="Mean improvement", row=4, col=1)
    fig.update_xaxes(title_text="Frame", row=5, col=1)
    fig.update_yaxes(title_text="abs(AVA z - target)", row=5, col=1)
    fig.update_xaxes(title_text="Event start frame", row=6, col=1)
    fig.update_yaxes(title_text="improvement", row=6, col=1)
    fig.update_xaxes(title_text="Distance before", row=7, col=1)
    fig.update_yaxes(title_text="Distance after", row=7, col=1)
    fig.update_xaxes(title_text="Frame", row=8, col=1)
    fig.update_yaxes(title_text="Activity / AVA z / light", row=8, col=1)
    fig.update_xaxes(title_text="Frame relative to light end", row=9, col=1)
    fig.update_yaxes(title_text="Delta PC score from frame 0 (offset)", row=9, col=1)
    fig.update_xaxes(title_text="Frame relative to light end", row=10, col=1)
    fig.update_yaxes(title_text="Light event (ordered by time)", row=10, col=1)
    fig.update_annotations(font_size=16)
    for annotation in fig.layout.annotations:
        text = str(annotation.text)
        if text in {"training end", "RL start", "RL end", "naive start", "naive end", "light end"}:
            annotation.font.size = 12
        elif text.startswith("Training variance explained"):
            annotation.font.size = 13

    html_out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(html_out), include_plotlyjs="cdn")


def build_report() -> dict[str, Any]:
    experiment_path = _EXPERIMENT_PATH
    if not experiment_path.is_absolute():
        experiment_path = PROJECT_ROOT / experiment_path
    if not experiment_path.exists():
        raise FileNotFoundError(f"Experiment path not found: {experiment_path}")

    if experiment_path.is_file():
        input_html = experiment_path
        out_dir = input_html.parent
    else:
        out_dir = experiment_path
        input_html = find_input_html(out_dir)

    h5_path = find_h5_for_folder(out_dir)
    html_out = out_dir / "ava_analyze_report.html"
    json_out = out_dir / "ava_analyze_report.json"

    if _AVA_ID is None:
        raise ValueError("Set _AVA_ID at the top of utils/ava_closed_loop_analyze.py before running.")
    ava_id = int(_AVA_ID)

    started = time.perf_counter()
    print(f"[ava-analyze] experiment folder: {out_dir}")
    print(f"[ava-analyze] input HTML: {input_html}")
    print(f"[ava-analyze] source H5: {h5_path}")
    print(f"[ava-analyze] ava_id={ava_id}")
    artifact_dir = resolve_model_artifact_dir(out_dir)
    use_model_artifacts = artifact_dir is not None
    signal_field = _MODEL_SIGNAL_FIELD if use_model_artifacts else _SIGNAL_FIELD
    analysis_metadata: dict[str, Any] = {
        "mode": "training_model_artifacts" if use_model_artifacts else "local_training_pca_ava_fallback",
        "signal_field": signal_field,
        "model_artifact_dir": artifact_dir,
        "ava_id": ava_id,
        "distance_definition": "abs(AVA_z - AVA_target_z)",
    }

    print(f"[ava-analyze] GPU acceleration: {'cupy' if _GPU_AVAILABLE else 'disabled'}")
    if use_model_artifacts:
        print(f"[ava-analyze] model artifacts: {artifact_dir}")

    times, ids, signal, intervals = load_signal_matrix(h5_path, signal_field=signal_field)
    (
        training_frames,
        train_cutoff_frame,
        rl_start_frame,
        rl_end_frame,
        naive_start_frame,
        naive_end_frame,
        boundary_metadata,
    ) = manual_boundaries(
        times,
        train_cutoff_time=_TRAIN_CUTOFF_TIME,
        rl_start_time=_RL_INFERENCE_START_TIME,
        rl_end_time=_RL_INFERENCE_END_TIME,
        naive_start_time=_NAIVE_BASELINE_START_TIME,
        naive_end_time=_NAIVE_BASELINE_END_TIME,
        stack_frames=_train_cfg.stack_frames,
    )
    print(
        "[ava-analyze] loaded "
        f"{signal.shape[0]} frames x {signal.shape[1]} neurons; "
        f"training_cutoff={train_cutoff_frame:.3f}; "
        f"rl_window=[{rl_start_frame:.3f}, {rl_end_frame:.3f}]"
    )
    if naive_start_frame is not None and naive_end_frame is not None:
        print(f"[ava-analyze] naive_window=[{naive_start_frame:.3f}, {naive_end_frame:.3f}]")

    light = build_light_vector(times, intervals)
    train_signal = signal[:training_frames]

    if use_model_artifacts and artifact_dir is not None:
        artifacts = load_model_artifacts(artifact_dir)
        pca = artifacts["pca"]
        signal, align_metadata = align_signal_to_neuron_ids(
            signal,
            ids,
            artifacts["neuron_ids"],
            pca.mean_,
        )
        ids = artifacts["neuron_ids"]
        train_signal = signal[:training_frames]
        full_z = pca.transform(signal).astype(np.float32)
        train_z = full_z[:training_frames]
        analysis_metadata["neuron_alignment"] = align_metadata
        target_neuron_stats = load_target_neuron_stats(artifact_dir)
        if target_neuron_stats is not None and "ava_id" in target_neuron_stats:
            stats_ava_id = int(target_neuron_stats["ava_id"])
            if stats_ava_id != ava_id:
                if not _ALLOW_LOCAL_TARGET_FALLBACK:
                    raise ValueError(
                        f"_AVA_ID={ava_id} does not match training artifact ava_id={stats_ava_id}."
                    )
                target_neuron_stats = None
    else:
        pca = PCA(n_components=_train_cfg.pca_dim, random_state=0)
        train_z = pca.fit_transform(train_signal).astype(np.float32)
        full_z = pca.transform(signal).astype(np.float32)
        target_neuron_stats = None

    ava_col = resolve_ava_column(ids, ava_id)
    ava_z, ava_metadata = ava_zscore_series(signal, ava_col, training_frames, target_neuron_stats)
    ava_metadata.update(
        {
            "ava_id": ava_id,
            "ava_column": int(ava_col),
            "target_neuron_id": ava_id,
        }
    )
    target_value, target_metadata = load_ava_target_value(
        artifact_dir if use_model_artifacts else None,
        ava_z,
        training_frames,
    )
    target_metadata.update(
        {
            "ava_id": ava_id,
            "ava_column": int(ava_col),
            "target_value_z": float(target_value),
        }
    )
    analysis_metadata["ava_target_value_z"] = float(target_value)

    dist = ava_distance_to_target(ava_z, target_value)
    dist_ma = rolling_mean(dist, _DIST_ROLLING_WINDOW)
    improvement_h = reward_like_improvement(dist, _REWARD_HORIZON)
    pop_mean = np.nanmean(signal, axis=1).astype(np.float32)

    phases = phase_array(
        times,
        train_cutoff_frame,
        rl_start_frame,
        rl_end_frame,
        naive_start_frame,
        naive_end_frame,
    )
    event_rows = event_effect_table(
        times,
        intervals,
        dist,
        train_cutoff_frame,
        rl_start_frame,
        rl_end_frame,
        naive_start_frame,
        naive_end_frame,
    )
    lag_data = lag_sweep_by_phase(
        times,
        intervals,
        dist,
        train_cutoff_frame,
        rl_start_frame,
        rl_end_frame,
        naive_start_frame,
        naive_end_frame,
    )
    metrics = metric_values(event_rows)
    add_discounted_returns_to_metrics(metrics, phases, improvement_h, light)

    pc_scores = full_z[:, :_train_cfg.pca_dim]
    full_data_pca_variance_percent = full_data_variance_explained_by_pcs(
        signal,
        pc_scores,
        pca.mean_,
    )
    pca_variance_percent = pca.explained_variance_ratio_[:_train_cfg.pca_dim].astype(np.float32) * 100.0
    pc_diagnostics = ava_pc_diagnostics(
        pca,
        ava_col,
        ava_z,
        pc_scores,
        pca_variance_percent,
        full_data_pca_variance_percent,
    )
    pc_reference_current = np.nanmean(train_z[:, :_train_cfg.pca_dim], axis=0).astype(np.float32)
    if not np.isfinite(pc_reference_current).all():
        pc_reference_current = np.nan_to_num(pc_reference_current, nan=0.0).astype(np.float32)
    pc_shifted, pc_reference_shifted, _pc_centers, pc_offsets, _pc_y_offset = build_pc_waterfall(
        pc_scores, pc_reference_current
    )
    light_end_pc = build_light_end_pc_windows(
        times=times,
        pc_shifted=pc_shifted,
        intervals=intervals,
        pc_offsets=pc_offsets,
    )
    target_aligned_ava = build_target_aligned_ava_waterfall(
        times=times,
        ava_z=ava_z,
        intervals=intervals,
        ava_target_value=target_value,
        train_cutoff_frame=train_cutoff_frame,
        rl_start_frame=rl_start_frame,
        rl_end_frame=rl_end_frame,
        naive_start_frame=naive_start_frame,
        naive_end_frame=naive_end_frame,
    )

    build_html(
        html_out=html_out,
        times=times,
        pc_scores=pc_scores,
        pc_shifted=pc_shifted,
        pc_reference_current=pc_reference_current,
        pc_reference_shifted=pc_reference_shifted,
        pc_offsets=pc_offsets,
        pca_variance_percent=pca_variance_percent,
        full_data_pca_variance_percent=full_data_pca_variance_percent,
        ava_z=ava_z,
        ava_target_value=target_value,
        pc_diagnostics=pc_diagnostics,
        light=light,
        pop_mean=pop_mean,
        dist=dist,
        dist_ma=dist_ma,
        improvement_h=improvement_h,
        intervals=intervals,
        train_cutoff_frame=train_cutoff_frame,
        rl_start_frame=rl_start_frame,
        rl_end_frame=rl_end_frame,
        naive_start_frame=naive_start_frame,
        naive_end_frame=naive_end_frame,
        event_rows=event_rows,
        lag_data=lag_data,
        metrics=metrics,
        light_end_pc=light_end_pc,
        target_aligned_ava=target_aligned_ava,
    )

    payload = build_summary(
        input_html=input_html,
        h5_path=h5_path,
        html_out=html_out,
        json_out=json_out,
        times=times,
        ids=ids,
        pca=pca,
        target_metadata=target_metadata,
        training_frames=training_frames,
        train_cutoff_frame=train_cutoff_frame,
        rl_start_frame=rl_start_frame,
        rl_end_frame=rl_end_frame,
        naive_start_frame=naive_start_frame,
        naive_end_frame=naive_end_frame,
        boundary_metadata=boundary_metadata,
        event_rows=event_rows,
        lag_data=lag_data,
        metrics=metrics,
        analysis_metadata=analysis_metadata,
        ava_z=ava_z,
        ava_metadata=ava_metadata,
        pc_diagnostics=pc_diagnostics,
        dist=dist,
        improvement_h=improvement_h,
        light=light,
    )
    json_out.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - started
    print(f"[ava-analyze] HTML saved: {html_out}")
    print(f"[ava-analyze] JSON saved: {json_out}")
    print(f"[ava-analyze] {metric_line(metrics)}")
    print(f"[timing] done in {elapsed:.2f}s")
    return payload


def main() -> None:
    build_report()


if __name__ == "__main__":
    main()
