import argparse
import csv
import json
import pickle
import re
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

try:
    from . import h5_to_zmq
    from .config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES, TARGET_MODE_CHOICES, TrainConfig
    from .data_utils import project_states_with_pca
    from .sac_agent import DiscreteSACAgent
    from .train_sac import resolve_device, train_sac_from_arrays
    from utils.filter import batch_denoise_median_sg
except ImportError:
    import h5_to_zmq
    from config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES, TARGET_MODE_CHOICES, TrainConfig
    from data_utils import project_states_with_pca
    from sac_agent import DiscreteSACAgent
    from train_sac import resolve_device, train_sac_from_arrays
    from utils.filter import batch_denoise_median_sg

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    train_defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Generate/replay ZMQ messages, train SAC on an early time split, "
            "and produce light on/off decisions."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["train-zmq-split", "checkpoint-replay"],
        default="train-zmq-split",
        help=(
            "train-zmq-split: generate ZMQ messages from H5, train on the first split, "
            "predict on the rest. checkpoint-replay: old behavior, load checkpoints and replay input-pkl."
        ),
    )
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path(
            "data/Raw_Data/"
            "20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5"
        ),
        help="H5 used to generate virtual ZMQ messages for train-zmq-split mode.",
    )
    parser.add_argument(
        "--output-zmq-pkl",
        type=Path,
        default=Path("outputs/mainline_replay_w4_zmq_split/virtual_zmq_messages.pkl"),
        help="Where to save the generated ZMQ pickle stream in train-zmq-split mode.",
    )
    parser.add_argument(
        "--signal-field",
        type=str,
        default="all_raw_signals",
        help="Signal field in the data_loader table used by h5_to_zmq.",
    )
    parser.add_argument(
        "--output-channel-sources",
        type=str,
        default=None,
        help=(
            "Exactly 3 comma-separated sources for generated fluorescence channels. "
            "Order is [red, green, ratio]. Default: red,green,ratio."
        ),
    )
    parser.add_argument(
        "--h5-fill-missing",
        choices=["nan", "zero", "ffill"],
        default="nan",
        help="Missing-value policy used while generating ZMQ messages from H5.",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=0,
        help="If > 0, generate and use only the first N ZMQ messages.",
    )
    parser.add_argument(
        "--split-ratio",
        type=float,
        default=0.70,
        help="Fraction of early ZMQ messages used for training in train-zmq-split mode.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/mainline_replay_w4_zmq_split"),
        help="Output directory for train-zmq-split artifacts.",
    )
    parser.add_argument(
        "--input-pkl",
        type=Path,
        default=Path(r"outputs\virtual_zmq_messages_same_worm.pkl"),
        help="Path to replay message pickle file.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/runs_discrete_sac"),
        help="Directory containing config.json, PCA artifacts and checkpoints in checkpoint-replay mode.",
    )
    parser.add_argument(
        "--train-h5-path",
        type=Path,
        default=Path(r"data\Raw_Data\20260316_immobile_OptoAct_AWCON\w4\data_loader_saved.h5"),
        help="Training h5 used to derive offline neuron-id order.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/mainline_replay_w4_zmq_split/test_light_predictions.csv"),
        help="Output CSV for per-frame action sequence or train/test predictions.",
    )
    parser.add_argument(
        "--output-summary-json",
        type=Path,
        default=Path("outputs/mainline_replay_w4_zmq_split/summary.json"),
        help="Output summary JSON.",
    )
    parser.add_argument(
        "--channel-index",
        type=int,
        default=0,
        help="Fluorescence channel index used for control (default=0, expected selected signal source).",
    )
    parser.add_argument(
        "--signal-source",
        "--signal_source",
        dest="signal_source",
        choices=SIGNAL_SOURCE_CHOICES,
        default=None,
        help=(
            "Signal source for ZMQ generation/training. In checkpoint-replay mode, "
            "if omitted, read run_dir/config.json, fallback config default."
        ),
    )
    parser.add_argument(
        "--action-threshold",
        type=float,
        default=0.5,
        help="Action threshold on ensemble mean p(action=1).",
    )
    parser.add_argument(
        "--num-agents",
        type=int,
        default=None,
        help="How many agents to load. If omitted, use run_dir/config.json ensemble_n.",
    )
    parser.add_argument(
        "--fill-policy",
        choices=["carry", "mean", "zero"],
        default="carry",
        help=(
            "How to fill missing offline neurons in each online frame. "
            "'carry': last value, then PCA mean; 'mean': PCA mean; 'zero': 0."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for inference: auto/cpu/cuda:0",
    )
    parser.add_argument("--seed", type=int, default=train_defaults.seed, help="Random seed for train-zmq-split mode.")
    parser.add_argument("--pca-dim", type=int, default=train_defaults.pca_dim, help="PCA dimension for ZMQ states.")
    parser.add_argument(
        "--stack-frames",
        type=int,
        default=train_defaults.stack_frames,
        help="Number of PCA frames stacked into each SAC state.",
    )
    parser.add_argument("--updates", type=int, default=train_defaults.updates, help="SAC update steps.")
    parser.add_argument("--batch-size", type=int, default=train_defaults.batch_size, help="SAC batch size.")
    parser.add_argument("--warmup-samples", type=int, default=train_defaults.warmup_samples)
    parser.add_argument("--replay-size", type=int, default=train_defaults.replay_size)
    parser.add_argument("--ensemble-n", type=int, default=train_defaults.ensemble_n, help="Number of SAC agents.")
    parser.add_argument("--eval-every", type=int, default=train_defaults.eval_every, help="Training progress print interval.")
    parser.add_argument("--hidden", type=int, default=train_defaults.hidden, help="Hidden size for SAC networks.")
    parser.add_argument("--gamma", type=float, default=train_defaults.gamma)
    parser.add_argument("--tau", type=float, default=train_defaults.tau)
    parser.add_argument("--lr-actor", type=float, default=train_defaults.lr_actor)
    parser.add_argument("--lr-critic", type=float, default=train_defaults.lr_critic)
    parser.add_argument("--lr-alpha", type=float, default=train_defaults.lr_alpha)
    parser.add_argument("--target-entropy", type=float, default=train_defaults.target_entropy)
    parser.add_argument(
        "--reward-on-action-only",
        action=argparse.BooleanOptionalAction,
        default=train_defaults.reward_on_action_only,
        help="If true, replay reward is nonzero only on recorded light-on frames.",
    )
    parser.add_argument("--reward-clip", type=float, default=train_defaults.reward_clip)
    parser.add_argument(
        "--target-mode",
        choices=TARGET_MODE_CHOICES,
        default=train_defaults.target_mode,
        help="How to choose the SAC target state from the training split.",
    )
    parser.add_argument("--target-index", type=int, default=train_defaults.target_index)
    parser.add_argument("--target-file", type=str, default=train_defaults.target_file)
    parser.add_argument(
        "--denoise-enabled",
        "--denoise_enabled",
        dest="denoise_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply OnlineMedianSGDenoiser per neuron before PCA.",
    )
    parser.add_argument(
        "--denoise-median-kernel",
        type=int,
        default=7,
        dest="denoise_median_kernel",
        help="Median filter kernel size for denoising.",
    )
    parser.add_argument(
        "--denoise-savgol-window",
        type=int,
        default=11,
        dest="denoise_savgol_window",
        help="Savitzky-Golay window length for denoising.",
    )
    parser.add_argument(
        "--denoise-savgol-polyorder",
        type=int,
        default=3,
        dest="denoise_savgol_polyorder",
        help="Savitzky-Golay polynomial order for denoising.",
    )
    return parser.parse_args()


def load_pickled_messages(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"input pickle not found: {path}")

    messages: List[dict] = []
    with path.open("rb") as reader:
        while True:
            try:
                obj = pickle.load(reader)
            except EOFError:
                break
            if isinstance(obj, dict):
                messages.append(obj)
    if not messages:
        raise RuntimeError(f"no valid dict messages in pickle: {path}")
    return messages


def resolve_input_path(path: Path, label: str) -> Path:
    raw = Path(path)
    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(raw)
        candidates.append(PROJECT_ROOT / raw)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"{label} not found: {path}. tried: {tried}")


def resolve_output_path(path: Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return (PROJECT_ROOT / raw).resolve()


def load_offline_neuron_ids(train_h5_path: Path, signal_source: str = DEFAULT_SIGNAL_SOURCE) -> np.ndarray:
    """
    Rebuild the exact offline feature id order:
    sorted(unique(valid ids)) from the selected data_loader signal table.
    """
    if not train_h5_path.exists():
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


def extract_frame_index(message: dict, fallback: int) -> int:
    for key in ("frame_index", "frame_idx", "volume_index", "volume_number"):
        value = message.get(key, None)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)) and np.isfinite(float(value)):
            return int(value)

    volume_name = message.get("volume_name", "")
    if isinstance(volume_name, str):
        match = re.search(r"(\d+)$", volume_name)
        if match is not None:
            try:
                return int(match.group(1))
            except ValueError:
                pass
    return int(fallback)


class OnlineFeatureProjector:
    """
    Convert online ZMQ frame (id-indexed sparse vector) into the same feature
    order used during offline training, then project to PCA and stack states.

    Important:
    - Online `neuron_pred_ids` order does not need to match offline order.
    - We align by neuron ID, not by array index.
    """

    def __init__(
        self,
        offline_neuron_ids: np.ndarray,
        pca_components: np.ndarray,
        pca_mean: np.ndarray,
        stack_frames: int,
        channel_index: int = 0,
        fill_policy: str = "carry",
        denoise_enabled: bool = True,
        denoise_median_kernel: int = 7,
        denoise_savgol_window: int = 11,
        denoise_savgol_polyorder: int = 3,
    ) -> None:
        self.offline_neuron_ids = np.asarray(offline_neuron_ids, dtype=np.int64).reshape(-1)
        self.id_to_col = {int(neuron_id): idx for idx, neuron_id in enumerate(self.offline_neuron_ids.tolist())}

        self.pca_components = np.asarray(pca_components, dtype=np.float32)
        self.pca_mean = np.asarray(pca_mean, dtype=np.float32).reshape(-1)
        self.stack_frames = int(stack_frames)
        self.channel_index = int(channel_index)
        self.fill_policy = str(fill_policy)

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

        self.last_feature = self.pca_mean.copy()
        self.z_history: Deque[np.ndarray] = deque(maxlen=self.stack_frames)

        # 在线降噪：滚动缓冲区 + 批量 numpy/scipy 滤波（避免逐个创建对象）
        self.denoise_enabled = bool(denoise_enabled)
        if self.denoise_enabled:
            self._denoise_k = int(denoise_median_kernel)
            self._denoise_sg = int(denoise_savgol_window)
            self._denoise_poly = int(denoise_savgol_polyorder)
            # 只保留最近帧，避免缓冲区无限增长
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
            # carry
            carry_values = self.last_feature
            replace = carry_values.copy()
            replace[~np.isfinite(replace)] = self.pca_mean[~np.isfinite(replace)]
            filled[missing] = replace[missing]
        return filled

    def _batch_denoise(self, feature: np.ndarray) -> np.ndarray:
        """滚动缓冲区 + 共享 batch_denoise_median_sg 批处理降噪。"""
        self._denoise_buffer.append(feature.copy())
        if len(self._denoise_buffer) > self._denoise_max_len * 2:
            self._denoise_buffer = self._denoise_buffer[-self._denoise_max_len:]

        n = len(self._denoise_buffer)
        if n < 3:
            return feature

        raw = np.stack(self._denoise_buffer, axis=0)  # [T, F]
        denoised = batch_denoise_median_sg(
            raw,
            median_kernel=self._denoise_k,
            savgol_window=self._denoise_sg,
            savgol_polyorder=self._denoise_poly,
        )
        return denoised[-1].astype(np.float32)

    def frame_to_state(self, message: dict) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        fluorescence = np.asarray(message.get("fluorescence"))
        online_ids = np.asarray(message.get("neuron_pred_ids")).reshape(-1)
        if fluorescence.ndim < 2:
            raise ValueError(f"unexpected fluorescence shape: {fluorescence.shape}")
        if self.channel_index < 0 or self.channel_index >= fluorescence.shape[1]:
            raise ValueError(
                f"channel_index out of range: {self.channel_index}, "
                f"available=[0,{fluorescence.shape[1]-1}]"
            )
        if fluorescence.shape[0] != online_ids.shape[0]:
            raise ValueError(
                "fluorescence row count and neuron id count mismatch: "
                f"{fluorescence.shape[0]} vs {online_ids.shape[0]}"
            )

        feature = np.full((self.feature_dim,), np.nan, dtype=np.float32)
        matched = 0
        for row_idx in range(online_ids.shape[0]):
            neuron_id = int(online_ids[row_idx])
            col_idx = self.id_to_col.get(neuron_id, None)
            if col_idx is None:
                continue
            value = float(fluorescence[row_idx, self.channel_index])
            if np.isfinite(value):
                feature[col_idx] = value
                matched += 1

        feature = self._fill_missing(feature)
        self.last_feature = feature

        # 批量降噪：收集历史帧，统一做 numpy/scipy 滤波
        if self.denoise_enabled:
            feature = self._batch_denoise(feature)

        z = np.matmul(feature - self.pca_mean, self.pca_components.T).astype(np.float32)
        self.z_history.append(z)

        ready = len(self.z_history) >= self.stack_frames
        state = None
        if ready:
            state = np.concatenate(list(self.z_history), axis=0).astype(np.float32)

        stats = {
            "matched_offline_neurons": float(matched),
            "offline_neuron_count": float(self.feature_dim),
            "online_neuron_count": float(online_ids.shape[0]),
            "coverage_ratio": float(matched / max(1, self.feature_dim)),
            "state_ready": float(1 if ready else 0),
        }
        return state, stats


def load_ensemble_agents(
    run_dir: Path,
    num_agents: Optional[int],
    device: str,
) -> Tuple[List[DiscreteSACAgent], Dict[str, Any]]:
    config_path = run_dir / "config.json"
    pca_components_path = run_dir / "pca_components.npy"
    pca_mean_path = run_dir / "pca_mean.npy"
    if not config_path.exists():
        raise FileNotFoundError(f"missing config: {config_path}")
    if not pca_components_path.exists() or not pca_mean_path.exists():
        raise FileNotFoundError("missing pca artifacts in run_dir")

    with config_path.open("r", encoding="utf-8") as reader:
        cfg = json.load(reader)

    pca_dim = int(cfg["pca_dim"])
    stack_frames = int(cfg["stack_frames"])
    hidden = int(cfg["hidden"])
    target_entropy = float(cfg["target_entropy"])
    state_dim = int(pca_dim * stack_frames)

    resolved_num_agents = int(cfg.get("ensemble_n", 20)) if num_agents is None else int(num_agents)
    if resolved_num_agents <= 0:
        raise ValueError(f"num_agents must be > 0, got {resolved_num_agents}")

    agents: List[DiscreteSACAgent] = []
    loaded_ckpts: List[str] = []
    for idx in range(resolved_num_agents):
        ckpt_path = run_dir / "checkpoints" / f"agent_{idx:02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing checkpoint: {ckpt_path}")

        agent = DiscreteSACAgent(
            state_dim=state_dim,
            act_dim=2,
            hidden=hidden,
            target_entropy=target_entropy,
            device=device,
        )
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.q1.load_state_dict(ckpt["q1"])
        agent.q2.load_state_dict(ckpt["q2"])
        agent.q1_t.load_state_dict(ckpt["q1_t"])
        agent.q2_t.load_state_dict(ckpt["q2_t"])

        log_alpha = ckpt.get("log_alpha", 0.0)
        log_alpha_value = float(np.asarray(log_alpha).reshape(-1)[0])
        agent.log_alpha = torch.tensor(log_alpha_value, device=agent.device, requires_grad=True)

        agent.actor.eval()
        agent.q1.eval()
        agent.q2.eval()
        agent.q1_t.eval()
        agent.q2_t.eval()
        agents.append(agent)
        loaded_ckpts.append(str(ckpt_path))

    meta = {
        "pca_dim": pca_dim,
        "stack_frames": stack_frames,
        "state_dim": state_dim,
        "hidden": hidden,
        "target_entropy": target_entropy,
        "num_agents": resolved_num_agents,
        "signal_source": str(cfg.get("signal_source", DEFAULT_SIGNAL_SOURCE)),
        "loaded_checkpoints": loaded_ckpts,
    }
    return agents, meta


def ensemble_action(agents: Sequence[DiscreteSACAgent], state: np.ndarray, threshold: float) -> Tuple[int, float]:
    if state.ndim != 1:
        raise ValueError(f"state must be 1D, got shape={state.shape}")
    prob_list: List[float] = []
    for agent in agents:
        prob = float(agent.act_prob(state[None, :])[0, 1])
        prob_list.append(prob)
    p_action1 = float(np.mean(prob_list))
    action = int(1 if p_action1 >= threshold else 0)
    return action, p_action1


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def generate_messages_from_h5(
    h5_path: Path,
    signal_source: str,
    signal_field: str,
    output_channel_sources: Optional[str],
    fill_missing: str,
    limit_frames: int,
) -> Tuple[List[dict], Dict[str, Any]]:
    """Generate virtual ZMQ messages through sac.h5_to_zmq, keeping them in memory."""
    output_sources = output_channel_sources or "red,green,ratio"
    src0, src1, src2 = h5_to_zmq.parse_output_sources(output_sources)

    with h5py.File(h5_path, "r") as h5f:
        unique_ids, unique_times = h5_to_zmq.extract_ids_and_times(h5f, signal_source=signal_source)
        source_matrix: Dict[str, np.ndarray] = {}
        for source in (src0, src1, src2):
            source_matrix[source] = h5_to_zmq.load_channel_matrix(
                h5f=h5f,
                channel_name=source,
                signal_field=signal_field,
                unique_ids=unique_ids,
                unique_times=unique_times,
            )

    for source in list(source_matrix.keys()):
        source_matrix[source] = h5_to_zmq.apply_fill_policy(source_matrix[source], fill_missing)

    t = int(unique_times.shape[0])
    n = int(unique_ids.shape[0])
    output_channels = np.zeros((t, n, 3), dtype=np.float32)
    for channel_idx, source in enumerate((src0, src1, src2)):
        output_channels[:, :, channel_idx] = source_matrix[source]

    messages = h5_to_zmq.build_messages(
        unique_ids=unique_ids,
        unique_times=unique_times,
        output_channels=output_channels,
        limit_frames=int(limit_frames),
    )
    meta = {
        "signal_source": signal_source,
        "signal_field": signal_field,
        "output_channel_sources": [src0, src1, src2],
        "fill_missing": fill_missing,
        "source_timepoints": int(t),
        "generated_messages": int(len(messages)),
        "neurons": int(n),
    }
    return messages, meta


def load_light_labels_for_frame_times(h5_path: Path, frame_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Expand data_loader light intervals onto generated message frame_time values."""
    interval_key = "data_loader/highlight_data/light_on_interval_in_volume"
    with h5py.File(h5_path, "r") as h5f:
        if interval_key not in h5f:
            raise KeyError(f"missing light interval key: {interval_key}")
        intervals = np.asarray(h5f[interval_key][:], dtype=np.float32)

    times = np.asarray(frame_times, dtype=np.float32).reshape(-1)
    labels = np.zeros(times.shape[0], dtype=np.float32)
    for start, end in intervals:
        mask = (times >= float(start)) & (times <= float(end))
        labels[mask] = 1.0
    return labels, intervals


def messages_to_feature_matrix(
    messages: Sequence[dict],
    channel_index: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ZMQ message fluorescence into a time-major feature matrix by neuron id."""
    if not messages:
        raise ValueError("messages must be non-empty")

    id_chunks: List[np.ndarray] = []
    for message in messages:
        ids_raw = np.asarray(message.get("neuron_pred_ids", []), dtype=np.float64).reshape(-1)
        valid = np.isfinite(ids_raw) & np.isclose(ids_raw, np.round(ids_raw)) & (ids_raw >= 0)
        if np.any(valid):
            id_chunks.append(np.round(ids_raw[valid]).astype(np.int64))
    if not id_chunks:
        raise ValueError("No valid neuron_pred_ids found in ZMQ messages.")

    neuron_ids = np.unique(np.concatenate(id_chunks))
    id_to_col = {int(neuron_id): idx for idx, neuron_id in enumerate(neuron_ids.tolist())}
    features = np.full((len(messages), neuron_ids.shape[0]), np.nan, dtype=np.float32)
    coverage = np.zeros(len(messages), dtype=np.float32)

    for i, message in enumerate(messages):
        fluorescence = np.asarray(message.get("fluorescence"), dtype=np.float32)
        online_ids_raw = np.asarray(message.get("neuron_pred_ids", []), dtype=np.float64).reshape(-1)
        if fluorescence.ndim == 1:
            if int(channel_index) != 0:
                raise ValueError(f"channel_index={channel_index} but message fluorescence is 1D")
            values = fluorescence.reshape(-1)
        elif fluorescence.ndim >= 2:
            if int(channel_index) < 0 or int(channel_index) >= fluorescence.shape[1]:
                raise ValueError(
                    f"channel_index out of range: {channel_index}, available=[0,{fluorescence.shape[1] - 1}]"
                )
            values = fluorescence[:, int(channel_index)].reshape(-1)
        else:
            raise ValueError(f"unexpected fluorescence shape: {fluorescence.shape}")

        count = min(values.shape[0], online_ids_raw.shape[0])
        matched = 0
        for row_idx in range(count):
            neuron_id_raw = online_ids_raw[row_idx]
            if not (np.isfinite(neuron_id_raw) and np.isclose(neuron_id_raw, round(neuron_id_raw))):
                continue
            neuron_id = int(round(float(neuron_id_raw)))
            col_idx = id_to_col.get(neuron_id)
            if col_idx is None:
                continue
            value = float(values[row_idx])
            if np.isfinite(value):
                features[i, col_idx] = value
                matched += 1
        coverage[i] = float(matched / max(1, neuron_ids.shape[0]))

    return features, neuron_ids.astype(np.int64), coverage


def compute_binary_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, Any]:
    pred_bool = np.asarray(pred).reshape(-1).astype(np.int8) > 0
    truth_bool = np.asarray(truth).reshape(-1).astype(np.int8) > 0
    if pred_bool.shape[0] != truth_bool.shape[0]:
        raise ValueError(f"pred/truth length mismatch: {pred_bool.shape[0]} vs {truth_bool.shape[0]}")

    tp = int(np.logical_and(pred_bool, truth_bool).sum())
    tn = int(np.logical_and(~pred_bool, ~truth_bool).sum())
    fp = int(np.logical_and(pred_bool, ~truth_bool).sum())
    fn = int(np.logical_and(~pred_bool, truth_bool).sum())

    def div_or_none(num: int, den: int) -> Optional[float]:
        return float(num / den) if den else None

    precision = div_or_none(tp, tp + fp)
    recall = div_or_none(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = float(2 * precision * recall / (precision + recall))

    return {
        "count": int(pred_bool.shape[0]),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": div_or_none(tp + tn, pred_bool.shape[0]),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def build_test_prediction_rows(
    ensemble: Any,
    states: np.ndarray,
    messages: Sequence[dict],
    light: np.ndarray,
    split_idx: int,
    threshold: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    test_indices = np.arange(int(split_idx), len(messages), dtype=np.int64)
    ready_mask = np.isfinite(states[test_indices]).all(axis=1)
    ready_indices = test_indices[ready_mask]

    p_action1 = np.zeros(test_indices.shape[0], dtype=np.float32)
    pred_action = np.zeros(test_indices.shape[0], dtype=np.int64)
    if ready_indices.shape[0] > 0:
        probs = ensemble.act_prob(states[ready_indices].astype(np.float32))
        ready_p = probs[:, 1].astype(np.float32)
        p_action1[ready_mask] = ready_p
        pred_action[ready_mask] = (ready_p >= float(threshold)).astype(np.int64)

    for local_idx, seq_idx in enumerate(test_indices.tolist()):
        message = messages[seq_idx]
        recorded = int(1 if float(light[seq_idx]) > 0.5 else 0)
        predicted = int(pred_action[local_idx])
        rows.append(
            {
                "seq_idx": int(seq_idx),
                "volume_name": str(message.get("volume_name", "<unknown>")),
                "frame_index": int(extract_frame_index(message, fallback=seq_idx)),
                "frame_time": float(message.get("frame_time", np.nan)),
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


def run_train_zmq_split(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    signal_source = str(args.signal_source or DEFAULT_SIGNAL_SOURCE)
    if signal_source not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")
    if not (0.0 < float(args.split_ratio) < 1.0):
        raise ValueError(f"split_ratio must be between 0 and 1, got {args.split_ratio}")

    h5_path = resolve_input_path(args.h5_path, "h5")
    output_zmq_pkl = resolve_output_path(args.output_zmq_pkl)
    out_dir = resolve_output_path(args.out_dir)
    output_csv = resolve_output_path(args.output_csv)
    output_summary_json = resolve_output_path(args.output_summary_json)

    print(f"[ZMQ] h5={h5_path}")
    messages, generation_meta = generate_messages_from_h5(
        h5_path=h5_path,
        signal_source=signal_source,
        signal_field=str(args.signal_field),
        output_channel_sources=args.output_channel_sources,
        fill_missing=str(args.h5_fill_missing),
        limit_frames=int(args.limit_frames),
    )
    if len(messages) < 10:
        raise ValueError(f"Too few generated ZMQ messages: {len(messages)}")

    ensure_parent(output_zmq_pkl)
    h5_to_zmq.save_pickle_stream(messages, output_zmq_pkl)
    print(f"[ZMQ] generated={len(messages)}, saved={output_zmq_pkl}")

    frame_times = np.asarray([float(message.get("frame_time", np.nan)) for message in messages], dtype=np.float32)
    light, light_intervals = load_light_labels_for_frame_times(h5_path, frame_times)
    features, neuron_ids, coverage = messages_to_feature_matrix(messages, channel_index=int(args.channel_index))

    # ---- 对全特征矩阵（训练+测试）做统一的 Median+SG 降噪 ----
    if args.denoise_enabled:
        print(f"[denoise] applying batch_denoise_median_sg on full features ({features.shape}) "
              f"median_kernel={args.denoise_median_kernel}, "
              f"savgol_window={args.denoise_savgol_window}")
        features = batch_denoise_median_sg(
            features,
            median_kernel=args.denoise_median_kernel,
            savgol_window=args.denoise_savgol_window,
            savgol_polyorder=args.denoise_savgol_polyorder,
        )
        print(f"[denoise] done")

    total_frames = len(messages)
    split_idx = int(np.floor(total_frames * float(args.split_ratio)))
    min_train_end = int(args.stack_frames) + 5
    if split_idx < min_train_end or split_idx >= total_frames:
        raise ValueError(
            f"Invalid train split: split_idx={split_idx}, total_frames={total_frames}, "
            f"minimum_train_end={min_train_end}"
        )

    train_cfg = TrainConfig(
        h5_path=str(h5_path),
        signal_source=signal_source,
        out_dir=str(out_dir),
        device=device,
        seed=int(args.seed),
        pca_dim=int(args.pca_dim),
        stack_frames=int(args.stack_frames),
        gamma=float(args.gamma),
        tau=float(args.tau),
        batch_size=int(args.batch_size),
        updates=int(args.updates),
        warmup_samples=int(args.warmup_samples),
        replay_size=int(args.replay_size),
        lr_actor=float(args.lr_actor),
        lr_critic=float(args.lr_critic),
        lr_alpha=float(args.lr_alpha),
        hidden=int(args.hidden),
        target_entropy=float(args.target_entropy),
        reward_on_action_only=bool(args.reward_on_action_only),
        reward_clip=float(args.reward_clip),
        ensemble_n=int(args.ensemble_n),
        eval_every=int(args.eval_every),
        target_mode=str(args.target_mode),
        target_index=args.target_index,
        target_file=args.target_file,
        denoise_enabled=False,
    )
    train_result = train_sac_from_arrays(features[:split_idx], light[:split_idx], train_cfg)
    ensemble = train_result["ensemble"]
    pca = train_result["pca"]
    states = project_states_with_pca(features, pca, stack_frames=int(args.stack_frames))
    pca_meta = {
        "pca_dim": int(getattr(pca, "n_components_", args.pca_dim)),
        "stack_frames": int(args.stack_frames),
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
        messages=messages,
        light=light,
        split_idx=split_idx,
        threshold=float(args.action_threshold),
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
        "mode": "train-zmq-split",
        "h5_path": str(h5_path),
        "output_zmq_pkl": str(output_zmq_pkl),
        "out_dir": str(out_dir),
        "output_csv": str(output_csv),
        "total_frames": int(total_frames),
        "train_frames": int(split_idx),
        "test_frames": int(total_frames - split_idx),
        "split_ratio": float(args.split_ratio),
        "split_frame_time": float(frame_times[split_idx]) if split_idx < frame_times.shape[0] else None,
        "signal_source": signal_source,
        "channel_index": int(args.channel_index),
        "light_interval_count": int(light_intervals.shape[0]),
        "train_recorded_light_on_ratio": float((light[:split_idx] > 0.5).mean()) if split_idx > 0 else 0.0,
        "test_recorded_light_on_ratio": float((light[split_idx:] > 0.5).mean()) if split_idx < len(light) else 0.0,
        "mean_message_coverage": float(np.mean(coverage)) if coverage.size else 0.0,
        "median_message_coverage": float(np.median(coverage)) if coverage.size else 0.0,
        "generation": generation_meta,
        "pca": pca_meta,
        "replay": train_result["dataset_stats"],
        "pseudo_reference": train_result["pseudo_reference"],
        "train": train_result["ensemble_summary"],
        "agent_summaries": train_result["agent_summaries"],
        "prediction": prediction_stats,
        "action_threshold": float(args.action_threshold),
        "device": device,
        "note": (
            "ZMQ messages are generated via sac.h5_to_zmq. Training is delegated to "
            "sac.train_sac.train_sac_from_arrays on the first split_ratio messages; "
            "the final segment is used for light on/off decisions."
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
    print(f"[DONE] predictions={output_csv}")
    print(f"[DONE] summary={output_summary_json}")


def run_checkpoint_replay(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    input_pkl = resolve_input_path(args.input_pkl, "input pickle")
    run_dir = resolve_input_path(args.run_dir, "run dir")
    train_h5_path = resolve_input_path(args.train_h5_path, "train h5")
    output_csv = resolve_output_path(args.output_csv)
    output_summary_json = resolve_output_path(args.output_summary_json)

    agents, agent_meta = load_ensemble_agents(run_dir, args.num_agents, device)
    signal_source = str(args.signal_source or agent_meta.get("signal_source", DEFAULT_SIGNAL_SOURCE))
    if signal_source not in SIGNAL_SOURCE_CHOICES:
        raise ValueError(f"signal_source must be one of {SIGNAL_SOURCE_CHOICES}, got {signal_source!r}")

    messages = load_pickled_messages(input_pkl)
    offline_ids = load_offline_neuron_ids(train_h5_path, signal_source=signal_source)
    pca_components = np.load(run_dir / "pca_components.npy").astype(np.float32)
    pca_mean = np.load(run_dir / "pca_mean.npy").astype(np.float32).reshape(-1)

    projector = OnlineFeatureProjector(
        offline_neuron_ids=offline_ids,
        pca_components=pca_components,
        pca_mean=pca_mean,
        stack_frames=int(agent_meta["stack_frames"]),
        channel_index=args.channel_index,
        fill_policy=args.fill_policy,
        denoise_enabled=args.denoise_enabled,
        denoise_median_kernel=args.denoise_median_kernel,
        denoise_savgol_window=args.denoise_savgol_window,
        denoise_savgol_polyorder=args.denoise_savgol_polyorder,
    )

    rows: List[Dict[str, Any]] = []
    action_sum = 0
    ready_count = 0
    coverage_values: List[float] = []

    for i, message in enumerate(messages):
        volume_name = str(message.get("volume_name", "<unknown>"))
        frame_index = extract_frame_index(message, fallback=i)

        state: Optional[np.ndarray]
        map_stats: Dict[str, float]
        state, map_stats = projector.frame_to_state(message)

        if state is None:
            action = 0
            p_action1 = 0.0
            state_ready = False
        else:
            action, p_action1 = ensemble_action(agents, state, threshold=float(args.action_threshold))
            state_ready = True
            ready_count += 1

        action_sum += action
        coverage_values.append(float(map_stats["coverage_ratio"]))

        rows.append(
            {
                "seq_idx": int(i),
                "volume_name": volume_name,
                "frame_index": int(frame_index),
                "state_ready": int(1 if state_ready else 0),
                "action": int(action),
                "p_action1": float(p_action1),
                "matched_offline_neurons": int(map_stats["matched_offline_neurons"]),
                "offline_neuron_count": int(map_stats["offline_neuron_count"]),
                "online_neuron_count": int(map_stats["online_neuron_count"]),
                "coverage_ratio": float(map_stats["coverage_ratio"]),
            }
        )

    ensure_parent(output_csv)
    with output_csv.open("w", encoding="utf-8", newline="") as writer:
        fieldnames = [
            "seq_idx",
            "volume_name",
            "frame_index",
            "state_ready",
            "action",
            "p_action1",
            "matched_offline_neurons",
            "offline_neuron_count",
            "online_neuron_count",
            "coverage_ratio",
        ]
        csv_writer = csv.DictWriter(writer, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    ensure_parent(output_summary_json)
    summary = {
        "input_pkl": str(input_pkl),
        "run_dir": str(run_dir),
        "train_h5_path": str(train_h5_path),
        "output_csv": str(output_csv),
        "num_frames": int(len(rows)),
        "num_state_ready": int(ready_count),
        "num_action1": int(action_sum),
        "action1_ratio_over_all_frames": float(action_sum / max(1, len(rows))),
        "action1_ratio_over_ready_frames": float(action_sum / max(1, ready_count)),
        "mean_coverage_ratio": float(np.mean(coverage_values) if coverage_values else 0.0),
        "median_coverage_ratio": float(np.median(coverage_values) if coverage_values else 0.0),
        "device": device,
        "signal_source": signal_source,
        "channel_index": int(args.channel_index),
        "action_threshold": float(args.action_threshold),
        "fill_policy": str(args.fill_policy),
        "agent_meta": agent_meta,
        "neuron_id_alignment_note": (
            "Online messages are aligned to offline feature order by neuron ID mapping, "
            "not by row index. Missing offline ids are filled per fill_policy."
        ),
    }
    with output_summary_json.open("w", encoding="utf-8") as writer:
        json.dump(summary, writer, ensure_ascii=False, indent=2)

    print(f"[DONE] frames={len(rows)}, ready={ready_count}, action1={action_sum}")
    print(f"[DONE] csv={output_csv}")
    print(f"[DONE] summary={output_summary_json}")


def main() -> None:
    args = parse_args()
    if args.mode == "checkpoint-replay":
        run_checkpoint_replay(args)
    else:
        run_train_zmq_split(args)


if __name__ == "__main__":
    main()
