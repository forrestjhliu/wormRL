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
    from .config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
    from .sac_agent import DiscreteSACAgent
except ImportError:
    from config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
    from sac_agent import DiscreteSACAgent

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay offline-captured ZMQ messages and run ensemble SAC policy "
            "to produce light on/off action sequence."
        )
    )
    parser.add_argument(
        "--input-pkl",
        type=Path,
        default=Path("data\example_data\zmq_messages.pkl"),
        help="Path to replay message pickle file.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/runs_discrete_sac"),
        help="Directory containing config.json, PCA artifacts and checkpoints.",
    )
    parser.add_argument(
        "--train-h5-path",
        type=Path,
        default=Path("data/Raw_Data/20260311/data_loader_saved.h5"),
        help="Training h5 used to derive offline neuron-id order.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/replay_ensemble_actions.csv"),
        help="Output CSV for per-frame action sequence.",
    )
    parser.add_argument(
        "--output-summary-json",
        type=Path,
        default=Path("outputs/replay_ensemble_actions_summary.json"),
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
        help="Training signal source for offline neuron-id order. If omitted, read run_dir/config.json, fallback config default.",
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
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    value = device_arg.lower()
    if value == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if value.startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] CUDA unavailable, fallback to CPU (requested={device_arg})")
        return "cpu"
    return device_arg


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


def main() -> None:
    args = parse_args()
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


if __name__ == "__main__":
    main()
