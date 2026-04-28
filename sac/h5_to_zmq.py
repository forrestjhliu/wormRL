import argparse
import pickle
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np

try:
    from .config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
except ImportError:
    from config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES

try:
    import zmq
except Exception:
    zmq = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_SOURCES = SIGNAL_SOURCE_CHOICES + ("zero",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate virtual ZMQ frame messages from offline data_loader_saved.h5 "
            "for same-worm replay testing."
        )
    )
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path("data/Raw Data/20260311/data_loader_saved.h5"),
        help="Offline data_loader_saved.h5 path (same worm as training).",
    )
    parser.add_argument(
        "--output-pkl",
        type=Path,
        default=Path("outputs/virtual_zmq_messages_same_worm.pkl"),
        help="Output pickle stream file (one dict per pickle.dump).",
    )
    parser.add_argument(
        "--signal-field",
        type=str,
        default="all_raw_signals",
        help="Signal field in table, e.g. all_raw_signals / post_processed_signal.",
    )
    parser.add_argument(
        "--signal-source",
        "--signal_source",
        dest="signal_source",
        choices=SIGNAL_SOURCE_CHOICES,
        default=DEFAULT_SIGNAL_SOURCE,
        help="Canonical signal source for neuron ids/times and the default output channel.",
    )
    parser.add_argument(
        "--output-channel-sources",
        type=str,
        default=None,
        help=(
            "Exactly 3 comma-separated sources for output fluorescence channels. "
            f"Each source in {VALID_SOURCES}. If omitted, use <signal-source>,zero,zero."
        ),
    )
    parser.add_argument(
        "--fill-missing",
        choices=["nan", "zero", "ffill"],
        default="nan",
        help="How to handle missing neuron values after pivot.",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=0,
        help="If > 0, only output first N frames.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Publish generated messages to ZMQ PUB in addition to saving pkl.",
    )
    parser.add_argument("--bind-host", type=str, default="127.0.0.1", help="PUB bind host.")
    parser.add_argument("--bind-port", type=int, default=33091, help="PUB bind port.")
    parser.add_argument("--interval-ms", type=float, default=33.3, help="Publish interval in ms.")
    parser.add_argument("--loop", action="store_true", help="Loop publish forever.")
    return parser.parse_args()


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


def parse_output_sources(raw: str) -> Tuple[str, str, str]:
    parts = [p.strip().lower() for p in str(raw).split(",")]
    if len(parts) != 3:
        raise ValueError("--output-channel-sources must contain exactly 3 comma-separated items.")
    for part in parts:
        if part not in VALID_SOURCES:
            raise ValueError(f"Invalid source '{part}'. valid={VALID_SOURCES}")
    return (parts[0], parts[1], parts[2])


def extract_ids_and_times(h5f: h5py.File, signal_source: str) -> Tuple[np.ndarray, np.ndarray]:
    table_key = f"data_loader/dataframes/{signal_source}/ori_dataframe/table"
    if table_key not in h5f:
        raise KeyError(f"Missing table: {table_key}")
    table = h5f[table_key][:]

    ids_raw = np.asarray(table["id"], dtype=np.float64)
    times_raw = np.asarray(table["time"], dtype=np.float64)

    valid = (
        np.isfinite(ids_raw)
        & np.isclose(ids_raw, np.round(ids_raw))
        & (ids_raw >= 0)
        & np.isfinite(times_raw)
    )
    ids = np.round(ids_raw[valid]).astype(np.int64)
    times = times_raw[valid]

    unique_ids = np.unique(ids)
    unique_times = np.unique(times)
    if unique_ids.size <= 0 or unique_times.size <= 0:
        raise ValueError(f"Failed to extract non-empty ids/times from offline h5 source={signal_source}.")
    return unique_ids, unique_times


def load_channel_matrix(
    h5f: h5py.File,
    channel_name: str,
    signal_field: str,
    unique_ids: np.ndarray,
    unique_times: np.ndarray,
) -> np.ndarray:
    table_key = f"data_loader/dataframes/{channel_name}/ori_dataframe/table"
    if table_key not in h5f:
        raise KeyError(f"Missing table: {table_key}")
    table = h5f[table_key][:]
    if signal_field not in table.dtype.names:
        raise KeyError(f"Field '{signal_field}' not found in {table_key}")

    ids_raw = np.asarray(table["id"], dtype=np.float64)
    times_raw = np.asarray(table["time"], dtype=np.float64)
    signals = np.asarray(table[signal_field], dtype=np.float32)

    valid = (
        np.isfinite(ids_raw)
        & np.isclose(ids_raw, np.round(ids_raw))
        & (ids_raw >= 0)
        & np.isfinite(times_raw)
    )
    ids = np.round(ids_raw[valid]).astype(np.int64)
    times = times_raw[valid]
    vals = signals[valid]

    id_index = {int(neuron_id): idx for idx, neuron_id in enumerate(unique_ids.tolist())}
    time_index = {float(t): idx for idx, t in enumerate(unique_times.tolist())}

    matrix = np.full((unique_times.shape[0], unique_ids.shape[0]), np.nan, dtype=np.float32)
    skipped = 0
    for i in range(vals.shape[0]):
        nid = int(ids[i])
        t = float(times[i])
        if nid not in id_index or t not in time_index:
            skipped += 1
            continue
        matrix[time_index[t], id_index[nid]] = float(vals[i])
    if skipped > 0:
        print(f"[GEN][WARN] {channel_name}: skipped rows not in canonical ids/times = {skipped}")
    return matrix


def forward_fill_nan(x: np.ndarray) -> np.ndarray:
    # x: [T, N]
    y = x.copy()
    t, n = y.shape
    for j in range(n):
        last = np.nan
        for i in range(t):
            v = y[i, j]
            if np.isfinite(v):
                last = v
            else:
                if np.isfinite(last):
                    y[i, j] = last
    return y


def apply_fill_policy(x: np.ndarray, policy: str) -> np.ndarray:
    if policy == "nan":
        return x
    if policy == "zero":
        return np.nan_to_num(x, nan=0.0).astype(np.float32)
    # ffill
    ffilled = forward_fill_nan(x)
    return np.nan_to_num(ffilled, nan=0.0).astype(np.float32)


def build_messages(
    unique_ids: np.ndarray,
    unique_times: np.ndarray,
    output_channels: np.ndarray,
    limit_frames: int = 0,
) -> List[dict]:
    total_frames = int(unique_times.shape[0])
    if limit_frames > 0:
        total_frames = min(total_frames, int(limit_frames))

    messages: List[dict] = []
    for i in range(total_frames):
        frame_index = i + 1
        message = {
            "volume_name": f"volume_{frame_index:08d}",
            "frame_index": int(frame_index),
            "frame_time": float(unique_times[i]),
            "neuron_pred_ids": unique_ids.astype(np.int32),
            "fluorescence": output_channels[i].astype(np.float32),  # [N, 3]
        }
        messages.append(message)
    return messages


def save_pickle_stream(messages: Sequence[dict], output_pkl: Path) -> None:
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as writer:
        for message in messages:
            pickle.dump(message, writer, protocol=pickle.HIGHEST_PROTOCOL)


def publish_messages(messages: Sequence[dict], host: str, port: int, interval_ms: float, loop: bool) -> None:
    if zmq is None:
        raise RuntimeError("pyzmq is not installed, cannot use --publish.")

    context = zmq.Context.instance()
    socket = context.socket(zmq.PUB)
    socket.bind(f"tcp://{host}:{port}")
    print(f"[GEN][PUB] bind tcp://{host}:{port}, interval={interval_ms}ms, loop={loop}")
    try:
        while True:
            sent = 0
            for message in messages:
                socket.send_pyobj(message)
                sent += 1
                if interval_ms > 0:
                    time.sleep(interval_ms / 1000.0)
            print(f"[GEN][PUB] round done, sent={sent}")
            if not loop:
                break
    except KeyboardInterrupt:
        print("\n[GEN][PUB] interrupted by user.")
    finally:
        socket.close(linger=0)


def main() -> None:
    args = parse_args()
    h5_path = resolve_input_path(args.h5_path, "h5")
    output_pkl = resolve_output_path(args.output_pkl)
    output_sources = args.output_channel_sources or f"{args.signal_source},zero,zero"
    src0, src1, src2 = parse_output_sources(output_sources)

    print(f"[GEN] h5={h5_path}")
    print(f"[GEN] output_pkl={output_pkl}")
    print(f"[GEN] signal_source={args.signal_source}")
    print(f"[GEN] output_channel_sources=({src0}, {src1}, {src2})")
    print(f"[GEN] signal_field={args.signal_field}, fill_missing={args.fill_missing}")

    with h5py.File(h5_path, "r") as h5f:
        unique_ids, unique_times = extract_ids_and_times(h5f, signal_source=args.signal_source)
        needed_sources = sorted(set([s for s in (src0, src1, src2) if s != "zero"]))
        source_matrix: Dict[str, np.ndarray] = {}
        for source in needed_sources:
            source_matrix[source] = load_channel_matrix(
                h5f=h5f,
                channel_name=source,
                signal_field=args.signal_field,
                unique_ids=unique_ids,
                unique_times=unique_times,
            )

    for key in list(source_matrix.keys()):
        source_matrix[key] = apply_fill_policy(source_matrix[key], args.fill_missing)

    t = unique_times.shape[0]
    n = unique_ids.shape[0]
    out = np.zeros((t, n, 3), dtype=np.float32)
    for ch_idx, source in enumerate((src0, src1, src2)):
        if source == "zero":
            out[:, :, ch_idx] = 0.0
        else:
            out[:, :, ch_idx] = source_matrix[source]

    messages = build_messages(
        unique_ids=unique_ids,
        unique_times=unique_times,
        output_channels=out,
        limit_frames=int(args.limit_frames),
    )
    save_pickle_stream(messages, output_pkl)

    print(
        f"[GEN] generated messages={len(messages)}, neurons={n}, "
        f"time_range=[{float(unique_times[0]):.3f}, {float(unique_times[min(len(messages)-1, t-1)]):.3f}]"
    )
    print("[GEN] message schema: volume_name, frame_index, frame_time, neuron_pred_ids, fluorescence[N,3]")

    if args.publish:
        publish_messages(
            messages=messages,
            host=args.bind_host,
            port=int(args.bind_port),
            interval_ms=float(args.interval_ms),
            loop=bool(args.loop),
        )


if __name__ == "__main__":
    main()

