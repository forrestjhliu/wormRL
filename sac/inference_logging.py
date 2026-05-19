"""JSONL inference logging helpers for ZMQ closed-loop runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


FRAME_TIME_KEYS = ("frame_time", "time_point", "time", "timestamp", "send_timestamp")


def optional_finite_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def optional_int(value: Any) -> Optional[int]:
    try:
        out = int(value)
    except (TypeError, ValueError):
        return None
    return out


def extract_frame_time_info(
    message: Dict[str, Any],
    fallback_frame_index: Optional[int] = None,
) -> Dict[str, Any]:
    """Return frame time plus its source using the CBMI subscriber convention."""
    for key in FRAME_TIME_KEYS:
        value = optional_finite_float(message.get(key))
        if value is None:
            continue
        if key in ("timestamp", "send_timestamp") and value > 1e12:
            value = value / 1000.0
        return {
            "frame_time": value,
            "frame_time_source": key,
            "frame_time_fallback": False,
        }

    fallback = optional_finite_float(fallback_frame_index)
    return {
        "frame_time": fallback,
        "frame_time_source": "frame_index" if fallback is not None else None,
        "frame_time_fallback": fallback is not None,
    }


def build_inference_log_metadata(
    *,
    controller: str,
    mode: str,
    frame_records: Iterable[Dict[str, Any]],
    t_start_utc: Optional[float] = None,
    t_end_utc: Optional[float] = None,
    elapsed_sec: Optional[float] = None,
    interrupted: Optional[bool] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    records = list(frame_records)
    first = records[0] if records else {}
    last = records[-1] if records else {}

    first_frame_time = optional_finite_float(first.get("frame_time"))
    last_frame_time = optional_finite_float(last.get("frame_time"))
    valid_times = [
        optional_finite_float(record.get("frame_time"))
        for record in records
    ]
    valid_times = [value for value in valid_times if value is not None]
    frame_time_source_counts: Dict[str, int] = {}
    frame_time_fallback_count = 0
    for record in records:
        source = record.get("frame_time_source")
        if source is not None:
            key = str(source)
            frame_time_source_counts[key] = frame_time_source_counts.get(key, 0) + 1
        if bool(record.get("frame_time_fallback", False)):
            frame_time_fallback_count += 1
    first_valid_frame_time = valid_times[0] if valid_times else None
    last_valid_frame_time = valid_times[-1] if valid_times else None

    start_time = first_frame_time if first_frame_time is not None else first_valid_frame_time
    end_time = last_frame_time if last_frame_time is not None else last_valid_frame_time
    window_prefix = "naive_baseline" if str(controller).lower() == "naive" else "rl_inference"

    metadata: Dict[str, Any] = {
        "record_type": "inference_metadata",
        "schema_version": 1,
        "controller": str(controller),
        "mode": str(mode),
        "t_start_utc": optional_finite_float(t_start_utc),
        "t_end_utc": optional_finite_float(t_end_utc),
        "elapsed_sec": optional_finite_float(elapsed_sec),
        "interrupted": None if interrupted is None else bool(interrupted),
        "frames": int(len(records)),
        "first_frame": optional_int(first.get("frame")),
        "last_frame": optional_int(last.get("frame")),
        "first_source_frame_index": optional_int(first.get("source_frame_index")),
        "last_source_frame_index": optional_int(last.get("source_frame_index")),
        "first_frame_time": first_frame_time,
        "last_frame_time": last_frame_time,
        "first_valid_frame_time": first_valid_frame_time,
        "last_valid_frame_time": last_valid_frame_time,
        "inference_start_time": start_time,
        "inference_end_time": end_time,
        f"{window_prefix}_start_time": start_time,
        f"{window_prefix}_end_time": end_time,
        "frame_time_missing_count": int(len(records) - len(valid_times)),
        "frame_time_fallback_count": int(frame_time_fallback_count),
        "frame_time_source_counts": frame_time_source_counts,
    }
    if extra:
        metadata.update(extra)
    return metadata


def write_inference_log_jsonl(
    path: Path,
    *,
    metadata: Dict[str, Any],
    frame_records: Iterable[Dict[str, Any]],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as writer:
        writer.write(json.dumps(_json_safe(metadata), ensure_ascii=False) + "\n")
        for record in frame_records:
            row = {"record_type": "frame"}
            row.update(record)
            writer.write(json.dumps(_json_safe(row), ensure_ascii=False) + "\n")
    return path


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value
