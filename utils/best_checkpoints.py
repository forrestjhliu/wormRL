"""Reusable best-checkpoint selection helpers.

The module is intentionally framework-agnostic: callers decide how to save a
model, while this code decides whether a metric improved and records why a
checkpoint was selected.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class BestCheckpointSpec:
    """Selection rule for one named best checkpoint."""

    tag: str
    metric: str
    direction: str
    description: str
    flag: Optional[str] = None
    checkpoint_name: Optional[str] = None
    checkpoint_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if self.direction not in ("max", "min"):
            raise ValueError(f"direction must be 'max' or 'min', got {self.direction!r}")


def json_safe(value: Any) -> Any:
    """Convert common scientific Python values into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return json_safe(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def coerce_finite_float(value: Any) -> Optional[float]:
    """Return a finite float or None if the value cannot be compared."""
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return None
    return value_f if math.isfinite(value_f) else None


def is_better(value: Any, current: Any, direction: str) -> bool:
    """Compare a candidate metric against the current best."""
    value_f = coerce_finite_float(value)
    if value_f is None:
        return False

    current_f = coerce_finite_float(current)
    if current_f is None:
        return True
    if direction == "max":
        return value_f > current_f
    if direction == "min":
        return value_f < current_f
    raise ValueError(f"Unknown checkpoint selection direction: {direction}")


def empty_best_record(spec: BestCheckpointSpec) -> Dict[str, Any]:
    """Build the initial record for one best-checkpoint rule."""
    initial = float("-inf") if spec.direction == "max" else float("inf")
    return {
        "tag": spec.tag,
        "metric": spec.metric,
        "direction": spec.direction,
        "value": initial,
        "step": None,
        "path": None,
        "description": spec.description,
    }


class BestCheckpointTracker:
    """Track a set of best-checkpoint rules for one model or agent."""

    def __init__(self, specs: Iterable[BestCheckpointSpec]):
        self.specs = list(specs)
        self.records: Dict[str, Dict[str, Any]] = {
            spec.tag: empty_best_record(spec) for spec in self.specs
        }

    def update(
        self,
        metrics: Dict[str, Any],
        *,
        step: int,
        path_for: Callable[[BestCheckpointSpec], Any],
        eval_metrics: Optional[Dict[str, Any]] = None,
        extra_record: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Update records for improved metrics and return changed records."""
        updates: List[Dict[str, Any]] = []
        for spec in self.specs:
            if spec.flag is not None and not metrics.get(spec.flag, False):
                continue

            value = metrics.get(spec.metric)
            current = self.records[spec.tag].get("value")
            if not is_better(value, current, spec.direction):
                continue

            path = path_for(spec)
            record = {
                "tag": spec.tag,
                "metric": spec.metric,
                "direction": spec.direction,
                "value": coerce_finite_float(value),
                "step": int(step),
                "path": str(path),
                "description": spec.description,
            }
            if eval_metrics is not None:
                record["eval_metrics"] = eval_metrics
            if extra_record:
                record.update(extra_record)

            self.records[spec.tag] = record
            updates.append(record)
        return updates

    def get(self, tag: str) -> Dict[str, Any]:
        return self.records[tag]

    def as_dict(self) -> Dict[str, Dict[str, Any]]:
        return self.records


def selection_rules_payload(specs: Iterable[BestCheckpointSpec]) -> List[Dict[str, Any]]:
    """JSON-ready selection-rule metadata."""
    return [asdict(spec) for spec in specs]


def build_best_checkpoint_index(
    specs: Iterable[BestCheckpointSpec],
    records: Any,
    *,
    records_key: str = "checkpoints",
) -> Dict[str, Any]:
    """Build a standard best_checkpoints.json payload."""
    return {
        "selection_rules": selection_rules_payload(specs),
        records_key: records,
    }


def write_json(path: Any, payload: Any) -> Path:
    """Write JSON with scientific values converted to builtin types."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, ensure_ascii=False, indent=2)
    return path
