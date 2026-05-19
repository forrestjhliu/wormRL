"""Non-neural light policy for training-data collection.

This module is intended for the pre-RL data collection block in a real worm
experiment. It deliberately does not use a neural network or neural activity.
It generates safe, jittered light pulses so the training set contains both
light-on and light-off samples across a broad range of states.

Action convention:
    0 = light off
    1 = light on
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sac.config import fps


@dataclass(frozen=True)
class TrainingLightPolicyConfig:
    """Configuration for jittered exploratory light pulses.

    Defaults are frame-based and scaled by sac.config.fps:
    after an initial no-light adaptation period, emit short pulses every
    35-70 seconds worth of frames.
    """

    adaptation_frames: int = int(180 * fps)
    pulse_width_frames: int = int(5 * fps)
    min_off_frames: int = int(35 * fps)
    max_off_frames: int = int(70 * fps)
    max_duty_cycle: float = 0.15
    max_events: Optional[int] = None
    seed: int = 0
    start_with_pulse: bool = False

    def validate(self) -> None:
        if self.adaptation_frames < 0:
            raise ValueError(f"adaptation_frames must be >= 0, got {self.adaptation_frames}")
        if self.pulse_width_frames < 1:
            raise ValueError(f"pulse_width_frames must be >= 1, got {self.pulse_width_frames}")
        if self.min_off_frames < 1:
            raise ValueError(f"min_off_frames must be >= 1, got {self.min_off_frames}")
        if self.max_off_frames < self.min_off_frames:
            raise ValueError(
                f"max_off_frames must be >= min_off_frames, got "
                f"{self.max_off_frames} < {self.min_off_frames}"
            )
        if not (0.0 < self.max_duty_cycle < 1.0):
            raise ValueError(f"max_duty_cycle must be in (0, 1), got {self.max_duty_cycle}")
        if self.max_events is not None and self.max_events < 1:
            raise ValueError(f"max_events must be None or >= 1, got {self.max_events}")


class JitteredTrainingLightPolicy:
    """Frame-by-frame non-neural exploratory light policy.

    The policy is state-free with respect to the animal: neural activity is
    accepted in the method signature for easy integration, but ignored.
    """

    def __init__(self, config: TrainingLightPolicyConfig | None = None):
        self.config = config or TrainingLightPolicyConfig()
        self.config.validate()
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(int(self.config.seed))
        self.frame_index = 0
        self.events_started = 0
        self.scheduled_light_frames = 0
        self.current_pulse_start: Optional[int] = None
        self.current_pulse_end: Optional[int] = None
        self.intervals: list[tuple[int, int]] = []
        first_gap = 0 if self.config.start_with_pulse else self._sample_off_gap()
        self.next_pulse_start: Optional[int] = int(self.config.adaptation_frames + first_gap)

    def _sample_off_gap(self) -> int:
        return int(self.rng.integers(self.config.min_off_frames, self.config.max_off_frames + 1))

    def _can_start_pulse(self, frame: int) -> bool:
        if self.next_pulse_start is None:
            return False
        if self.config.max_events is not None and self.events_started >= self.config.max_events:
            return False

        projected_light = self.scheduled_light_frames + self.config.pulse_width_frames
        projected_elapsed = max(1, int(frame) + self.config.pulse_width_frames)
        projected_duty = projected_light / projected_elapsed
        return projected_duty <= self.config.max_duty_cycle

    def _start_pulse(self, frame: int) -> None:
        start = int(frame)
        end = start + int(self.config.pulse_width_frames)
        self.current_pulse_start = start
        self.current_pulse_end = end
        self.events_started += 1
        self.scheduled_light_frames += int(self.config.pulse_width_frames)
        self.intervals.append((start, end))
        self.next_pulse_start = end + self._sample_off_gap()

    def act(self, frame_index: Optional[int] = None, *_args: Any, **_kwargs: Any) -> int:
        """Return the light action for one frame.

        Parameters
        ----------
        frame_index:
            Optional external frame index. If omitted, the policy advances one
            frame per call. Neural state arguments may be passed but are ignored.
        """
        if frame_index is None:
            frame = int(self.frame_index)
            self.frame_index += 1
        else:
            frame = int(frame_index)
            self.frame_index = frame + 1

        if self.current_pulse_end is not None and frame >= self.current_pulse_end:
            self.current_pulse_start = None
            self.current_pulse_end = None

        if (
            self.current_pulse_end is None
            and self.next_pulse_start is not None
            and frame >= self.next_pulse_start
        ):
            if self._can_start_pulse(frame):
                self._start_pulse(frame)
            else:
                self.next_pulse_start = frame + self._sample_off_gap()

        if self.current_pulse_start is not None and self.current_pulse_end is not None:
            return int(self.current_pulse_start <= frame < self.current_pulse_end)
        return 0

    def step(self, frame_index: Optional[int] = None, *args: Any, **kwargs: Any) -> int:
        """Alias for act(), useful for code that expects step()."""
        return self.act(frame_index, *args, **kwargs)

    def generate_actions(self, num_frames: int, *, reset: bool = True) -> np.ndarray:
        """Generate a full action vector for offline planning or smoke tests."""
        if num_frames < 0:
            raise ValueError(f"num_frames must be >= 0, got {num_frames}")
        if reset:
            self.reset()
        actions = np.zeros(int(num_frames), dtype=np.int64)
        for frame in range(int(num_frames)):
            actions[frame] = self.act(frame)
        return actions

    def intervals_array(self, *, inclusive_end: bool = False) -> np.ndarray:
        """Return pulse intervals as [start, end) or [start, end_inclusive]."""
        if not self.intervals:
            return np.empty((0, 2), dtype=np.int64)
        arr = np.asarray(self.intervals, dtype=np.int64)
        if inclusive_end:
            arr = arr.copy()
            arr[:, 1] -= 1
        return arr

    def summary(self, actions: Optional[np.ndarray] = None) -> dict[str, Any]:
        payload = {"config": asdict(self.config)}
        if actions is None:
            payload.update(
                {
                    "events_started": int(self.events_started),
                    "scheduled_light_frames": int(self.scheduled_light_frames),
                    "intervals_half_open": self.intervals_array().astype(int).tolist(),
                }
            )
            return payload
        payload.update(summarize_actions(actions))
        payload["intervals_half_open"] = extract_light_intervals(actions).astype(int).tolist()
        return payload


def extract_light_intervals(actions: np.ndarray) -> np.ndarray:
    """Extract half-open [start, end) light intervals from a binary action vector."""
    a = (np.asarray(actions).reshape(-1) > 0.5).astype(np.int8)
    if a.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    padded = np.concatenate([[0], a, [0]])
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    return np.stack([starts, ends], axis=1).astype(np.int64) if starts.size else np.empty((0, 2), dtype=np.int64)


def summarize_actions(actions: np.ndarray) -> dict[str, Any]:
    a = (np.asarray(actions).reshape(-1) > 0.5).astype(np.int64)
    intervals = extract_light_intervals(a)
    event_lengths = intervals[:, 1] - intervals[:, 0] if intervals.size else np.asarray([], dtype=np.int64)
    off_gaps = intervals[1:, 0] - intervals[:-1, 1] if intervals.shape[0] > 1 else np.asarray([], dtype=np.int64)
    return {
        "frames": int(a.shape[0]),
        "light_frames": int(a.sum()),
        "light_frame_ratio": float(a.mean()) if a.size else 0.0,
        "event_count": int(intervals.shape[0]),
        "event_length_mean": float(event_lengths.mean()) if event_lengths.size else 0.0,
        "event_length_min": int(event_lengths.min()) if event_lengths.size else 0,
        "event_length_max": int(event_lengths.max()) if event_lengths.size else 0,
        "off_gap_mean": float(off_gaps.mean()) if off_gaps.size else 0.0,
        "off_gap_min": int(off_gaps.min()) if off_gaps.size else 0,
        "off_gap_max": int(off_gaps.max()) if off_gaps.size else 0,
    }


def save_plan(out_dir: Path, actions: np.ndarray, summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "training_collection_actions.npy", actions.astype(np.int64))
    (out_dir / "training_collection_policy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    intervals = extract_light_intervals(actions)
    with (out_dir / "training_collection_intervals.csv").open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.writer(writer_file)
        writer.writerow(["event_index", "start_frame", "end_frame_exclusive", "duration_frames"])
        for event_index, (start, end) in enumerate(intervals.tolist()):
            writer.writerow([event_index, int(start), int(end), int(end - start)])

    with (out_dir / "training_collection_actions.csv").open("w", newline="", encoding="utf-8") as writer_file:
        writer = csv.writer(writer_file)
        writer.writerow(["frame", "action"])
        for frame, action in enumerate(actions.astype(int).tolist()):
            writer.writerow([frame, action])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a non-neural training data collection light schedule.")
    parser.add_argument("--frames", type=int, required=True, help="Number of frames to plan.")
    parser.add_argument("--out_dir", "--out-dir", type=Path, default=Path("outputs/training_data_collection_policy"))
    parser.add_argument("--seed", type=int, default=TrainingLightPolicyConfig.seed)
    parser.add_argument("--adaptation_frames", "--adaptation-frames", type=int, default=TrainingLightPolicyConfig.adaptation_frames)
    parser.add_argument("--pulse_width_frames", "--pulse-width-frames", type=int, default=TrainingLightPolicyConfig.pulse_width_frames)
    parser.add_argument("--min_off_frames", "--min-off-frames", type=int, default=TrainingLightPolicyConfig.min_off_frames)
    parser.add_argument("--max_off_frames", "--max-off-frames", type=int, default=TrainingLightPolicyConfig.max_off_frames)
    parser.add_argument("--max_duty_cycle", "--max-duty-cycle", type=float, default=TrainingLightPolicyConfig.max_duty_cycle)
    parser.add_argument("--max_events", "--max-events", type=int, default=None)
    parser.add_argument("--start_with_pulse", "--start-with-pulse", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = TrainingLightPolicyConfig(
        adaptation_frames=int(args.adaptation_frames),
        pulse_width_frames=int(args.pulse_width_frames),
        min_off_frames=int(args.min_off_frames),
        max_off_frames=int(args.max_off_frames),
        max_duty_cycle=float(args.max_duty_cycle),
        max_events=args.max_events,
        seed=int(args.seed),
        start_with_pulse=bool(args.start_with_pulse),
    )
    policy = JitteredTrainingLightPolicy(config)
    actions = policy.generate_actions(int(args.frames))
    summary = policy.summary(actions)
    save_plan(Path(args.out_dir), actions, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[OK] saved training collection plan to {args.out_dir}")


if __name__ == "__main__":
    main()
