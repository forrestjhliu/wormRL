"""Random light policy for training data collection.

Every frame: randomly decide to trigger a light pulse based on target frequency.
Enforces a minimum gap between pulses to avoid stimulation too close together.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class CollectionPolicyConfig:
    fps: float = 1.0                # frames per second
    pulse_duration_sec: float = 5.0  # pulse width (seconds)
    freq_per_min: float = 1.0       # target pulses per minute
    min_gap_sec: float = 35.0       # minimum gap between pulses (seconds)
    seed: int = 0

    def validate(self) -> None:
        if self.fps <= 0:
            raise ValueError(f"fps must be > 0, got {self.fps}")
        if self.pulse_duration_sec <= 0:
            raise ValueError(f"pulse_duration_sec must be > 0, got {self.pulse_duration_sec}")
        if self.freq_per_min <= 0:
            raise ValueError(f"freq_per_min must be > 0, got {self.freq_per_min}")
        if self.min_gap_sec < 0:
            raise ValueError(f"min_gap_sec must be >= 0, got {self.min_gap_sec}")

        pulse_frames = int(self.pulse_duration_sec * self.fps)
        gap_frames = int(self.min_gap_sec * self.fps)
        cycle_frames = 60.0 * self.fps / self.freq_per_min
        if cycle_frames <= pulse_frames + gap_frames:
            raise ValueError(
                f"Frequency too high for constraints: cycle={cycle_frames:.1f}frames, "
                f"pulse={pulse_frames}, min_gap={gap_frames}"
            )


class CollectionLightPolicy:
    """Frame-by-frame random light policy with minimum gap enforcement."""

    def __init__(self, config: CollectionPolicyConfig | None = None):
        self.config = config or CollectionPolicyConfig()
        self.config.validate()
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.config.seed)

        self._pulse_frames = int(self.config.pulse_duration_sec * self.config.fps)
        self._gap_frames = int(self.config.min_gap_sec * self.config.fps)
        cycle_frames = 60.0 * self.config.fps / self.config.freq_per_min
        mean_wait = cycle_frames - self._pulse_frames - self._gap_frames
        self._prob = 1.0 / max(mean_wait, 1.0)

        self._frame = 0
        self._pulse_end: int | None = None
        self._cooldown_end: int | None = None
        self._intervals: list[tuple[int, int]] = []

    def act(self, frame_index: int | None = None) -> int:
        """Return 0 (off) or 1 (on) for this frame."""
        f = int(frame_index) if frame_index is not None else self._frame
        self._frame = f + 1

        # Currently in a pulse
        if self._pulse_end is not None and f < self._pulse_end:
            return 1

        # Pulse just ended → enter cooldown
        if self._pulse_end is not None and f >= self._pulse_end:
            self._cooldown_end = f + self._gap_frames
            self._pulse_end = None

        # In cooldown
        if self._cooldown_end is not None and f < self._cooldown_end:
            return 0

        # Eligible: randomly decide
        self._cooldown_end = None
        if self._rng.random() < self._prob:
            start = f
            self._pulse_end = f + self._pulse_frames
            self._intervals.append((start, self._pulse_end))
            return 1
        return 0

    def step(self, frame_index: int | None = None) -> int:
        """Alias for act()."""
        return self.act(frame_index)

    def generate_actions(self, num_frames: int) -> np.ndarray:
        self.reset()
        return np.array([self.act(i) for i in range(int(num_frames))], dtype=np.int64)

    def summary(self) -> dict[str, Any]:
        a = np.zeros(self._frame, dtype=np.int64)
        for s, e in self._intervals:
            a[s:e] = 1
        light_frames = int(a.sum())
        intervals = np.array(self._intervals, dtype=np.int64)
        off_gaps = (intervals[1:, 0] - intervals[:-1, 1]) if len(intervals) > 1 else np.array([])
        return {
            "config": asdict(self.config),
            "frames": len(a),
            "light_frames": light_frames,
            "duty_cycle": float(light_frames / max(1, len(a))),
            "event_count": len(self._intervals),
            "pulse_width_frames": self._pulse_frames,
            "off_gaps_frames": off_gaps.astype(int).tolist(),
            "off_gap_min": int(off_gaps.min()) if off_gaps.size else None,
            "off_gap_mean": float(off_gaps.mean()) if off_gaps.size else None,
        }
