#!/usr/bin/env python3
"""Minimal LabJack collection policy.

Edit LIGHT_FREQUENCY_HZ, then run:
    python utils/collection_policy.py

LIGHT_FREQUENCY_HZ is the per-second probability of sending one light pulse.
For example, 0.2 means each second has a 20% chance to trigger light.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .send_labjack_protocol import LabJackProtocolSender
except ImportError:
    from send_labjack_protocol import LabJackProtocolSender

from sac.config import DEFAULT_TRAIN_CONFIG

LIGHT_FREQUENCY_HZ = 1.0/25

# PULSE_MS = DEFAULT_TRAIN_CONFIG.light_pulse_ms
# WAIT_SEC = 1.0 / DEFAULT_TRAIN_CONFIG.fps
PULSE_MS = 3000
WAIT_SEC = 10
CHANNEL_INDEX = 7
OFF_STATES = [0, 0, 0, 0, 0, 0, 0, 0]


def channel_states(value: int) -> list[int]:
    states = OFF_STATES.copy()
    states[CHANNEL_INDEX] = int(value)
    return states


def all_off(sender: LabJackProtocolSender) -> None:
    sender.send_operations([sender.make_operation(0, OFF_STATES)])


def light_once(sender: LabJackProtocolSender) -> None:
    sender.send_operations(
        [
            sender.make_operation(PULSE_MS, channel_states(1)),
            sender.make_operation(0, OFF_STATES),
        ]
    )


def main() -> None:
    if not 0.0 <= LIGHT_FREQUENCY_HZ <= 1.0:
        raise ValueError("LIGHT_FREQUENCY_HZ must be in [0, 1] as a per-second light probability.")

    with LabJackProtocolSender() as sender:
        print(f"[collection] connected: {sender.endpoint}")
        print(f"[collection] p(light per second)={LIGHT_FREQUENCY_HZ}")
        all_off(sender)

        try:
            while True:
                if random.random() < LIGHT_FREQUENCY_HZ * WAIT_SEC:
                    light_once(sender)
                    print("[collection] light pulse sent")
                time.sleep(WAIT_SEC)
        except KeyboardInterrupt:
            print("[collection] stopped")
        finally:
            all_off(sender)
            print("[collection] final all-off sent")


if __name__ == "__main__":
    main()
