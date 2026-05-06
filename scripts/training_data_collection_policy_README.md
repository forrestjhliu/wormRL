# Training Data Collection Light Policy

## Purpose

This policy is for the pre-RL training data collection block in a real worm
experiment. It does not use a neural network and does not read neural activity.
It only generates safe, reproducible, jittered light pulses.

The goal is to collect a useful training dataset with both light-on and
light-off samples, while avoiding a perfectly periodic stimulation schedule.

Important: this is not a no-light blank policy. It is a non-neural exploratory
stimulation policy.

## Action Convention

```text
0 = light off
1 = light on
```

The policy decides only from the current frame index. Neural signal inputs are
ignored.

## Recommended Defaults

```python
adaptation_frames = 180
pulse_width_frames = 5
min_off_frames = 35
max_off_frames = 70
max_duty_cycle = 0.15
seed = 202605
```

If one frame is not one second on the experiment computer, convert these
frame-based values from the intended real time. The principle is:

- keep each pulse short;
- leave enough recovery time between pulses;
- keep the overall light-on ratio around 5% to 15%;
- collect at least 30 light events if possible.

## Algorithm

1. Keep light off for the first `adaptation_frames`.
2. After adaptation, sample a random off gap from
   `[min_off_frames, max_off_frames]`.
3. At the scheduled pulse start, turn light on for `pulse_width_frames`.
4. After the pulse ends, sample the next random off gap.
5. Before starting a new pulse, check the projected total duty cycle.
6. If the projected duty cycle is above `max_duty_cycle`, skip that pulse and
   sample a new off gap.
7. Repeat until the training collection block ends.

## Pseudocode

```python
rng = Random(seed)
frame = 0
light_frames = 0
current_pulse_end = None
next_pulse_start = adaptation_frames + randint(min_off_frames, max_off_frames)

for each frame:
    action = 0

    if current_pulse_end is not None and frame < current_pulse_end:
        action = 1

    if current_pulse_end is not None and frame >= current_pulse_end:
        current_pulse_end = None

    if current_pulse_end is None and frame >= next_pulse_start:
        projected_light = light_frames + pulse_width_frames
        projected_elapsed = frame + pulse_width_frames
        projected_duty = projected_light / projected_elapsed

        if projected_duty <= max_duty_cycle:
            action = 1
            current_pulse_end = frame + pulse_width_frames
            light_frames += pulse_width_frames
            next_pulse_start = current_pulse_end + randint(min_off_frames, max_off_frames)
        else:
            next_pulse_start = frame + randint(min_off_frames, max_off_frames)

    send action to the light controller
```

## Minimal Python Interface

The experiment computer can implement this as a small class:

```python
policy = TrainingCollectionPolicy(
    seed=202605,
    adaptation_frames=180,
    pulse_width_frames=5,
    min_off_frames=35,
    max_off_frames=70,
    max_duty_cycle=0.15,
)

action = policy.act(frame_index)
```

`policy.act(frame_index)` must return either `0` or `1`.

## Required Logs

For every frame, log at least:

```text
frame_index
timestamp
action
light_command_success
```

At the end of the experiment, also save light intervals:

```text
event_index
start_frame
end_frame_exclusive
duration_frames
```

These intervals can later be converted to the binary action vector `e_t` or to
`light_on_interval_in_volume`.

## Quality Checks After Collection

Check these immediately after the training block:

```text
event_count >= 30 if possible
light_frame_ratio between 0.05 and 0.15
all pulse durations equal pulse_width_frames
all off gaps >= min_off_frames
no long continuous light-on segment
```

If the training block contains no light-on samples, the RL model and the naive
baseline cannot reliably estimate light effects.

## Suggested One-Hour Experiment Schedule

```text
5 min   no-light baseline
35 min  training data collection with this policy
5 min   train model and select checkpoint
8 min   RL on-policy test
7 min   naive policy test
```

If model training finishes early, give the extra time to the training data
collection block.
