# AGENTS.md

Guidance for Codex in this repository. Keep this file short and update it only when the project workflow changes.

## Core Shape

This project has two main workflows:

- `sac/mainline_replay.py`: offline model-parameter testing. It reads H5 directly, trains on an early chronological split, validates on the remaining frames, and writes validation artifacts.
- `sac/zmq_closed_loop.py`: closed-loop experiment workflow. `real` mode subscribes to external microscope ZMQ for inference; `dummy` mode uses H5-derived fake ZMQ frames for an end-to-end dry run.

Training uses H5-derived `features` and `light` labels from `sac/h5_to_feature.py`. ZMQ is for online inference and dummy communication tests, not the normal training path.

## Useful Defaults

Preferred offline validation H5:

```text
data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5
```

`run_mainline_split()` currently uses a direct chronological split:

```text
train = frames[:floor(total_frames * split_ratio)]
test  = frames[floor(total_frames * split_ratio):]
```

Default `split_ratio` is `0.70`. If train/test light frequency looks very different, mention that the validation score may be biased.

## Commands

Smoke check:

```bash
pixi run python -m py_compile sac/h5_to_feature.py sac/mainline_replay.py sac/zmq_closed_loop.py
pixi run python -c "from sac.mainline_replay import run_mainline_split; from sac.zmq_closed_loop import run_online_workflow; from sac.h5_to_feature import load_h5_frame_data; print('imports ok')"
```

Offline model test:

```bash
pixi run python -c "
from pathlib import Path
from sac.mainline_replay import run_mainline_split

run_mainline_split(
    h5_path=Path('data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5'),
    out_dir=Path('outputs/mainline_model_test'),
    signal_source='green',
    channel_index=1,
)
"
```

Closed-loop dummy:

```bash
pixi run python -c "
from pathlib import Path
from sac.zmq_closed_loop import run_online_workflow

run_online_workflow(
    h5_path=Path('data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5'),
    out_dir=Path('outputs/closed_loop_dummy'),
    mode='dummy',
    limit_frames=200,
    signal_source='green',
    channel_index=1,
    labjack_enabled=False,
)
"
```

Closed-loop real:

```bash
pixi run python -c "
from pathlib import Path
from sac.zmq_closed_loop import run_online_workflow

run_online_workflow(
    h5_path=Path('data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5'),
    out_dir=Path('outputs/closed_loop_real'),
    mode='real',
    zmq_host='127.0.0.1',
    zmq_port=33091,
    signal_source='green',
    channel_index=1,
    max_frames=1000,
    labjack_enabled=True,
)
"
```

## Notes

- Don't write CLIs, put the configs in config.py, and programming in modular.
- `channel_index=1` selects `green` when `output_channel_sources` is `"red,green,ratio"`.
- `pca_dim * stack_frames` is the state dimension; current defaults are 10 and 3.
- Be cautious when changing `zmq_closed_loop.py`, especially LabJack output behavior.
- Prefer small, targeted changes and run the smoke checks when shared loading/training code changes.
