# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Closed-loop optogenetics project that trains discrete-action SAC (Soft Actor-Critic) policies on historical neural calcium imaging data to predict light stimulation actions. See README.md for full details.

## Commands

```bash
# Train SAC ensemble (from project root)
python -m sac.train_sac --h5_path "data/Raw_Data/20260311/data_loader_saved.h5" --out_dir "outputs/runs_discrete_sac" --device "cuda:0"

# Run naive baseline for comparison
python -m sac.naive_policy_baseline --h5_path "data/Raw_Data/20260311/data_loader_saved.h5" --out_dir "outputs/runs_naive_policy"

# Full pipeline (ZMQ generation + training + prediction), pure Python API
python -c "
from pathlib import Path
from sac.mainline_replay import run_train_zmq_split
run_train_zmq_split(
    h5_path=Path('data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5'),
    out_dir=Path('outputs/runs_full_pipeline'),
)
"
# Replay offline ZMQ messages through trained ensemble (checkpoint-replay)
python -c "
from pathlib import Path
from sac.mainline_replay import run_checkpoint_replay
run_checkpoint_replay(
    input_pkl=Path('outputs/full_pipeline_run/virtual_zmq_messages.pkl'),
    run_dir=Path('outputs/full_pipeline_run'),
    train_h5_path=Path('data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5'),
)
"
# Online worker: dummy mode (70% train, 30% self-publish ZMQ → subscribe inference)
python -c "
from pathlib import Path
from sac.online_worker import run_online_workflow
run_online_workflow(
    h5_path=Path('data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5'),
    out_dir=Path('outputs/online_dummy'),
    mode='dummy',
    limit_frames=200,
)
"
# Online worker: real mode (100% train, subscribe to external ZMQ PUB on port 33091)
python -c "
from pathlib import Path
from sac.online_worker import run_online_workflow
run_online_workflow(
    h5_path=Path('data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5'),
    out_dir=Path('outputs/online_real'),
    mode='real',
    max_frames=1000,
)
"
# Generate virtual ZMQ frames from H5 data (for testing)
python -c "from sac.generate_virtual_zmq_from_h5 import generate_virtual_zmq; generate_virtual_zmq(limit_frames=100)"

# PCA visualization
python -m scripts.pca_neuron5_visualization --h5-path "data/Raw_Data/20260311/data_loader_saved.h5"
python -m scripts.pca_neuron2_w6_visualization --h5-path "data/Raw_Data/20260311/data_loader_saved_w6.h5"
```

# Data visualization
python -m viz.v01_raw_signals --h5-path "data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5" --signal-source green --out-dir outputs/viz/
python -m viz.v02_denoising --h5-path "data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5" --config-json "outputs/runs_discrete_sac/config.json" --out-dir outputs/viz/
python -m viz.v03_nan_imputation --h5-path "data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5" --out-dir outputs/viz/
python -m viz.v04_pca_analysis --run-dir "outputs/runs_discrete_sac" --out-dir outputs/viz/
python -m viz.v05_frame_stacking --run-dir "outputs/runs_discrete_sac" --out-dir outputs/viz/
python -m viz.v06_target_selection --run-dir "outputs/runs_discrete_sac" --out-dir outputs/viz/
python -m viz.v07_reward_analysis --run-dir "outputs/runs_discrete_sac" --out-dir outputs/viz/
python -m viz.v08_replay_buffer --run-dir "outputs/runs_discrete_sac" --out-dir outputs/viz/
python -m viz.v09_training_curves --run-dir "outputs/runs_discrete_sac" --out-dir outputs/viz/
python -m viz.v10_ensemble_behavior --run-dir "outputs/runs_discrete_sac" --out-dir outputs/viz/
python -m viz.v11_policy_evaluation --prediction-dir "outputs/mainline_replay_w4_zmq_split" --out-dir outputs/viz/
python -m viz.v12_pipeline_dashboard --h5-path "data/Raw_Data/20260316_immobile_OptoAct_AWCON/w4/data_loader_saved.h5" --run-dir "outputs/runs_discrete_sac" --prediction-dir "outputs/mainline_replay_w4_zmq_split" --out-dir outputs/viz/
```

Always use `python -m module.path` (not `python path/to/file.py`) — imports are relative.

## Code Architecture

### `sac/` — Training & Policy Core

- **`train_sac.py`** — Main entry point: loads H5 data, builds PCA-transformed states, creates offline replay buffer, trains an ensemble of `DiscreteSACAgent` (configurable via CLI / `TrainConfig`). Each agent trains independently with early stopping. Saves checkpoints, logs, convergence plots, and ensemble summaries.

- **`sac_agent.py`** — Two classes:
  - `DiscreteSACAgent`: discrete-action SAC with twin-Q critics, MLP actor/critic (2-layer, 64 hidden), automatic entropy tuning. `act_prob()` returns action probabilities without grad.
  - `Replay`: circular buffer experience replay with numpy arrays.

- **`data_utils.py`** — Data pipeline:
  - `load_h5()`: reads two H5 formats (data_loader_saved.h5 and processed_data.h5). Extracts neural ratio signals and light-on intervals. Handles field compatibility.
  - `load_h5_data_loader()`: reads data_loader_saved.h5 format (pivoted table with neuron IDs, time, and signals).
  - `build_states()`: PCA (116→6 dims) + frame stacking (5 frames → 30-dim state).
  - `select_target()`: target state selection (mean of last N, specific index, or from file).
  - `build_offline_replay()`: constructs Replay buffer from offline trajectory with distance-based reward (L2 improvement over 3 steps), optional action gating, normalization, and clipping.

- **`config.py`** — `TrainConfig` dataclass as single source of truth for all hyperparameters. `add_train_args()` builds argparse from it.

- **`naive_policy_baseline.py`** — Rule-based policy: finds the most light-responsive neuron, then uses a deadband threshold controller with optional cooldown. Generates comparable offline metrics for benchmarking against RL.

- **`mainline_replay.py`** — Inference pipeline: loads offline-trained ensemble and replays it over ZMQ-captured message pickle files. `OnlineFeatureProjector` aligns online neuron IDs to offline feature order (by neuron ID, not array index), fills missing neurons per configurable policy (carry/mean/zero), applies PCA projection, and stacks frames. Outputs CSV with per-frame actions and summary JSON.

- **`generate_virtual_zmq_from_h5.py`** — Generates mock ZMQ frame messages from offline H5 data for same-worm replay testing. Supports multi-channel fluorescence output (green/red/ratio/zero), optional ZMQ PUB publishing.

### `scripts/` — Visualization

- **`pca_neuron5_visualization.py`** / `pca_neuron2_w6_visualization.py` — PCA analysis targeted at specific neurons: score plots colored by neuron signal, bar charts of neuron contribution per PC.
- **`vis_web_utils.py`** — Plotly-based waterfall plots and interval highlight regions for web visualization.

## Key Design Details

- **State representation**: PCA-reduced neural activity (configurable dim, default 6) stacked over configurable frames (default 5) → state dim = pca_dim × stack_frames.
- **Reward**: Negative L2 distance change to target state over 3-step horizon (d(t) - d(t+3)), optionally gated by action occurrence.
- **Ensemble**: Multiple agents (default 10) trained independently with different random seeds; inference averages their action probabilities.
- **Early stopping**: Composite score (critic rel. improvement + critic CV + entropy gap MA) must stay below threshold for patience count.
- **Online alignment**: Neuron ID-based mapping between online ZMQ frames and offline training order, not positional index.
- **Environment**: pixi-managed with Python 3.12, CUDA 12.8, PyTorch 2.10.

## Coding Style

- Never put CLI argument parsing (argparse, click, etc.) inside core business logic.
- All functionality must be encapsulated as reusable Python functions, classes, or modules.
- Functions accept plain parameters (int, str, list, torch.Tensor, etc.), never argparse.Namespace or other CLI objects.
- If a CLI entry point is needed, write a separate script file that calls the core functions. The core module itself must remain importable.
- Code must be usable via `from xxx import yyy` directly, without requiring a prior script execution.
