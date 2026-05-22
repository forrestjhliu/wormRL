"""Configuration for online RL training."""
from dataclasses import dataclass, replace
from typing import Optional
import os

from sac.config import DEFAULT_TARGET_MODE, DEFAULT_TARGET_POST_LIGHT_FRAMES


DEFAULT_SIGNAL_SOURCE = "green"


@dataclass
class OnlineConfig:
    """Online RL configuration."""

    # ZMQ subscriber
    zmq_host: str = "127.0.0.1"
    zmq_port: int = 33091
    zmq_interval_ms: float = 33.3

    # PCA and state
    pca_dim: int = 4
    stack_frames: int = 5
    state_dim: int = 20  # auto-updated in __post_init__: pca_dim * stack_frames

    # Offline PCA model (fitted on training data)
    pca_model_path: Optional[str] = None  # Path to saved PCA model

    # DQN hyperparameters
    gamma: float = 0.99
    tau: float = 0.005  # Target network update rate
    lr: float = 3e-4
    hidden_dim: int = 64
    batch_size: int = 64
    replay_size: int = 10000
    warmup_samples: int = 500
    target_update_freq: int = 100  # steps

    # Prioritized experience replay
    per_alpha: float = 0.6
    per_beta: float = 0.4
    per_epsilon: float = 1e-6

    # Exploration
    epsilon_start: float = 0.5
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995

    # Training
    device: str = "auto"
    seed: int = 42
    log_interval: int = 10
    eval_interval: int = 100
    max_steps: int = 10000

    # Reward
    reward_clip: float = 5.0
    action_penalty_lambda: float = 0.5

    # Output
    out_dir: str = os.path.join("outputs", "online_rl")
    save_interval: int = 500
    enable_visualizations: bool = False
    generate_only: bool = False
    zmq_pkl: str = "virtual_zmq_messages.pkl"

    # Data paths
    h5_path: str = r"data\Raw_Data\20260316_immobile_OptoAct_AWCON\w4\data_loader_saved.h5"
    signal_source: str = DEFAULT_SIGNAL_SOURCE

    # Virtual ZMQ generation
    virtual_output_channel_sources: str = "red,green,ratio"
    virtual_signal_field: str = "all_raw_signals"
    virtual_fill_missing: str = "ffill"
    virtual_limit_frames: int = 0
    virtual_publish: bool = False

    # Target selection
    target_mode: str = DEFAULT_TARGET_MODE
    target_index: Optional[int] = None
    target_file: Optional[str] = None
    target_post_light_frames: int = DEFAULT_TARGET_POST_LIGHT_FRAMES

    def __post_init__(self):
        self.state_dim = int(self.pca_dim) * int(self.stack_frames)


def file_replay_config() -> OnlineConfig:
    """Config for replaying generated ZMQ messages from an H5 file."""
    return OnlineConfig()


def live_config() -> OnlineConfig:
    """Config for live ZMQ training from a running experiment or publisher."""
    return replace(
        OnlineConfig(),
        out_dir=os.path.join("outputs", "online_rl_live"),
        max_steps=20000,
    )
