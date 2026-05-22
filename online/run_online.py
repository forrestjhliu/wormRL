"""Main entry point for online RL training with metrics and visualization."""
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from online.online_config import OnlineConfig, file_replay_config
from online.state_buffer import OfflineStateProcessor
from online.online_trainer import OnlineTrainer
from online.zmq_subscriber import ZMQSubscriberFile
from online.metrics import build_pseudo_reward_eval

# Import from existing codebase
from sac.h5_to_zmq import generate_virtual_zmq
from sac.data_utils import load_h5, select_target


def generate_replay_messages(config: OnlineConfig) -> Path:
    """Generate a ZMQ-compatible pickle stream from the configured H5 file."""
    print("\n[Main] Step 1: Generating ZMQ messages from H5...")
    output_pkl = Path(config.out_dir) / config.zmq_pkl
    output_pkl.parent.mkdir(parents=True, exist_ok=True)

    messages = generate_virtual_zmq(
        h5_path=config.h5_path,
        output_pkl=str(output_pkl),
        signal_source=config.signal_source,
        output_channel_sources=config.virtual_output_channel_sources,
        signal_field=config.virtual_signal_field,
        fill_missing=config.virtual_fill_missing,
        limit_frames=config.virtual_limit_frames,
        publish=config.virtual_publish,
    )
    print(f"[Main] Generated {len(messages)} ZMQ messages")
    return output_pkl


def prepare_offline_components(config: OnlineConfig):
    """Fit PCA, choose the target, and build the offline evaluation set."""
    print("\n[Main] Step 2: Fitting PCA on offline data...")
    ratio, e = load_h5(config.h5_path, signal_source=config.signal_source)

    valid_mask = ~np.isnan(ratio).any(axis=1)
    ratio_valid = ratio[valid_mask]
    print(f"[Main] Loaded data: ratio shape={ratio.shape}, valid={valid_mask.sum()}")

    processor = OfflineStateProcessor(pca_dim=config.pca_dim, stack_frames=config.stack_frames)
    processor.fit(ratio_valid)

    # Step 3: Build states and target
    print("\n[Main] Step 3: Building states and target...")
    states_t20 = processor.build_states(ratio)
    target = select_target(
        states_t20,
        mode=config.target_mode,
        index=config.target_index,
        file_path=config.target_file,
        e_t=e,
        post_light_frames=config.target_post_light_frames,
    )
    print(f"[Main] Target state: shape={target.shape}, norm={np.linalg.norm(target):.4f}")

    # Step 4: Build evaluation data for pseudo reward
    print("\n[Main] Step 4: Building pseudo reward evaluation data...")
    pseudo_eval = build_pseudo_reward_eval(states_t20, target)
    eval_states = pseudo_eval["states"]
    eval_future_states = pseudo_eval["future_states"]
    eval_raw_reward = pseudo_eval["raw"]
    eval_centered_reward = pseudo_eval["centered"]
    print(f"[Main] Eval data: {eval_states.shape[0]} state pairs")
    print(f"[Main] Raw reward: mean={pseudo_eval['raw_mean']:.4f}, std={pseudo_eval['raw_std']:.4f}")
    print(f"[Main] Positive ratio: {pseudo_eval['raw_positive_ratio']:.2%}")

    pseudo_ref_path = Path(config.out_dir) / "pseudo_reward_reference.json"
    with open(pseudo_ref_path, "w") as f:
        json.dump({
            "raw_mean": float(pseudo_eval["raw_mean"]),
            "raw_std": float(pseudo_eval["raw_std"]),
            "raw_positive_ratio": float(pseudo_eval["raw_positive_ratio"]),
            "eval_steps": int(eval_states.shape[0]),
        }, f, indent=2)

    return processor, target, eval_states, eval_future_states, eval_raw_reward, eval_centered_reward


def build_trainer(config: OnlineConfig, processor, eval_data, **kwargs) -> OnlineTrainer:
    """Create the online trainer with optional offline evaluation data.

    Extra keyword arguments are forwarded to OnlineTrainer (e.g. pretrained_path,
    freeze_features, finetune_lr_feature, finetune_lr_head for fine-tuning).
    """
    eval_states, eval_future_states, eval_raw_reward, eval_centered_reward = eval_data
    print("\n[Main] Step 5: Setting up online trainer...")
    return OnlineTrainer(
        config=config,
        state_processor=processor,
        eval_states=eval_states,
        eval_future_states=eval_future_states,
        eval_raw_reward=eval_raw_reward,
        eval_centered_reward=eval_centered_reward,
        **kwargs,
    )


def run_training(config: OnlineConfig, trainer: OnlineTrainer, output_pkl: Path, target: np.ndarray) -> None:
    """Replay generated ZMQ messages and train the online DQN."""
    print("\n[Main] Step 6: Starting training...")
    subscriber = ZMQSubscriberFile(str(output_pkl))
    subscriber.load()
    data_stream = subscriber.stream(interval_ms=config.zmq_interval_ms, loop=False)
    available_steps = max(len(subscriber) - config.stack_frames, 0)
    max_steps = min(config.max_steps, available_steps) if config.max_steps is not None else available_steps

    trainer.run(
        data_stream=data_stream,
        target=target,
        max_steps=max_steps,
    )


def main():
    config = file_replay_config()

    print(f"[Main] H5 path: {config.h5_path}")
    print(f"[Main] Output dir: {config.out_dir}")

    output_pkl = generate_replay_messages(config)
    if config.generate_only:
        print("[Main] generate_only=True, skipping training")
        return

    processor, target, *eval_data = prepare_offline_components(config)
    trainer = build_trainer(config, processor, eval_data)
    run_training(config, trainer, output_pkl, target)

    print("\n[Main] Done!")
    print(f"[Main] Output directory: {config.out_dir}")


if __name__ == "__main__":
    main()
