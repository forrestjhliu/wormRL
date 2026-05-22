"""Run online training with live ZMQ stream (from real experiment or publisher)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from online.online_config import live_config
from online.state_buffer import OfflineStateProcessor
from online.online_trainer import OnlineTrainer
from online.zmq_subscriber import ZMQSubscriber
from sac.data_utils import load_h5, select_target


def prepare_live_components(config):
    """Fit PCA from the configured H5 file and choose the online target."""
    print(f"[Live] Loading H5: {config.h5_path}")
    ratio, e = load_h5(config.h5_path, signal_source=config.signal_source)

    valid_mask = ~np.isnan(ratio).any(axis=1)
    ratio_valid = ratio[valid_mask]

    processor = OfflineStateProcessor(pca_dim=config.pca_dim, stack_frames=config.stack_frames)
    processor.fit(ratio_valid)

    states_t20 = processor.build_states(ratio)
    target = select_target(
        states_t20,
        mode=config.target_mode,
        index=config.target_index,
        file_path=config.target_file,
        e_t=e,
        post_light_frames=config.target_post_light_frames,
    )
    return processor, target


def run_live_training(config, trainer, target):
    """Connect to the configured ZMQ stream and train until max_steps."""
    print(f"[Live] Connecting to ZMQ: tcp://{config.zmq_host}:{config.zmq_port}")
    subscriber = ZMQSubscriber(host=config.zmq_host, port=config.zmq_port)
    subscriber.connect()

    def stream_gen():
        for msg in subscriber.stream():
            yield msg
            if trainer.total_steps >= config.max_steps:
                subscriber.stop()
                break

    trainer.run(
        data_stream=stream_gen(),
        target=target,
        max_steps=config.max_steps,
    )


def main():
    config = live_config()
    processor, target = prepare_live_components(config)
    trainer = OnlineTrainer(config=config, state_processor=processor)
    run_live_training(config, trainer, target)
    print("[Live] Training complete!")


if __name__ == "__main__":
    main()
