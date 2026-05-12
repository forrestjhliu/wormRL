"""Online RL trainer for closed-loop optogenetics with metrics and visualization."""
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from .online_config import OnlineConfig
from .dueling_dqn import DQNAgent
from .replay_buffer import PrioritizedReplayBuffer
from .state_buffer import OfflineStateProcessor
from .metrics import OnlineLogger
from utils.best_checkpoints import (
    BestCheckpointSpec,
    BestCheckpointTracker,
    build_best_checkpoint_index,
    json_safe,
    write_json,
)


ONLINE_BEST_CHECKPOINT_SPECS = (
    BestCheckpointSpec(
        tag="best_hard_lift",
        metric="eval_hard_lift",
        direction="max",
        checkpoint_name="best_hard_lift.pt",
        description=(
            "Primary policy-performance checkpoint: highest hard-threshold "
            "pseudo reward lift on the offline evaluation set."
        ),
    ),
    BestCheckpointSpec(
        tag="best_soft_lift",
        metric="eval_soft_lift",
        direction="max",
        checkpoint_name="best_soft_lift.pt",
        description=(
            "Smooth policy-performance checkpoint: highest probability-weighted "
            "pseudo reward lift on the offline evaluation set."
        ),
    ),
    BestCheckpointSpec(
        tag="best_convergence",
        metric="eval_convergence_score",
        direction="min",
        checkpoint_name="best_convergence.pt",
        description=(
            "Training-stability checkpoint: lowest convergence score "
            "(TD-error CV + Q-value CV + epsilon/10)."
        ),
    ),
)


class OnlineTrainer:
    """Trainer for online RL with ZMQ data stream and metrics tracking."""

    def __init__(
        self,
        config: OnlineConfig,
        state_processor: OfflineStateProcessor,
        eval_states: Optional[np.ndarray] = None,
        eval_future_states: Optional[np.ndarray] = None,
        eval_raw_reward: Optional[np.ndarray] = None,
        eval_centered_reward: Optional[np.ndarray] = None,
        pretrained_path: Optional[str] = None,
        freeze_features: bool = False,
        finetune_lr_feature: float = 1e-5,
        finetune_lr_head: float = 3e-4,
    ):
        self.config = config
        self.state_processor = state_processor

        # Create online state buffer
        self.state_buffer = state_processor.create_online_buffer()

        # Action dim: 2 (light on/off)
        self.action_dim = 2

        # Create DQN agent
        self.agent = DQNAgent(
            state_dim=state_processor.state_dim,
            action_dim=self.action_dim,
            hidden_dim=config.hidden_dim,
            lr=config.lr,
            gamma=config.gamma,
            tau=config.tau,
            target_update_freq=config.target_update_freq,
            epsilon_start=config.epsilon_start,
            epsilon_end=config.epsilon_end,
            epsilon_decay=config.epsilon_decay,
            device=config.device,
            seed=config.seed,
        )

        # Load pre-trained weights for fine-tuning
        if pretrained_path is not None:
            print(f"[OnlineTrainer] Loading pre-trained model: {pretrained_path}")
            self.agent.load_pretrained_weights(pretrained_path)

            if freeze_features:
                self.agent.freeze_feature_encoder(freeze=True)
                self.agent.set_finetune_optimizer(
                    lr_feature=finetune_lr_feature,
                    lr_head=finetune_lr_head,
                )
                # Override epsilon for fine-tuning: less exploration needed
                self.agent.epsilon = 0.1
                self.agent.epsilon_end = 0.02
                print(
                    f"[OnlineTrainer] Fine-tune mode: features frozen, "
                    f"epsilon={self.agent.epsilon:.3f}"
                )
            else:
                print("[OnlineTrainer] Full fine-tune mode: all layers updated")

        # Replay buffer
        self.replay = PrioritizedReplayBuffer(
            capacity=config.replay_size,
            alpha=config.per_alpha,
            epsilon=config.per_epsilon,
        )

        # Training state
        self.total_steps = 0
        self.episode_count = 0
        self.episode_reward = 0.0
        self.episode_rewards: List[float] = []
        self.losses: List[float] = []
        self.q_values: List[float] = []
        self.td_errors: List[float] = []
        self.last_eval_metrics: Dict[str, float] = {}
        self.best_checkpoint_tracker = BestCheckpointTracker(ONLINE_BEST_CHECKPOINT_SPECS)

        # Output directory
        self.out_dir = Path(config.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # Metrics logger
        self.logger = OnlineLogger(
            out_dir=str(self.out_dir),
            eval_states=eval_states if eval_states is not None else np.array([]),
            eval_future_states=eval_future_states if eval_future_states is not None else np.array([]),
            eval_raw_reward=eval_raw_reward if eval_raw_reward is not None else np.array([]),
            eval_centered_reward=eval_centered_reward if eval_centered_reward is not None else np.array([]),
            log_interval=config.log_interval,
            eval_interval=config.eval_interval,
            save_interval=config.save_interval,
        )

        # Stats
        self.start_time = time.time()
        self._progress_bar = None

    def compute_reward(self, state: np.ndarray, next_state: np.ndarray, action: int, target: np.ndarray) -> float:
        """Compute reward based on distance improvement to target."""
        dist_current = np.linalg.norm(state - target)
        dist_next = np.linalg.norm(next_state - target)

        # Reward: reduction in distance (positive = improved)
        reward = dist_current - dist_next

        # Only give reward if action was light on
        if action == 0:
            reward = 0.0
        else:
            reward = reward - self.config.action_penalty_lambda

        # Clip reward
        if self.config.reward_clip > 0:
            reward = np.clip(reward, -self.config.reward_clip, self.config.reward_clip)

        return float(reward)

    def train_step(self) -> Optional[Dict]:
        """Perform one training step with PER."""
        if len(self.replay) < self.config.warmup_samples:
            return None

        beta = min(1.0, self.config.per_beta + (1.0 - self.config.per_beta) * (self.total_steps / 10000))
        batch = self.replay.sample(self.config.batch_size, beta=beta)

        if batch is None:
            return None

        loss, td_errors, indices = self.agent.update(batch)
        self.replay.update_priorities(indices, td_errors)

        # Track metrics
        self.losses.append(loss)
        self.td_errors.extend(np.abs(td_errors).tolist())

        # Estimate Q-value for tracking
        with torch.no_grad():
            states_t = torch.FloatTensor(batch[0]).to(self.agent.device)
            q_vals = self.agent.q_network(states_t).cpu().numpy()
            self.q_values.extend(q_vals.max(axis=1).tolist())

        return {"loss": loss, "td_errors": td_errors}

    def evaluate_policy(self) -> Dict:
        """Evaluate current policy on offline evaluation set."""
        if len(self.logger.eval_states) == 0:
            return {}

        metrics = self.logger.evaluate_policy(self.agent, self.total_steps)
        return metrics

    def save_checkpoint(
        self,
        path: Optional[Path] = None,
        *,
        checkpoint_kind: str = "periodic",
        selection_metric: Optional[str] = None,
        selection_direction: Optional[str] = None,
        selection_value: Optional[float] = None,
        selection_description: Optional[str] = None,
        eval_metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save training checkpoint with metrics."""
        if path is None:
            path = self.out_dir / f"checkpoint_{self.total_steps}.pt"

        path.parent.mkdir(parents=True, exist_ok=True)
        self.agent.save(str(path))

        meta = {
            "total_steps": self.total_steps,
            "episode_count": self.episode_count,
            "checkpoint_kind": checkpoint_kind,
            "config": vars(self.config),
            "best_convergence_score": self.logger.best_convergence_score,
            "best_pseudo_reward": self.logger.best_pseudo_reward,
            "best_hard_lift": self.logger.best_hard_lift,
        }
        if selection_metric is not None:
            meta["selection"] = {
                "metric": selection_metric,
                "direction": selection_direction,
                "value": selection_value,
                "description": selection_description,
            }
        if eval_metrics is not None:
            meta["eval_metrics"] = eval_metrics
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(json_safe(meta), f, indent=2)

        # Save logger data
        self.logger.save_json_logs()

        return path

    def _write_best_checkpoint_index(self) -> None:
        """Persist a compact index of named best checkpoints."""
        write_json(
            self.out_dir / "best_checkpoints.json",
            build_best_checkpoint_index(
                ONLINE_BEST_CHECKPOINT_SPECS,
                self.best_checkpoint_tracker.as_dict(),
            ),
        )

    def _save_best_checkpoints(self, eval_metrics: Dict[str, Any]) -> List[Path]:
        """Save named checkpoints when an evaluation metric reaches a new best."""
        spec_by_tag = {spec.tag: spec for spec in ONLINE_BEST_CHECKPOINT_SPECS}
        updates = self.best_checkpoint_tracker.update(
            eval_metrics,
            step=self.total_steps,
            path_for=lambda spec: self.out_dir / str(spec.checkpoint_name),
            eval_metrics=eval_metrics,
        )

        saved_paths: List[Path] = []
        for record in updates:
            spec = spec_by_tag[record["tag"]]
            checkpoint_path = Path(record["path"])
            checkpoint_path = self.save_checkpoint(
                checkpoint_path,
                checkpoint_kind=spec.tag,
                selection_metric=spec.metric,
                selection_direction=spec.direction,
                selection_value=record["value"],
                selection_description=spec.description,
                eval_metrics=eval_metrics,
            )
            saved_paths.append(checkpoint_path)

        if saved_paths:
            self._write_best_checkpoint_index()
        return saved_paths

    def _recent_stats(self) -> Dict[str, float]:
        """Return compact recent training statistics."""
        elapsed = time.time() - self.start_time
        recent_loss = np.mean(self.losses[-100:]) if self.losses else 0.0
        recent_reward = np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0.0
        recent_q = np.mean(self.q_values[-100:]) if self.q_values else 0.0
        recent_td = np.mean(self.td_errors[-100:]) if self.td_errors else 0.0
        return {
            "elapsed": float(elapsed),
            "loss": float(recent_loss),
            "reward": float(recent_reward),
            "q_value": float(recent_q),
            "td_error": float(recent_td),
            "epsilon": float(self.agent.epsilon),
            "buffer_size": float(len(self.replay)),
        }

    def _update_progress_postfix(self) -> None:
        """Refresh the single-line tqdm status with train and eval metrics."""
        if self._progress_bar is None:
            return
        stats = self._recent_stats()
        postfix = {
            "eps": f"{stats['epsilon']:.3f}",
            "loss": f"{stats['loss']:.4f}",
            "reward": f"{stats['reward']:.3f}",
            "q": f"{stats['q_value']:.3f}",
            "td": f"{stats['td_error']:.4f}",
            "buf": int(stats["buffer_size"]),
        }
        if self.last_eval_metrics:
            postfix.update({
                "soft": f"{self.last_eval_metrics.get('eval_soft_lift', float('nan')):.4f}",
                "conv": f"{self.last_eval_metrics.get('eval_convergence_score', float('nan')):.4f}",
            })
        self._progress_bar.set_postfix(**postfix, refresh=False)

    def _write_progress(self, message: str) -> None:
        """Write a message without breaking the tqdm progress display."""
        if self._progress_bar is not None:
            self._progress_bar.write(message)
        else:
            print(message)

    def log_stats(self):
        """Log training statistics."""
        stats = self._recent_stats()
        self._write_progress(
            f"[Train] step={self.total_steps:6d} | "
            f"eps={stats['epsilon']:.3f} | "
            f"loss={stats['loss']:.4f} | "
            f"reward={stats['reward']:7.3f} | "
            f"Q={stats['q_value']:6.3f} | "
            f"TD={stats['td_error']:.4f} | "
            f"buf={int(stats['buffer_size']):5d} | "
            f"time={stats['elapsed']:.1f}s"
        )

    def run(
        self,
        data_stream,
        target: np.ndarray,
        max_steps: Optional[int] = None,
    ):
        """Run online training loop with metrics tracking."""
        print(f"[Train] Starting online training (max_steps={max_steps})")
        print(f"[Train] State dim={self.state_processor.state_dim}, action_dim={self.action_dim}")
        print(f"[Train] Output dir: {self.out_dir}")

        prev_state = None
        prev_action = None
        use_progress_bar = tqdm is not None and sys.stderr.isatty()
        progress_context = nullcontext()
        if use_progress_bar:
            progress_context = tqdm(
                total=max_steps,
                desc="DQN train",
                unit="step",
                dynamic_ncols=True,
                leave=True,
                mininterval=0.5,
            )

        with progress_context as progress_bar:
            self._progress_bar = progress_bar if use_progress_bar else None

            for msg in data_stream:
                if msg is None:
                    continue

                fluorescence = msg.get("fluorescence", None)
                if fluorescence is None:
                    continue

                # Get signal (green channel)
                signal = fluorescence[:, 1].astype(np.float32)

                # Get current state
                current_state = self.state_buffer.append(signal)

                if not self.state_buffer.is_ready:
                    continue

                # Select action
                action = self.agent.act(current_state, training=True)

                # Compute reward if we have a previous transition
                reward = 0.0
                if prev_state is not None and prev_action is not None:
                    reward = self.compute_reward(prev_state, current_state, prev_action, target)
                    self.replay.add(prev_state, prev_action, reward, current_state, 0.0)
                    self.episode_reward += reward
                    self.episode_rewards.append(reward)

                # Training step
                train_result = self.train_step()
                if train_result is not None:
                    self.logger.add_training_step(
                        step=self.total_steps,
                        loss=train_result.get("loss"),
                        reward=reward,
                        q_value=np.mean(self.q_values[-100:]) if self.q_values else None,
                        td_error=np.mean(self.td_errors[-100:]) if self.td_errors else None,
                    )

                    # Evaluation
                    if self.logger.should_eval(self.total_steps):
                        eval_metrics = self.evaluate_policy()
                        if eval_metrics:
                            self.last_eval_metrics = eval_metrics
                            best_paths = self._save_best_checkpoints(eval_metrics)
                            for best_path in best_paths:
                                self._write_progress(f"[Train] Best checkpoint updated: {best_path}")
                            if self._progress_bar is None and self.logger.should_save(self.total_steps):
                                self._write_progress(
                                    f"[Eval] step={self.total_steps:6d} | "
                                    f"soft_lift={eval_metrics.get('eval_soft_lift', float('nan')):.4f} | "
                                    f"hard_lift={eval_metrics.get('eval_hard_lift', float('nan')):.4f} | "
                                    f"action1={eval_metrics.get('eval_action1_ratio', float('nan')):.2%} | "
                                    f"conv={eval_metrics.get('eval_convergence_score', float('nan')):.4f}"
                                )

                # Logging
                if self.logger.should_log(self.total_steps):
                    if self._progress_bar is not None:
                        self._update_progress_postfix()
                    elif self.logger.should_save(self.total_steps):
                        self.log_stats()

                # Save checkpoint with visualizations
                if self.logger.should_save(self.total_steps):
                    checkpoint_path = self.save_checkpoint()
                    self._write_progress(f"[Train] Checkpoint saved: {checkpoint_path}")
                    if self.config.enable_visualizations:
                        self.logger.save_visualizations(self.total_steps, self.agent)

                # Update step counter
                if prev_state is not None and prev_action is not None:
                    self.total_steps += 1
                    if self._progress_bar is not None:
                        self._progress_bar.update(1)

                # Max steps limit
                if max_steps is not None and self.total_steps >= max_steps:
                    self._write_progress(f"[Train] Reached max_steps={max_steps}")
                    break

                # Update previous state/action
                prev_state = current_state.copy()
                prev_action = action

            self._progress_bar = None

        # Final save
        self.save_checkpoint(self.out_dir / "final_model.pt")
        if self.config.enable_visualizations:
            self.logger.save_visualizations(self.total_steps, self.agent)
        print(f"[Train] Training complete. Total steps={self.total_steps}, episodes={self.episode_count}")
        print(f"[Train] Best convergence score: {self.logger.best_convergence_score:.4f}")
        print(f"[Train] Best soft reward lift: {self.logger.best_pseudo_reward:.4f}")
        print(f"[Train] Best hard reward lift: {self.logger.best_hard_lift:.4f}")
