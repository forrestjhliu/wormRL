"""Dueling DQN agent for online RL with discrete actions."""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DuelingDQN(nn.Module):
    """Dueling Q-network: separates state value and action advantages."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        # Shared feature encoder
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # Value stream: V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Advantage stream: A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, state):
        features = self.feature(state)
        value = self.value_stream(features)  # (batch, 1)
        advantage = self.advantage_stream(features)  # (batch, action_dim)
        # Q = V + (A - mean(A))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


class DQNAgent:
    """Dueling DQN agent with target network and prioritized replay."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_update_freq: int = 100,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        device: str = "auto",
        seed: int = 42,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.target_update_freq = target_update_freq

        # Exploration
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        print(f"[DQNAgent] Using device: {self.device}")

        # Networks
        self.q_network = DuelingDQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network = DuelingDQN(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        self.training_step = 0

    def act(self, state, training: bool = True):
        """Epsilon-greedy action selection."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_t)
            return q_values.argmax(dim=1).item()

    def update(self, batch):
        """Update Q-network with a batch of transitions."""
        states, actions, rewards, next_states, dones, indices, weights = batch

        # Convert to tensors
        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)
        weights_t = torch.FloatTensor(weights).to(self.device)

        # Current Q values
        current_q = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q values (Double DQN)
        with torch.no_grad():
            best_actions = self.q_network(next_states_t).argmax(dim=1)
            target_q = self.target_network(next_states_t).gather(1, best_actions.unsqueeze(1)).squeeze(1)
            target = rewards_t + (1 - dones_t) * self.gamma * target_q

        # TD error for PER
        td_errors = torch.abs(current_q - target).detach().cpu().numpy()

        # Weighted loss
        loss = (weights_t * torch.nn.functional.mse_loss(current_q, target, reduction='none')).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()

        self.training_step += 1

        # Soft update target network
        if self.training_step % self.target_update_freq == 0:
            self._soft_update_target()

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item(), td_errors, indices

    def _soft_update_target(self):
        """Soft update target network parameters."""
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def hard_update_target(self):
        """Hard update target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
        }, path)

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']

    def load_pretrained_weights(self, path: str, strict: bool = False):
        """Load only Q-network weights from a pre-trained checkpoint.

        Use this for transfer learning: load offline-trained feature encoder,
        then fine-tune with a fresh optimizer and exploration schedule.

        Args:
            path: Path to .pt checkpoint (from save() or scripts/opt_dqn/train_offline_dqn.py)
            strict: If True, require all keys to match. Set False for partial load.
        """
        checkpoint = torch.load(path, map_location=self.device)
        state_dict = checkpoint.get('q_network', checkpoint)
        missing, unexpected = self.q_network.load_state_dict(state_dict, strict=strict)
        if missing:
            print(f"[DQNAgent] Pretrained weights missing keys: {missing}")
        if unexpected:
            print(f"[DQNAgent] Pretrained weights unexpected keys: {unexpected}")
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        # Reset exploration for fine-tuning
        self.training_step = 0
        print(f"[DQNAgent] Loaded pre-trained weights from {path}")

    def freeze_feature_encoder(self, freeze: bool = True):
        """Freeze or unfreeze the shared feature encoder.

        When frozen, only value_stream and advantage_stream receive gradients.
        This preserves the general neural dynamics knowledge while adapting
        the decision heads to the new worm.
        """
        for param in self.q_network.feature.parameters():
            param.requires_grad = not freeze
        for param in self.target_network.feature.parameters():
            param.requires_grad = not freeze

        frozen_count = sum(
            p.numel() for p in self.q_network.feature.parameters() if not p.requires_grad
        )
        trainable_count = sum(
            p.numel() for p in self.q_network.parameters() if p.requires_grad
        )
        status = "frozen" if freeze else "unfrozen"
        print(
            f"[DQNAgent] Feature encoder {status}: "
            f"{frozen_count} frozen params, {trainable_count} trainable params"
        )

    def set_finetune_optimizer(
        self,
        lr_feature: float = 1e-5,
        lr_head: float = 3e-4,
    ):
        """Create optimizer with separate learning rates for feature vs heads.

        Call this AFTER freeze_feature_encoder() to set appropriate LRs.
        Typically lr_feature << lr_head since the encoder is pre-trained.
        """
        feature_params = list(self.q_network.feature.parameters())
        head_params = (
            list(self.q_network.value_stream.parameters())
            + list(self.q_network.advantage_stream.parameters())
        )

        param_groups = []
        if feature_params:
            param_groups.append({
                "params": feature_params,
                "lr": lr_feature,
                "name": "feature_encoder",
            })
        if head_params:
            param_groups.append({
                "params": head_params,
                "lr": lr_head,
                "name": "heads",
            })

        self.optimizer = optim.Adam(param_groups)
        print(
            f"[DQNAgent] Fine-tune optimizer: feature_lr={lr_feature}, "
            f"head_lr={lr_head}"
        )
