from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """简单的两层 MLP，用于 Actor / Critic。"""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiscreteSACAgent:
    """离散动作空间的 Soft Actor-Critic 智能体。"""

    def __init__(
        self,
        state_dim: int,
        act_dim: int = 2,
        hidden: int = 64,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        lr_alpha: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float = -np.log(1.0 / 2.0) * 0.98,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau

        self.actor = MLP(state_dim, act_dim, hidden).to(self.device)
        self.q1 = MLP(state_dim, act_dim, hidden).to(self.device)
        self.q2 = MLP(state_dim, act_dim, hidden).to(self.device)
        self.q1_t = MLP(state_dim, act_dim, hidden).to(self.device)
        self.q2_t = MLP(state_dim, act_dim, hidden).to(self.device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr_critic)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr_critic)

        self.log_alpha = torch.tensor(0.0, device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr_alpha)
        self.target_entropy = float(target_entropy)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def policy(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(s)
        pi = F.softmax(logits, dim=-1)
        log_pi = F.log_softmax(logits, dim=-1)
        return pi, log_pi

    @torch.no_grad()
    def act_prob(self, s_np: np.ndarray) -> np.ndarray:
        s = torch.from_numpy(s_np).to(self.device).float()
        if s.ndim == 1:
            s = s[None, :]
        pi, _ = self.policy(s)
        return pi.cpu().numpy()

    def soft_update(self) -> None:
        with torch.no_grad():
            for p, pt in zip(self.q1.parameters(), self.q1_t.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)
            for p, pt in zip(self.q2.parameters(), self.q2_t.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        s, a, r, sp, done = batch["s"], batch["a"], batch["r"], batch["sp"], batch["done"]
        a = a.long().view(-1, 1)

        # critic
        q1 = self.q1(s).gather(1, a).squeeze(1)
        q2 = self.q2(s).gather(1, a).squeeze(1)

        with torch.no_grad():
            pi_sp, log_pi_sp = self.policy(sp)
            q1_sp = self.q1_t(sp)
            q2_sp = self.q2_t(sp)
            min_q_sp = torch.min(q1_sp, q2_sp)
            v_sp = (pi_sp * (min_q_sp - self.alpha.detach() * log_pi_sp)).sum(dim=1)
            y = r + self.gamma * (1.0 - done) * v_sp

        q1_loss = F.mse_loss(q1, y)
        q2_loss = F.mse_loss(q2, y)
        self.q1_opt.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_opt.step()
        self.q2_opt.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_opt.step()

        # actor
        pi_s, log_pi_s = self.policy(s)
        q1_s = self.q1(s)
        q2_s = self.q2(s)
        min_q_s = torch.min(q1_s, q2_s)
        actor_loss = (pi_s * (self.alpha.detach() * log_pi_s - min_q_s)).sum(dim=1).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        # alpha
        entropy = -(pi_s * log_pi_s).sum(dim=1).detach()
        alpha_loss = (self.alpha * (entropy - self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        self.soft_update()

        return {
            "q1_loss": float(q1_loss.item()),
            "q2_loss": float(q2_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
            "entropy": float(entropy.mean().item()),
        }

    def save(self, path: str) -> None:
        import os

        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "q1_t": self.q1_t.state_dict(),
                "q2_t": self.q2_t.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu().numpy(),
            },
            path,
        )


class Replay:
    """简单的环形缓冲区经验回放。"""

    def __init__(self, size: int, state_dim: int):
        self.size = size
        self.state_dim = state_dim
        self.ptr = 0
        self.full = False
        self.s = np.zeros((size, state_dim), dtype=np.float32)
        self.a = np.zeros((size,), dtype=np.int64)
        self.r = np.zeros((size,), dtype=np.float32)
        self.sp = np.zeros((size, state_dim), dtype=np.float32)
        self.done = np.zeros((size,), dtype=np.float32)

    def add(self, s, a, r, sp, done):
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.sp[i] = sp
        self.done[i] = float(done)
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        n = len(self)
        idx = np.random.randint(0, n, size=batch_size)
        batch = {
            "s": torch.from_numpy(self.s[idx]).to(device).float(),
            "a": torch.from_numpy(self.a[idx]).to(device),
            "r": torch.from_numpy(self.r[idx]).to(device).float(),
            "sp": torch.from_numpy(self.sp[idx]).to(device).float(),
            "done": torch.from_numpy(self.done[idx]).to(device).float(),
        }
        return batch


@torch.no_grad()
def eval_ensemble_prob(agents, states: np.ndarray, device: str) -> np.ndarray:
    """对集成智能体输出的动作概率做平均，用于评估/可视化。"""
    valid = states[~np.isnan(states).any(axis=1)]
    if valid.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    probs = []
    for ag in agents:
        probs.append(ag.act_prob(valid))
    p = np.mean(np.stack(probs, axis=0), axis=0)
    return p.astype(np.float32)

