from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import DEFAULT_TARGET_ENTROPY
except ImportError:
    from config import DEFAULT_TARGET_ENTROPY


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
        target_entropy: float = DEFAULT_TARGET_ENTROPY,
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


# -------------------------------------------------------------------
#  优化版：GPU-resident replay buffer + 向量化多 agent 训练
# -------------------------------------------------------------------

class FastReplay:
    """GPU-resident 环形缓冲区。采样时零拷贝，避免每步 CPU→GPU 搬运开销。"""

    def __init__(self, size: int, state_dim: int, device: torch.device):
        self.device = device
        self.size = size
        self.state_dim = state_dim
        self.ptr = 0
        self.full = False
        self.s = torch.zeros((size, state_dim), dtype=torch.float32, device=device)
        self.a = torch.zeros((size,), dtype=torch.int64, device=device)
        self.r = torch.zeros((size,), dtype=torch.float32, device=device)
        self.sp = torch.zeros((size, state_dim), dtype=torch.float32, device=device)
        self.done = torch.zeros((size,), dtype=torch.float32, device=device)

    def add(self, s, a, r, sp, done):
        i = self.ptr
        self.s[i] = torch.as_tensor(s, device=self.device)
        self.a[i] = torch.as_tensor(a, device=self.device)
        self.r[i] = torch.as_tensor(r, device=self.device)
        self.sp[i] = torch.as_tensor(sp, device=self.device)
        self.done[i] = torch.as_tensor(float(done), device=self.device)
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    @staticmethod
    def from_replay(replay, device: torch.device):
        """从 CPU Replay 对象一次性转换到 GPU。"""
        n = len(replay)
        buf = FastReplay(replay.size, replay.state_dim, device)
        buf.s[:n] = torch.from_numpy(replay.s[:n]).to(device)
        buf.a[:n] = torch.from_numpy(replay.a[:n]).to(device)
        buf.r[:n] = torch.from_numpy(replay.r[:n]).to(device)
        buf.sp[:n] = torch.from_numpy(replay.sp[:n]).to(device)
        buf.done[:n] = torch.from_numpy(replay.done[:n]).to(device)
        buf.ptr = replay.ptr
        buf.full = replay.full
        return buf

    def sample_multi_agent(self, n_agents: int, batch_size: int) -> Dict[str, torch.Tensor]:
        """一次性为 N 个 agent 采不同的 batch。[N, B, ...] 形状。"""
        n = len(self)
        idx = torch.randint(0, n, (n_agents, batch_size), device=self.device)
        return {
            "s": self.s[idx],
            "a": self.a[idx],
            "r": self.r[idx],
            "sp": self.sp[idx],
            "done": self.done[idx],
        }


class BatchedLinear(nn.Module):
    """一次前向计算 N 个 agent 的 Linear 层。权重 shape [N, out, in]。"""

    def __init__(self, n_agents: int, in_dim: int, out_dim: int):
        super().__init__()
        self.n_agents = n_agents
        self.weight = nn.Parameter(torch.empty(n_agents, out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(n_agents, out_dim))
        nn.init.kaiming_uniform_(self.weight.view(-1, in_dim), a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, B, in] → [N, B, out]
        return torch.baddbmm(self.bias[:, None, :], x, self.weight.transpose(1, 2))


class BatchedMLP(nn.Module):
    """批量化 MLP：共享结构，但每个 agent 有一组独立权重。"""

    def __init__(self, n_agents: int, in_dim: int, out_dim: int, hidden: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.net = nn.Sequential(
            BatchedLinear(n_agents, in_dim, hidden), nn.ReLU(),
            BatchedLinear(n_agents, hidden, hidden), nn.ReLU(),
            BatchedLinear(n_agents, hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VectorizedSACEnsemble(nn.Module):
    """N 个 SAC agent 并行训练。一次 update 等价于原来 N 次 update 的计算量。"""

    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        act_dim: int = 2,
        hidden: int = 64,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        lr_alpha: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        target_entropy: float = DEFAULT_TARGET_ENTROPY,
        device: str = "cpu",
    ):
        super().__init__()
        self.n_agents = n_agents
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.actor = BatchedMLP(n_agents, state_dim, act_dim, hidden).to(self.device)
        self.q1 = BatchedMLP(n_agents, state_dim, act_dim, hidden).to(self.device)
        self.q2 = BatchedMLP(n_agents, state_dim, act_dim, hidden).to(self.device)
        self.q1_t = BatchedMLP(n_agents, state_dim, act_dim, hidden).to(self.device)
        self.q2_t = BatchedMLP(n_agents, state_dim, act_dim, hidden).to(self.device)
        # target 网络初始化为 online 的副本
        self.q1_t.load_state_dict({k: v.clone() for k, v in self.q1.state_dict().items()})
        self.q2_t.load_state_dict({k: v.clone() for k, v in self.q2.state_dict().items()})

        self.log_alpha = nn.Parameter(torch.zeros(n_agents, device=self.device))
        self.target_entropy = float(target_entropy)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr_critic)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr_critic)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr_alpha)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()  # [N]

    def policy(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # s: [N, B, state_dim] → pi: [N, B, act_dim], log_pi: [N, B, act_dim]
        logits = self.actor(s)
        pi = F.softmax(logits, dim=-1)
        log_pi = F.log_softmax(logits, dim=-1)
        return pi, log_pi

    @torch.no_grad()
    def act_prob(self, s_np: np.ndarray) -> np.ndarray:
        """对 valid states 做集成推理，返回 [V, act_dim] 的平均动作概率。"""
        t = torch.from_numpy(s_np).to(self.device).float()           # [V, D]
        t = t.unsqueeze(0).expand(self.n_agents, -1, -1)             # [N, V, D]
        pi, _ = self.policy(t)                                        # [N, V, act_dim]
        return pi.mean(dim=0).cpu().numpy()                           # [V, act_dim]

    @torch.no_grad()
    def act_prob_per_agent(self, s_np: np.ndarray) -> np.ndarray:
        """每个 agent 各自推理，返回 [N, V, act_dim]。"""
        t = torch.from_numpy(s_np).to(self.device).float()           # [V, D]
        t = t.unsqueeze(0).expand(self.n_agents, -1, -1)             # [N, V, D]
        pi, _ = self.policy(t)                                        # [N, V, act_dim]
        return pi.cpu().numpy()

    def soft_update(self) -> None:
        with torch.no_grad():
            for tp, p in [(self.q1_t, self.q1), (self.q2_t, self.q2)]:
                for t_param, param in zip(tp.parameters(), p.parameters()):
                    t_param.data.mul_(1 - self.tau).add_(self.tau * param.data)

    def update(self, batch: Dict[str, torch.Tensor],
               active_mask: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """一次 SAC update，同时更新所有尚未早停的 agent。

        Args:
            batch: [N, B, ...] 形状的 batch 字典
            active_mask: [N] bool 张量，True = 该 agent 仍在训练

        Returns:
            metrics: 平均指标 (标量)
            per_agent: 每个 agent 的指标 [N]
        """
        s, a, r, sp, done = batch["s"], batch["a"], batch["r"], batch["sp"], batch["done"]
        n_active = max(int(active_mask.sum().item()), 1)
        mask = active_mask.float().unsqueeze(-1)  # [N, 1]
        a = a.long().unsqueeze(-1)                 # [N, B, 1]

        # ---- Critic ----
        q1_all = self.q1(s)                        # [N, B, act_dim]
        q2_all = self.q2(s)
        q1 = q1_all.gather(-1, a).squeeze(-1)      # [N, B]
        q2 = q2_all.gather(-1, a).squeeze(-1)

        with torch.no_grad():
            pi_sp, log_pi_sp = self.policy(sp)      # [N, B, act_dim]
            q1_sp = self.q1_t(sp)
            q2_sp = self.q2_t(sp)
            min_q_sp = torch.min(q1_sp, q2_sp)
            alpha_d = self.alpha.detach()[:, None, None]  # [N, 1, 1]
            v_sp = (pi_sp * (min_q_sp - alpha_d * log_pi_sp)).sum(dim=-1)  # [N, B]
            y = r + self.gamma * (1.0 - done) * v_sp

        q1_mse = F.mse_loss(q1, y, reduction="none").mean(dim=-1)  # [N]
        q2_mse = F.mse_loss(q2, y, reduction="none").mean(dim=-1)  # [N]
        q1_loss = (q1_mse * mask.squeeze(-1)).sum() / n_active
        q2_loss = (q2_mse * mask.squeeze(-1)).sum() / n_active

        self.q1_opt.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_opt.step()

        # ---- Actor ----
        pi_s, log_pi_s = self.policy(s)
        q1_s = self.q1(s)
        q2_s = self.q2(s)
        min_q_s = torch.min(q1_s, q2_s)
        alpha_d2 = self.alpha.detach()[:, None, None]
        actor_per_agent = (pi_s * (alpha_d2 * log_pi_s - min_q_s)).sum(dim=-1).mean(dim=-1)  # [N]
        actor_loss = (actor_per_agent * mask.squeeze(-1)).sum() / n_active

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        # ---- Alpha ----
        entropy = (pi_s * log_pi_s).sum(dim=-1).detach()          # [N, B]
        entropy_per_agent = -entropy.mean(dim=-1)                  # [N]  (正 entropy)
        alpha_per_agent = self.alpha * (entropy_per_agent - self.target_entropy)  # [N]
        alpha_loss = (alpha_per_agent * mask.squeeze(-1)).sum() / n_active

        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        self.soft_update()

        metrics = {
            "q1_loss": q1_loss.detach(),
            "q2_loss": q2_loss.detach(),
            "actor_loss": actor_loss.detach(),
        }
        per_agent = {
            "q1_loss": q1_mse.detach(),
            "q2_loss": q2_mse.detach(),
            "actor_loss": actor_per_agent.detach(),
            "alpha": self.alpha.detach(),
            "entropy": entropy_per_agent.detach(),
        }
        return metrics, per_agent

    def save_agent(self, agent_idx: int, path: str) -> None:
        """从 BatchedMLP 中切片保存单个 agent 的权重，格式与 DiscreteSACAgent 兼容。"""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)

        def slice_sd(module, idx):
            return {k: v[idx].clone() for k, v in module.state_dict().items()}

        torch.save({
            "actor": slice_sd(self.actor, agent_idx),
            "q1": slice_sd(self.q1, agent_idx),
            "q2": slice_sd(self.q2, agent_idx),
            "q1_t": slice_sd(self.q1_t, agent_idx),
            "q2_t": slice_sd(self.q2_t, agent_idx),
            "log_alpha": self.log_alpha[agent_idx].detach().cpu().numpy().reshape(-1),
        }, path)

