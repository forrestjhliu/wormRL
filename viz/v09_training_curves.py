"""训练收敛曲线。

图表:
  (a) Ensemble 范围 (mean±std) 的 Q1/Q2/Actor loss 曲线
  (b) 每 agent 早停步数分布直方图
  (c) 每 agent 收敛分数轨迹
  (d) 每 agent Entropy 轨迹 + target_entropy 参考线
  (e) Soft/Hard pseudo-reward lift 轨迹
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from viz.style import STYLE, COLORS, get_color, save_figure

STYLE.apply()


def load_train_log(run_dir: Path) -> list:
    """读取 train_log.jsonl, 返回每行的 dict 列表。"""
    records = []
    log_path = run_dir / "train_log.jsonl"
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            # Convert NaN strings back
            for k, v in d.items():
                if isinstance(v, float) and np.isnan(v):
                    d[k] = np.nan
            records.append(d)
    return records


def load_agent_stop(run_dir: Path) -> list:
    path = run_dir / "agent_stop_summary.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_config(run_dir: Path) -> dict:
    path = run_dir / "config.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_ensemble_loss(records: list, out_dir: Path) -> Path:
    """Ensemble 范围 (mean±std) 的 Q1/Q2/Actor loss 曲线。"""
    step_groups = defaultdict(list)
    for r in records:
        step_groups[r["step"]].append(r)

    steps = sorted(step_groups.keys())
    s_list = []
    q1_mean, q1_std = [], []
    q2_mean, q2_std = [], []
    actor_mean, actor_std = [], []

    for s in steps:
        group = step_groups[s]
        q1_vals = [r["q1_loss"] for r in group if np.isfinite(r["q1_loss"])]
        q2_vals = [r["q2_loss"] for r in group if np.isfinite(r["q2_loss"])]
        actor_vals = [abs(r["actor_loss"]) for r in group if np.isfinite(r["actor_loss"])]
        if q1_vals:
            s_list.append(s)
            q1_mean.append(np.mean(q1_vals))
            q1_std.append(np.std(q1_vals))
            q2_mean.append(np.mean(q2_vals))
            q2_std.append(np.std(q2_vals))
            actor_mean.append(np.mean(actor_vals))
            actor_std.append(np.std(actor_vals))

    s_arr = np.array(s_list)
    fig, ax = plt.subplots(figsize=STYLE.figsize_medium)

    def plot_band(x, mean, std, color, label):
        mean = np.array(mean)
        std = np.array(std)
        ax.plot(x, mean, color=color, linewidth=1.8, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12)

    plot_band(s_arr, q1_mean, q1_std, COLORS["blue"], "Q1 loss")
    plot_band(s_arr, q2_mean, q2_std, COLORS["orange"], "Q2 loss")
    plot_band(s_arr, actor_mean, actor_std, COLORS["green"], "|actor loss|")

    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_title(f"Ensemble loss curves (mean ± 1σ across agents)")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v09a_ensemble_loss.png")


def plot_stop_steps(agent_stop: list, out_dir: Path) -> Path:
    """每 agent 早停步数分布直方图。"""
    stop_steps = [a["stop_step"] for a in agent_stop]
    n_agents = len(stop_steps)

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    ax.hist(stop_steps, bins=min(20, n_agents), color=COLORS["purple"], alpha=0.8,
            edgecolor="white", linewidth=0.5)
    ax.axvline(np.mean(stop_steps), color=COLORS["red"], linestyle="--", linewidth=1.5,
               label=f"mean={np.mean(stop_steps):.0f}")
    ax.set_xlabel("Stop step")
    ax.set_ylabel("Agent count")
    ax.set_title(f"Early-stop step distribution (N={n_agents})")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v09b_stop_steps.png")


def plot_convergence_scores(records: list, agent_stop: list, out_dir: Path) -> Path:
    """每 agent 收敛分数轨迹。"""
    agent_stop_steps = {a["agent"]: a["stop_step"] for a in agent_stop}
    agent_data = defaultdict(lambda: {"steps": [], "scores": []})
    for r in records:
        agent = r["agent"]
        if np.isfinite(r.get("convergence_score", np.nan)):
            agent_data[agent]["steps"].append(r["step"])
            agent_data[agent]["scores"].append(r["convergence_score"])

    config_path = Path(str(out_dir) + "/../../runs_discrete_sac/config.json")
    threshold = 0.216  # default es threshold

    fig, ax = plt.subplots(figsize=STYLE.figsize_medium)
    n_agents = len(agent_data)
    for agent_id in sorted(agent_data.keys()):
        d = agent_data[agent_id]
        color = get_color(agent_id)
        alpha = 0.5 if n_agents > 10 else 0.8
        ax.plot(d["steps"], d["scores"], color=color, linewidth=0.8, alpha=alpha,
                label=f"Agent {agent_id}" if n_agents <= 10 else None)

    ax.axhline(threshold, color=COLORS["red"], linestyle="--", linewidth=1.5,
               label=f"threshold≈{threshold:.2f}")
    if n_agents <= 10:
        ax.legend(fontsize=6, loc="upper right")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Convergence score")
    ax.set_title(f"Convergence score trajectories ({n_agents} agents)")
    return save_figure(fig, out_dir / "v09c_convergence_scores.png")


def plot_entropy_trajectories(records: list, config: dict, out_dir: Path) -> Path:
    """每 agent Entropy 轨迹 + target_entropy 参考线。"""
    target_entropy = float(config.get("target_entropy", 0.45))
    agent_data = defaultdict(lambda: {"steps": [], "entropy": []})
    for r in records:
        agent = r["agent"]
        if np.isfinite(r.get("entropy", np.nan)):
            agent_data[agent]["steps"].append(r["step"])
            agent_data[agent]["entropy"].append(r["entropy"])

    fig, ax = plt.subplots(figsize=STYLE.figsize_medium)
    n_agents = len(agent_data)
    for agent_id in sorted(agent_data.keys()):
        d = agent_data[agent_id]
        color = get_color(agent_id)
        alpha = 0.5 if n_agents > 10 else 0.8
        ax.plot(d["steps"], d["entropy"], color=color, linewidth=0.8, alpha=alpha)

    ax.axhline(target_entropy, color=COLORS["brown"], linestyle="--", linewidth=1.8,
               label=f"target entropy = {target_entropy}")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Entropy")
    ax.set_title(f"Entropy trajectories ({n_agents} agents)")
    ax.legend(fontsize=9)
    return save_figure(fig, out_dir / "v09d_entropy_trajectories.png")


def plot_pseudo_reward_lift(records: list, out_dir: Path) -> Path:
    """Soft/Hard pseudo-reward lift 轨迹。"""
    agent_data = defaultdict(lambda: {"steps": [], "soft": [], "hard": []})
    for r in records:
        agent = r["agent"]
        if np.isfinite(r.get("pseudo_reward_soft_lift", np.nan)):
            agent_data[agent]["steps"].append(r["step"])
            agent_data[agent]["soft"].append(r["pseudo_reward_soft_lift"])
            agent_data[agent]["hard"].append(r["pseudo_reward_hard_lift"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    n_agents = len(agent_data)

    for agent_id in sorted(agent_data.keys()):
        d = agent_data[agent_id]
        color = get_color(agent_id)
        alpha = 0.5 if n_agents > 10 else 0.8
        ax1.plot(d["steps"], d["soft"], color=color, linewidth=0.8, alpha=alpha)
        ax2.plot(d["steps"], d["hard"], color=color, linewidth=0.8, alpha=alpha)

    ax1.axhline(0, color=COLORS["dark"], linewidth=0.8, linestyle="--")
    ax2.axhline(0, color=COLORS["dark"], linewidth=0.8, linestyle="--")
    ax1.set_ylabel("Soft lift")
    ax2.set_ylabel("Hard lift")
    ax2.set_xlabel("Training step")
    ax1.set_title(f"Pseudo-reward soft lift ({n_agents} agents)")
    ax2.set_title(f"Pseudo-reward hard lift ({n_agents} agents)")
    fig.tight_layout()
    return save_figure(fig, out_dir / "v09e_pseudo_reward_lift.png", dpi=STYLE.dpi_high)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练收敛曲线")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else _PROJECT_ROOT / args.run_dir
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    print(f"[v09] Loading training data from: {run_dir}")
    records = load_train_log(run_dir)
    agent_stop = load_agent_stop(run_dir)
    config = load_config(run_dir)
    print(f"[v09] records={len(records)}, agents_stopped={len(agent_stop)}")

    for name, fn in [
        ("ensemble_loss", lambda: plot_ensemble_loss(records, out_dir)),
        ("stop_steps", lambda: plot_stop_steps(agent_stop, out_dir)),
        ("convergence_scores", lambda: plot_convergence_scores(records, agent_stop, out_dir)),
        ("entropy_trajectories", lambda: plot_entropy_trajectories(records, config, out_dir)),
        ("pseudo_reward_lift", lambda: plot_pseudo_reward_lift(records, out_dir)),
    ]:
        saved = fn()
        print(f"[v09] {name} -> {saved}")

    print("[v09] done.")


if __name__ == "__main__":
    main()
