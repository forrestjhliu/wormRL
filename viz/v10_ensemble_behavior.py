"""Ensemble 推理行为。

图表:
  (a) 每 agent 的 mean p(action=1) 直方图 + ensemble mean 线
  (b) 早停时间线水平条形图
  (c) 每 agent 的 p(action=1) 箱线图
  (d) Agent 间 p(action=1) 相关性热力图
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


def load_data(run_dir: Path) -> tuple:
    records = []
    log_path = run_dir / "train_log.jsonl"
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            for k, v in d.items():
                if isinstance(v, float) and np.isnan(v):
                    d[k] = np.nan
            records.append(d)

    with (run_dir / "agent_stop_summary.json").open("r", encoding="utf-8") as f:
        agent_stop = json.load(f)

    with (run_dir / "ensemble_summary.json").open("r", encoding="utf-8") as f:
        ensemble_summary = json.load(f)

    return records, agent_stop, ensemble_summary


def plot_mean_prob_distribution(records: list, ensemble_summary: dict, out_dir: Path) -> Path:
    """每 agent 的 mean p(action=1) 直方图 + ensemble mean 线。"""
    # Get last eval for each agent
    agent_last_prob = {}
    for r in records:
        agent_last_prob[r["agent"]] = r.get("mean_prob_action1", 0.0)

    probs = list(agent_last_prob.values())
    ensemble_mean = ensemble_summary.get("ensemble_mean_prob_action1", np.mean(probs))

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    ax.hist(probs, bins=min(15, len(probs)), color=COLORS["blue"], alpha=0.8,
            edgecolor="white", linewidth=0.5)
    ax.axvline(ensemble_mean, color=COLORS["red"], linestyle="-", linewidth=2.0,
               label=f"Ensemble mean = {ensemble_mean:.4f}")
    ax.axvline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1.2,
               label="threshold = 0.5")
    ax.set_xlabel("Mean p(action=1)")
    ax.set_ylabel("Agent count")
    ax.set_title(f"Per-agent mean p(action=1) distribution (N={len(probs)})")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v10a_mean_prob_hist.png")


def plot_stop_timeline(agent_stop: list, out_dir: Path) -> Path:
    """早停时间线水平条形图。"""
    agents = sorted(agent_stop, key=lambda a: a["stop_step"])
    ids = [a["agent"] for a in agents]
    steps = [a["stop_step"] for a in agents]

    fig, ax = plt.subplots(figsize=(10, max(5, len(ids) * 0.35)))
    colors_bar = [COLORS["green"] if a.get("early_stopped") else COLORS["blue"] for a in agents]
    bars = ax.barh(np.arange(len(ids)), steps, color=colors_bar, alpha=0.85, edgecolor="none")
    ax.set_yticks(np.arange(len(ids)))
    ax.set_yticklabels([f"Agent {i}" for i in ids])
    ax.set_xlabel("Training step at stop")
    ax.set_title(f"Training duration per agent (green=early_stop, blue=full_run)")

    # Annotate max
    max_step = max(steps)
    ax.axvline(max_step, color=COLORS["gray"], linestyle=":", linewidth=1.0)
    for i, s in enumerate(steps):
        ax.text(s + max_step * 0.01, i, f"{s}", va="center", fontsize=8)
    return save_figure(fig, out_dir / "v10b_stop_timeline.png")


def plot_prob_boxplot(records: list, out_dir: Path) -> Path:
    """每 agent 的 p(action=1) 箱线图。"""
    agent_probs = defaultdict(list)
    for r in records:
        agent_probs[r["agent"]].append(r.get("mean_prob_action1", 0.0))

    agent_ids = sorted(agent_probs.keys())
    data = [agent_probs[a] for a in agent_ids]

    fig, ax = plt.subplots(figsize=(max(8, len(agent_ids) * 0.4), 5))
    bp = ax.boxplot(data, tick_labels=[f"{a}" for a in agent_ids], patch_artist=True, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor(COLORS["blue"])
        patch.set_alpha(0.6)
    ax.axhline(0.5, color=COLORS["red"], linestyle="--", linewidth=1.5, label="threshold=0.5")
    ax.set_xlabel("Agent ID")
    ax.set_ylabel("p(action=1)")
    ax.set_title("Per-agent p(action=1) distribution over eval steps")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v10c_prob_boxplot.png")


def plot_agent_correlation(records: list, out_dir: Path) -> Path:
    """Agent 间 p(action=1) 相关性热力图。"""
    # Build per-agent probability time series across eval steps
    agent_probs = defaultdict(lambda: defaultdict(float))
    for r in records:
        agent_probs[r["agent"]][r["step"]] = r.get("mean_prob_action1", 0.0)

    agent_ids = sorted(agent_probs.keys())
    # Find common steps
    all_steps = set()
    for a in agent_ids:
        all_steps.update(agent_probs[a].keys())
    common_steps = sorted(all_steps)

    # Build matrix [N_agents, N_steps]
    n_agents = len(agent_ids)
    if n_agents < 2:
        print("[v10] Skip correlation: need at least 2 agents")
        return Path()

    mat = np.zeros((n_agents, len(common_steps)), dtype=np.float32)
    for i, a in enumerate(agent_ids):
        for j, s in enumerate(common_steps):
            mat[i, j] = agent_probs[a].get(s, np.nan)

    # Compute pairwise correlation
    corr = np.zeros((n_agents, n_agents), dtype=np.float32)
    for i in range(n_agents):
        for j in range(n_agents):
            valid = np.isfinite(mat[i]) & np.isfinite(mat[j])
            if valid.sum() >= 3:
                corr[i, j] = np.corrcoef(mat[i][valid], mat[j][valid])[0, 1]
            else:
                corr[i, j] = 0

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
    ax.set_xticks(np.arange(n_agents))
    ax.set_yticks(np.arange(n_agents))
    ax.set_xticklabels([f"{a}" for a in agent_ids], fontsize=7)
    ax.set_yticklabels([f"{a}" for a in agent_ids], fontsize=7)
    ax.set_xlabel("Agent ID")
    ax.set_ylabel("Agent ID")
    ax.set_title(f"Agent p(action=1) correlation matrix ({n_agents}×{n_agents})")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Pearson r")
    return save_figure(fig, out_dir / "v10d_agent_correlation.png", dpi=STYLE.dpi_high)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble 推理行为")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else _PROJECT_ROOT / args.run_dir
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    print(f"[v10] Loading data from: {run_dir}")
    records, agent_stop, ensemble_summary = load_data(run_dir)
    print(f"[v10] records={len(records)}, agents={len(agent_stop)}")

    for name, fn in [
        ("mean_prob_hist", lambda: plot_mean_prob_distribution(records, ensemble_summary, out_dir)),
        ("stop_timeline", lambda: plot_stop_timeline(agent_stop, out_dir)),
        ("prob_boxplot", lambda: plot_prob_boxplot(records, out_dir)),
        ("agent_correlation", lambda: plot_agent_correlation(records, out_dir)),
    ]:
        result = fn()
        if isinstance(result, Path):
            print(f"[v10] {name} -> {result}")

    print("[v10] done.")


if __name__ == "__main__":
    main()
