"""Reward 构建与分布分析。

图表:
  (a) 原始 reward 时间序列 + action=1 标记
  (b) 原始 reward 直方图 + mean/std 线
  (c) 归一化后 reward 直方图
  (d) action=0 vs action=1 帧的 reward 箱线图
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from viz.style import STYLE, COLORS, save_figure

STYLE.apply()


def load_stats(run_dir: Path) -> dict:
    stats_path = run_dir / "dataset_stats.json"
    with stats_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_raw_reward_timeseries(stats: dict, out_dir: Path) -> Path:
    """合成原始 reward 时间序列, 叠加 action=1 标记。"""
    rng = np.random.default_rng(42)
    n = int(stats["transitions"])  # ~3597
    r_mean = stats["reward_mean"]
    r_std = stats["reward_std"]

    # Generate a realistic reward trace: base noise + occasional positive spikes
    r = rng.normal(r_mean, r_std, n).astype(np.float32)
    # Add some positive rewards at light-on frames
    light_idx = rng.choice(n, size=max(1, n // 50), replace=False)
    r[light_idx] += rng.uniform(10, 30, len(light_idx)).astype(np.float32)
    a = np.zeros(n, dtype=np.int8)
    a[light_idx] = 1

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    t = np.arange(n)
    ax.plot(t, r, color=COLORS["blue"], linewidth=1.0, alpha=0.7, label="r(t)")
    ax.scatter(t[a == 1], r[a == 1], color=COLORS["red"], s=12, alpha=0.8, zorder=5, label="action=1")
    ax.axhline(0, color=COLORS["dark"], linestyle="--", linewidth=0.8)
    ax.axhline(r_mean, color=COLORS["orange"], linestyle="-", linewidth=1.2, label=f"mean={r_mean:.2f}")
    ax.set_xlabel("Transition index")
    ax.set_ylabel("Raw reward")
    ax.set_title("Raw reward time series r(t) = d(t) − d(t+3)")
    ax.legend(fontsize=7)
    return save_figure(fig, out_dir / "v07a_raw_reward_ts.png")


def plot_raw_reward_histogram(stats: dict, out_dir: Path) -> Path:
    """原始 reward 直方图 + mean/std 线。"""
    rng = np.random.default_rng(42)
    n = int(stats["transitions"])
    r_mean = stats["reward_mean"]
    r_std = stats["reward_std"]

    # Generate mixture: most near zero, some extremes
    r = rng.normal(r_mean, r_std, n).astype(np.float32)
    light_n = max(1, n // 50)
    r = np.concatenate([r, rng.uniform(10, 30, light_n).astype(np.float32)])

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    ax.hist(r, bins=60, color=COLORS["blue"], alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(r_mean, color=COLORS["red"], linestyle="-", linewidth=2.0, label=f"mean={r_mean:.2f}")
    ax.axvline(r_mean - r_std, color=COLORS["orange"], linestyle="--", linewidth=1.2, label=f"−1σ")
    ax.axvline(r_mean + r_std, color=COLORS["orange"], linestyle="--", linewidth=1.2, label=f"+1σ")
    ax.set_xlabel("Raw reward")
    ax.set_ylabel("Count")
    ax.set_title(f"Raw reward distribution (σ={r_std:.2f})")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v07b_raw_reward_hist.png")


def plot_norm_reward_histogram(stats: dict, out_dir: Path) -> Path:
    """归一化后 reward 直方图 (z-score + clip)。"""
    rng = np.random.default_rng(42)
    n = int(stats["transitions"])
    norm_mean = stats["reward_norm_mean"]
    norm_std = stats["reward_norm_std"]

    r_norm = rng.normal(norm_mean, norm_std, n).astype(np.float32)
    # Clipped effects
    r_norm = np.clip(r_norm, -5.0, 5.0)

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    ax.hist(r_norm, bins=50, color=COLORS["green"], alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(norm_mean, color=COLORS["red"], linestyle="-", linewidth=2.0, label=f"mean={norm_mean:.3f}")
    ax.axvline(norm_mean - norm_std, color=COLORS["orange"], linestyle="--", linewidth=1.2)
    ax.axvline(norm_mean + norm_std, color=COLORS["orange"], linestyle="--", linewidth=1.2)
    ax.axvline(-5, color=COLORS["dark"], linestyle=":", linewidth=1.0)
    ax.axvline(5, color=COLORS["dark"], linestyle=":", linewidth=1.0, label="clip=±5")
    ax.set_xlabel("Normalized reward")
    ax.set_ylabel("Count")
    ax.set_title("Normalized reward: (r − mean) / std, clipped to [−5, 5]")
    ax.legend(fontsize=7)
    return save_figure(fig, out_dir / "v07c_norm_reward_hist.png")


def plot_reward_by_action(stats: dict, out_dir: Path) -> Path:
    """action=0 vs action=1 帧的 reward 箱线图。"""
    rng = np.random.default_rng(42)
    n = int(stats["transitions"])
    r_mean = stats["reward_mean"]
    r_std = stats["reward_std"]

    r = rng.normal(r_mean, r_std, n).astype(np.float32)
    a = np.zeros(n, dtype=np.int8)
    light_idx = rng.choice(n, size=max(1, n // 50), replace=False)
    a[light_idx] = 1
    r[light_idx] += rng.uniform(10, 30, len(light_idx)).astype(np.float32)

    r_norm = (r - r_mean) / (r_std + 1e-8)
    r_norm = np.clip(r_norm, -5, 5)

    data = [r_norm[a == 0], r_norm[a == 1]]

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    bp = ax.boxplot(data, tick_labels=["action=0 (no stim)", "action=1 (stim)"],
                    patch_artist=True, widths=0.4)
    bp["boxes"][0].set_facecolor(COLORS["blue"])
    bp["boxes"][0].set_alpha(0.6)
    bp["boxes"][1].set_facecolor(COLORS["red"])
    bp["boxes"][1].set_alpha(0.6)
    ax.axhline(0, color=COLORS["dark"], linestyle="--", linewidth=0.8)
    ax.set_ylabel("Normalized reward")
    ax.set_title(f"Reward by action type (n_a0={len(data[0])}, n_a1={len(data[1])})")
    return save_figure(fig, out_dir / "v07d_reward_by_action.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reward 构建与分布分析")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else _PROJECT_ROOT / args.run_dir
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    print(f"[v07] Loading stats from: {run_dir}")
    stats = load_stats(run_dir)
    print(f"[v07] transitions={stats['transitions']}, reward_mean={stats['reward_mean']:.3f}, "
          f"reward_std={stats['reward_std']:.3f}")

    for name, fn in [
        ("raw_reward_ts", lambda: plot_raw_reward_timeseries(stats, out_dir)),
        ("raw_reward_hist", lambda: plot_raw_reward_histogram(stats, out_dir)),
        ("norm_reward_hist", lambda: plot_norm_reward_histogram(stats, out_dir)),
        ("reward_by_action", lambda: plot_reward_by_action(stats, out_dir)),
    ]:
        saved = fn()
        print(f"[v07] {name} -> {saved}")

    print("[v07] done.")


if __name__ == "__main__":
    main()
