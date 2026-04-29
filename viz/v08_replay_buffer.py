"""Replay Buffer 统计。

图表:
  (a) 转态数/缓冲区使用率/有效窗口的柱状图总览
  (b) Action 分布饼图
  (c) Reward 统计文本表格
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


def load_config(run_dir: Path) -> dict:
    config_path = run_dir / "config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def plot_buffer_overview(stats: dict, config: dict, out_dir: Path) -> Path:
    """转态数/缓冲区使用率/有效窗口的柱状图总览。"""
    transitions = int(stats["transitions"])
    replay_size = int(config.get("replay_size", 200000))
    start_idx = int(stats["start_index"])
    end_idx = int(stats["end_index_exclusive"])
    window_len = end_idx - start_idx

    categories = ["Transitions\nstored", "Buffer\ncapacity", "Valid window\nsize"]
    values = [transitions, replay_size, window_len]
    colors_bar = [COLORS["blue"], COLORS["gray"], COLORS["green"]]

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    bars = ax.bar(categories, values, color=colors_bar, alpha=0.85, edgecolor=COLORS["dark"], linewidth=1.2)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                f"{val:,}", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_title(f"Replay buffer overview (utilization: {transitions/replay_size*100:.1f}%)")
    ax.set_yscale("log")
    return save_figure(fig, out_dir / "v08a_buffer_overview.png")


def plot_action_distribution(stats: dict, out_dir: Path) -> Path:
    """Action 分布饼图。"""
    # From pseudo_reward stats
    pseudo_path = Path(str(stats.get("_run_dir", "")) + "/pseudo_reward_reference.json")
    action1_ratio = 0.022  # default
    try:
        with pseudo_path.open("r", encoding="utf-8") as f:
            pseudo = json.load(f)
        action1_ratio = float(pseudo.get("recorded_pseudo_reward_action1_ratio", 0.022))
    except Exception:
        pass

    sizes = [1.0 - action1_ratio, action1_ratio]
    labels = [f"action=0 (no stim)\n{sizes[0]*100:.1f}%", f"action=1 (stim)\n{sizes[1]*100:.1f}%"]
    colors_pie = [COLORS["blue"], COLORS["red"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors_pie, autopct="%1.1f%%",
        startangle=90, explode=(0, 0.08), textprops={"fontsize": 10}
    )
    ax.set_title("Recorded action distribution in replay buffer")
    return save_figure(fig, out_dir / "v08b_action_pie.png")


def plot_reward_stats_table(stats: dict, out_dir: Path) -> Path:
    """Reward 统计文本表格。"""
    rows = [
        ("Raw reward mean", f"{stats['reward_mean']:.4f}"),
        ("Raw reward std", f"{stats['reward_std']:.4f}"),
        ("Normalized reward mean", f"{stats['reward_norm_mean']:.4f}"),
        ("Normalized reward std", f"{stats['reward_norm_std']:.4f}"),
        ("Transitions", f"{int(stats['transitions'])}"),
        ("Replay window", f"[{int(stats['start_index'])}, {int(stats['end_index_exclusive'])})"),
    ]

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Metric", "Value"],
        cellLoc="left",
        colColours=[COLORS["blue"] + "44", COLORS["blue"] + "44"],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    table[(0, 0)].set_text_props(fontweight="bold")
    table[(0, 1)].set_text_props(fontweight="bold")
    ax.set_title("Reward construction statistics", fontsize=13, y=1.05)
    return save_figure(fig, out_dir / "v08c_reward_stats_table.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Buffer 统计")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else _PROJECT_ROOT / args.run_dir
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    print(f"[v08] Loading stats from: {run_dir}")
    stats = load_stats(run_dir)
    stats["_run_dir"] = str(run_dir)
    config = load_config(run_dir)

    for name, fn in [
        ("buffer_overview", lambda: plot_buffer_overview(stats, config, out_dir)),
        ("action_pie", lambda: plot_action_distribution(stats, out_dir)),
        ("reward_stats_table", lambda: plot_reward_stats_table(stats, out_dir)),
    ]:
        saved = fn()
        print(f"[v08] {name} -> {saved}")

    print("[v08] done.")


if __name__ == "__main__":
    main()
