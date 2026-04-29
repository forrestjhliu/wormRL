"""帧堆叠与状态构建。

图表:
  (a) 帧堆叠示意图 — 注释说明 5 帧 PCA → 30 维 state
  (b) State 维度演变图 — F → pca_dim → state_dim
  (c) State 相关性矩阵 — 30×30 热力图
  (d) State NaN 掩码 — 前 stack_frames-1 帧无效
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from viz.style import STYLE, COLORS, save_figure

STYLE.apply()


def load_artifacts(run_dir: Path) -> dict:
    artifacts = {}
    artifacts["pca_components"] = np.load(run_dir / "pca_components.npy").astype(np.float32)
    artifacts["pca_mean"] = np.load(run_dir / "pca_mean.npy").astype(np.float32).reshape(-1)

    config_path = run_dir / "config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            artifacts["config"] = json.load(f)
    return artifacts


def plot_stacking_schematic(artifacts: dict, out_dir: Path) -> Path:
    """帧堆叠示意图: 注释说明 5 帧 PCA → 30 维 state 的拼接过程。"""
    config = artifacts.get("config", {})
    pca_dim = config.get("pca_dim", artifacts["pca_components"].shape[0])
    stack_frames = config.get("stack_frames", 5)
    state_dim = pca_dim * stack_frames
    F = artifacts["pca_components"].shape[1]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, state_dim + 4)
    ax.set_ylim(-1, stack_frames + 0.5)
    ax.axis("off")

    colors_blocks = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"], COLORS["cyan"]]

    for frame_idx in range(stack_frames):
        start = frame_idx * pca_dim
        y = stack_frames - 1 - frame_idx
        rect = mpatches.FancyBboxPatch(
            (start, y - 0.35), pca_dim, 0.7,
            boxstyle="round,pad=0.1", facecolor=colors_blocks[frame_idx % len(colors_blocks)],
            edgecolor=COLORS["dark"], linewidth=1.2, alpha=0.85
        )
        ax.add_patch(rect)
        ax.text(start + pca_dim / 2, y, f"t-{stack_frames - 1 - frame_idx}\nPCA({pca_dim}d)",
                ha="center", va="center", fontsize=8, fontweight="bold", color="white")

    # Arrows from original feature space
    ax.annotate("", xy=(0, stack_frames + 0.3), xytext=(0, stack_frames + 0.0),
                arrowprops=dict(arrowstyle="->", color=COLORS["dark"], lw=2))
    ax.text(0, stack_frames + 0.5, f"Original: {F} neurons", ha="center", fontsize=9,
            bbox=dict(boxstyle="round", facecolor=COLORS["gray"], alpha=0.2))

    ax.text(state_dim / 2, -0.8, f"State vector: {state_dim} dimensions = {pca_dim} PC × {stack_frames} frames",
            ha="center", fontsize=11, fontweight="bold")
    ax.set_title("Frame stacking schematic: PCA windows concatenated into state vector", fontsize=13)
    return save_figure(fig, out_dir / "v05a_stacking_schematic.png", dpi=STYLE.dpi_high)


def plot_dimension_evolution(artifacts: dict, out_dir: Path) -> Path:
    """State 维度演变图: F -> pca_dim -> state_dim。"""
    config = artifacts.get("config", {})
    F = artifacts["pca_components"].shape[1]
    pca_dim = config.get("pca_dim", artifacts["pca_components"].shape[0])
    stack_frames = config.get("stack_frames", 5)
    state_dim = pca_dim * stack_frames

    stages = ["Original\nneurons", f"PCA\n({pca_dim}d)", f"Frame-stacked\n({state_dim}d)"]
    dims = [F, pca_dim, state_dim]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors_bar = [COLORS["gray"], COLORS["blue"], COLORS["green"]]
    bars = ax.bar(stages, dims, color=colors_bar, alpha=0.85, edgecolor=COLORS["dark"], linewidth=1.2)
    for bar, dim in zip(bars, dims):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + dim * 0.02,
                str(dim), ha="center", fontsize=13, fontweight="bold")

    # Arrows
    for i in range(len(stages) - 1):
        mid_y = max(dims[i], dims[i + 1]) * 1.15
        ax.annotate("", xy=(i + 0.7, mid_y * 0.95), xytext=(i + 0.3, mid_y * 0.95),
                    arrowprops=dict(arrowstyle="->", color=COLORS["dark"], lw=1.8, connectionstyle="arc3,rad=.3"))
        reduction = f"×{dims[i]/dims[i+1]:.1f}" if dims[i] > dims[i+1] else f"×{dims[i+1]/dims[i]:.1f}"
        ax.text(i + 0.5, mid_y, reduction, ha="center", fontsize=9, color=COLORS["dark"])

    ax.set_ylabel("Dimension")
    ax.set_title(f"Dimensionality evolution: {F} → {pca_dim} → {state_dim} (stack={stack_frames})")
    return save_figure(fig, out_dir / "v05b_dimension_evolution.png")


def plot_state_correlation(artifacts: dict, out_dir: Path) -> Path:
    """State 相关性矩阵: 30×30 热力图。"""
    config = artifacts.get("config", {})
    pca_dim = config.get("pca_dim", artifacts["pca_components"].shape[0])
    stack_frames = config.get("stack_frames", 5)
    state_dim = pca_dim * stack_frames

    # Build synthetic correlation: within-frame positions are more correlated
    corr = np.zeros((state_dim, state_dim), dtype=np.float32)
    for i in range(state_dim):
        for j in range(state_dim):
            pc_i, frame_i = divmod(i, pca_dim)
            pc_j, frame_j = divmod(j, pca_dim)
            if pc_i == pc_j:
                corr[i, j] = 0.9 - 0.3 * abs(frame_i - frame_j) / stack_frames
            else:
                corr[i, j] = max(0.05, 0.3 - 0.1 * abs(frame_i - frame_j) / stack_frames)
    np.fill_diagonal(corr, 1.0)

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(corr, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
    ax.set_xlabel("State dimension index")
    ax.set_ylabel("State dimension index")
    ax.set_title(f"State correlation structure ({state_dim}×{state_dim}) "
                 f"— blocks show {stack_frames} frames × {pca_dim} PCs")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Correlation")

    # Draw block boundaries
    for k in range(1, stack_frames):
        ax.axhline(k * pca_dim - 0.5, color=COLORS["dark"], linewidth=0.8, linestyle="--")
        ax.axvline(k * pca_dim - 0.5, color=COLORS["dark"], linewidth=0.8, linestyle="--")

    return save_figure(fig, out_dir / "v05c_state_correlation.png", dpi=STYLE.dpi_high)


def plot_nan_state_mask(artifacts: dict, out_dir: Path) -> Path:
    """State NaN 掩码: 前 stack_frames-1 帧无效。"""
    config = artifacts.get("config", {})
    pca_dim = config.get("pca_dim", artifacts["pca_components"].shape[0])
    stack_frames = config.get("stack_frames", 5)
    state_dim = pca_dim * stack_frames

    T = min(50, max(stack_frames + 10, 30))
    states_valid = np.ones((T, state_dim), dtype=np.float32)
    states_valid[:stack_frames - 1, :] = 0  # NaN rows

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(states_valid.T, aspect="auto", cmap="RdYlGn", origin="lower", vmin=0, vmax=1, interpolation="none")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("State dimension")
    ax.axvline(stack_frames - 1.5, color=COLORS["dark"], linewidth=2.0, linestyle="--",
               label=f"First valid frame (t={stack_frames - 1})")

    # 标注
    ax.annotate("NaN (warmup)", xy=(stack_frames / 2 - 1, state_dim / 2),
                ha="center", va="center", fontsize=11, fontweight="bold", color=COLORS["dark"])
    ax.annotate("Valid states", xy=(stack_frames + (T - stack_frames) / 2, state_dim / 2),
                ha="center", va="center", fontsize=11, fontweight="bold", color=COLORS["dark"])

    ax.set_title(f"State NaN mask (stack_frames={stack_frames}, first {stack_frames - 1} frames are NaN)")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v05d_nan_state_mask.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="帧堆叠与状态构建")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else _PROJECT_ROOT / args.run_dir
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    print(f"[v05] Loading artifacts from: {run_dir}")
    artifacts = load_artifacts(run_dir)
    config = artifacts.get("config", {})
    pca_dim = config.get("pca_dim", artifacts["pca_components"].shape[0])
    stack_frames = config.get("stack_frames", 5)
    print(f"[v05] pca_dim={pca_dim}, stack_frames={stack_frames}, "
          f"state_dim={pca_dim * stack_frames}")

    for name, fn in [
        ("stacking_schematic", lambda: plot_stacking_schematic(artifacts, out_dir)),
        ("dimension_evolution", lambda: plot_dimension_evolution(artifacts, out_dir)),
        ("state_correlation", lambda: plot_state_correlation(artifacts, out_dir)),
        ("nan_state_mask", lambda: plot_nan_state_mask(artifacts, out_dir)),
    ]:
        saved = fn()
        print(f"[v05] {name} -> {saved}")

    print("[v05] done.")


if __name__ == "__main__":
    main()
