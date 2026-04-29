"""原始钙成像信号总览。

图表:
  (a) 全神经元热力图 (T, F)
  (b) 代表性神经元时序轨迹
  (c) 光刺激区间叠加
  (d) 缺失值二值掩码图
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 项目根路径
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from sac.data_utils import load_h5
from sac.config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
from viz.style import STYLE, COLORS, get_color, save_figure, add_light_regions

STYLE.apply()


def _ensure_outputs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def plot_heatmap(ratio: np.ndarray, out_dir: Path) -> Path:
    """全神经元热力图 (T, F)，NaN 显示为白色。"""
    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    masked = np.ma.masked_invalid(ratio)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad("white")
    im = ax.imshow(
        masked.T,
        aspect="auto",
        cmap=cmap,
        origin="lower",
        interpolation="none",
    )
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Neuron index")
    ax.set_title(f"Raw calcium signals — (T={ratio.shape[0]}, F={ratio.shape[1]})")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Signal intensity")
    return save_figure(fig, out_dir / "v01a_heatmap.png")


def plot_traces(ratio: np.ndarray, out_dir: Path, n_neurons: int = 6) -> Path:
    """代表性神经元时序轨迹。"""
    _, F = ratio.shape
    rng = np.random.default_rng(42)
    idxs = sorted(rng.choice(F, size=min(n_neurons, F), replace=False))

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    for i, idx in enumerate(idxs):
        col = get_color(i)
        ax.plot(np.arange(len(ratio)), ratio[:, idx], color=col, linewidth=STYLE.linewidth_thin, label=f"Neuron {idx}")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Signal")
    ax.set_title(f"Representative neuron traces ({n_neurons}/{F})")
    ax.legend(fontsize=7, loc="upper right")
    return save_figure(fig, out_dir / "v01b_traces.png")


def plot_light_overlay(ratio: np.ndarray, e: np.ndarray, out_dir: Path) -> Path:
    """光刺激区间叠加在某神经元上。"""
    pick_idx = np.argmax(np.nanmean(ratio, axis=0)) if ratio.shape[1] > 0 else 0

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    times = np.arange(len(ratio), dtype=np.float32)
    ax.plot(times, ratio[:, pick_idx], color=COLORS["blue"], linewidth=STYLE.linewidth_thin, label=f"Neuron {pick_idx}")
    y_min, y_max = ax.get_ylim()
    add_light_regions(ax, e, times, color=COLORS["red"], alpha=0.15)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Signal")
    ax.set_title("Light stimulation intervals on top of a representative neuron")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v01c_light_overlay.png")


def plot_nan_mask(ratio: np.ndarray, out_dir: Path) -> Path:
    """缺失值二值掩码图。"""
    mask = (~np.isfinite(ratio)).astype(np.float32)
    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    im = ax.imshow(mask.T, aspect="auto", cmap="gray_r", origin="lower", interpolation="none", vmin=0, vmax=1)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Neuron index")
    nan_pct = mask.sum() / mask.size * 100
    ax.set_title(f"Missing value mask (black=NaN, white=valid) — {nan_pct:.2f}% missing")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1])
    cbar.ax.set_yticklabels(["valid", "NaN"])
    return save_figure(fig, out_dir / "v01d_nan_mask.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="原始钙成像信号总览")
    parser.add_argument("--h5-path", type=Path, required=True)
    parser.add_argument("--signal-source", choices=SIGNAL_SOURCE_CHOICES, default=DEFAULT_SIGNAL_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    parser.add_argument("--max-neurons", type=int, default=6, help="代表性轨迹展示的神经元数量")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    _ensure_outputs(out_dir)

    h5_path = args.h5_path
    if not h5_path.is_absolute():
        h5_path = _PROJECT_ROOT / h5_path
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 not found: {h5_path}")

    print(f"[v01] Loading H5: {h5_path}, source={args.signal_source}")
    ratio, e = load_h5(str(h5_path), signal_source=args.signal_source)
    print(f"[v01] ratio={ratio.shape}, e={e.shape}, nan_ratio={100*(~np.isfinite(ratio)).sum()/ratio.size:.2f}%")

    for name, fn in [
        ("heatmap", lambda: plot_heatmap(ratio, out_dir)),
        ("traces", lambda: plot_traces(ratio, out_dir, args.max_neurons)),
        ("light_overlay", lambda: plot_light_overlay(ratio, e, out_dir)),
        ("nan_mask", lambda: plot_nan_mask(ratio, out_dir)),
    ]:
        saved = fn()
        print(f"[v01] {name} -> {saved}")

    print("[v01] done.")


if __name__ == "__main__":
    main()
