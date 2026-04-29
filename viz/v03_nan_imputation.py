"""NaN 缺失值诊断。

图表:
  (a) 每列 NaN 比例排序条形图
  (b) 每帧 NaN 比例时间序列
  (c) 列均值条形图 (用于填充的值)
  (d) 缺失模式二值图 (时间 vs 神经元)
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from sac.data_utils import load_h5
from sac.config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
from viz.style import STYLE, COLORS, get_color, save_figure, add_light_regions

STYLE.apply()


def plot_column_nan_fraction(ratio: np.ndarray, out_dir: Path) -> Path:
    """每列 NaN 比例排序条形图。"""
    nan_frac = np.mean(~np.isfinite(ratio), axis=0)
    order = np.argsort(nan_frac)[::-1]
    F = len(nan_frac)

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    colors = [COLORS["red"] if f > 0.2 else COLORS["blue"] for f in nan_frac[order]]
    ax.bar(np.arange(F), nan_frac[order] * 100, color=colors, alpha=0.85, edgecolor="none")
    ax.axhline(np.mean(nan_frac) * 100, color=COLORS["dark"], linestyle="--",
               linewidth=1.0, label=f"Mean={np.mean(nan_frac)*100:.2f}%")
    ax.set_xlabel("Neuron (sorted by NaN%)")
    ax.set_ylabel("NaN fraction (%)")
    ax.set_title(f"Per-neuron NaN fraction (F={F}) — red: >20% NaN")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v03a_column_nan.png")


def plot_frame_nan_fraction(ratio: np.ndarray, e: np.ndarray, out_dir: Path) -> Path:
    """每帧 NaN 比例时间序列, 叠加光刺激区间。"""
    nan_frac = np.mean(~np.isfinite(ratio), axis=1) * 100  # percent

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    t = np.arange(len(ratio), dtype=np.float32)
    ax.plot(t, nan_frac, color=COLORS["blue"], linewidth=STYLE.linewidth_thin)
    y_min, y_max = ax.get_ylim()
    add_light_regions(ax, e, t, color=COLORS["red"], alpha=0.12)
    ax.set_ylim(max(0, y_min), y_max)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("NaN fraction (%)")
    ax.set_title("Per-frame NaN fraction over time (red bands = light on)")
    return save_figure(fig, out_dir / "v03b_frame_nan.png")


def plot_column_means(ratio: np.ndarray, out_dir: Path) -> Path:
    """列均值条形图。"""
    col_mean = np.nanmean(ratio, axis=0)
    col_std = np.nanstd(ratio, axis=0)
    valid = np.isfinite(col_mean)
    col_mean = col_mean[valid]
    col_std = col_std[valid]
    F = len(col_mean)
    order = np.argsort(col_mean)

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    x = np.arange(F)
    ax.bar(x, col_mean[order], color=COLORS["green"], alpha=0.8, edgecolor="none")
    ax.set_xlabel("Neuron (sorted by mean)")
    ax.set_ylabel("Mean signal value")
    ax.set_title(f"Column means used for NaN imputation (F={F})")
    return save_figure(fig, out_dir / "v03c_column_means.png")


def plot_missing_pattern(ratio: np.ndarray, out_dir: Path) -> Path:
    """缺失模式二值图, 必要时下采样。"""
    T, F = ratio.shape
    mask = (~np.isfinite(ratio)).astype(np.float32)

    # 下采样以适应显示
    max_pixels = 2000
    ds_factor_t = max(1, T // max_pixels)
    ds_factor_f = max(1, F // max_pixels)
    if ds_factor_t > 1 or ds_factor_f > 1:
        mask_ds = mask[::ds_factor_t, ::ds_factor_f]
        title = f"Missing pattern (downsampled {ds_factor_t}x{ds_factor_f}) — {mask.sum()/mask.size*100:.2f}% NaN"
    else:
        mask_ds = mask
        title = f"Missing pattern — {mask.sum()/mask.size*100:.2f}% NaN"

    fig, ax = plt.subplots(figsize=STYLE.figsize_medium)
    im = ax.imshow(mask_ds.T, aspect="auto", cmap="gray_r", origin="lower", interpolation="none", vmin=0, vmax=1)
    ax.set_xlabel(f"Time (×{ds_factor_t})" if ds_factor_t > 1 else "Time")
    ax.set_ylabel(f"Neuron (×{ds_factor_f})" if ds_factor_f > 1 else "Neuron")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1])
    cbar.ax.set_yticklabels(["valid", "NaN"])
    return save_figure(fig, out_dir / "v03d_missing_pattern.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="NaN 缺失值诊断")
    parser.add_argument("--h5-path", type=Path, required=True)
    parser.add_argument("--signal-source", choices=SIGNAL_SOURCE_CHOICES, default=DEFAULT_SIGNAL_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    h5_path = args.h5_path if args.h5_path.is_absolute() else _PROJECT_ROOT / args.h5_path
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 not found: {h5_path}")

    print(f"[v03] Loading H5: {h5_path}, source={args.signal_source}")
    ratio, e = load_h5(str(h5_path), signal_source=args.signal_source)
    print(f"[v03] ratio={ratio.shape}, e={e.shape}")

    for name, fn in [
        ("column_nan", lambda: plot_column_nan_fraction(ratio, out_dir)),
        ("frame_nan", lambda: plot_frame_nan_fraction(ratio, e, out_dir)),
        ("column_means", lambda: plot_column_means(ratio, out_dir)),
        ("missing_pattern", lambda: plot_missing_pattern(ratio, out_dir)),
    ]:
        saved = fn()
        print(f"[v03] {name} -> {saved}")

    print("[v03] done.")


if __name__ == "__main__":
    main()
