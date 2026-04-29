"""降噪前后对比。

图表:
  (a) 2×2 网格: 4 个神经元的原始 vs 降噪后轨迹
  (b) 残差（原始-降噪）分布直方图
  (c) 降噪前后逐神经元标准差对比条形图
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

from sac.data_utils import load_h5
from sac.config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
from utils.filter import batch_denoise_median_sg
from viz.style import STYLE, COLORS, get_color, save_figure

STYLE.apply()


def _load_denoise_params(config_json: Path) -> dict:
    if not config_json.exists():
        return {"median_kernel": 7, "savgol_window": 11, "savgol_polyorder": 3}
    with config_json.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    return {
        "median_kernel": int(cfg.get("denoise_median_kernel", 7)),
        "savgol_window": int(cfg.get("denoise_savgol_window", 11)),
        "savgol_polyorder": int(cfg.get("denoise_savgol_polyorder", 3)),
    }


def _denoise(ratio: np.ndarray, params: dict) -> np.ndarray:
    x = ratio.copy()
    bad = ~np.isfinite(x)
    if bad.any():
        col_mean = np.nanmean(x, axis=0)
        col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0).astype(np.float32)
        rows, cols = np.where(bad)
        x[rows, cols] = col_mean[cols]
    return batch_denoise_median_sg(x, **params)


def plot_neuron_comparison(ratio: np.ndarray, denoised: np.ndarray,
                           out_dir: Path, neuron_indices: list) -> Path:
    """2×2 网格: 4 个神经元的原始 vs 降噪后轨迹。"""
    if not neuron_indices:
        _, F = ratio.shape
        rng = np.random.default_rng(42)
        neuron_indices = sorted(rng.choice(F, size=min(4, F), replace=False))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    for i, idx in enumerate(neuron_indices[:4]):
        ax = axes.flat[i]
        t = np.arange(len(ratio))
        ax.plot(t, ratio[:, idx], color=COLORS["gray"], linewidth=1.0, alpha=0.7, label="Raw")
        ax.plot(t, denoised[:, idx], color=COLORS["blue"], linewidth=1.5, label="Denoised")
        ax.set_title(f"Neuron {idx}")
        if i >= 2:
            ax.set_xlabel("Frame index")
        ax.set_ylabel("Signal")
        ax.legend(fontsize=7)

    fig.suptitle("Raw vs Denoised — 4 representative neurons", fontsize=13, y=1.01)
    fig.tight_layout()
    return save_figure(fig, out_dir / "v02a_neuron_comparison.png", dpi=STYLE.dpi_high)


def plot_residual_histogram(ratio: np.ndarray, denoised: np.ndarray, out_dir: Path) -> Path:
    """残差 (原始-降噪) 分布直方图。"""
    residual = (ratio - denoised).ravel()
    residual = residual[np.isfinite(residual)]

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    ax.hist(residual, bins=80, color=COLORS["blue"], alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(0, color=COLORS["red"], linestyle="--", linewidth=1.2)
    ax.axvline(float(np.mean(residual)), color=COLORS["purple"], linestyle="-", linewidth=1.2,
               label=f"mean={np.mean(residual):.4f}")
    ax.set_xlabel("Residual (raw − denoised)")
    ax.set_ylabel("Count")
    ax.set_title(f"Denoising residual distribution (σ={np.std(residual):.4f})")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v02b_residual_hist.png")


def plot_std_comparison(ratio: np.ndarray, denoised: np.ndarray, out_dir: Path) -> Path:
    """降噪前后逐神经元标准差对比条形图。"""
    std_raw = np.nanstd(ratio, axis=0)
    std_denoised = np.nanstd(denoised, axis=0)
    valid = np.isfinite(std_raw) & np.isfinite(std_denoised)
    std_raw = std_raw[valid]
    std_denoised = std_denoised[valid]
    F = std_raw.shape[0]

    x = np.arange(F)
    width = 0.35
    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    ax.bar(x - width / 2, std_raw, width, color=COLORS["gray"], alpha=0.6, label="Raw std")
    ax.bar(x + width / 2, std_denoised, width, color=COLORS["blue"], alpha=0.9, label="Denoised std")
    ax.set_xlabel("Neuron index")
    ax.set_ylabel("Standard deviation")
    ax.set_title(f"Per-neuron std before/after denoising (F={F})")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v02c_std_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="降噪前后对比")
    parser.add_argument("--h5-path", type=Path, required=True)
    parser.add_argument("--signal-source", choices=SIGNAL_SOURCE_CHOICES, default=DEFAULT_SIGNAL_SOURCE)
    parser.add_argument("--config-json", type=Path, default=Path("outputs/runs_discrete_sac/config.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    parser.add_argument("--neuron-indices", type=int, nargs="*", default=[])
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    h5_path = args.h5_path if args.h5_path.is_absolute() else _PROJECT_ROOT / args.h5_path
    config_json = args.config_json if args.config_json.is_absolute() else _PROJECT_ROOT / args.config_json

    if not h5_path.exists():
        raise FileNotFoundError(f"H5 not found: {h5_path}")

    params = _load_denoise_params(config_json)
    print(f"[v02] Loading H5: {h5_path}, source={args.signal_source}")
    print(f"[v02] Denoise params: {params}")
    ratio, e = load_h5(str(h5_path), signal_source=args.signal_source)
    print(f"[v02] ratio={ratio.shape}")

    print("[v02] Applying denoising...")
    denoised = _denoise(ratio, params)

    for name, fn in [
        ("neuron_comparison", lambda: plot_neuron_comparison(ratio, denoised, out_dir, args.neuron_indices)),
        ("residual_histogram", lambda: plot_residual_histogram(ratio, denoised, out_dir)),
        ("std_comparison", lambda: plot_std_comparison(ratio, denoised, out_dir)),
    ]:
        saved = fn()
        print(f"[v02] {name} -> {saved}")

    print("[v02] done.")


if __name__ == "__main__":
    main()
