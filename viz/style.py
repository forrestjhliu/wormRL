"""共享 matplotlib 样式配置与工具函数。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ---- 颜色调色板（与现有 train_sac.py / naive_policy_baseline.py 一致）----
COLORS = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "cyan": "#17becf",
    "gray": "#777777",
    "dark": "#111111",
    "light_gray": "#999999",
}

COLOR_LIST = list(COLORS.values())


@dataclass
class PlotStyle:
    dpi: int = 160
    dpi_high: int = 220
    figsize_small: Tuple[float, float] = (8, 5)
    figsize_medium: Tuple[float, float] = (12, 8)
    figsize_large: Tuple[float, float] = (16, 10)
    figsize_wide: Tuple[float, float] = (14, 6)
    linewidth: float = 1.8
    linewidth_thin: float = 1.2
    grid_alpha: float = 0.3
    grid_style: str = "--"

    def apply(self) -> None:
        matplotlib.rcParams.update(
            {
                "font.family": "sans-serif",
                "axes.grid": True,
                "grid.alpha": self.grid_alpha,
                "grid.linestyle": self.grid_style,
                "lines.linewidth": self.linewidth,
                "savefig.dpi": self.dpi,
                "savefig.bbox": "tight",
            }
        )


STYLE = PlotStyle()


def get_color(idx: int) -> str:
    return COLOR_LIST[idx % len(COLOR_LIST)]


def save_figure(fig: plt.Figure, path: Path, dpi: Optional[int] = None, close: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi or STYLE.dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return path


def add_light_regions(ax: plt.Axes, light: np.ndarray, times: Optional[np.ndarray] = None,
                      color: str = "#d62728", alpha: float = 0.12) -> None:
    """在轴上添加光刺激区间的半透明高亮。

    Args:
        ax: matplotlib Axes
        light: 形状 (T,) 的 0/1 二值光刺激标记
        times: 形状 (T,) 的 x 轴时间值，若为 None 则使用帧索引
        color: 高亮颜色
        alpha: 高亮透明度
    """
    if times is None:
        times = np.arange(len(light), dtype=np.float32)
    else:
        times = np.asarray(times, dtype=np.float32)

    light_bool = np.asarray(light) > 0.5
    if not np.any(light_bool):
        return

    edges = np.diff(light_bool.astype(np.int8))
    starts = np.where(edges == 1)[0] + 1
    if light_bool[0]:
        starts = np.concatenate([[0], starts])
    ends = np.where(edges == -1)[0] + 1
    if light_bool[-1]:
        ends = np.concatenate([ends, [len(light_bool)]])

    y_min, y_max = ax.get_ylim()
    for s, e in zip(starts, ends):
        t0 = float(times[max(0, s - 1)])
        t1 = float(times[min(len(times) - 1, e)])
        ax.axvspan(t0, t1, color=color, alpha=alpha, linewidth=0)
    ax.set_ylim(y_min, y_max)
