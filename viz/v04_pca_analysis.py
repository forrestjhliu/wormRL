"""PCA 降维分析。

图表:
  (a) Scree plot: 解释方差比 + 累积方差
  (b) PCA 成分热力图 (pca_dim, F)
  (c) 各 PC score 时间序列 (分面)
  (d) 全部 PC scores 叠覆在一张图上
  (e) PC scores 热力图 (时间 × PC)
  (f) PC1 vs PC2 散点图
  (g) PCA mean vector
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from viz.style import STYLE, COLORS, get_color, save_figure, add_light_regions

STYLE.apply()

# ------- 轻量 H5 读取 (仅用 h5py, 不依赖 torch) -------

def _load_h5_lightweight(h5_path: str, signal_source: str = "green"):
    """直接用 h5py 读取 data_loader 格式 H5, 返回 (ratio, e), 不触发 torch import。"""
    table_key = f"data_loader/dataframes/{signal_source}/ori_dataframe/table"
    light_key = "data_loader/highlight_data/light_on_interval_in_volume"

    with h5py.File(h5_path, "r") as f:
        table = f[table_key][:]
        light_intervals = np.asarray(f[light_key][:], dtype=np.float32)

    ids_raw = np.asarray(table["id"], dtype=np.float64)
    times_raw = np.asarray(table["time"], dtype=np.float64)
    signals = np.asarray(table["all_raw_signals"], dtype=np.float64)

    valid = (np.isfinite(ids_raw) & np.isclose(ids_raw, np.round(ids_raw))
             & (ids_raw >= 0) & np.isfinite(times_raw) & np.isfinite(signals))
    ids_v = np.round(ids_raw[valid]).astype(np.int64)
    times_v = times_raw[valid]
    signals_v = signals[valid]

    unique_ids = np.unique(ids_v)
    unique_times = np.unique(times_v)
    id_to_col = {int(nid): i for i, nid in enumerate(unique_ids)}

    ratio = np.full((len(unique_times), len(unique_ids)), np.nan, dtype=np.float32)
    for i in range(len(ids_v)):
        t_idx = int(np.searchsorted(unique_times, times_v[i]))
        n_idx = id_to_col[int(ids_v[i])]
        ratio[t_idx, n_idx] = float(signals_v[i])

    # light labels
    e = np.zeros(len(unique_times), dtype=np.float32)
    for start, end in light_intervals:
        mask = (unique_times >= float(start)) & (unique_times <= float(end))
        e[mask] = 1.0

    # ensure time-major
    if ratio.shape[0] < ratio.shape[1]:
        ratio = ratio.T

    return ratio.astype(np.float32), e.astype(np.float32), unique_times.astype(np.float32)


def _compute_scores(artifacts: dict, h5_path: str, signal_source: str):
    """用 PCA artifacts 计算 PC scores, 返回 (scores, e, times)。"""
    components = artifacts["pca_components"]
    pca_mean = artifacts["pca_mean"]

    ratio, e, times = _load_h5_lightweight(h5_path, signal_source=signal_source)
    # NaN imputation
    x = ratio.copy()
    bad = ~np.isfinite(x)
    if bad.any():
        rows, cols = np.where(bad)
        x[rows, cols] = pca_mean[cols]
    scores = (x - pca_mean) @ components.T  # (T, pca_dim)
    return scores.astype(np.float32), e, times


# ------- 绘图函数 -------

def load_run_artifacts(run_dir: Path) -> dict:
    artifacts = {}
    artifacts["pca_components"] = np.load(run_dir / "pca_components.npy").astype(np.float32)
    artifacts["pca_mean"] = np.load(run_dir / "pca_mean.npy").astype(np.float32).reshape(-1)

    # 优先读取训练时保存的真实 explained_variance_ratio_
    evr_path = run_dir / "pca_explained_variance_ratio.npy"
    if evr_path.exists():
        artifacts["explained_variance_ratio"] = np.load(evr_path).astype(np.float32)
    else:
        artifacts["explained_variance_ratio"] = None

    config_path = run_dir / "config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            artifacts["config"] = json.load(f)
    return artifacts


def _compute_explained_variance_from_data(artifacts: dict, h5_path: str, signal_source: str) -> np.ndarray:
    """从原始数据 + PCA 成分实时计算 explained variance ratio。

    用 h5py 直接读取数据, 不做 PCA 重拟合, 而是:
      X_centered = X - mean
      total_var  = sum(var per feature)       ← 全部 F 个特征的方差总和
      per_pc_var = var of (X_centered @ components.T) per PC
      evr[i] = per_pc_var[i] / total_var       ← 第 i 个 PC 占总方差的比例

    注意: pca_dim < F 时, k 个 PC 的 evr 之和 < 1.0.
    这表示降维丢弃的信息量, 是正确行为, 不应做 re-normalize.
    """
    ratio, _, _ = _load_h5_lightweight(h5_path, signal_source=signal_source)
    components = artifacts["pca_components"]
    pca_mean = artifacts["pca_mean"]

    x = ratio.copy()
    bad = ~np.isfinite(x)
    if bad.any():
        rows, cols = np.where(bad)
        x[rows, cols] = pca_mean[cols]
    x_centered = x - pca_mean

    total_var = np.var(x_centered, axis=0).sum()
    if total_var <= 0:
        return np.ones(components.shape[0], dtype=np.float32) / components.shape[0]

    scores = x_centered @ components.T
    per_pc_var = np.var(scores, axis=0)
    evr = per_pc_var / total_var
    return evr.astype(np.float32)


def plot_scree(artifacts: dict, out_dir: Path) -> Path:
    pca_dim = artifacts["pca_components"].shape[0]
    explained_var = artifacts.get("explained_variance_ratio")

    if explained_var is not None:
        source_note = "(from pca_explained_variance_ratio.npy)"
    else:
        # fallback: 从 config.json 读取 (仅 mainline_replay 旧输出会有)
        config = artifacts.get("config", {})
        ev_list = config.get("pca_train_explained_variance_ratio", None)
        if ev_list is not None and len(ev_list) == pca_dim:
            explained_var = np.array(ev_list, dtype=np.float32)
            source_note = "(from config.json)"
        else:
            # 最终 fallback: 均匀分布 + 警告
            explained_var = np.ones(pca_dim, dtype=np.float32) / pca_dim
            source_note = "(FALLBACK: uniform — no real data found!)"

    cum_var = np.cumsum(explained_var)
    x = np.arange(1, len(explained_var) + 1)

    fig, ax1 = plt.subplots(figsize=STYLE.figsize_small)
    ax1.bar(x, explained_var, color=COLORS["blue"], alpha=0.85, label="Explained variance ratio")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio", color=COLORS["blue"])
    ax1.tick_params(axis="y", labelcolor=COLORS["blue"])

    ax2 = ax1.twinx()
    ax2.plot(x, cum_var, color=COLORS["red"], marker="o", linewidth=2.0, markersize=6)
    ax2.set_ylabel("Cumulative variance", color=COLORS["red"])
    ax2.tick_params(axis="y", labelcolor=COLORS["red"])
    ax2.axhline(0.9, color=COLORS["gray"], linestyle="--", linewidth=1.0, alpha=0.7)

    F = artifacts["pca_mean"].shape[0]
    ax1.set_title(
        f"PCA Scree Plot — {pca_dim} PCs from {F} original features\n"
        f"cumulative explained: {cum_var[-1]*100:.1f}% of total variance  {source_note}",
        fontsize=10,
    )
    return save_figure(fig, out_dir / "v04a_scree.png")


def plot_components_heatmap(artifacts: dict, out_dir: Path) -> Path:
    components = artifacts["pca_components"]
    pca_dim, F = components.shape

    fig, ax = plt.subplots(figsize=STYLE.figsize_medium)
    vmax = np.abs(components).max()
    im = ax.imshow(components, aspect="auto", cmap="RdBu_r", origin="lower",
                   vmin=-vmax, vmax=vmax, interpolation="none")
    ax.set_xlabel("Original neuron index")
    ax.set_ylabel("Principal component")
    ax.set_yticks(np.arange(pca_dim))
    ax.set_yticklabels([f"PC{i+1}" for i in range(pca_dim)])
    ax.set_title(f"PCA component loadings ({pca_dim} PCs × {F} neurons)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Loading weight")
    return save_figure(fig, out_dir / "v04b_components_heatmap.png")


def plot_pc_scores_subplots(scores: np.ndarray, e: np.ndarray, times: np.ndarray,
                            artifacts: dict, out_dir: Path) -> Path:
    """各 PC score 独立子图, 叠加光刺激区间。"""
    pca_dim = scores.shape[1]
    n_show = min(6, pca_dim)

    fig, axes = plt.subplots(n_show, 1, figsize=(14, 2.2 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.plot(times, scores[:, i], color=get_color(i), linewidth=1.0)
        ax.set_ylabel(f"PC{i+1}")
        label = f"σ={np.std(scores[:, i]):.2f}"
        ax.text(0.01, 0.92, label, transform=ax.transAxes, fontsize=7, color=COLORS["gray"])
        y_min, y_max = ax.get_ylim()
        add_light_regions(ax, e, times, color=COLORS["red"], alpha=0.10)
        ax.set_ylim(y_min, y_max)
    axes[-1].set_xlabel("Frame time")
    fig.suptitle(f"PC score trajectories (first {n_show} PCs)", fontsize=13, y=1.01)
    fig.tight_layout()
    return save_figure(fig, out_dir / "v04c_pc_scores_subplots.png", dpi=STYLE.dpi_high)


def plot_pc_scores_overlay(scores: np.ndarray, e: np.ndarray, times: np.ndarray,
                           artifacts: dict, out_dir: Path) -> Path:
    """全部 PC scores 叠覆在同一张图上。"""
    pca_dim = scores.shape[1]

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    for i in range(pca_dim):
        ax.plot(times, scores[:, i], color=get_color(i), linewidth=1.0, alpha=0.85, label=f"PC{i+1}")
    y_min, y_max = ax.get_ylim()
    add_light_regions(ax, e, times, color=COLORS["red"], alpha=0.08)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Frame time")
    ax.set_ylabel("PC score")
    ax.set_title(f"All {pca_dim} PC scores overlaid (red bands = light on)")
    ax.legend(fontsize=7, ncol=min(6, pca_dim), loc="upper right")
    return save_figure(fig, out_dir / "v04d_pc_scores_overlay.png", dpi=STYLE.dpi_high)


def plot_pc_scores_heatmap(scores: np.ndarray, e: np.ndarray, times: np.ndarray,
                           artifacts: dict, out_dir: Path) -> Path:
    """PC scores 热力图 (时间 × PC): 展示全部组分随时间的整体演化。"""
    pca_dim = scores.shape[1]

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [1, 0.15]})

    # 热力图
    ax = axes[0]
    vmax = max(abs(scores.min()), abs(scores.max()))
    im = ax.imshow(scores.T, aspect="auto", cmap="RdBu_r", origin="lower",
                   vmin=-vmax, vmax=vmax, interpolation="none",
                   extent=[times[0], times[-1], 0.5, pca_dim + 0.5])
    ax.set_yticks(np.arange(1, pca_dim + 1))
    ax.set_yticklabels([f"PC{i}" for i in range(1, pca_dim + 1)])
    ax.set_ylabel("Principal component")
    ax.set_title(f"PC scores heatmap — temporal evolution of all {pca_dim} components")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Score")

    # 光刺激条 (底部)
    ax2 = axes[1]
    light_bool = e > 0.5
    ax2.fill_between(times, 0, 1, where=light_bool, color=COLORS["red"], alpha=0.5, step="mid", label="Light ON")
    ax2.fill_between(times, 0, 1, where=~light_bool, color=COLORS["gray"], alpha=0.15, step="mid", label="Light OFF")
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    ax2.set_xlabel("Frame time")
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    return save_figure(fig, out_dir / "v04e_pc_scores_heatmap.png", dpi=STYLE.dpi_high)


def plot_pc_scatter(scores: np.ndarray, e: np.ndarray, out_dir: Path) -> Path:
    """PC1 vs PC2 散点图, 按时间和光状态分别着色。"""
    light_on = e > 0.5

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    sc = ax.scatter(scores[:, 0], scores[:, 1], c=np.arange(scores.shape[0]),
                    cmap="viridis", s=8, alpha=0.6, edgecolor="none")
    ax.set_xlabel("PC1 score")
    ax.set_ylabel("PC2 score")
    ax.set_title("PC1 vs PC2 (colored by time)")
    fig.colorbar(sc, ax=ax, label="Frame index")

    ax = axes[1]
    ax.scatter(scores[~light_on, 0], scores[~light_on, 1],
               c=COLORS["blue"], s=8, alpha=0.4, label="Light OFF", edgecolor="none")
    ax.scatter(scores[light_on, 0], scores[light_on, 1],
               c=COLORS["red"], s=12, alpha=0.7, label="Light ON", edgecolor="none")
    ax.set_xlabel("PC1 score")
    ax.set_ylabel("PC2 score")
    ax.set_title("PC1 vs PC2 (colored by light status)")
    ax.legend(fontsize=7)

    fig.tight_layout()
    return save_figure(fig, out_dir / "v04f_pc_scatter.png", dpi=STYLE.dpi_high)


def plot_pca_mean(artifacts: dict, out_dir: Path) -> Path:
    pca_mean = artifacts["pca_mean"]
    F = len(pca_mean)

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    ax.bar(np.arange(F), pca_mean, color=COLORS["purple"], alpha=0.8, edgecolor="none")
    ax.axhline(0, color=COLORS["dark"], linewidth=0.8)
    ax.set_xlabel("Original neuron index")
    ax.set_ylabel("Mean value")
    ax.set_title(f"PCA mean vector (F={F})")
    return save_figure(fig, out_dir / "v04g_pca_mean.png")


# ------- PCA 降噪前后对比 -------

def plot_pc_denoise_comparison(artifacts: dict, h5_path: str, signal_source: str,
                                e: np.ndarray, times: np.ndarray, out_dir: Path) -> Path:
    """对原始数据施加 Median+SG 降噪，对比降噪前后的 PC scores。

    仅在可视化中演示降噪效果，不修改主流程参数。
    """
    from utils.filter import batch_denoise_median_sg

    # 加载原始数据 (不带降噪)
    ratio_raw, _, _ = _load_h5_lightweight(h5_path, signal_source=signal_source)
    components = artifacts["pca_components"]
    pca_mean = artifacts["pca_mean"]
    pca_dim = components.shape[0]

    # ---- 原始 PC scores ----
    x_raw = ratio_raw.copy()
    bad = ~np.isfinite(x_raw)
    if bad.any():
        rows, cols = np.where(bad)
        x_raw[rows, cols] = pca_mean[cols]
    scores_raw = ((x_raw - pca_mean) @ components.T).astype(np.float32)

    # ---- 降噪后 PC scores (Median kernel=7, SG window=11, polyorder=3) ----
    x_den = ratio_raw.copy()
    if bad.any():
        rows, cols = np.where(bad)
        x_den[rows, cols] = pca_mean[cols]
    # batch_denoise_median_sg 内部会再做一次 NaN 填充，这里保证输入干净
    ratio_denoised = batch_denoise_median_sg(
        x_den, median_kernel=7, savgol_window=11, savgol_polyorder=3,
    )
    x_den_centered = ratio_denoised - pca_mean
    scores_den = (x_den_centered @ components.T).astype(np.float32)

    n_show = min(6, pca_dim)
    fig, axes = plt.subplots(n_show, 1, figsize=(14, 2.6 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(times, scores_raw[:, i], color=COLORS["gray"], linewidth=0.8, alpha=0.7, label="Raw")
        ax.plot(times, scores_den[:, i], color=get_color(i), linewidth=1.2, label="Denoised")
        # 残差背景
        residual = scores_den[:, i] - scores_raw[:, i]
        r_std = np.std(residual)
        ax.set_ylabel(f"PC{i+1}")
        ax.text(0.99, 0.90, f"resid σ={r_std:.2f}", transform=ax.transAxes,
                ha="right", fontsize=7, color=COLORS["purple"])
        y_min, y_max = ax.get_ylim()
        add_light_regions(ax, e, times, color=COLORS["red"], alpha=0.08)
        ax.set_ylim(y_min, y_max)
        if i == 0:
            ax.legend(fontsize=8, loc="upper right")

    axes[-1].set_xlabel("Frame time")
    fig.suptitle("PCA scores: Raw vs Denoised (Median+SG outside pipeline, for comparison only)",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    return save_figure(fig, out_dir / "v04i_pc_denoise_comparison.png", dpi=STYLE.dpi_high)


# ------- Plotly 3D 交互轨迹 -------

def plot_pc_3d_trajectory(scores: np.ndarray, e: np.ndarray, times: np.ndarray,
                           artifacts: dict, out_dir: Path) -> Path:
    """PC1-PC2-PC3 三维交互式轨迹 (Plotly HTML), 使用原始 PC scores。"""
    return _build_3d_trajectory_html(scores, e, times, artifacts, out_dir,
                                      filename="v04h_pc3d_trajectory.html",
                                      title_extra="")


def plot_pc_3d_animation(scores: np.ndarray, e: np.ndarray, times: np.ndarray,
                          artifacts: dict, out_dir: Path) -> Path:
    """PC1-PC2-PC3 三维轨迹动画 (原始 PC scores, 步长=1)。"""
    return _build_3d_animation_html(scores, e, times, artifacts, out_dir,
                                     filename="v04k_pc3d_animation.html",
                                     title_extra="")


def plot_pc_denoised_3d_animation(artifacts: dict, h5_path: str, signal_source: str,
                                    e: np.ndarray, times: np.ndarray, out_dir: Path) -> Path:
    """降噪后的 PC1-PC2-PC3 三维轨迹动画 (步长=1)。"""
    from utils.filter import batch_denoise_median_sg

    components = artifacts["pca_components"]
    pca_mean = artifacts["pca_mean"]
    if components.shape[0] < 3:
        print("[v04] Skip denoised 3D animation: need at least 3 PCs")
        return Path()

    ratio_raw, _, _ = _load_h5_lightweight(h5_path, signal_source=signal_source)
    x = ratio_raw.copy()
    bad = ~np.isfinite(x)
    if bad.any():
        rows, cols = np.where(bad)
        x[rows, cols] = pca_mean[cols]
    ratio_denoised = batch_denoise_median_sg(x, median_kernel=7, savgol_window=11, savgol_polyorder=3)
    scores = ((ratio_denoised - pca_mean) @ components.T).astype(np.float32)

    return _build_3d_animation_html(scores, e, times, artifacts, out_dir,
                                     filename="v04l_pc3d_denoised_animation.html",
                                     title_extra=" (Median+SG denoised)")


def _build_3d_animation_html(scores: np.ndarray, e: np.ndarray, times: np.ndarray,
                               artifacts: dict, out_dir: Path, filename: str,
                               title_extra: str = "") -> Path:
    """通用 3D 动画: 步长=1, 每帧展示从 t=0 到当前时刻的轨迹增长线。"""
    import plotly.graph_objects as go

    T = scores.shape[0]
    # 下采样数据点 (目标 ~1500 点, 动画帧数 = 数据点数, 步长=1)
    ds_pts = max(1, T // 1500)
    idx = np.arange(0, T, ds_pts)
    s = scores[idx]
    t_vals = times[idx]
    N = len(s)

    c_min, c_max = float(s[:, 2].min()), float(s[:, 2].max())

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=[s[0, 0]], y=[s[0, 1]], z=[s[0, 2]],
                mode="markers", marker=dict(size=6, color="green"), name="Start",
            ),
            go.Scatter3d(
                x=[s[0, 0]], y=[s[0, 1]], z=[s[0, 2]],
                mode="lines",
                line=dict(width=3, color=s[0, 2], colorscale="Viridis",
                          cmin=c_min, cmax=c_max),
                name="Trajectory",
                hovertemplate="PC1=%{x:.2f}<br>PC2=%{y:.2f}<br>PC3=%{z:.2f}<extra></extra>",
            ),
    ],
    layout=go.Layout(
        title=dict(text=f"PCA trajectory evolution{title_extra} — {T} frames, step=1, {N} keyframes",
                   font=dict(size=12)),
        template="plotly_white", height=750,
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="data"),
        updatemenus=[dict(
            type="buttons",
            buttons=[
                dict(label="▶ Play", method="animate",
                     args=[None, dict(frame=dict(duration=30, redraw=True),
                            fromcurrent=True, mode="immediate")]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                            fromcurrent=True, mode="immediate")]),
            ],
            x=0.1, y=0, xanchor="right", yanchor="top",
        )],
        sliders=[dict(active=0, steps=[],
                      currentvalue=dict(prefix="Frame: ", visible=True),
                      x=0.1, len=0.9, tickwidth=0)],
    ),
)

    # frames — 步长=1
    frames = []
    slider_steps = []
    label_interval = max(1, N // 30)
    for k in range(1, N + 1):
        frame_name = f"f{k}"
        frames.append(go.Frame(
            name=frame_name,
            data=[
                go.Scatter3d(x=[s[0, 0]], y=[s[0, 1]], z=[s[0, 2]],
                             mode="markers", marker=dict(size=6, color="green")),
                go.Scatter3d(x=s[:k, 0], y=s[:k, 1], z=s[:k, 2],
                             mode="lines",
                             line=dict(width=3, color=s[:k, 2], colorscale="Viridis",
                                       cmin=c_min, cmax=c_max)),
            ],
            traces=[0, 1],
        ))
        label = f"{t_vals[k - 1]:.0f}" if (k - 1) % label_interval == 0 else ""
        slider_steps.append(dict(
            args=[[frame_name], dict(frame=dict(duration=0, redraw=True), mode="immediate")],
            label=label, method="animate",
        ))

    fig.add_trace(
        go.Scatter3d(x=[s[-1, 0]], y=[s[-1, 1]], z=[s[-1, 2]],
                     mode="markers", marker=dict(size=8, color="red", symbol="diamond"),
                     name="End"),
    )
    fig.frames = frames
    fig.layout.sliders[0].steps = slider_steps

    ev = artifacts.get("explained_variance_ratio")
    if ev is not None and len(ev) >= 3:
        fig.layout.title.text += (f" | PC1:{ev[0]*100:.1f}% PC2:{ev[1]*100:.1f}% "
                                   f"PC3:{ev[2]*100:.1f}% sum={ev[:3].sum()*100:.1f}%")

    out_path = out_dir / filename
    fig.write_html(str(out_path))
    print(f"[v04] 3D animation HTML saved: {out_path} ({N} points, {N} frames, ds_pts={ds_pts})")
    return out_path


def _add_light_segments_3d(s: np.ndarray, lo: np.ndarray, t_vals: np.ndarray,
                            fig: "go.Figure") -> None:
    """在 3D 轨迹上叠加光刺激 ON 段的红色粗线。"""
    import plotly.graph_objects as go

    edges = np.diff(lo.astype(np.int8))
    starts = np.where(edges == 1)[0] + 1
    if lo[0]:
        starts = np.concatenate([[0], starts])
    ends = np.where(edges == -1)[0] + 1
    if lo[-1]:
        ends = np.concatenate([ends, [len(lo)]])
    N_light = len(s)

    for seg_i, (a, b) in enumerate(zip(starts, ends)):
        a_clamped = max(0, a - 1)
        b_clamped = min(N_light, b + 1)
        seg_slice = slice(a_clamped, b_clamped)
        fig.add_trace(
            go.Scatter3d(
                x=s[seg_slice, 0], y=s[seg_slice, 1], z=s[seg_slice, 2],
                mode="lines",
                line=dict(width=5, color="rgba(220,30,30,0.7)"),
                name=f"Light ON #{seg_i+1}" if seg_i == 0 else f"ON #{seg_i+1}",
                showlegend=(seg_i == 0),
                legendgroup="light_on",
                hovertemplate="%{text}<extra></extra>",
                text=[f"Light ON<br>t={t_vals[j]:.1f}" for j in range(a_clamped, b_clamped)],
            ),
            row=1, col=1,
        )


# ------- 降噪后 PCA 3D 交互轨迹 -------

def plot_pc_denoised_3d_trajectory(artifacts: dict, h5_path: str, signal_source: str,
                                     e: np.ndarray, times: np.ndarray, out_dir: Path) -> Path:
    """降噪后的 PC1-PC2-PC3 三维交互式轨迹 (Plotly HTML)。

    与 v04h 对比，展示降噪对 PCA 轨迹的影响。
    """
    from utils.filter import batch_denoise_median_sg

    components = artifacts["pca_components"]
    pca_mean = artifacts["pca_mean"]
    pca_dim = components.shape[0]
    if pca_dim < 3:
        print("[v04] Skip denoised 3D plot: need at least 3 PCs")
        return Path()

    # 加载原始数据 + 降噪
    ratio_raw, _, _ = _load_h5_lightweight(h5_path, signal_source=signal_source)
    x = ratio_raw.copy()
    bad = ~np.isfinite(x)
    if bad.any():
        rows, cols = np.where(bad)
        x[rows, cols] = pca_mean[cols]
    ratio_denoised = batch_denoise_median_sg(x, median_kernel=7, savgol_window=11, savgol_polyorder=3)
    scores = ((ratio_denoised - pca_mean) @ components.T).astype(np.float32)

    # 复用 3D 绘制逻辑
    return _build_3d_trajectory_html(scores, e, times, artifacts, out_dir,
                                      filename="v04j_pc3d_denoised_trajectory.html",
                                      title_extra=" (Median+SG denoised)")


def _build_3d_trajectory_html(scores: np.ndarray, e: np.ndarray, times: np.ndarray,
                                artifacts: dict, out_dir: Path, filename: str,
                                title_extra: str = "") -> Path:
    """通用 3D 轨迹 HTML 构建函数, 供原始和降噪版本共用。"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    pca_dim = scores.shape[1]
    light_on = e > 0.5
    T = scores.shape[0]

    ds = max(1, T // 4000)
    if ds > 1:
        idx = np.arange(0, T, ds)
        s = scores[idx]
        t_vals = times[idx]
        lo = light_on[idx]
    else:
        s = scores
        t_vals = times
        lo = light_on

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "scatter3d", "rowspan": 2}, {"type": "scatter"}],
               [None, {"type": "scatter"}]],
        column_widths=[0.72, 0.28],
        row_heights=[0.7, 0.3],
        subplot_titles=(f"PC1–PC2–PC3 trajectory{title_extra}", "Light intervals",
                        "PC scores over time"),
    )

    # 3D 线图
    fig.add_trace(
        go.Scatter3d(
            x=s[:, 0], y=s[:, 1], z=s[:, 2],
            mode="lines",
            line=dict(width=3, color=np.arange(len(s)), colorscale="Viridis",
                      colorbar=dict(title="Frame index", x=0.70, len=0.5)),
            name="Trajectory",
            hovertemplate="PC1=%{x:.2f}<br>PC2=%{y:.2f}<br>PC3=%{z:.2f}<extra></extra>",
        ),
        row=1, col=1,
    )

    _add_light_segments_3d(s, lo, t_vals, fig)

    fig.add_trace(
        go.Scatter3d(x=[s[0, 0]], y=[s[0, 1]], z=[s[0, 2]],
                     mode="markers", marker=dict(size=8, color="green", symbol="circle"),
                     name="Start"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter3d(x=[s[-1, 0]], y=[s[-1, 1]], z=[s[-1, 2]],
                     mode="markers", marker=dict(size=8, color="red", symbol="diamond"),
                     name="End"),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(x=t_vals, y=lo.astype(np.float32), mode="lines", fill="tozeroy",
                   line=dict(width=0.5, color="red"), fillcolor="rgba(200,0,0,0.15)",
                   name="Light ON", showlegend=False),
        row=1, col=2,
    )

    for i in range(min(3, pca_dim)):
        fig.add_trace(
            go.Scatter(x=t_vals, y=s[:, i], mode="lines", line=dict(width=1.2), name=f"PC{i+1}"),
            row=2, col=2,
        )

    ev = artifacts.get("explained_variance_ratio")
    ev_note = ""
    if ev is not None and len(ev) >= 3:
        ev_note = (f" | PC1: {ev[0]*100:.1f}%  PC2: {ev[1]*100:.1f}%  "
                   f"PC3: {ev[2]*100:.1f}%  sum={ev[:3].sum()*100:.1f}%")
    fig.update_layout(
        title=dict(
            text=f"Interactive PCA trajectory{title_extra} — {pca_dim} PCs × "
                 f"{artifacts['pca_components'].shape[1]} neurons{ev_note}",
            font=dict(size=13),
        ),
        template="plotly_white", height=800,
        showlegend=True, legend=dict(x=0.75, y=0.48),
    )
    fig.update_scenes(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3", aspectmode="data")
    fig.update_xaxes(title_text="Frame time", row=2, col=2)
    fig.update_xaxes(title_text="Frame time", row=1, col=2)
    fig.update_yaxes(title_text="Light", row=1, col=2, range=[-0.05, 1.05])

    out_path = out_dir / filename
    fig.write_html(str(out_path))
    print(f"[v04] 3D trajectory HTML saved: {out_path} ({len(s)} points, ds={ds})")
    return out_path


# ------- 入口 -------

def main() -> None:
    parser = argparse.ArgumentParser(description="PCA 降维分析")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--h5-path", type=Path, default=None)
    parser.add_argument("--signal-source", type=str, default="green")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else _PROJECT_ROOT / args.run_dir
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    print(f"[v04] Loading artifacts from: {run_dir}")
    artifacts = load_run_artifacts(run_dir)
    pca_dim = artifacts["pca_components"].shape[0]
    have_real_ev = artifacts.get("explained_variance_ratio") is not None
    print(f"[v04] PCA components: {artifacts['pca_components'].shape}, "
          f"mean: {artifacts['pca_mean'].shape}, "
          f"explained_variance_ratio: {'yes' if have_real_ev else 'NO (will try fallback)'}")

    # 如果能访问 H5 但没有真实 explained variance, 从数据实时计算
    if not have_real_ev and args.h5_path:
        h5_path = args.h5_path if Path(args.h5_path).is_absolute() else _PROJECT_ROOT / args.h5_path
        if h5_path.exists():
            try:
                artifacts["explained_variance_ratio"] = _compute_explained_variance_from_data(
                    artifacts, str(h5_path), args.signal_source
                )
                print(f"[v04] Computed explained variance from data: "
                      f"{np.round(artifacts['explained_variance_ratio'], 4).tolist()}")
            except Exception as exc:
                print(f"[v04] Cannot compute explained variance from data: {exc}")

    # 无需 H5 的图
    for name, fn in [
        ("scree", lambda: plot_scree(artifacts, out_dir)),
        ("components_heatmap", lambda: plot_components_heatmap(artifacts, out_dir)),
        ("pca_mean", lambda: plot_pca_mean(artifacts, out_dir)),
    ]:
        saved = fn()
        print(f"[v04] {name} -> {saved}")

    # 需要 H5 计算 PC scores 的图 —— 用 h5py 直接读, 不触发 torch
    if args.h5_path:
        h5_path = args.h5_path if Path(args.h5_path).is_absolute() else _PROJECT_ROOT / args.h5_path
        if h5_path.exists():
            try:
                scores, e, times = _compute_scores(artifacts, str(h5_path), args.signal_source)
                print(f"[v04] PC scores computed: {scores.shape}, "
                      f"range=[{scores.min():.2f}, {scores.max():.2f}]")

                for name, fn in [
                    ("pc_scores_subplots", lambda: plot_pc_scores_subplots(scores, e, times, artifacts, out_dir)),
                    ("pc_scores_overlay", lambda: plot_pc_scores_overlay(scores, e, times, artifacts, out_dir)),
                    ("pc_scores_heatmap", lambda: plot_pc_scores_heatmap(scores, e, times, artifacts, out_dir)),
                    ("pc_scatter", lambda: plot_pc_scatter(scores, e, out_dir)),
                    ("pc_3d_trajectory", lambda: plot_pc_3d_trajectory(scores, e, times, artifacts, out_dir)),
                    ("pc_denoise_comparison", lambda: plot_pc_denoise_comparison(
                        artifacts, str(h5_path), args.signal_source, e, times, out_dir)),
                    ("pc_denoised_3d", lambda: plot_pc_denoised_3d_trajectory(
                        artifacts, str(h5_path), args.signal_source, e, times, out_dir)),
                    ("pc_3d_animation", lambda: plot_pc_3d_animation(scores, e, times, artifacts, out_dir)),
                    ("pc_denoised_3d_ani", lambda: plot_pc_denoised_3d_animation(
                        artifacts, str(h5_path), args.signal_source, e, times, out_dir)),
                ]:
                    saved = fn()
                    print(f"[v04] {name} -> {saved}")
            except Exception as exc:
                print(f"[v04] Skip H5-dependent plots: {exc}")
        else:
            print(f"[v04] Skip H5-dependent plots: H5 not found at {h5_path}")
    else:
        print("[v04] Skip H5-dependent plots: no --h5-path provided (add to enable PC scores)")

    print("[v04] done.")


if __name__ == "__main__":
    main()
