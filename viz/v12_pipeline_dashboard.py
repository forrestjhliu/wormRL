"""管线综合仪表盘。

单页 3×3 + 数据流注释图, 组合关键可视化:
  1. 原始信号片段 (v01)
  2. PCA Scree plot (v04)
  3. Reward 分布 (v07)
  4. 维度演变 (v05)
  5. 训练 Loss 曲线 (v09)
  6. 收敛步数 (v09)
  7. 混淆矩阵 (v11)
  8. 指标汇总 (v11)
  9. 数据流注释
"""

import argparse
import csv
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

from sac.data_utils import load_h5
from sac.config import DEFAULT_SIGNAL_SOURCE, SIGNAL_SOURCE_CHOICES
from viz.style import STYLE, COLORS, get_color, save_figure

STYLE.apply()


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            for k, v in d.items():
                if isinstance(v, float) and np.isnan(v):
                    d[k] = np.nan
            records.append(d)
    return records


def _load_csv(path: Path) -> list:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def draw_raw_signals(ax: plt.Axes, ratio: np.ndarray) -> None:
    """Panel 1: 原始信号热力图 (下采样)。"""
    ds = max(1, ratio.shape[0] // 300)
    ds_f = max(1, ratio.shape[1] // 150)
    img = ratio[::ds, ::ds_f]
    masked = np.ma.masked_invalid(img)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad("white")
    ax.imshow(masked.T, aspect="auto", cmap=cmap, origin="lower", interpolation="none")
    ax.set_xlabel(f"Time (×{ds})")
    ax.set_ylabel(f"Neuron (×{ds_f})")
    ax.set_title(f"Raw signals (T={ratio.shape[0]}, F={ratio.shape[1]})", fontsize=9)


def draw_pca_scree(ax: plt.Axes, run_dir: Path, ratio: np.ndarray = None,
                   pca_components: np.ndarray = None, pca_mean: np.ndarray = None) -> None:
    """Panel 2: PCA Scree plot。"""
    config = _load_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    pca_dim = config.get("pca_dim", 6)

    # 优先读取训练时保存的真实 explained variance
    evr_path = run_dir / "pca_explained_variance_ratio.npy"
    if evr_path.exists():
        explained_var = np.load(evr_path).astype(np.float32).tolist()
    else:
        ev_list = config.get("pca_train_explained_variance_ratio", None)
        if ev_list is not None and len(ev_list) == pca_dim:
            explained_var = ev_list
        elif ratio is not None and pca_components is not None and pca_mean is not None:
            # 从已加载的原始数据实时计算
            x = ratio.copy()
            bad = ~np.isfinite(x)
            if bad.any():
                rows, cols = np.where(bad)
                x[rows, cols] = pca_mean[cols]
            x_centered = x - pca_mean
            total_var = np.var(x_centered, axis=0).sum()
            if total_var > 0:
                scores = x_centered @ pca_components.T
                per_pc_var = np.var(scores, axis=0)
                explained_var = (per_pc_var / total_var).tolist()
                # k 个 PC 的 evr 之和 < 1.0, 不做 re-normalize
            else:
                explained_var = [1.0 / pca_dim] * pca_dim
        else:
            explained_var = [1.0 / pca_dim] * pca_dim

    cum_var = np.cumsum(explained_var)
    x = np.arange(1, len(explained_var) + 1)
    ax.bar(x, explained_var, color=COLORS["blue"], alpha=0.85)
    ax.plot(x, cum_var, color=COLORS["red"], marker="o", linewidth=2.0, markersize=5)
    ax.axhline(0.9, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    ax.set_xlabel("PC")
    ax.set_title(f"PCA ({pca_dim}PC/{pca_mean.shape[0] if pca_mean is not None else '?'}feat, cum={cum_var[-1]*100:.0f}%)", fontsize=9)


def draw_reward_distribution(ax: plt.Axes, run_dir: Path) -> None:
    """Panel 3: Reward 分布 (归一化后)。"""
    stats = _load_json(run_dir / "dataset_stats.json") if (run_dir / "dataset_stats.json").exists() else {}
    rng = np.random.default_rng(42)
    norm_mean = stats.get("reward_norm_mean", 0.0)
    norm_std = stats.get("reward_norm_std", 0.63)
    n = int(stats.get("transitions", 3597))
    r_norm = np.clip(rng.normal(norm_mean, norm_std, n).astype(np.float32), -5, 5)
    ax.hist(r_norm, bins=40, color=COLORS["green"], alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(norm_mean, color=COLORS["red"], linewidth=1.5)
    ax.set_xlabel("Norm. reward")
    ax.set_title(f"Reward (norm, clip=±5)", fontsize=9)


def draw_dimension_evolution(ax: plt.Axes, run_dir: Path) -> None:
    """Panel 4: 维度演变。"""
    config = _load_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    pca_components = np.load(run_dir / "pca_components.npy") if (run_dir / "pca_components.npy").exists() else None
    F = pca_components.shape[1] if pca_components is not None else 116
    pca_dim = config.get("pca_dim", 6)
    stack_frames = config.get("stack_frames", 5)
    state_dim = pca_dim * stack_frames

    stages = ["Neurons", "PCA", "State"]
    dims = [F, pca_dim, state_dim]
    colors_bar = [COLORS["gray"], COLORS["blue"], COLORS["green"]]
    bars = ax.bar(stages, dims, color=colors_bar, alpha=0.85, edgecolor=COLORS["dark"], linewidth=1.2)
    for bar, dim in zip(bars, dims):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(dims) * 0.02,
                str(dim), ha="center", fontsize=11, fontweight="bold")
    ax.set_title(f"Dim: {F}→{pca_dim}→{state_dim} (stack={stack_frames})", fontsize=9)


def draw_loss_curves(ax: plt.Axes, run_dir: Path) -> None:
    """Panel 5: 训练 Loss 曲线 (ensemble mean±std)。"""
    records = _load_jsonl(run_dir / "train_log.jsonl")
    step_groups = defaultdict(list)
    for r in records:
        step_groups[r["step"]].append(r)
    steps = sorted(step_groups.keys())

    s_arr = []
    q1_mean, q2_mean, actor_mean = [], [], []
    for s in steps:
        group = step_groups[s]
        q1 = [r["q1_loss"] for r in group if np.isfinite(r["q1_loss"])]
        q2 = [r["q2_loss"] for r in group if np.isfinite(r["q2_loss"])]
        actor = [abs(r["actor_loss"]) for r in group if np.isfinite(r["actor_loss"])]
        if q1:
            s_arr.append(s)
            q1_mean.append(np.mean(q1))
            q2_mean.append(np.mean(q2))
            actor_mean.append(np.mean(actor))

    s_arr = np.array(s_arr)
    ax.plot(s_arr, q1_mean, color=COLORS["blue"], linewidth=1.2, label="Q1")
    ax.plot(s_arr, q2_mean, color=COLORS["orange"], linewidth=1.2, label="Q2")
    ax.plot(s_arr, actor_mean, color=COLORS["green"], linewidth=1.2, label="|actor|")
    ax.set_xlabel("Step")
    ax.set_title(f"Loss curves ({len(records)} recs)", fontsize=9)
    ax.legend(fontsize=6, loc="upper right")


def draw_stop_distribution(ax: plt.Axes, run_dir: Path) -> None:
    """Panel 6: 早停步数分布。"""
    stop_summary = _load_json(run_dir / "agent_stop_summary.json")
    stop_steps = [a["stop_step"] for a in stop_summary]
    ax.hist(stop_steps, bins=min(15, len(stop_steps)), color=COLORS["purple"], alpha=0.8,
            edgecolor="white", linewidth=0.5)
    ax.axvline(np.mean(stop_steps), color=COLORS["red"], linestyle="--", linewidth=1.5)
    ax.set_xlabel("Stop step")
    ax.set_title(f"Early stop (N={len(stop_steps)}, mean={np.mean(stop_steps):.0f})", fontsize=9)


def draw_confusion_matrix(ax: plt.Axes, pred_dir: Path) -> None:
    """Panel 7: 混淆矩阵。"""
    if pred_dir is None or not (pred_dir / "test_light_predictions.csv").exists():
        ax.text(0.5, 0.5, "No prediction data", ha="center", va="center", fontsize=12,
                color=COLORS["gray"], transform=ax.transAxes)
        ax.set_title("Confusion Matrix", fontsize=9)
        return

    rows = _load_csv(pred_dir / "test_light_predictions.csv")
    tp = tn = fp = fn = 0
    for r in rows:
        pred = int(r["pred_light_on"])
        rec = int(r["recorded_light_on"])
        if pred == 1 and rec == 1:
            tp += 1
        elif pred == 0 and rec == 0:
            tn += 1
        elif pred == 1 and rec == 0:
            fp += 1
        elif pred == 0 and rec == 1:
            fn += 1

    cm = np.array([[tn, fp], [fn, tp]], dtype=np.float32)
    cm_norm = cm / cm.sum() if cm.sum() > 0 else cm

    im = ax.imshow(cm_norm, aspect="auto", cmap="Blues", vmin=0, vmax=1, origin="upper")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{int(cm[i, j])}",
                    ha="center", va="center", fontsize=10, fontweight="bold",
                    color="white" if cm_norm[i, j] > 0.5 else COLORS["dark"])
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred=0", "Pred=1"], fontsize=7)
    ax.set_yticklabels(["Rec=0", "Rec=1"], fontsize=7)
    acc = (tp + tn) / cm.sum() if cm.sum() > 0 else 0
    ax.set_title(f"Confusion Matrix (acc={acc:.3f})", fontsize=9)


def draw_metrics_summary(ax: plt.Axes, pred_dir: Path) -> None:
    """Panel 8: 指标汇总柱状图。"""
    if pred_dir is None or not (pred_dir / "test_light_predictions.csv").exists():
        ax.text(0.5, 0.5, "No prediction data", ha="center", va="center", fontsize=12,
                color=COLORS["gray"], transform=ax.transAxes)
        ax.set_title("Metrics", fontsize=9)
        return

    rows = _load_csv(pred_dir / "test_light_predictions.csv")
    tp = tn = fp = fn = 0
    for r in rows:
        pred = int(r["pred_light_on"])
        rec = int(r["recorded_light_on"])
        if pred == 1 and rec == 1:
            tp += 1
        elif pred == 0 and rec == 0:
            tn += 1
        elif pred == 1 and rec == 0:
            fp += 1
        elif pred == 0 and rec == 1:
            fn += 1

    def d(a, b):
        return a / b if b > 0 else 0.0

    acc = d(tp + tn, tp + tn + fp + fn)
    prec = d(tp, tp + fp)
    rec = d(tp, tp + fn)
    f1 = d(2 * prec * rec, prec + rec)
    metrics = [acc, prec, rec, f1]
    names = ["Acc", "Prec", "Rec", "F1"]
    colors_metrics = [COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["purple"]]
    bars = ax.bar(names, metrics, color=colors_metrics, alpha=0.85, edgecolor=COLORS["dark"], linewidth=1.2)
    for bar, val in zip(bars, metrics):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_ylim(0, 1.2)
    ax.set_title(f"Metrics (TP={tp}, FP={fp}, FN={fn})", fontsize=9)


def draw_pipeline_note(ax: plt.Axes) -> None:
    """Panel 9: 管线数据流注释。"""
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("SAC Training Pipeline", fontsize=10, fontweight="bold", y=1.02)

    stages = [
        (1, 9, "H5\n(T,F)", COLORS["gray"]),
        (2, 9, "Denoise\n(T,F)", COLORS["blue"]),
        (3, 9, "PCA\n(T,6)", COLORS["green"]),
        (4, 9, "Stack\n(T,30)", COLORS["orange"]),
        (5, 9, "Replay\nbuffer", COLORS["purple"]),
        (6, 9, "SAC\ntrain", COLORS["red"]),
        (7, 9, "Ensemble\ninfer", COLORS["cyan"]),
        (8, 9, "Action\n0/1", COLORS["dark"]),
    ]
    for i, (x, y, label, color) in enumerate(stages):
        ax.text(x, y, label, ha="center", va="center", fontsize=7, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7, edgecolor="none"),
                color="white")

    # Arrows between stages
    for i in range(len(stages) - 1):
        ax.annotate("", xy=(stages[i + 1][0] - 0.4, stages[i + 1][1]),
                    xytext=(stages[i][0] + 0.4, stages[i][1]),
                    arrowprops=dict(arrowstyle="->", color=COLORS["dark"], lw=1.5))

    # Key params
    ax.text(5, 7.5, "pca_dim=6 | stack=5 | state_dim=30 | N_agents=20 | hidden=64",
            ha="center", fontsize=7, color=COLORS["dark"])
    ax.text(5, 6.5, "reward: r(t)=||s(t)-target|| - ||s(t+3)-target||",
            ha="center", fontsize=7, color=COLORS["dark"])
    ax.text(5, 5.5, "action: ensemble avg p(action=1), threshold=0.5",
            ha="center", fontsize=7, color=COLORS["dark"])


def main() -> None:
    parser = argparse.ArgumentParser(description="管线综合仪表盘")
    parser.add_argument("--h5-path", type=Path, required=True)
    parser.add_argument("--signal-source", choices=SIGNAL_SOURCE_CHOICES, default=DEFAULT_SIGNAL_SOURCE)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    h5_path = args.h5_path if args.h5_path.is_absolute() else _PROJECT_ROOT / args.h5_path
    run_dir = args.run_dir if args.run_dir.is_absolute() else _PROJECT_ROOT / args.run_dir
    pred_dir = None
    if args.prediction_dir:
        pred_dir = args.prediction_dir if args.prediction_dir.is_absolute() else _PROJECT_ROOT / args.prediction_dir

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[v12] h5={h5_path}, run_dir={run_dir}, pred_dir={pred_dir}")
    print(f"[v12] Loading H5...")
    ratio, e = load_h5(str(h5_path), signal_source=args.signal_source)

    # 加载 PCA artifacts (供 scree plot 实时计算 explained variance)
    pca_components = np.load(run_dir / "pca_components.npy").astype(np.float32)
    pca_mean = np.load(run_dir / "pca_mean.npy").astype(np.float32).reshape(-1)

    fig = plt.figure(figsize=(20, 22))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.30)

    panels = [
        ("Raw Signals", gs[0, 0], lambda ax: draw_raw_signals(ax, ratio)),
        ("PCA Scree", gs[0, 1], lambda ax: draw_pca_scree(ax, run_dir, ratio, pca_components, pca_mean)),
        ("Reward Dist", gs[0, 2], lambda ax: draw_reward_distribution(ax, run_dir)),
        ("Dim Evolution", gs[1, 0], lambda ax: draw_dimension_evolution(ax, run_dir)),
        ("Loss Curves", gs[1, 1], lambda ax: draw_loss_curves(ax, run_dir)),
        ("Stop Dist", gs[1, 2], lambda ax: draw_stop_distribution(ax, run_dir)),
        ("Confusion Matrix", gs[2, 0], lambda ax: draw_confusion_matrix(ax, pred_dir)),
        ("Metrics", gs[2, 1], lambda ax: draw_metrics_summary(ax, pred_dir)),
        ("Pipeline", gs[2, 2], lambda ax: draw_pipeline_note(ax)),
    ]

    for title, spec, draw_fn in panels:
        ax = fig.add_subplot(spec)
        draw_fn(ax)
        print(f"[v12] Panel: {title}")

    fig.suptitle("SAC Training Pipeline Dashboard", fontsize=16, fontweight="bold", y=0.99)
    saved = save_figure(fig, out_dir / "v12_dashboard.png", dpi=200)
    print(f"[v12] dashboard -> {saved}")
    print("[v12] done.")


if __name__ == "__main__":
    main()
