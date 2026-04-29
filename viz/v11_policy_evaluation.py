"""测试集预测评估。

图表:
  (a) p_light_on / pred_light_on / recorded_light_on 时间序列
  (b) 混淆矩阵热力图
  (c) p_light_on 分布直方图, 按 recorded=0 vs 1 分组
  (d) 滑动窗口准确率折线图
  (e) 指标汇总: accuracy/precision/recall/F1 柱状图
"""

import argparse
import csv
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


def load_predictions(csv_path: Path) -> list:
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_summary(json_path: Path) -> dict:
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_prediction_timeline(rows: list, out_dir: Path) -> Path:
    """p_light_on / pred_light_on / recorded_light_on 时间序列。"""
    n_show = min(500, len(rows))
    rows_show = rows[-n_show:]  # Show last N for better visibility

    seq = [int(r["seq_idx"]) for r in rows_show]
    p_light = [float(r["p_light_on"]) for r in rows_show]
    pred = [int(r["pred_light_on"]) for r in rows_show]
    recorded = [int(r["recorded_light_on"]) for r in rows_show]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(seq, p_light, color=COLORS["blue"], linewidth=1.2, label="p(light=1)")
    ax1.axhline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1.0, label="threshold=0.5")
    ax1.set_ylabel("p(light=1)")
    ax1.set_title("Ensemble action probability over test frames")
    ax1.legend(fontsize=8)

    ax2.step(seq, pred, color=COLORS["green"], linewidth=1.2, where="mid", label="Predicted")
    ax2.step(seq, recorded, color=COLORS["orange"], linewidth=1.2, where="mid", label="Recorded")
    ax2.set_xlabel("Frame seq_idx")
    ax2.set_ylabel("Action (0/1)")
    ax2.set_title("Predicted vs Recorded actions")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return save_figure(fig, out_dir / "v11a_prediction_timeline.png", dpi=STYLE.dpi_high)


def plot_confusion_matrix(rows: list, out_dir: Path) -> Path:
    """混淆矩阵热力图。"""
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
    cm_norm = cm / cm.sum()

    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm_norm, aspect="auto", cmap="Blues", vmin=0, vmax=1, origin="upper")

    labels = [["TN", "FP"], ["FN", "TP"]]
    true_labels = ["Recorded=0", "Recorded=1"]
    pred_labels = ["Pred=0", "Pred=1"]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{int(cm[i, j])}\n({cm_norm[i, j]*100:.1f}%)",
                    ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if cm_norm[i, j] > 0.5 else COLORS["dark"])

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(pred_labels)
    ax.set_yticklabels(true_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Recorded")
    ax.set_title("Confusion Matrix")

    total = cm.sum()
    acc = (tp + tn) / total if total > 0 else 0
    ax.text(0.5, -0.18, f"Accuracy = {acc:.4f}  |  Total test frames = {int(total)}",
            transform=ax.transAxes, ha="center", fontsize=10)
    return save_figure(fig, out_dir / "v11b_confusion_matrix.png", dpi=STYLE.dpi_high)


def plot_prob_distribution_by_label(rows: list, out_dir: Path) -> Path:
    """p_light_on 分布直方图, 按 recorded=0 vs 1 分组着色。"""
    probs_0 = [float(r["p_light_on"]) for r in rows if int(r["recorded_light_on"]) == 0]
    probs_1 = [float(r["p_light_on"]) for r in rows if int(r["recorded_light_on"]) == 1]

    fig, ax = plt.subplots(figsize=STYLE.figsize_small)
    bins = np.linspace(0, 1, 41)
    ax.hist(probs_0, bins=bins, color=COLORS["blue"], alpha=0.6, edgecolor="white", linewidth=0.3,
            label=f"Recorded=0 (n={len(probs_0)})")
    ax.hist(probs_1, bins=bins, color=COLORS["red"], alpha=0.6, edgecolor="white", linewidth=0.3,
            label=f"Recorded=1 (n={len(probs_1)})")
    ax.axvline(0.5, color=COLORS["dark"], linestyle="--", linewidth=1.5, label="threshold=0.5")
    ax.set_xlabel("p(light=1)")
    ax.set_ylabel("Count")
    ax.set_title("Ensemble p(light=1) distribution by recorded label")
    ax.legend(fontsize=8)
    return save_figure(fig, out_dir / "v11c_prob_by_label.png")


def plot_sliding_accuracy(rows: list, out_dir: Path) -> Path:
    """滑动窗口准确率折线图。"""
    correct = np.array([int(r.get("correct", 0) == 1 or r.get("correct") == "1")
                        for r in rows], dtype=np.float32)
    window = min(200, len(correct) // 5)
    if window < 5:
        window = max(5, len(correct) // 2)

    if len(correct) > window:
        kernel = np.ones(window, dtype=np.float32) / window
        acc_smooth = np.convolve(correct, kernel, mode="valid")
        seq = np.arange(window - 1, len(correct))
    else:
        acc_smooth = np.array([np.mean(correct)] * len(correct))
        seq = np.arange(len(correct))

    fig, ax = plt.subplots(figsize=STYLE.figsize_wide)
    ax.plot(seq, acc_smooth, color=COLORS["blue"], linewidth=1.5)
    ax.axhline(np.mean(correct), color=COLORS["red"], linestyle="--", linewidth=1.2,
               label=f"Overall accuracy = {np.mean(correct):.4f}")
    ax.axhline(0.5, color=COLORS["gray"], linestyle=":", linewidth=1.0, label="random=0.5")
    ax.set_xlabel("Frame index (test set)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Sliding window accuracy (window={window})")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    return save_figure(fig, out_dir / "v11d_sliding_accuracy.png")


def plot_metrics_summary(rows: list, summary: dict, out_dir: Path) -> Path:
    """指标汇总柱状图: accuracy/precision/recall/F1。"""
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

    def div_or_zero(a, b):
        return a / b if b > 0 else 0.0

    accuracy = div_or_zero(tp + tn, tp + tn + fp + fn)
    precision = div_or_zero(tp, tp + fp)
    recall = div_or_zero(tp, tp + fn)
    f1 = div_or_zero(2 * precision * recall, precision + recall)

    metric_names = ["Accuracy", "Precision", "Recall", "F1"]
    metric_values = [accuracy, precision, recall, f1]
    metric_colors = [COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["purple"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(metric_names, metric_values, color=metric_colors, alpha=0.85, edgecolor=COLORS["dark"], linewidth=1.2)
    for bar, val in zip(bars, metric_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.4f}", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Binary classification metrics")
    # Add text with counts
    ax.text(0.5, -0.18,
            f"TP={tp}  TN={tn}  FP={fp}  FN={fn}  |  Total={tp+tn+fp+fn}",
            transform=ax.transAxes, ha="center", fontsize=9, color=COLORS["gray"])

    return save_figure(fig, out_dir / "v11e_metrics_summary.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="测试集预测评估")
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/viz"))
    args = parser.parse_args()

    pred_dir = args.prediction_dir if args.prediction_dir.is_absolute() else _PROJECT_ROOT / args.prediction_dir
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pred_dir.exists():
        raise FileNotFoundError(f"Prediction dir not found: {pred_dir}")

    csv_path = pred_dir / "test_light_predictions.csv"
    json_path = pred_dir / "summary.json"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    print(f"[v11] Loading predictions from: {pred_dir}")
    rows = load_predictions(csv_path)
    summary = load_summary(json_path) if json_path.exists() else {}
    print(f"[v11] test rows={len(rows)}")

    for name, fn in [
        ("prediction_timeline", lambda: plot_prediction_timeline(rows, out_dir)),
        ("confusion_matrix", lambda: plot_confusion_matrix(rows, out_dir)),
        ("prob_by_label", lambda: plot_prob_distribution_by_label(rows, out_dir)),
        ("sliding_accuracy", lambda: plot_sliding_accuracy(rows, out_dir)),
        ("metrics_summary", lambda: plot_metrics_summary(rows, summary, out_dir)),
    ]:
        saved = fn()
        print(f"[v11] {name} -> {saved}")

    print("[v11] done.")


if __name__ == "__main__":
    main()
