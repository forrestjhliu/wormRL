"""Metrics tracking, convergence score computation, and visualization for online RL."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from sac.data_utils import compute_reward_signal
from utils.best_checkpoints import json_safe as _json_safe


def compute_online_convergence_score(
    td_errors: np.ndarray,
    q_values: np.ndarray,
    epsilon: float,
    window: int = 100,
) -> Dict[str, float]:
    """
    Compute convergence metrics for online DQN.

    Returns dict with:
    - td_error_ma: moving average of TD errors (lower = stable)
    - q_value_cv: coefficient of variation of Q values (lower = stable)
    - q_value_ma: moving average Q value
    - epsilon: current exploration rate
    - convergence_score: composite score (lower is better)
    """
    td_errors = np.asarray(td_errors, dtype=np.float32).flatten()
    q_values = np.asarray(q_values, dtype=np.float32).flatten()

    td_ma = float(np.mean(td_errors[-window:])) if len(td_errors) >= window else float(np.mean(td_errors)) if len(td_errors) > 0 else float('nan')
    td_cv = float(np.std(td_errors) / (np.abs(td_ma) + 1e-8)) if td_ma != 0 else float('nan')

    q_ma = float(np.mean(q_values[-window:])) if len(q_values) >= window else float(np.mean(q_values)) if len(q_values) > 0 else float('nan')
    q_cv = float(np.std(q_values) / (np.abs(q_ma) + 1e-8)) if q_ma != 0 else float('nan')

    # Composite score: lower is better (stable training)
    # Normalize components to similar scales
    score = td_cv + q_cv + (epsilon / 10.0)  # epsilon contributes 0 to 0.1

    return {
        "td_error_ma": td_ma,
        "td_error_cv": td_cv,
        "q_value_ma": q_ma,
        "q_value_cv": q_cv,
        "epsilon": epsilon,
        "convergence_score": score,
    }


def _compute_reward_signal_from_states(
    states: np.ndarray,
    target: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Compute raw and centered replay-style rewards without normalization."""
    states = np.asarray(states, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32).reshape(-1)

    raw, stats = compute_reward_signal(
        states,
        target=target,
        action_mask=None,
        normalize=False,
        clip=0.0,
    )
    start = int(stats["start_index"])
    end = int(stats["end_index_exclusive"])
    horizon = int(stats["horizon"])

    pair_mask = np.isfinite(raw)
    eval_states = states[start:end][pair_mask].astype(np.float32)
    future_states = states[start + horizon: end + horizon][pair_mask].astype(np.float32)
    raw = raw[pair_mask].astype(np.float32)

    raw_mean = float(np.nanmean(raw))
    centered = (raw - raw_mean).astype(np.float32)

    return raw, centered, eval_states, future_states, stats


def build_pseudo_reward_eval(states: np.ndarray, target: np.ndarray) -> Dict:
    """Build evaluation data for pseudo reward computation (offline reference).

    Reward logic is centralized in _compute_reward_signal_from_states().
    """
    raw, centered, eval_states, future_states, stats = _compute_reward_signal_from_states(states, target)

    return {
        "states": eval_states,
        "future_states": future_states,
        "raw": raw,
        "centered": centered,
        "raw_mean": float(np.nanmean(raw)),
        "raw_std": float(np.nanstd(raw)),
        "raw_positive_ratio": float((raw > 0).mean()),
    }


def compute_pseudo_reward_metrics(
    prob_action1: np.ndarray,
    raw_reward: np.ndarray,
    centered_reward: np.ndarray,
    threshold: float = 0.5,
    prefix: str = "pseudo_reward",
) -> Dict[str, float]:
    """Compute pseudo reward metrics given action1 probabilities and rewards."""
    p1 = np.asarray(prob_action1, dtype=np.float32).reshape(-1)
    raw = np.asarray(raw_reward, dtype=np.float32).reshape(-1)
    centered = np.asarray(centered_reward, dtype=np.float32).reshape(-1)

    if p1.shape[0] == 0:
        return {f"{prefix}_{k}": float('nan') for k in [
            "soft_raw", "hard_raw", "soft_lift", "hard_lift",
            "action1_ratio", "action1_count", "conditional_raw_mean",
        ]}

    hard = (p1 > threshold).astype(np.float32)
    picked = hard > 0.5
    action_count = int(picked.sum())

    if action_count > 0:
        conditional_raw = float(raw[picked].mean())
        conditional_lift = float(centered[picked].mean())
        positive_pick_ratio = float((raw[picked] > 0).mean())
    else:
        conditional_raw = float('nan')
        conditional_lift = float('nan')
        positive_pick_ratio = float('nan')

    return {
        f"{prefix}_soft_raw": float(np.mean(raw * p1)),
        f"{prefix}_hard_raw": float(np.mean(raw * hard)),
        f"{prefix}_soft_lift": float(np.mean(centered * p1)),
        f"{prefix}_hard_lift": float(np.mean(centered * hard)),
        f"{prefix}_action1_ratio": float(hard.mean()),
        f"{prefix}_action1_count": action_count,
        f"{prefix}_conditional_raw_mean": conditional_raw,
        f"{prefix}_conditional_lift_mean": conditional_lift,
        f"{prefix}_positive_pick_ratio": positive_pick_ratio,
        f"{prefix}_raw_mean": float(raw.mean()),
        f"{prefix}_raw_std": float(raw.std()),
    }


class OnlineLogger:
    """Logger for online RL training with metrics tracking and visualization."""

    def __init__(
        self,
        out_dir: str,
        eval_states: np.ndarray,
        eval_future_states: np.ndarray,
        eval_raw_reward: np.ndarray,
        eval_centered_reward: np.ndarray,
        log_interval: int = 10,
        eval_interval: int = 100,
        save_interval: int = 500,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.save_interval = save_interval

        # Offline evaluation data for pseudo reward
        self.eval_states = eval_states
        self.eval_future_states = eval_future_states
        self.eval_raw_reward = eval_raw_reward
        self.eval_centered_reward = eval_centered_reward

        # Training history
        self.history: List[Dict] = []
        self.eval_history: List[Dict] = []

        # Metrics buffers
        self.recent_losses: List[float] = []
        self.recent_rewards: List[float] = []
        self.q_values_buffer: List[float] = []
        self.td_errors_buffer: List[float] = []

        # Best tracking
        self.best_convergence_score = float('inf')
        self.best_pseudo_reward = float('-inf')
        self.best_hard_lift = float('-inf')
        self.best_step = 0
        self.best_convergence_step = 0
        self.best_soft_lift_step = 0
        self.best_hard_lift_step = 0

    def add_training_step(
        self,
        step: int,
        loss: Optional[float],
        reward: float,
        q_value: Optional[float] = None,
        td_error: Optional[float] = None,
    ):
        """Record a training step."""
        if loss is not None:
            self.recent_losses.append(loss)
        if reward != 0 or len(self.recent_rewards) < 100:
            self.recent_rewards.append(reward)
        if q_value is not None:
            self.q_values_buffer.append(q_value)
        if td_error is not None:
            self.td_errors_buffer.append(td_error)

        record = {
            "step": int(step),
            "reward": float(reward),
        }
        if loss is not None:
            record["loss"] = float(loss)
        if q_value is not None:
            record["q_value"] = float(q_value)
        if td_error is not None:
            record["td_error"] = float(td_error)
        self.history.append(record)

        # Keep buffers bounded
        max_buffer = 10000
        if len(self.recent_losses) > max_buffer:
            self.recent_losses = self.recent_losses[-max_buffer:]
        if len(self.recent_rewards) > max_buffer:
            self.recent_rewards = self.recent_rewards[-max_buffer:]
        if len(self.q_values_buffer) > max_buffer:
            self.q_values_buffer = self.q_values_buffer[-max_buffer:]
        if len(self.td_errors_buffer) > max_buffer:
            self.td_errors_buffer = self.td_errors_buffer[-max_buffer:]
        if len(self.history) > max_buffer:
            self.history = self.history[-max_buffer:]

    def evaluate_policy(self, agent, step: int) -> Dict:
        """Evaluate current policy on offline evaluation set."""
        import torch

        if len(self.eval_states) == 0 or self.eval_states.shape[0] == 0:
            return {}

        states_t = torch.FloatTensor(self.eval_states).to(agent.device)
        with torch.no_grad():
            q_vals = agent.q_network(states_t).cpu().numpy()

        # Get action probabilities (softmax of Q values)
        q_max = q_vals.max(axis=1, keepdims=True)
        q_exp = np.exp(q_vals - q_max)
        probs = q_exp / (q_exp.sum(axis=1, keepdims=True) + 1e-8)
        prob_action1 = probs[:, 1]  # Assuming action 1 is light on

        metrics = compute_pseudo_reward_metrics(
            prob_action1,
            self.eval_raw_reward,
            self.eval_centered_reward,
            threshold=0.5,
            prefix="eval",
        )

        # Q-value stats
        metrics["eval_q_value_ma"] = float(np.mean(q_vals.max(axis=1)))
        metrics["eval_q_value_std"] = float(np.std(q_vals.max(axis=1)))

        # Convergence score
        conv = compute_online_convergence_score(
            np.array(self.td_errors_buffer[-500:]) if self.td_errors_buffer else np.array([0.0]),
            np.array(self.q_values_buffer[-500:]) if self.q_values_buffer else np.array([0.0]),
            agent.epsilon,
        )
        metrics.update({k: v for k, v in conv.items() if k != 'convergence_score'})
        metrics["eval_convergence_score"] = conv["convergence_score"]

        metrics["step"] = step
        metrics["epsilon"] = agent.epsilon

        # Update best
        if conv["convergence_score"] < self.best_convergence_score:
            self.best_convergence_score = conv["convergence_score"]
            self.best_convergence_step = step
            metrics["is_best_convergence"] = True

        eval_hard_lift = metrics.get("eval_hard_lift", float('nan'))
        if not np.isnan(eval_hard_lift) and eval_hard_lift > self.best_hard_lift:
            self.best_hard_lift = eval_hard_lift
            self.best_hard_lift_step = step
            self.best_step = step
            metrics["is_best_hard_lift"] = True

        eval_pseudo = metrics.get("eval_soft_lift", float('nan'))
        if not np.isnan(eval_pseudo) and eval_pseudo > self.best_pseudo_reward:
            self.best_pseudo_reward = eval_pseudo
            self.best_soft_lift_step = step
            metrics["is_best_soft_lift"] = True
            # Backward-compatible flag used by older analysis scripts.
            metrics["is_best_pseudo"] = True

        self.eval_history.append(metrics)
        return metrics

    def should_log(self, step: int) -> bool:
        return step % self.log_interval == 0

    def should_eval(self, step: int) -> bool:
        return step % self.eval_interval == 0 and step > 0

    def should_save(self, step: int) -> bool:
        return step > 0 and step % self.save_interval == 0

    def log_summary(self, step: int, agent) -> str:
        """Get formatted log string."""
        recent_loss = np.mean(self.recent_losses[-100:]) if self.recent_losses else 0.0
        recent_reward = np.mean(self.recent_rewards[-100:]) if self.recent_rewards else 0.0
        replay_size = len(agent.replay) if hasattr(agent, 'replay') else 0

        return (
            f"step={step:6d} | "
            f"eps={agent.epsilon:.3f} | "
            f"loss={recent_loss:.4f} | "
            f"reward={recent_reward:.4f} | "
            f"buf={replay_size}"
        )

    def save_json_logs(self):
        """Save training logs as JSON."""
        log_path = self.out_dir / "train_log.json"
        with open(log_path, "w") as f:
            json.dump({
                "history": _json_safe([h for h in self.history if "step" in h]),
                "eval_history": _json_safe(self.eval_history),
                "best": _json_safe({
                    "best_convergence_score": self.best_convergence_score,
                    "best_convergence_step": self.best_convergence_step,
                    "best_soft_lift": self.best_pseudo_reward,
                    "best_soft_lift_step": self.best_soft_lift_step,
                    "best_hard_lift": self.best_hard_lift,
                    "best_hard_lift_step": self.best_hard_lift_step,
                }),
            }, f, indent=2)

        eval_path = self.out_dir / "eval_log.jsonl"
        with open(eval_path, "w") as f:
            for rec in self.eval_history:
                f.write(json.dumps(_json_safe(rec)) + "\n")

        self.save_html_report()

    def save_html_report(self) -> Path:
        """Save a self-contained interactive HTML dashboard for training metrics."""
        payload = _json_safe({
            "history": [h for h in self.history if "step" in h],
            "eval_history": self.eval_history,
            "best_convergence_score": self.best_convergence_score,
            "best_pseudo_reward": self.best_pseudo_reward,
            "best_hard_lift": self.best_hard_lift,
            "best_step": self.best_step,
            "best_convergence_step": self.best_convergence_step,
            "best_soft_lift_step": self.best_soft_lift_step,
            "best_hard_lift_step": self.best_hard_lift_step,
        })
        report_path = self.out_dir / "training_report.html"
        data_json = json.dumps(payload, ensure_ascii=True)
        html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Online DQN Training Report</title>
  <style>
    :root {
      --bg: #f7f7f4;
      --panel: #ffffff;
      --ink: #202124;
      --muted: #646a73;
      --line: #d9ddd6;
      --line-strong: #b9c0b7;
      --green: #237a57;
      --blue: #2f65b7;
      --red: #bb4d3e;
      --yellow: #a06a00;
      --violet: #7357a8;
      --cyan: #127481;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Segoe UI, Arial, sans-serif;
      line-height: 1.45;
    }
    main {
      width: min(1240px, calc(100vw - 32px));
      margin: 24px auto 40px;
    }
    header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
    }
    h1 {
      font-size: 28px;
      line-height: 1.1;
      margin: 0 0 6px;
      font-weight: 700;
    }
    h2 {
      font-size: 16px;
      margin: 0 0 10px;
      font-weight: 650;
    }
    .muted { color: var(--muted); font-size: 13px; }
    .cards {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }
    .card, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }
    .card { padding: 12px 14px; min-height: 76px; }
    .label {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0;
    }
    .value {
      font-size: 23px;
      font-weight: 700;
      margin-top: 4px;
      font-variant-numeric: tabular-nums;
      overflow-wrap: anywhere;
    }
    .layout {
      display: grid;
      grid-template-columns: 260px minmax(0, 1fr);
      gap: 12px;
      align-items: start;
    }
    .panel { padding: 12px; }
    .main-panel { min-height: 590px; }
    .control-group { margin-bottom: 16px; }
    .buttons {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    button {
      appearance: none;
      border: 1px solid var(--line-strong);
      background: #fff;
      color: var(--ink);
      border-radius: 6px;
      padding: 6px 9px;
      font: inherit;
      font-size: 13px;
      cursor: pointer;
    }
    button.active {
      border-color: var(--blue);
      box-shadow: inset 0 0 0 1px var(--blue);
    }
    label.option {
      display: flex;
      align-items: center;
      gap: 7px;
      padding: 5px 0;
      font-size: 13px;
      color: var(--ink);
      cursor: pointer;
    }
    input[type="checkbox"] { width: 15px; height: 15px; }
    .swatch {
      display: inline-block;
      width: 11px;
      height: 11px;
      border-radius: 50%;
      flex: 0 0 auto;
    }
    .chart-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 8px;
    }
    .chart-tools {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      color: var(--muted);
      font-size: 13px;
    }
    select {
      border: 1px solid var(--line-strong);
      border-radius: 6px;
      background: #fff;
      padding: 5px 7px;
      font: inherit;
      font-size: 13px;
    }
    svg {
      width: 100%;
      height: 430px;
      display: block;
      overflow: visible;
      border-top: 1px solid var(--line);
      border-bottom: 1px solid var(--line);
      background: #fffdfa;
    }
    .axis { stroke: #aeb4ad; stroke-width: 1; }
    .gridline { stroke: #e8ebe6; stroke-width: 1; }
    .series { fill: none; stroke-width: 2.2; }
    .focus-line { stroke: #757b82; stroke-width: 1; stroke-dasharray: 4 4; }
    .focus-dot { stroke: #fff; stroke-width: 2; }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      color: var(--muted);
      font-size: 12px;
      margin-top: 9px;
    }
    .tooltip {
      min-height: 92px;
      margin-top: 10px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 9px 10px;
      background: #fbfbf8;
      font-size: 13px;
    }
    .tooltip-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 5px 12px;
      margin-top: 6px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 7px 8px;
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    th:first-child, td:first-child { text-align: left; }
    .table-panel { margin-top: 12px; }
    @media (max-width: 900px) {
      .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .layout { grid-template-columns: 1fr; }
      header, .chart-head { display: block; }
      svg { height: 340px; }
      .tooltip-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Online DQN Training Report</h1>
      <div class="muted" id="subtitle">Generated from train_log.json</div>
    </div>
    <div class="muted" id="stamp"></div>
  </header>
  <section class="cards" id="cards"></section>

  <section class="layout">
    <aside class="panel">
      <div class="control-group">
        <h2>Metric Groups</h2>
        <div class="buttons" id="presets"></div>
      </div>
      <div class="control-group">
        <h2>Metrics</h2>
        <div id="metricOptions"></div>
      </div>
      <div class="control-group">
        <h2>View</h2>
        <label class="option"><input id="normalizeToggle" type="checkbox" checked> normalize selected series</label>
        <label class="option"><input id="pointsToggle" type="checkbox" checked> show points</label>
      </div>
      <div class="muted">Hover on the chart to inspect raw metric values at the nearest step.</div>
    </aside>

    <section>
      <div class="panel main-panel">
        <div class="chart-head">
          <div>
            <h2>Interactive Metrics</h2>
            <div class="muted" id="chartSubtitle">Selected metrics share one timeline.</div>
          </div>
          <div class="chart-tools">
            <span>step range</span>
            <select id="rangeSelect">
              <option value="all">all</option>
              <option value="1000">last 1000</option>
              <option value="500">last 500</option>
            </select>
          </div>
        </div>
        <svg id="mainChart"></svg>
        <div class="legend" id="legend"></div>
        <div class="tooltip" id="tooltip">Move over the chart to inspect metrics.</div>
      </div>
      <div class="panel table-panel">
        <h2>Latest Evaluation Rows</h2>
        <div id="table"></div>
      </div>
    </section>
  </section>
</main>
<script id="training-data" type="application/json">__DATA__</script>
<script>
const payload = JSON.parse(document.getElementById('training-data').textContent);
const history = payload.history || [];
const evalHistory = payload.eval_history || [];
const fmt = (value, digits = 4) => Number.isFinite(value) ? value.toFixed(digits) : 'n/a';
const pct = (value) => Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : 'n/a';
const last = (items) => items.length ? items[items.length - 1] : {};
const lastTrain = last(history);
const lastEval = last(evalHistory);
document.getElementById('stamp').textContent = new Date().toLocaleString();
document.getElementById('subtitle').textContent = `${history.length} train records, ${evalHistory.length} eval records`;

function addCard(label, value) {
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `<div class="label">${label}</div><div class="value">${value}</div>`;
  document.getElementById('cards').appendChild(card);
}
addCard('Last Step', lastTrain.step ?? lastEval.step ?? 'n/a');
addCard('Loss', fmt(lastTrain.loss));
addCard('Soft Lift', fmt(lastEval.eval_soft_lift));
addCard('Convergence', fmt(lastEval.eval_convergence_score));
addCard('Epsilon', fmt(lastEval.epsilon ?? lastTrain.epsilon));
addCard('Action 1 Ratio', pct(lastEval.eval_action1_ratio));
addCard('Best Lift', fmt(payload.best_pseudo_reward));
addCard('Best Conv', fmt(payload.best_convergence_score));

const metrics = [
  {id: 'loss', label: 'Loss', source: 'train', key: 'loss', color: '#2f65b7', preset: ['overview', 'train']},
  {id: 'reward', label: 'Reward', source: 'train', key: 'reward', color: '#237a57', preset: ['overview', 'train', 'reward']},
  {id: 'q_value', label: 'Q Value', source: 'train', key: 'q_value', color: '#7357a8', preset: ['train', 'value']},
  {id: 'td_error', label: 'TD Error', source: 'train', key: 'td_error', color: '#bb4d3e', preset: ['train', 'stability']},
  {id: 'soft_lift', label: 'Soft Lift', source: 'eval', key: 'eval_soft_lift', color: '#127481', preset: ['overview', 'reward']},
  {id: 'hard_lift', label: 'Hard Lift', source: 'eval', key: 'eval_hard_lift', color: '#a06a00', preset: ['reward']},
  {id: 'convergence', label: 'Convergence', source: 'eval', key: 'eval_convergence_score', color: '#bb4d3e', preset: ['overview', 'stability']},
  {id: 'epsilon', label: 'Epsilon', source: 'eval', key: 'epsilon', color: '#237a57', preset: ['stability']},
  {id: 'action_ratio', label: 'Action 1 Ratio', source: 'eval', key: 'eval_action1_ratio', color: '#7357a8', preset: ['overview', 'policy']},
  {id: 'eval_q', label: 'Eval Q Mean', source: 'eval', key: 'eval_q_value_ma', color: '#2f65b7', preset: ['value']},
  {id: 'eval_td', label: 'TD Mean', source: 'eval', key: 'td_error_ma', color: '#a06a00', preset: ['value', 'stability']},
];
const presets = [
  {id: 'overview', label: 'Overview'},
  {id: 'train', label: 'Train'},
  {id: 'reward', label: 'Reward'},
  {id: 'stability', label: 'Stability'},
  {id: 'policy', label: 'Policy'},
  {id: 'value', label: 'Value'},
];
let activePreset = 'overview';

function rowsFor(metric) {
  return metric.source === 'train' ? history : evalHistory;
}
function metricPoints(metric) {
  return rowsFor(metric)
    .map(row => ({step: Number(row.step), value: Number(row[metric.key])}))
    .filter(point => Number.isFinite(point.step) && Number.isFinite(point.value));
}
function selectedMetrics() {
  return metrics.filter(metric => document.getElementById(`metric-${metric.id}`)?.checked);
}

function renderControls() {
  const presetRoot = document.getElementById('presets');
  presetRoot.innerHTML = presets.map(preset => `<button type="button" data-preset="${preset.id}">${preset.label}</button>`).join('');
  presetRoot.querySelectorAll('button').forEach(button => {
    button.addEventListener('click', () => {
      activePreset = button.dataset.preset;
      metrics.forEach(metric => {
        const input = document.getElementById(`metric-${metric.id}`);
        if (input) input.checked = metric.preset.includes(activePreset);
      });
      updatePresetButtons();
      draw();
    });
  });

  const metricRoot = document.getElementById('metricOptions');
  metricRoot.innerHTML = metrics.map(metric => `
    <label class="option">
      <input id="metric-${metric.id}" type="checkbox" ${metric.preset.includes(activePreset) ? 'checked' : ''}>
      <span class="swatch" style="background:${metric.color}"></span>
      <span>${metric.label}</span>
    </label>`).join('');
  metricRoot.querySelectorAll('input').forEach(input => input.addEventListener('change', draw));
  document.getElementById('normalizeToggle').addEventListener('change', draw);
  document.getElementById('pointsToggle').addEventListener('change', draw);
  document.getElementById('rangeSelect').addEventListener('change', draw);
  updatePresetButtons();
}
function updatePresetButtons() {
  document.querySelectorAll('#presets button').forEach(button => {
    button.classList.toggle('active', button.dataset.preset === activePreset);
  });
}

function draw() {
  const svg = document.getElementById('mainChart');
  const legend = document.getElementById('legend');
  const tooltip = document.getElementById('tooltip');
  const width = 980, height = 430, pad = {left: 50, right: 22, top: 18, bottom: 34};
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.innerHTML = '';

  const normalize = document.getElementById('normalizeToggle').checked;
  const showPoints = document.getElementById('pointsToggle').checked;
  const rangeValue = document.getElementById('rangeSelect').value;
  const selected = selectedMetrics();
  const rawSeries = selected.map(metric => ({metric, data: metricPoints(metric)}));
  const allSteps = rawSeries.flatMap(series => series.data.map(point => point.step));
  if (!allSteps.length) {
    legend.innerHTML = '';
    tooltip.textContent = 'No data for the selected metrics.';
    const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    text.setAttribute('x', width / 2);
    text.setAttribute('y', height / 2);
    text.setAttribute('text-anchor', 'middle');
    text.setAttribute('fill', '#646a73');
    text.textContent = 'No data selected';
    svg.appendChild(text);
    return;
  }

  let minStep = Math.min(...allSteps);
  let maxStep = Math.max(...allSteps);
  if (rangeValue !== 'all') minStep = Math.max(minStep, maxStep - Number(rangeValue));
  const series = rawSeries
    .map(item => ({metric: item.metric, data: item.data.filter(point => point.step >= minStep && point.step <= maxStep)}))
    .filter(item => item.data.length);
  const visible = series.flatMap(item => item.data.map(point => ({...point, metric: item.metric})));
  const values = visible.map(point => point.value);
  let minY = normalize ? 0 : Math.min(...values);
  let maxY = normalize ? 1 : Math.max(...values);
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const yPad = normalize ? 0.02 : (maxY - minY) * 0.08;
  minY -= yPad;
  maxY += yPad;
  const x0 = pad.left, x1 = width - pad.right, y0 = height - pad.bottom, y1 = pad.top;
  const sx = step => x0 + (step - minStep) / Math.max(maxStep - minStep, 1) * (x1 - x0);
  const sy = value => y0 - (value - minY) / Math.max(maxY - minY, 1e-9) * (y0 - y1);
  const displayValue = (value, data) => {
    if (!normalize) return value;
    const vals = data.map(point => point.value);
    const localMin = Math.min(...vals);
    const localMax = Math.max(...vals);
    if (localMax === localMin) return 0.5;
    return (value - localMin) / (localMax - localMin);
  };

  for (let i = 0; i <= 5; i++) {
    const y = y1 + i * (y0 - y1) / 5;
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', x0);
    line.setAttribute('x2', x1);
    line.setAttribute('y1', y);
    line.setAttribute('y2', y);
    line.setAttribute('class', 'gridline');
    svg.appendChild(line);
  }
  const axes = [
    ['line', {x1: x0, x2: x1, y1: y0, y2: y0, class: 'axis'}],
    ['line', {x1: x0, x2: x0, y1: y1, y2: y0, class: 'axis'}],
  ];
  axes.forEach(([tag, attrs]) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
    svg.appendChild(el);
  });
  [
    [x0, height - 10, Math.round(minStep)],
    [x1 - 30, height - 10, Math.round(maxStep)],
    [8, y0, fmt(minY, 2)],
    [8, y1 + 4, fmt(maxY, 2)],
  ].forEach(([x, y, label]) => {
    const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    text.setAttribute('x', x);
    text.setAttribute('y', y);
    text.setAttribute('fill', '#646a73');
    text.setAttribute('font-size', '11');
    text.textContent = label;
    svg.appendChild(text);
  });

  series.forEach(item => {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('class', 'series');
    path.setAttribute('stroke', item.metric.color);
    path.setAttribute('d', item.data.map((point, i) => {
      const yValue = displayValue(point.value, item.data);
      return `${i ? 'L' : 'M'}${sx(point.step).toFixed(1)},${sy(yValue).toFixed(1)}`;
    }).join(' '));
    svg.appendChild(path);
    if (showPoints && item.data.length <= 220) {
      item.data.forEach(point => {
        const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        dot.setAttribute('cx', sx(point.step));
        dot.setAttribute('cy', sy(displayValue(point.value, item.data)));
        dot.setAttribute('r', 2.5);
        dot.setAttribute('fill', item.metric.color);
        svg.appendChild(dot);
      });
    }
  });

  const focusLine = document.createElementNS('http://www.w3.org/2000/svg', 'line');
  focusLine.setAttribute('y1', y1);
  focusLine.setAttribute('y2', y0);
  focusLine.setAttribute('class', 'focus-line');
  focusLine.style.display = 'none';
  svg.appendChild(focusLine);
  const overlay = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  overlay.setAttribute('x', x0);
  overlay.setAttribute('y', y1);
  overlay.setAttribute('width', x1 - x0);
  overlay.setAttribute('height', y0 - y1);
  overlay.setAttribute('fill', 'transparent');
  svg.appendChild(overlay);
  const focusDots = [];
  overlay.addEventListener('mousemove', event => {
    const rect = svg.getBoundingClientRect();
    const mouseX = (event.clientX - rect.left) / rect.width * width;
    const step = minStep + (mouseX - x0) / (x1 - x0) * (maxStep - minStep);
    const nearest = series.map(item => {
      let best = null;
      for (const point of item.data) {
        const dist = Math.abs(point.step - step);
        if (best === null || dist < best.dist) best = {point, dist};
      }
      return best ? {metric: item.metric, point: best.point, data: item.data} : null;
    }).filter(Boolean);
    if (!nearest.length) return;
    const focusStep = nearest[0].point.step;
    focusLine.style.display = 'block';
    focusLine.setAttribute('x1', sx(focusStep));
    focusLine.setAttribute('x2', sx(focusStep));
    focusDots.forEach(dot => dot.remove());
    focusDots.length = 0;
    nearest.forEach(item => {
      const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      dot.setAttribute('cx', sx(item.point.step));
      dot.setAttribute('cy', sy(displayValue(item.point.value, item.data)));
      dot.setAttribute('r', 4);
      dot.setAttribute('fill', item.metric.color);
      dot.setAttribute('class', 'focus-dot');
      svg.appendChild(dot);
      focusDots.push(dot);
    });
    tooltip.innerHTML = `<strong>step ${focusStep}</strong><div class="tooltip-grid">${
      nearest.map(item => `<div><span class="swatch" style="background:${item.metric.color}"></span>${item.metric.label}: <strong>${fmt(item.point.value)}</strong></div>`).join('')
    }</div>`;
  });
  overlay.addEventListener('mouseleave', () => {
    focusLine.style.display = 'none';
    focusDots.forEach(dot => dot.remove());
    focusDots.length = 0;
  });

  legend.innerHTML = series.map(item => `<span><i class="swatch" style="background:${item.metric.color}"></i>${item.metric.label}</span>`).join('');
  document.getElementById('chartSubtitle').textContent = normalize
    ? 'Selected metrics are normalized independently to compare shape and timing.'
    : 'Selected metrics use their raw values on one shared y-axis.';
}

function renderTable() {
  const rows = evalHistory.slice(-12).reverse();
  document.getElementById('table').innerHTML = rows.length ? `
    <table>
      <thead><tr><th>step</th><th>soft lift</th><th>hard lift</th><th>action1</th><th>conv</th></tr></thead>
      <tbody>${rows.map(row => `
        <tr><td>${row.step}</td><td>${fmt(row.eval_soft_lift)}</td><td>${fmt(row.eval_hard_lift)}</td><td>${pct(row.eval_action1_ratio)}</td><td>${fmt(row.eval_convergence_score)}</td></tr>`).join('')}
      </tbody>
    </table>` : '<div class="muted">No evaluation rows yet.</div>';
}

renderControls();
draw();
renderTable();
</script>
</body>
</html>
"""
        report_path.write_text(
            html.replace("__DATA__", data_json),
            encoding="utf-8",
        )
        return report_path

    def save_visualizations(self, step: int, agent):
        """Generate and save convergence and metrics plots."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("[Logger] matplotlib not available, skipping plots")
            return

        steps = [h["step"] for h in self.eval_history if "step" in h]
        if len(steps) < 2:
            return

        fig, axes = plt.subplots(3, 2, figsize=(14, 12))

        # Extract data
        conv_scores = [h.get("eval_convergence_score", float('nan')) for h in self.eval_history]
        td_ma = [h.get("td_error_ma", float('nan')) for h in self.eval_history]
        q_ma = [h.get("q_value_ma", float('nan')) for h in self.eval_history]
        epsilons = [h.get("epsilon", 0) for h in self.eval_history]
        pseudo_soft = [h.get("eval_soft_lift", float('nan')) for h in self.eval_history]
        pseudo_hard = [h.get("eval_hard_lift", float('nan')) for h in self.eval_history]
        action1_ratio = [h.get("eval_action1_ratio", float('nan')) for h in self.eval_history]
        loss_vals = [h.get("loss", float('nan')) for h in self.history[-1000:] if "loss" in h]
        loss_steps = [i for i, h in enumerate(self.history[-1000:]) if "loss" in h]

        # Plot 1: Convergence Score
        ax = axes[0, 0]
        ax.plot(steps, conv_scores, 'b-', linewidth=2, label='convergence_score')
        ax.axhline(self.best_convergence_score, color='g', linestyle='--', alpha=0.7, label=f'best={self.best_convergence_score:.3f}')
        ax.set_xlabel('Step')
        ax.set_ylabel('Score (lower=better)')
        ax.set_title('Convergence Score')
        ax.grid(alpha=0.3)
        ax.legend()

        # Plot 2: TD Error MA
        ax = axes[0, 1]
        ax.plot(steps, td_ma, 'r-', linewidth=1.5, label='TD Error MA')
        ax.set_xlabel('Step')
        ax.set_ylabel('TD Error')
        ax.set_title('TD Error (Moving Avg)')
        ax.grid(alpha=0.3)
        ax.legend()

        # Plot 3: Q-Value MA
        ax = axes[1, 0]
        ax.plot(steps, q_ma, 'g-', linewidth=1.5, label='Q-value MA')
        ax.set_xlabel('Step')
        ax.set_ylabel('Q-value')
        ax.set_title('Q-Value (Moving Avg)')
        ax.grid(alpha=0.3)
        ax.legend()

        # Plot 4: Epsilon Decay
        ax = axes[1, 1]
        ax.plot(steps, epsilons, 'm-', linewidth=2, label='epsilon')
        ax.set_xlabel('Step')
        ax.set_ylabel('Epsilon')
        ax.set_title('Exploration Rate')
        ax.grid(alpha=0.3)
        ax.legend()

        # Plot 5: Pseudo Reward (Soft/Hard Lift)
        ax = axes[2, 0]
        ax.plot(steps, pseudo_soft, 'b-', linewidth=1.5, label='soft_lift', alpha=0.8)
        ax.plot(steps, pseudo_hard, 'r-', linewidth=1.5, label='hard_lift', alpha=0.8)
        ax.axhline(0, color='gray', linestyle='--', linewidth=1)
        ax.set_xlabel('Step')
        ax.set_ylabel('Pseudo Reward Lift')
        ax.set_title('Pseudo Reward Lift (eval set)')
        ax.grid(alpha=0.3)
        ax.legend()

        # Plot 6: Action1 Ratio
        ax = axes[2, 1]
        ax.plot(steps, action1_ratio, 'c-', linewidth=1.5, label='action1_ratio')
        ax.axhline(0.5, color='orange', linestyle='--', alpha=0.7, label='random=0.5')
        ax.set_xlabel('Step')
        ax.set_ylabel('Probability')
        ax.set_title('Policy Action1 Probability (eval set)')
        ax.grid(alpha=0.3)
        ax.legend()

        fig.suptitle(f'Online RL Training (step={step})', fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96))

        plot_path = self.out_dir / f"training_metrics_step{step}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"[Logger] Saved plots: {plot_path}")

        # Save final summary plot
        self._save_summary_plot()

    def _save_summary_plot(self):
        """Save a summary plot with all key metrics."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        if len(self.eval_history) < 2:
            return

        steps = [h["step"] for h in self.eval_history]
        conv_scores = [h.get("eval_convergence_score", float('nan')) for h in self.eval_history]
        pseudo_soft = [h.get("eval_soft_lift", float('nan')) for h in self.eval_history]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        ax1.plot(steps, conv_scores, 'b-', linewidth=2)
        ax1.set_ylabel('Convergence Score (lower=better)')
        ax1.set_title('Training Summary')
        ax1.grid(alpha=0.3)
        ax1.axhline(self.best_convergence_score, color='g', linestyle='--', label=f'best={self.best_convergence_score:.3f}')
        ax1.legend()

        ax2.plot(steps, pseudo_soft, 'g-', linewidth=2)
        ax2.set_xlabel('Training Step')
        ax2.set_ylabel('Pseudo Reward Lift')
        ax2.set_title('Policy Performance')
        ax2.grid(alpha=0.3)
        ax2.axhline(0, color='gray', linestyle='--')

        fig.tight_layout()
        plot_path = self.out_dir / "training_summary.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"[Logger] Saved summary: {plot_path}")
