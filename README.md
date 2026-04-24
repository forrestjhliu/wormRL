# 离线 SAC 闭环控制模块集成说明

本仓库提供一个可复用的离线强化学习模块（Discrete SAC, 二分类动作），用于从历史实验数据训练策略，再接入外部闭环控制系统做在线推理。

本文档面向协作者，目标是让你可以把本仓库整体接入到你的闭环系统中，完成以下流程：

1. 采集数据（含神经活动与打光区间）
2. 离线训练策略
3. 导出模型产物
4. 在线系统实时调用策略输出动作

---

## 1. 仓库能力与边界

当前仓库已包含：

1. 离线训练脚本：`train_sac.py`
2. 数据读取与预处理：`data_utils.py`
3. SAC 模型定义：`sac_agent.py`
4. 收敛分析与可视化输出（训练后自动产出）

当前仓库未包含：

1. 现成的在线推理服务脚本（例如 HTTP/ZeroMQ/gRPC 服务）
2. 与硬件打光器直接通信的 I/O 驱动

因此，推荐做法是：

1. 用本仓库训练并导出模型
2. 在你的闭环主程序里嵌入“策略适配层”（本文第 7 节给出最小可用代码）

---

## 2. 环境要求

建议环境：

1. Python 3.10+
2. PyTorch（CPU 或 CUDA）
3. Windows/Linux 均可

安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 当前包含：

1. `numpy`
2. `h5py`
3. `scikit-learn`
4. `torch`
5. `tqdm`
6. `matplotlib`

---

## 3. 数据格式契约

训练入口默认支持两种 H5 结构。

### 3.1 `data_loader_saved.h5`（推荐）

必须包含：

1. `data_loader/dataframes/ratio/ori_dataframe/table`
2. `data_loader/highlight_data/light_on_interval_in_volume`

其中 ratio 表需至少有字段：

1. `time`
2. `id`
3. `all_raw_signals`

动作标签来源：

1. `light_on_interval_in_volume`（训练时转换为二值 action 序列）

### 3.2 `processed_data.h5`（兼容）

读取逻辑位于 `data_utils.py::load_h5()`，按已有字段自动处理。

### 3.3 神经元维度自动推断

`load_h5_data_loader()` 已改为自动推断神经元数：

1. 不再写死 `95`
2. 依据有效 `id` 自动构建特征维度
3. 自动过滤非法 id（NaN/非整数/负数）

注意：

1. 在线推理时，必须使用与训练一致的神经元 id 顺序（本文第 7 节给出做法）

---

## 4. 训练流程（离线）

最小训练命令：

```bash
python train_sac.py \
  --h5_path "Raw Data/20260311/data_loader_saved.h5" \
  --out_dir "runs_discrete_sac" \
  --device "cuda:0"
```

常用参数：

1. `--ensemble_n`：集成模型数（默认 20）
2. `--updates`：每个 agent 的更新步数（默认 20000）
3. `--eval_every`：评估间隔（默认 2000）
4. `--early_stop` / `--no-early_stop`：是否启用早停
5. `--target_mode`：`mean_last` / `from_index` / `from_file`
6. `--pca_dim` 与 `--stack_frames`：状态构造维度

30 分钟预算建议（初次接入）：

```bash
python train_sac.py \
  --h5_path "<your_30min_data.h5>" \
  --out_dir "runs_30min_v1" \
  --device "cuda:0" \
  --ensemble_n 8 \
  --updates 12000 \
  --eval_every 1000 \
  --early_stop
```

---

## 5. 训练输出产物（对接时必须保留）

训练完成后 `out_dir` 下关键文件：

1. `config.json`：完整训练参数
2. `dataset_stats.json`：数据集统计
3. `target_state.npy`：目标状态向量
4. `pca_components.npy`：PCA 变换矩阵
5. `pca_mean.npy`：PCA 均值
6. `train_log.jsonl`：训练过程日志
7. `agent_stop_summary.json`：每个 agent 收敛摘要
8. `ensemble_summary.json`：集成汇总
9. `checkpoints/agent_XX.pt`：模型权重
10. `convergence_plots/*.png`：收敛图

给协作者交付时，建议最少打包：

1. `config.json`
2. `pca_components.npy`
3. `pca_mean.npy`
4. `target_state.npy`
5. `agent_stop_summary.json`
6. `checkpoints/`（至少 top-k）

---

## 6. 动作语义与状态定义

动作空间：

1. `0`：不打光
2. `1`：打光

状态构造：

1. 单帧神经活动先做 PCA（`F -> pca_dim`）
2. 堆叠 `stack_frames` 帧
3. 最终状态维度 = `pca_dim * stack_frames`

奖励（离线构造，训练内部）：

1. `r_t = d(state_t, target) - d(state_{t+3}, target)`
2. 可选仅在动作=1时生效（默认开启）

---

## 7. 接入闭环系统：最小策略适配层（可直接复制）

将以下代码保存为 `closed_loop_adapter.py`，在你的闭环主程序中调用。

```python
import json
from collections import deque
from pathlib import Path

import h5py
import numpy as np
import torch

from sac_agent import DiscreteSACAgent


def load_training_id_order_from_h5(h5_path: str) -> np.ndarray:
    """
    与 data_utils.load_h5_data_loader() 对齐：
    从训练数据中恢复神经元 id 顺序（升序 unique id）。
    """
    with h5py.File(h5_path, "r") as f:
        table = f["data_loader/dataframes/ratio/ori_dataframe/table"][:]
        signal_col = np.asarray(table["all_raw_signals"])
        id_col = np.asarray(table["id"], dtype=np.float64)

    signal_valid = np.isfinite(signal_col)
    ids_raw = id_col[signal_valid]
    id_valid = np.isfinite(ids_raw) & np.isclose(ids_raw, np.round(ids_raw)) & (ids_raw >= 0)
    ids = np.round(ids_raw[id_valid]).astype(np.int64)
    unique_ids = np.unique(ids)
    if unique_ids.size == 0:
        raise ValueError("No valid neuron ids in training h5.")
    return unique_ids


def load_agent_ckpt(ckpt_path: str, state_dim: int, hidden: int, target_entropy: float, device: str):
    agent = DiscreteSACAgent(
        state_dim=state_dim,
        act_dim=2,
        hidden=hidden,
        target_entropy=target_entropy,
        device=device,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    agent.actor.load_state_dict(ckpt["actor"])
    agent.q1.load_state_dict(ckpt["q1"])
    agent.q2.load_state_dict(ckpt["q2"])
    agent.q1_t.load_state_dict(ckpt["q1_t"])
    agent.q2_t.load_state_dict(ckpt["q2_t"])

    log_alpha = ckpt.get("log_alpha", 0.0)
    log_alpha_value = float(np.asarray(log_alpha).reshape(-1)[0])
    agent.log_alpha = torch.tensor(log_alpha_value, device=agent.device, requires_grad=True)

    agent.actor.eval()
    agent.q1.eval()
    agent.q2.eval()
    agent.q1_t.eval()
    agent.q2_t.eval()
    return agent


class SACClosedLoopPolicy:
    """
    输入：当前时刻神经活动（dict: neuron_id -> signal）
    输出：action(0/1), p_action1, state_ready
    """

    def __init__(
        self,
        run_dir: str,
        train_h5_path: str,
        top_k: int = 5,
        action_threshold: float = 0.5,
        min_light_interval_steps: int = 0,
        device: str = "cpu",
    ):
        self.run_dir = Path(run_dir)
        self.device = device
        self.action_threshold = float(action_threshold)
        self.min_light_interval_steps = int(min_light_interval_steps)
        self.cooldown = 0

        with open(self.run_dir / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.pca_dim = int(cfg["pca_dim"])
        self.stack_frames = int(cfg["stack_frames"])
        self.hidden = int(cfg["hidden"])
        self.target_entropy = float(cfg["target_entropy"])
        self.state_dim = self.pca_dim * self.stack_frames

        self.pca_components = np.load(self.run_dir / "pca_components.npy")  # [pca_dim, F]
        self.pca_mean = np.load(self.run_dir / "pca_mean.npy")              # [F]
        self.target_state = np.load(self.run_dir / "target_state.npy")

        self.neuron_id_order = load_training_id_order_from_h5(train_h5_path)
        if self.pca_mean.shape[0] != self.neuron_id_order.shape[0]:
            raise ValueError(
                f"Feature mismatch: pca_mean={self.pca_mean.shape[0]}, "
                f"neuron_ids={self.neuron_id_order.shape[0]}"
            )

        with open(self.run_dir / "agent_stop_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)

        # 按最后收敛分数升序选 top-k
        summary_sorted = sorted(
            summary,
            key=lambda x: float(x.get("last_eval", {}).get("convergence_score", 1e9)),
        )
        selected = summary_sorted[: max(1, top_k)]

        self.agents = []
        for item in selected:
            idx = int(item["agent"])
            ckpt_path = self.run_dir / "checkpoints" / f"agent_{idx:02d}.pt"
            if ckpt_path.exists():
                ag = load_agent_ckpt(
                    str(ckpt_path),
                    state_dim=self.state_dim,
                    hidden=self.hidden,
                    target_entropy=self.target_entropy,
                    device=self.device,
                )
                self.agents.append(ag)

        if len(self.agents) == 0:
            raise RuntimeError("No valid checkpoints loaded.")

        self.z_buffer = deque(maxlen=self.stack_frames)

    def _frame_to_feature(self, neuron_signal_dict: dict[int, float]) -> np.ndarray:
        """
        将在线输入映射到训练时特征顺序。
        缺失神经元用 pca_mean 对应值填充。
        """
        x = self.pca_mean.astype(np.float32).copy()
        id_to_col = {int(nid): i for i, nid in enumerate(self.neuron_id_order.tolist())}
        for nid, val in neuron_signal_dict.items():
            if nid in id_to_col and np.isfinite(val):
                x[id_to_col[nid]] = float(val)
        return x

    def step(self, neuron_signal_dict: dict[int, float]):
        """
        每个控制周期调用一次。
        返回:
        1) action: 0/1
        2) p_action1: 集成平均概率
        3) state_ready: 是否已累积足够帧
        """
        x = self._frame_to_feature(neuron_signal_dict)
        z = (x - self.pca_mean) @ self.pca_components.T  # [pca_dim]
        z = z.astype(np.float32)

        self.z_buffer.append(z)
        if len(self.z_buffer) < self.stack_frames:
            return 0, 0.0, False

        state = np.concatenate(list(self.z_buffer), axis=0).astype(np.float32)

        probs = []
        for ag in self.agents:
            p1 = float(ag.act_prob(state)[0, 1])
            probs.append(p1)
        p_action1 = float(np.mean(probs))

        raw_action = 1 if p_action1 >= self.action_threshold else 0

        # 可选安全门控：限制过密打光
        if self.cooldown > 0:
            action = 0
            self.cooldown -= 1
        elif raw_action == 1:
            action = 1
            self.cooldown = self.min_light_interval_steps
        else:
            action = 0

        return action, p_action1, True
```

---

## 8. 闭环主程序对接接口建议

你的主程序每个控制周期至少准备：

1. `neuron_signal_dict`：`{neuron_id: signal_value}`
2. 时间戳（可选）
3. 当前系统安全状态（可选）

建议调用流程：

1. 采集一帧神经活动
2. 调用 `policy.step(neuron_signal_dict)`
3. 读取 `action`
4. 经你的硬件安全规则二次确认后执行打光
5. 记录日志：`timestamp, p_action1, action, hardware_status`

建议在系统里追加硬安全保护：

1. 最大连续打光时长
2. 最小两次打光间隔
3. 当采集异常/延迟超阈值时强制 `action=0`

---

## 9. 上线前检查清单（必须）

上线前必须逐条确认：

1. 训练数据与在线数据使用同一 neuron id 体系
2. 在线帧率与训练数据时间步定义一致
3. `pca_mean.npy`、`pca_components.npy` 与 checkpoint 来自同一 `out_dir`
4. 在线输入中的缺失值处理已定义（推荐填 `pca_mean`）
5. 已做“影子模式”验证（只预测不打光）
6. 已做硬件安全联锁验证

---



## 11. 目录说明

1. `train_sac.py`：训练入口
2. `config.py`：参数定义与 CLI 映射
3. `data_utils.py`：H5 读取、PCA、replay 构建
4. `sac_agent.py`：SAC agent 与 replay
5. `vis_web_utils.py`：可视化工具
6. `runs_discrete_sac/`：示例训练产物目录

---

## 12. 推荐协作交付格式

当你把本模块交给闭环系统负责人时，建议直接提供：

1. 本仓库 commit id
2. 训练产物目录（第 5 节最小打包清单）
3. 你本次训练命令全文
4. 闭环系统接入参数：`top_k`, `action_threshold`, `min_light_interval_steps`
5. 一段 5-10 分钟影子模式日志

这样对方可以快速复现、审计和上线。
