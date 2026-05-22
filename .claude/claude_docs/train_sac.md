# `sac/train_sac.py` 结构与功能详细说明

## 文件定位

**训练入口**。加载离线钙成像 H5 数据，构建 PCA + 帧堆叠状态，构建经验回放缓冲区，训练一个向量化的 SAC 集成策略，保存 checkpoint、收敛图和评估指标。

---

## 整体工作流

```
H5 文件
  │
  ▼
load_h5()             ── 读取神经信号 ratio[T, F] 和光刺激 e[T]
  │
  ▼
[可选] denoise        ── OnlineMedianSGDenoiser 逐神经元降噪
  │
  ▼
build_states()        ── PCA 降维 (116→6) + 帧堆叠 (5帧→30维状态)
  │
  ▼
select_target()       ── 选择目标状态（默认取最后50帧均值）
  │
  ▼
build_offline_replay() ── 构建经验回放（含 reward 设计和归一化）
  │
  ▼
FastReplay.from_replay() ── 转移到 GPU
  │
  ▼
VectorizedSACEnsemble ── N 个 agent 并行训练
  │
  ▼
训练循环 → 收敛检测 → 保存 checkpoint → 评估 → 输出
```

---

## 函数/类详解

### 1. `print_cuda_debug_info()`

打印 CUDA 调试信息：PyTorch 版本、CUDA 版本、是否可用、设备数量和名称。用于启动时诊断环境。

### 2. `resolve_device(device_arg: str) -> str`

与 `mainline_replay.py` 中的版本相同：`"auto"` 自动选择 CUDA 或 CPU，不支持时安全回退。

### 3. `compute_convergence_metrics()`

**作用**：判断单个 agent 是否已经收敛。

**三个指标**：
| 指标 | 含义 | 条件与计算 |
|------|------|-----------|
| `critic_rel_improve` | critic loss 的相对改进 | `max(prev_mean - cur_mean, 0) / |prev_mean|` |
| `critic_cv` | critic loss 的变异系数 | `std / |mean|`，衡量波动程度 |
| `entropy_gap_ma` | 熵与目标熵的平均差距 | `mean(|entropy - target_entropy|)` |

**收敛判定**（三个条件同时满足）：
1. `critic_rel_improve < es_rel_improve_tol`（loss 不再下降）
2. `critic_cv < es_critic_cv_tol`（loss 波动小）
3. `entropy_gap_ma < es_entropy_tol`（熵接近目标）

**复合得分**：`score = critic_rel_improve + critic_cv + entropy_gap_ma / entropy_scale`，得分越低说明越接近收敛。

### 4. `save_agent_convergence_plot()`

为单个 agent 生成收敛图，包含三个面板：
- **上面板**：q1_loss、q2_loss、|actor_loss| 随训练步数的变化
- **中间板**：entropy 变化 + target_entropy 参考线
- **下面板**：convergence_score + 阈值参考线 + 收敛点散点标记

所有面板用一条竖线标记 early stop 的位置。输出到 `{out_dir}/convergence_plots/agent_{idx:02d}_convergence.png`。

---

## `main()` — 主训练流程

### 阶段 1：初始化

```python
cfg = train_config_from_args(args)   # 解析配置
set_seed(cfg.seed)                    # 设置随机种子
os.makedirs(cfg.out_dir)             # 创建输出目录
json.dump(asdict(cfg), ...)          # 保存完整配置到 config.json
```

### 阶段 2：数据加载与预处理

```python
ratio, e = load_h5(cfg.h5_path, signal_source=cfg.signal_source)
```

`ratio` 是 `[T, F]` 矩阵，`e` 是 `[T]` 的光刺激指示向量。

**可选降噪步骤**（默认开启）：
- 用 `OnlineMedianSGDenoiser` 逐神经元处理
- 先做 column-mean 填补 NaN
- 输出降噪后的 `ratio`

### 阶段 3：构建状态

```python
states, pca = build_states(ratio, pca_dim=6, stack_frames=5)
target = select_target(states, ...)
```

- `states`: `[T, 30]`（6维 PCA × 5帧堆叠）
- `target`: `[30]` 目标状态（默认最后 50 帧均值）
- 保存 PCA 成分、均值、目标状态到 `out_dir`

### 阶段 4：构建经验回放

```python
replay, stats = build_offline_replay(states, e, target, ...)
```

- reward：`d(t) - d(t+3)`（到目标的 L2 距离的 3 步改善）
- 可选只在动作发生时给予 reward
- reward 做归一化 + 裁剪
- 保存 `dataset_stats.json`

### 阶段 5：转移到 GPU + 创建 Ensemble

```python
fast_replay = FastReplay.from_replay(replay, device)  # CPU→GPU
del replay  # 释放 CPU 内存

ensemble = VectorizedSACEnsemble(
    n_agents=20, state_dim=30, act_dim=2, ...
)
```

`VectorizedSACEnsemble` 是优化版本——N 个 agent 共享一次前向/反向传播，性能远高于逐个 agent 训练。

### 阶段 6：训练循环

```
for step in range(16000 updates):
    1. sample_multi_agent(n_agents, batch_size)  →  [N, B, ...] batch
    2. ensemble.update(batch, active_mask)        →  一次计算 N 个 agent
    3. 每 200 步: 更新进度条
    4. 每 eval_every 步 (默认500):
       a. 所有 agent 同时推理 valid_states →  [N, V, 2] 概率
       b. 每个 active agent:
          - 记录 eval 指标到 train_log.jsonl
          - compute_convergence_metrics()
          - 检查 early stop (连续 patience 次收敛)
       c. 所有 agent 都收敛 → 提前退出
```

**关键设计**：
- **active_mask**：标记哪些 agent 仍在训练。已 early stop 的 agent 不再参与 `update()` 的 loss 计算（通过 mask 屏蔽）
- **单行日志**：每个 eval 点的指标追加写入 `train_log.jsonl`

### 阶段 7：保存与评估

```python
for each agent:
    ensemble.save_agent(idx, f"checkpoints/agent_{idx:02d}.pt")
    save_agent_convergence_plot(...)
    → agent_stop_summary.json

ensemble.act_prob(valid_states)  →  集成推理评估
→ ensemble_summary.json
```

每个 agent 保存独立 checkpoint（格式兼容 `DiscreteSACAgent`），输出收敛图和每 agent 的 stop summary。

---

## 关键设计要点

### 1. 向量化集成训练（VectorizedSACEnsemble）

传统做法是逐个 agent 训练，每个 agent 独立做前向/反向。这里用 `BatchedMLP` 将所有 agent 的权重合并为 `[N, out, in]` 的张量，一次矩阵乘法计算 N 个 agent 的输出。一个 `update()` 等价于原来 N 次 `update()` 的计算量。

### 2. GPU Resident Replay（FastReplay）

经验回放缓冲区直接放在 GPU 上，采样时无需每步 CPU→GPU 搬运。`from_replay()` 一次性将 CPU 上的 `Replay` 对象转换为 GPU 上的 `FastReplay`，之后所有操作都在 GPU 上。

### 3. Active Mask + Early Stopping

每个 agent 独立跟踪收敛状态。一旦某个 agent 连续 `es_patience` 次评估都判定为收敛，该 agent 被标记为 inactive。后续 update 时，inactive agent 的 loss 被 mask 掉不影响梯度。所有 agent 都 inactive 时训练提前结束。

### 4. 复合收敛指标

不依赖单一指标，而是结合 critic 下降趋势（改进率）、波动程度（变异系数）和熵差距三个维度做综合判断，避免误停。

### 5. Eval 点推理加速

评估时使用 `act_prob_per_agent()` 一次计算所有 agent 在所有 valid states 上的动作概率，而非逐个 agent 逐个 state 推理。

### 6. Checkpoint 兼容性

`VectorizedSACEnsemble.save_agent()` 保存的单个 agent checkpoint 可以直接用 `DiscreteSACAgent` 加载，实现训练（向量化）和推理（逐个加载）的解耦。

---

## 输出目录结构

```
{out_dir}/
├── config.json                          # 完整训练配置
├── dataset_stats.json                   # 数据集统计
├── train_log.jsonl                      # 逐 eval 点训练日志
├── agent_stop_summary.json              # 每 agent 停止信息
├── ensemble_summary.json                # 集成评估结果
├── target_state.npy                     # 目标状态向量
├── pca_components.npy                   # PCA 成分矩阵
├── pca_mean.npy                         # PCA 均值向量
├── checkpoints/
│   ├── agent_00.pt
│   ├── agent_01.pt
│   └── ...
└── convergence_plots/
    ├── agent_00_convergence.png
    ├── agent_01_convergence.png
    └── ...
```
