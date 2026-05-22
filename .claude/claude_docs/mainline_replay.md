# `sac/mainline_replay.py` 结构与功能详细说明

## 文件定位

这是一个**推理管线（inference pipeline）**：加载训练好的 SAC 集成策略，对离线捕获的 ZMQ 消息（存为 pickle 文件）进行逐帧重放，输出每个时间步的预测动作（光刺激开/关）。

与 `train_sac.py`（训练）相对，本文件只做推理（inference），不涉及梯度更新。

---

## 整体工作流

```
ZMQ pickle 文件
      │
      ▼
load_pickled_messages()        ── 逐条加载消息
      │
      ▼
load_offline_neuron_ids()      ── 从 H5 获取离线神经元 ID 顺序
      │
      ▼
load_ensemble_agents()         ── 读取 config.json + 加载各 agent checkpoint
      │
      ▼
OnlineFeatureProjector          ── 每帧：ID 对齐 → PCA 投影 → 帧堆叠
      │
      ▼
ensemble_action()              ── 集成投票：各 agent p(action=1) 取均值
      │
      ▼
输出 CSV（逐帧动作）+ JSON（汇总统计）
```

---

## 命令行参数（`parse_args()`）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--input-pkl` | Path | `data/example_data/zmq_messages.pkl` | 输入 ZMQ 消息 pickle |
| `--run-dir` | Path | `outputs/runs_discrete_sac` | 训练输出目录（含 config.json、PCA 工件、checkpoints） |
| `--train-h5-path` | Path | `data/Raw_Data/20260311/data_loader_saved.h5` | 训练 H5，用于提取离线神经元 ID 顺序 |
| `--output-csv` | Path | `outputs/replay_ensemble_actions.csv` | 输出逐帧动作 CSV |
| `--output-summary-json` | Path | `outputs/replay_ensemble_actions_summary.json` | 输出汇总 JSON |
| `--channel-index` | int | 0 | 荧光通道索引 |
| `--signal-source` | str | `None`（从 config.json 读取） | 信号源（green/red/ratio） |
| `--action-threshold` | float | 0.5 | 动作阈值，集成均值 ≥ 此值输出 action=1 |
| `--num-agents` | int | `None`（使用 config.json 的 ensemble_n） | 加载的 agent 数量 |
| `--fill-policy` | str | `"carry"` | 缺失神经元填充策略（carry/mean/zero） |
| `--device` | str | `"auto"` | 推理设备（auto/cpu/cuda:0） |

---

## 函数/类详解

---

### 1. `resolve_device(device_arg: str) -> str`

**功能**：解析设备参数。

**逻辑**：
- `"auto"` → 检测 CUDA 是否可用，可用返回 `"cuda:0"`，否则 `"cpu"`
- `"cuda:N"` 但 CUDA 不可用 → 打印警告并回退到 `"cpu"`
- 其他值直接返回原值

---

### 2. `load_pickled_messages(path: Path) -> List[dict]`

**功能**：从 pickle 文件加载所有 ZMQ 消息。

**注意**：pickle 文件中可能包含多个对象（多次 `pickle.dump()`），这里使用循环逐次 `pickle.load()` 直到 EOF。只保留类型为 `dict` 的对象。

**错误处理**：
- 文件不存在 → `FileNotFoundError`
- 没有任何有效 dict → `RuntimeError`

---

### 3. `resolve_input_path(path: Path, label: str) -> Path`

**功能**：解析输入文件路径。优先尝试绝对路径，若是相对路径则尝试相对于 `PROJECT_ROOT` 解析。

**`PROJECT_ROOT`**：定义为 `Path(__file__).resolve().parents[1]`，即 `sac/` 的上级目录——项目根目录。

---

### 4. `resolve_output_path(path: Path) -> Path`

**功能**：解析输出路径。相对路径基于 `PROJECT_ROOT` 锚定。

---

### 5. `load_offline_neuron_ids(train_h5_path: Path, signal_source: str) -> np.ndarray`

**功能**：从训练 H5 文件中重建离线训练时使用的神经元 ID 顺序。

**关键逻辑**：
- 从 H5 的 `data_loader/dataframes/{signal_source}/ori_dataframe/table` 读取原始表格
- 提取 `id` 列，筛选出有效（有限值、整数、非负）的 ID
- **去重并排序**得到唯一的神经元 ID 列表
- 这个顺序就是离线时 PCA 特征矩阵的列顺序

**为什么需要这个函数**：
- 在线 ZMQ 消息中，每帧的神经元顺序可能变化
- 要正确做 PCA 投影，必须恢复训练时的特征顺序
- 排序保证确定性——无论 H5 中神经元以什么顺序出现，最终 ID 列表总是排好序的

---

### 6. `extract_frame_index(message: dict, fallback: int) -> int`

**功能**：从消息字典中提取帧序号。

**兼容多个字段名**：`frame_index`、`frame_idx`、`volume_index`、`volume_number`，以及从 `volume_name` 字符串末尾提取数字。所有字段均不存在时返回 `fallback`（当前消息序号）。

---

### 7. `class OnlineFeatureProjector`（核心类）

**职责**：将在线 ZMQ 帧对齐到离线训练的特征空间，做 PCA 投影，并维护帧堆叠历史。

#### `__init__()`

**参数**：
| 参数 | 说明 |
|------|------|
| `offline_neuron_ids` | 排序后的离线神经元 ID 数组（来自 `load_offline_neuron_ids`）|
| `pca_components` | PCA 成分矩阵，shape `[pca_dim, feature_dim]` |
| `pca_mean` | PCA 均值向量 |
| `stack_frames` | 堆叠帧数 |
| `channel_index` | 使用的荧光通道索引 |
| `fill_policy` | 缺失神经元填充策略 |

**初始化内容**：
- `id_to_col` 字典：`{neuron_id: 列索引}`，用于 O(1) 的 ID → 特征列查找
- `last_feature`：上次有效特征向量，初始值为 `pca_mean`，用于 `carry` 填充策略
- `z_history`：双端队列，保存最近的 PCA 投影向量，用于帧堆叠

**校验**：
- `offline_neuron_ids` 长度必须等于 PCA 特征维度
- `pca_components` 必须是 2D 且 shape[1] == feature_dim

#### `_fill_missing(values: np.ndarray) -> np.ndarray`

**功能**：填充特征向量中的 NaN 值。

三种策略：
| `fill_policy` | 行为 |
|------|------|
| `"mean"` | 用 PCA 均值填充所有 NaN |
| `"zero"` | 用 0 填充所有 NaN |
| `"carry"`（默认）| 用 `last_feature` 中对应位置的值填充；若 `last_feature` 中也 NaN，则回退到 PCA 均值 |

#### `frame_to_state(message: dict) -> Tuple[Optional[np.ndarray], Dict[str, float]]`

**功能**：将单帧 ZMQ 消息转换成一个状态向量。这是核心方法。

**步骤**：
1. **提取荧光和神经元 ID**：从消息中读取 `fluorescence` 矩阵和 `neuron_pred_ids` 数组
2. **校验**：检查维度一致性和通道索引范围
3. **ID 对齐**：创建一个全 NaN 的特征向量（长度 = feature_dim），遍历在线帧的每个神经元，通过 `id_to_col` 字典将值填入对应列（按 ID 而非位置）
4. **填充缺失**：调用 `_fill_missing()` 处理仍在 NaN 的位置
5. **更新 last_feature**：记录当前特征供下一帧 `carry` 使用
6. **PCA 投影**：`z = (feature - pca_mean) @ pca_components.T`，得到 PCA 空间中的低维表示
7. **帧堆叠**：将 `z` 推入 `z_history`（容量 = `stack_frames`）。若历史足够，将历史中的所有 z 拼接成一个状态向量；否则返回 `state=None`
8. **返回统计信息**：包括匹配到的离线神经元数、覆盖率等

**返回值**：
- `state`：如果帧堆叠已满，返回形状为 `[pca_dim × stack_frames]` 的 numpy 数组；否则 `None`
- `stats`：包含匹配数、覆盖度等指标的字典

---

### 8. `load_ensemble_agents(run_dir, num_agents, device) -> Tuple[List[DiscreteSACAgent], Dict]`

**功能**：从训练输出目录加载集成中的所有 SAC 智能体。

**步骤**：
1. 读取 `run_dir/config.json`，获取 `pca_dim`、`stack_frames`、`hidden`、`target_entropy`、`ensemble_n` 等超参数
2. 确定要加载的 agent 数量（`--num-agents` 或 `config.json` 中的 `ensemble_n`）
3. 循环加载每个 checkpoint：
   - 构造 `DiscreteSACAgent` 实例（网络结构同训练时一致）
   - `torch.load()` 加载 `.pt` 文件
   - 恢复 actor、q1、q2、q1_t、q2_t 的权重
   - 提取 `log_alpha`（兼容不同格式）
   - 将所有网络设置为 `eval()` 模式（关闭 dropout/batch norm 等）
4. 返回 agent 列表和元信息字典

---

### 9. `ensemble_action(agents, state, threshold) -> Tuple[int, float]`

**功能**：集成投票决定动作。

**逻辑**：
- 对每个 agent 调用 `act_prob(state)` 获取 `p(action=1)`
- 计算所有 agent 的均值 `p_action1`
- 输出：`p_action1 ≥ threshold` 则 `action=1`，否则 `action=0`
- 同时返回 `p_action1` 供日志记录

**为什么用集成**：单个 SAC agent 由于随机种子不同可能学到不同策略，集成平均可以降低方差，提高决策稳定性。

---

### 10. `ensure_parent(path: Path)`

**功能**：确保输出文件所在目录存在（`mkdir -p`）。在写入 CSV 和 JSON 前调用。

---

### 11. `main()`（主入口）

**完整流程**：

1. **解析参数** → `parse_args()`
2. **解析路径**：输入文件 resolve_input_path，输出文件 resolve_output_path
3. **加载集成**：`load_ensemble_agents()` → agents + agent_meta
4. **确定 signal_source**：优先 `--signal-source`，其次 agent_meta 中的值，最后 `DEFAULT_SIGNAL_SOURCE`
5. **加载消息**：`load_pickled_messages()`
6. **获取离线神经元 ID**：`load_offline_neuron_ids()`
7. **加载 PCA 工件**：`pca_components.npy` + `pca_mean.npy`
8. **构造投影器**：`OnlineFeatureProjector`
9. **逐帧推理**：
   - 对每条消息调用 `projector.frame_to_state()` 得到 state + stats
   - state 未就绪（预热阶段）时，动作默认为 0
   - state 就绪时调用 `ensemble_action()` 得到动作
   - 记录帧信息、覆盖率等到 rows 列表
10. **写入 CSV**：所有帧的逐行记录
11. **写入 JSON 汇总**：包括总帧数、就绪帧数、action1 占比、覆盖率统计、agent 元信息等
12. **打印完成信息**

---

## 关键设计要点

### 1. 在线-离线特征对齐（按 ID 而非位置）

这是本文件**最重要的设计决策**。在线 ZMQ 消息中，`neuron_pred_ids` 的顺序可能每帧都不同，而离线训练时 PCA 的特征顺序是固定的（排序后的唯一神经元 ID）。`OnlineFeatureProjector` 通过 `id_to_col` 字典实现从 `neuron_id` 到 `特征列索引` 的映射，保证了无论在线帧中的神经元顺序如何，最终的特征向量在语义上与训练时一致。

### 2. 缺失神经元处理（fill_policy）

在线帧不一定包含所有的离线神经元（原因可能是部分神经元被遮挡、未检测到等）。`fill_policy` 提供了三种处理策略：
- `carry`：用上一帧的值保持，适合神经元只是偶尔短暂丢失的场景
- `mean`：用训练集的整体均值，没有记忆效应
- `zero`：用零填充，表示"无信号"

### 3. 帧堆叠（frame stacking）

单帧 PCA 投影只有一个低维向量（如 6 维），但 SAC 策略需要感知时间动态。通过将最近 `stack_frames` 帧的 PCA 向量拼接成一个状态向量（如 5×6=30 维），网络可以同时观察到局部的时序变化。这相当于在状态空间中引入了"速度"信息。

### 4. 预热期

前 `stack_frames - 1` 帧由于 `z_history` 未满，`state` 为 `None`，此时输出动作默认为 0（无刺激）。这模拟了系统在开始决策前需要积累足够时间窗口信息的行为。

### 5. 集成投票（Ensemble）

多个独立训练的 SAC agent 各自计算动作概率，取均值后阈值判定。这模仿了集成学习的思想：通过平均多个略有不同的策略，减少单一策略的过拟合风险，提高推理的鲁棒性。

### 6. 兼容性

- **H5 格式兼容**：`load_offline_neuron_ids` 通过固定路径访问 H5 中的数据表，与 `data_utils.py` 中的 `load_h5_data_loader` 定位相同的数据结构
- **Checkpoint 格式兼容**：`load_ensemble_agents` 可以加载 `train_sac.py` 保存的标准 checkpoint，也兼容 `VectorizedSACEnsemble.save_agent()` 保存的切片 checkpoint
- **消息字段兼容**：`extract_frame_index` 支持多种可能的帧索引字段名

### 7. 统计指标

每帧记录 `coverage_ratio`（匹配到的离线神经元比例），可用于监控在线-离线对齐的质量。汇总 JSON 中的 `mean_coverage_ratio` 和 `median_coverage_ratio` 反映了整体对齐情况。

---

## 与训练阶段的关联

| 训练阶段（`train_sac.py`） | 推理阶段（本文件） |
|------|------|
| `build_states()`：PCA 拟合 + 帧堆叠构造离线状态 | `OnlineFeatureProjector`：用训练好的 PCA 参数做投影 + 帧堆叠 |
| 按排序后的唯一神经元 ID 排列特征矩阵 | 按相同 ID 顺序对齐在线帧 |
| `DiscreteSACAgent` 训练 | 加载相同结构的 agent 做推理 |
| 保存 checkpoints + PCA 工件到 run_dir | 从 run_dir 读取这些文件 |
| `TrainConfig.signal_source` 确定使用的信号通道 | `--signal-source` 参数或从 config.json 读取 |
