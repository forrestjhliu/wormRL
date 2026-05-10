# SAC Offline Training + Online Integration Guide

本项目用于：
1. 从历史神经信号与打光记录中离线训练离散动作 SAC 策略。
2. 输出可复用的模型产物（PCA、目标状态、checkpoint）。
3. 为在线闭环系统提供可对接的策略模块。

## 目录结构

```text
framework/
├─ sac/                         # 训练与基线核心代码
│  ├─ train_sac.py              # SAC 训练入口
│  ├─ naive_policy_baseline.py  # Naive baseline 入口
│  ├─ data_utils.py             # H5 读取、PCA、replay 构建
│  ├─ sac_agent.py              # 离散 SAC 模型与 Replay
│  └─ config.py                 # 训练配置与 CLI 参数默认值
├─ scripts/                     # 可视化与分析脚本
├─ data/                        # 本地数据（默认忽略提交）
├─ outputs/                     # 训练输出与日志（默认忽略提交）
├─ CBMI-pipeline-python-main/   # 可选参考的上游 CBMI 代码（本项目不直接 import）
└─ README.md
```

## 环境要求

- Python >= 3.9
- 推荐依赖：`requirements.txt`

安装依赖：

```bash
pip install -r requirements.txt
```

## 数据格式要求

训练入口默认支持两种 H5：

1. `data_loader_saved.h5`（推荐）
- `data_loader/dataframes/{green,red,ratio}/ori_dataframe/table`
- `data_loader/highlight_data/light_on_interval_in_volume`

2. 兼容旧结构（`D/{green,red,ratio}` + `E` 或相关兼容字段；旧数据通常只有 `ratio`）

`data_utils.load_h5()` 会自动做字段兼容和时间轴对齐。默认通道只需要改 `sac/config.py` 里的 `DEFAULT_SIGNAL_SOURCE`，可选值为 `green` / `red` / `ratio`；命令行也可以临时用 `--signal_source` 覆盖。

## 快速开始

### 1) 训练 SAC

```bash
python -m sac.train_sac \
  --h5_path "data/Raw Data/20260311/data_loader_saved.h5" \
  --signal_source green \
  --out_dir "outputs/runs_discrete_sac" \
  --device "cuda:0"
```

常用参数：
- `--ensemble_n`：集成 agent 数量
- `--signal_source`：训练信号源，支持 `green` / `red` / `ratio`，默认来自 `sac/config.py` 的 `DEFAULT_SIGNAL_SOURCE`
- `--updates`：每个 agent 的训练步数
- `--eval_every`：评估间隔
- `--early_stop` / `--no-early_stop`：是否早停
- `--pca_dim`、`--stack_frames`：状态构造维度
- `--target_mode`：`mean_last` / `from_index` / `from_file`

### 2) 运行 Naive Baseline

```bash
python -m sac.naive_policy_baseline \
  --h5_path "data/Raw Data/20260311/data_loader_saved.h5" \
  --signal_source green \
  --out_dir "outputs/runs_naive_policy"
```

## 训练产物说明

`outputs/runs_discrete_sac/` 下关键文件：

- `config.json`：训练参数快照
- `dataset_stats.json`：数据统计
- `target_state.npy`：目标状态向量
- `pca_components.npy` / `pca_mean.npy`：PCA 变换参数
- `checkpoints/agent_XX.pt`：模型权重
- `train_log.jsonl`：训练过程日志
- `agent_stop_summary.json`：每个 agent 的收敛摘要
- `ensemble_summary.json`：集成策略统计

## 与在线闭环对接建议

在线系统建议按如下链路接入：

1. 订阅实时帧（ZMQ）
2. 对关键神经元在线降噪
3. 复用训练时 PCA + 堆叠方式构造 state
4. 载入 `checkpoints` 推理得到 action
5. 将 action 映射为 LabJack 协议（仅控制 `eioStates[7]`）

`sac.mainline_replay` 默认从训练目录的 `config.json` 读取 `signal_source`；老模型没有该字段时回退到 `sac/config.py` 的 `DEFAULT_SIGNAL_SOURCE`。默认 `--channel-index 0`，因此在线/回放消息的 `fluorescence[:, 0]` 应该放训练使用的信号源；如果真实在线消息列顺序不同，可以显式传 `--channel-index`。

你当前已具备对接所需代码参考：
- 接收在线帧与显示：`CBMI-pipeline-python-main/closeloop/online_show_data.py`
- 发送 LabJack 协议：`CBMI-pipeline-python-main/closeloop/send_labjack_protocol.py`
- 回放 ZMQ 测试数据：`CBMI-pipeline-python-main/debug/replay_zmq_messages_with_drop.py`
- 在线降噪类：`CBMI-pipeline-python-main/result_analyze/filter.py` 中 `OnlineMedianSGDenoiser`

## 常见问题

1. `TypeError: unsupported operand type(s) for |`  
说明 Python 版本过低，请升级到 3.10+。

2. 找不到输入 H5 文件  
确认路径是否在 `data/Raw Data/...`，并检查命令中的 `--h5_path`。

3. CUDA 不可用  
可先使用 `--device cpu` 验证流程。

## 开发约定

- `data/`、`outputs/`、模型权重与大文件默认通过 `.gitignore` 忽略。
- 建议通过模块方式运行：
  - `python -m sac.train_sac`
  - `python -m sac.naive_policy_baseline`

