# Plan: zmq_closed_loop.py 集成 collection_policy 采集阶段

## 目标

real mode 最开头增加数据采集阶段：ZMQ 订阅显微镜帧 → CollectionLightPolicy 决定打光 → LabJack 输出 → 采集到的数据直接用于训练。最小程度修改现有代码。

## 现有 real mode 流程

```
1. 加载 H5 → 提取 features + light labels
2. 训练 SAC
3. ZMQ 订阅 → RL 推理
```

## 新 real mode 流程（提供 collection_policy 时）

```
0. ZMQ 订阅 → CollectionLightPolicy 控制打光 → 采集 features + light labels  ← NEW
1. 跳过 H5 加载，用采集数据替代
2. 训练 SAC（不变）
3. ZMQ 订阅 → RL 推理（不变）
```

## 具体修改（4 处，约 80 行）

### 1. 文件头部 import（+7 行）

```python
try:
    from utils.collection_policy import CollectionLightPolicy
except ImportError:
    CollectionLightPolicy = None
```

### 2. 函数签名新增 2 个参数（+3 行）

在 `# real mode` 注释后：

```python
collection_policy: Optional["CollectionLightPolicy"] = None,
collection_frames: int = 0,       # >0 时启用采集阶段，决定采集帧数
```

### 3. 主流程新增采集分支（+15 行）

在 `---- 1. 生成 ZMQ 消息 ----` 之前：

```python
if mode == "real" and collection_policy is not None and collection_frames > 0:
    all_messages, light = _subscribe_and_collect(
        policy=collection_policy,
        zmq_host=zmq_host, zmq_port=zmq_port,
        num_frames=collection_frames,
        signal_source=signal_source,
        labjack_enabled=labjack_enabled,
    )
    # 跳过 H5 加载，第 138-142 行的 H5→messages 不再执行
else:
    # 现有 H5 加载逻辑不变
    all_messages, _ = generate_messages_from_h5(...)
    light, _ = load_light_labels_for_frame_times(...)
```

> 为保持最小修改，用 `skip_h5_load` 标记跳过原有 H5 加载。

### 4. 新增 `_subscribe_and_collect()` 函数（+55 行）

放在 `_subscribe_and_infer` 之前，复用相同的 ZMQ SUB + LabJack 模式：

```
def _subscribe_and_collect(policy, zmq_host, zmq_port, num_frames,
                           signal_source, labjack_enabled):
    # LabJack 初始化 (同 _subscribe_and_infer)
    # ZMQ SUB 连接到显微镜 PUB
    # 循环 num_frames 次:
    #   msg = sock.recv_pyobj()
    #   action = policy.act(frame_index)
    #   if action==1 and labjack: 发送光刺激
    #   messages.append(msg)
    #   light_labels.append(action)
    # 返回 (messages, np.array(light_labels))
```

## 调用方式（明天的实验）

```python
from utils.collection_policy import CollectionLightPolicy, CollectionPolicyConfig
from sac.zmq_closed_loop import run_online_workflow

policy = CollectionLightPolicy(CollectionPolicyConfig(
    fps=30.0,              # 显微镜帧率
    freq_per_min=1.0,      # 1次/分钟
    pulse_duration_sec=5.0,
    min_gap_sec=35.0,
    seed=42,
))

run_online_workflow(
    h5_path=Path("data/dummy.h5"),  # real mode 下不会被读取
    out_dir=Path("outputs/real_test"),
    mode="real",
    collection_policy=policy,
    collection_frames=63000,   # 35分钟 × 30FPS
    labjack_enabled=True,
)
```

## 不变的部分

- dummy mode 完全不受影响
- 不提供 `collection_policy` 时，real mode 行为与之前完全一致
- 训练、推理、后分析代码零改动

## 验证

1. `python -c "import ast; ast.parse(open('sac/zmq_closed_loop.py').read()); print('syntax OK')"`
2. 默认参数调用（不传 collection_policy）行为不变
3. 传入 collection_policy + collection_frames 时走采集分支
