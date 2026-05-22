# `sac/generate_virtual_zmq_from_h5.py` 结构与功能详细说明

## 文件定位

这个文件的目的是**生成模拟的 ZMQ 消息**。具体来说，它从离线 H5 文件（`data_loader_saved.h5`）中读取真实记录的数据，然后将这些数据重新打包成与在线 ZMQ 消息格式兼容的 pickle 文件（或直接发布到 ZMQ PUB 端口），用于测试 `mainline_replay.py` 的推理管线。

简单说：**没有真实的显微成像设备连接时，用这个脚本从历史数据"伪造"ZMQ 消息来测试后续的推理流程。**

---

## 整体工作流

```
H5 文件（data_loader_saved.h5）
      │
      ▼
extract_ids_and_times()    ── 提取规范化的神经元 ID 和时间点
      │
      ▼
load_channel_matrix()      ── 对每个信号通道构建 [T×N] 矩阵
      │
      ▼
apply_fill_policy()        ── 处理 NaN（nan/zero/ffill）
      │
      ▼
合并 3 个通道 →            ── out: [T, N, 3] 三维数组
      │
      ▼
build_messages()           ── 逐帧构造消息字典
      │
      ├──→ save_pickle_stream()    ── 保存为 pickle 文件
      └──→ publish_messages()      ── 直接发布到 ZMQ PUB 端口
```

---

## 命令行参数（`parse_args()`）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--h5-path` | Path | `data/Raw Data/20260311/data_loader_saved.h5` | 离线 H5 文件路径 |
| `--output-pkl` | Path | `outputs/virtual_zmq_messages_same_worm.pkl` | 输出 pickle 文件 |
| `--signal-field` | str | `all_raw_signals` | H5 表中使用的信号字段名 |
| `--signal-source` | str | `"green"` | 规范信号源，用于确定神经元 ID 和时间基准 |
| `--output-channel-sources` | str | `None` | 三个输出通道的信号来源，如 `"green,red,ratio"` |
| `--fill-missing` | str | `"nan"` | 缺失值处理策略 |
| `--limit-frames` | int | 0 | 限制输出的帧数（0=全部） |
| `--publish` | flag | False | 是否同时发布到 ZMQ PUB 端口 |
| `--bind-host` | str | `127.0.0.1` | ZMQ PUB 绑定地址 |
| `--bind-port` | int | 33091 | ZMQ PUB 绑定端口 |
| `--interval-ms` | float | 33.3 | ZMQ 发布间隔（≈30fps） |
| `--loop` | flag | False | 是否循环发布 |

---

## 函数/类详解

---

### 1. `resolve_input_path()` / `resolve_output_path()`

与 `mainline_replay.py` 相同的逻辑：基于 `PROJECT_ROOT`（文件上级 × 2）解析相对路径。

---

### 2. `parse_output_sources(raw: str) -> Tuple[str, str, str]`

**功能**：解析 `--output-channel-sources` 参数，将逗号分隔的 3 个源名称拆分为三元组。

每个源必须是 `VALID_SOURCES = ("green", "red", "ratio", "zero")` 之一。

如果未指定，默认值为 `"<signal-source>,zero,zero"`，即只有第一个通道有实际信号，其余两个通道全零。

**为什么是 3 个通道**：ZMQ 消息的 `fluorescence` 字段形状为 `[N, 3]`，对应三个荧光通道（如绿/红/比值）。

---

### 3. `extract_ids_and_times(h5f, signal_source) -> Tuple[np.ndarray, np.ndarray]`

**功能**：从 H5 文件中提取规范化的**所有有效神经元 ID** 和**所有有效时间点**。

**逻辑**：
1. 从 `data_loader/dataframes/{signal_source}/ori_dataframe/table` 读取原始表格
2. 提取 `id` 和 `time` 两列
3. 筛选出 ID 有效（有限值、整数、非负）且 time 有效的行
4. 对 ID 和 time 分别去重并排序

**返回值**：
- `unique_ids`：排序后的唯一神经元 ID 数组
- `unique_times`：排序后的唯一时间点数组

**作用**：用 `signal_source`（默认 `"green"`）的时间点和 ID 作为"规范坐标系"，所有通道都对齐到这个坐标系上。

---

### 4. `load_channel_matrix(h5f, channel_name, signal_field, unique_ids, unique_times) -> np.ndarray`

**功能**：将某个信号通道的表格数据转换为 `[T, N]` 的矩阵。

**逻辑**：
1. 读取 `data_loader/dataframes/{channel_name}/ori_dataframe/table`
2. 提取 `id`、`time`、`{signal_field}`（如 `all_raw_signals`）三列
3. 筛选有效行
4. 构建两个索引字典：
   - `id_index`: `{neuron_id: 列索引}`（基于 unique_ids）
   - `time_index`: `{时间点: 行索引}`（基于 unique_times）
5. 创建全 NaN 的 `[T, N]` 矩阵
6. 逐行遍历表格，通过查表将信号值填入正确的位置

**注意**：如果某行的时间或 ID 不在 unique_ids/unique_times 中，会被跳过（这在多源数据中可能发生，因为不同信号源的时间/ID 列表可能不完全一致）。

---

### 5. `forward_fill_nan(x: np.ndarray) -> np.ndarray`

**功能**：对 `[T, N]` 矩阵做**前向填充**（forward fill）——每个神经元的 NaN 值被该神经元最近的先前有效值替代。

```python
# 原始: [0.5, NaN, NaN, 0.8, NaN]
# 填充后: [0.5, 0.5, 0.5, 0.8, 0.8]
```

如果一个神经元从头到尾都没有有效值，保持 NaN，后续由 `apply_fill_policy` 处理。

---

### 6. `apply_fill_policy(x: np.ndarray, policy: str) -> np.ndarray`

**功能**：统一的缺失值处理入口。

| 策略 | 行为 |
|------|------|
| `"nan"` | 保留 NaN（不做任何填充） |
| `"zero"` | 所有 NaN 替换为 0 |
| `"ffill"` | 先做前向填充，剩余的 NaN（头部或全 NaN 列）替换为 0 |

---

### 7. `build_messages(unique_ids, unique_times, output_channels, limit_frames) -> List[dict]`

**功能**：将矩阵数据组装成 ZMQ 兼容的消息字典列表。

**每帧消息的结构**：

```python
{
    "volume_name": "volume_00000001",       # 基于帧序号
    "frame_index": 1,                        # 从 1 开始
    "frame_time": 123.456,                   # 时间戳
    "neuron_pred_ids": [3, 7, 15, ...],      # [N] 神经元 ID 数组（int32）
    "fluorescence": [[...], [...], ...]      # [N, 3] 三通道荧光值（float32）
}
```

**关键**：`neuron_pred_ids` 在生成时就是**排序后的规范 ID 列表**。这意味着在测试时，如果直接用默认 ID 顺序，`mainline_replay.py` 中的 `OnlineFeatureProjector` 按 ID 做映射的结果等同于按位置映射（因为顺序一致）。但这只是测试数据，真实的 ZMQ 消息 ID 顺序可能不同。

---

### 8. `save_pickle_stream(messages, output_pkl)`

**功能**：将消息列表写为 pickle 文件。使用循环 `pickle.dump()`，每个消息独立序列化——与 `mainline_replay.py` 中的 `load_pickled_messages()` 使用的 `pickle.load()` 循环格式一致。

---

### 9. `publish_messages(messages, host, port, interval_ms, loop)`

**功能**：将生成的 ZMQ 消息通过 ZMQ PUB 套接字实时发布。

- 使用 `send_pyobj()` 发送 Python 对象的 pickle 序列化
- 可设置发送间隔（默认 33.3ms ≈ 30fps）
- 可循环发送（`--loop`）
- CTRL+C 中断

**依赖**：需要安装 `pyzmq` 库（try/except 保护，未安装时 `zmq = None`）。

---

### 10. `main()`（主入口）

**完整流程**：

1. **解析参数** → `parse_args()`
2. **确定输出通道源**：如果未指定，默认 `"<signal_source>,zero,zero"`
3. **打开 H5 文件**：
   - 调用 `extract_ids_and_times()` 获取规范 ID 和时间
   - 收集所有非 `"zero"` 的源
   - 对每个源调用 `load_channel_matrix()` 构建 `[T, N]` 矩阵
4. **填充缺失值**：对每个矩阵调用 `apply_fill_policy()`
5. **合并为 3 通道**：创建 `[T, N, 3]` 的零数组，按通道索引填充对应信号源
6. **逐帧构造消息**：`build_messages()`
7. **保存 pickle**：`save_pickle_stream()`
8. **可选发布**：如果指定 `--publish`，启动 ZMQ PUB

---

## 设计要点

### 1. 信号源与通道的分离

- **`--signal-source`** 是用来确定"规范坐标系"（哪些神经元、哪些时间点）的基准
- **`--output-channel-sources`** 控制最终输出 3 个荧光通道各来自哪个信号源

这种分离允许你基于 `green` 的时间轴，但输出 `green` + `red` + `ratio` 三个通道。

### 2. H5 格式兼容

与 `data_utils.py` 中的 `load_h5_data_loader()` 读取相同的 H5 内部路径格式（`data_loader/dataframes/{source}/ori_dataframe/table`），保证一致性。

### 3. 消息格式兼容

生成的消息字段名（`volume_name`、`frame_index`、`frame_time`、`neuron_pred_ids`、`fluorescence`）与 `mainline_replay.py` 中的 `extract_frame_index()` 和 `OnlineFeatureProjector.frame_to_state()` 期望的字段名完全匹配。

### 4. 参数化的信号字段

`--signal-field` 允许选择使用 `all_raw_signals`（原始信号）还是 `post_processed_signal`（后处理信号），方便对比不同预处理级别对推理结果的影响。

### 5. 测试/验证价值

这个文件生成的 pickle 可以直接作为 `mainline_replay.py` 的 `--input-pkl` 输入，实现**从离线 H5 → 虚拟 ZMQ → 推理管线**的完整闭环测试。
