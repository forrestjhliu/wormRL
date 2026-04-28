# `utils/filter.py` 结构与功能详细说明

## 文件定位

提供**信号去噪**工具集，包括：
- 多种离线去噪算法的独立函数（可直接调用）
- 一个**增量式/在线去噪器** `OnlineMedianSGDenoiser`，适用于流式数据的实时处理
- 一个可视化对比的 main 入口，用于评估不同去噪方法的效果

---

## 离线去噪函数

### 通用接口

所有离线去噪函数的签名都是 `(signal: np.ndarray, **kwargs) -> np.ndarray`，输入和输出都是一维数组。

| 函数 | 方法 | 关键参数 |
|------|------|---------|
| `moving_average()` | 移动平均 | `window=9` |
| `exponential_smoothing()` | 指数平滑 | `span=12` |
| `median_filter()` | 中值滤波 | `kernel_size=7`, `mode="nearest"` |
| `savgol_denoise()` | Savitzky-Golay | `window_length=11`, `polyorder=3` |
| `lowpass_butterworth()` | 低通 Butterworth | `cutoff_ratio=0.08`, `order=3` |
| `wiener_denoise()` | Wiener 滤波 | `mysize=9` |
| `kalman_denoise()` | Kalman 平滑 | （固定参数） |
| `median_then_filter()` | 两级滤波：先 median 再接其他 | 任意第二级滤波函数 |

---

## `OnlineMedianSGDenoiser`（核心类）

### 用来干什么的

这是一个**流式/增量式去噪器**。与离线去噪（一次性对整个信号滤波）不同，它适用于**逐点或逐批到来的数据**场景——比如从 ZMQ 实时接收钙成像荧光信号，在线去噪后再送入下游处理。

### 两级滤波流水线

```
原始信号 → Median 滤波（去脉冲噪声） → Savitzky-Golay 滤波（平滑） → 输出
```

- **Median 滤波**：去除尖峰/离群点，保留边缘
- **Savitzky-Golay 滤波**：多项式拟合平滑，同时保留信号形状特征

### 核心原理：增量更新

这是该类最巧妙的设计。当新数据到来时，它**不重新计算整个信号**，而只重新计算窗口边界附近受影响的范围：

```
时间轴:  旧数据 ......... old_len | 新数据 ++++++

Median 滤波的影响范围:
          ......... old_len |
                       ^---- 从 old_len - median_half 开始重新计算

SG 滤波的影响范围更大:
          ......... old_len |
                       ^----------- 从 old_len - (median_half + sg_window + sg_half) 开始
```

这样做的好处是每次更新的计算量是 **O(window_size)** 而不是 **O(total_length)**。

---

### 构造函数 `__init__()`

```python
denoiser = OnlineMedianSGDenoiser(
    median_kernel=7,      # Median 滤波核大小（奇数）
    savgol_window=11,     # SG 滤波窗口长度（奇数）
    savgol_polyorder=3,   # SG 多项式阶数
    median_mode="nearest", # Median 边界处理模式
    median_cval=0.0,       # median_mode="constant" 时的填充值
)
```

内部会确保所有窗口大小为奇数。

### 内部缓冲区

| 缓冲区 | 类型 | 说明 |
|--------|------|------|
| `raw_buffer` | `List[float]` | 原始信号值 |
| `median_buffer` | `List[float]` | Median 滤波后的中间结果 |
| `result_buffer` | `List[float]` | SG 滤波后的最终结果 |
| `time_buffer` | `List[object]` | 时间戳（可选） |

所有缓冲区的长度始终保持一致，一一对应。

---

### 核心方法

#### `update(points)` — 推送新数据（不含时间戳）

```python
# 逐点推送
denoiser.update(0.5)
denoiser.update(0.7)

# 批量推送
denoiser.update([0.5, 0.7, 0.6, 0.8])
denoiser.update(np.array([0.5, 0.7, 0.6, 0.8]))

# 获取结果（同时返回性能分析）
result, profile = denoiser.update(0.5, return_profile=True)
# profile = {
#     "denoise_preprocess_ms": 0.02,
#     "denoise_extend_buffers_ms": 0.01,
#     "denoise_median_filter_ms": 0.05,
#     "denoise_savgol_filter_ms": 0.08,
#     "denoise_total_ms": 0.20,
#     ...
# }
```

没有时间戳时，自动使用从 0 开始的递增整数作为时间。

#### `update_with_time(times, points)` — 推送新数据（含时间戳）

```python
# 单点
denoiser.update_with_time(123.5, 0.5)

# 批量
denoiser.update_with_time(
    [123.5, 124.0, 124.5],
    [0.5, 0.7, 0.6],
)
```

**输入验证**：
- 自动跳过无效时间（None、NaN）和无效信号（NaN/Inf）对应的配对数据
- 但 `points` 输入允许包含 NaN/Inf（通过 `allow_nonfinite=True`），然后在内部过滤

#### 返回值

`update()` 和 `update_with_time()` 始终返回**当前所有数据的完整去噪结果**（累积的 `result_buffer` 转换为 numpy 数组），而非仅新数据的去噪结果。

这样做简化了使用——调用者不需要自己拼接新旧结果。

---

### 数据访问方法

| 方法 | 返回 | 说明 |
|------|------|------|
| `get_raw()` | `np.ndarray` | 原始信号 |
| `get_median()` | `np.ndarray` | Median 中间结果 |
| `get_result()` | `np.ndarray` | 最终去噪结果 |
| `get_time()` | `np.ndarray` | 时间戳 |
| `get_plot_dataframe()` | `pd.DataFrame` | 含 time/raw/median/denoised 四列的 DataFrame，便于绘图 |
| `get_last_result_update_range()` | `(start, end)` | 上次更新实际修改了 result_buffer 的哪个区间 |

#### `reset()` — 重置

清空所有缓冲区，回到初始状态。

---

### 完整使用示例

```python
from utils.filter import OnlineMedianSGDenoiser
import numpy as np

# 创建去噪器
denoiser = OnlineMedianSGDenoiser(
    median_kernel=5,
    savgol_window=9,
    savgol_polyorder=2,
)

# 模拟流式数据
for i in range(100):
    noisy_value = np.sin(i * 0.1) + np.random.randn() * 0.1
    result = denoiser.update(noisy_value)
    # result[-1] 是当前点的去噪值

# 全部处理完后获取完整结果
import matplotlib.pyplot as plt
df = denoiser.get_plot_dataframe()
plt.plot(df["time"], df["raw"], label="raw")
plt.plot(df["time"], df["denoised"], label="denoised")
plt.legend()
```

---

## 其他辅助函数

| 函数 | 用途 |
|------|------|
| `load_signal_series()` | 从 H5 加载信号为 `pd.Series`（多级索引 id, time） |
| `select_ids()` | 从全部神经元 ID 中选择固定 ID + 随机补充 |
| `compute_metrics()` | 计算噪声抑制比和与原始信号的相关系数 |
| `denoise_signal_median_savgol()` | 离线版的两级 Median+SG 去噪（与 `OnlineMedianSGDenoiser` 的算法相同，但一次性处理全部数据） |

---

## `main()` — 去噪方法对比入口

运行 `python -m utils.filter` 会：
1. 从 H5 加载信号数据
2. 选择若干神经元 ID
3. 用 13 种去噪方法（含 7 种两级组合）分别处理
4. 输出 HTML 对比图 + CSV 指标文件到 `utils/filter_outputs/`

用于实验评估选择合适的去噪方法。
