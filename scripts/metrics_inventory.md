# Metrics Inventory — analyze_20260430_closed_loop.py & 20260430_policy_html.py

## A. 训练/RL 性能指标（来自 eval_log.jsonl）

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| A1 | Pseudo Reward Hard Lift | 硬阈值标准化伪奖励 | `(reward_mean - baseline_mean) / baseline_std`，仅 reward>0 的 action | PNG Panel 4, 报告表格, JSON |
| A2 | Pseudo Reward Soft Lift | 概率加权标准化伪奖励 | 同上但用 action 概率加权 | PNG Panel 4, 报告表格 |
| A3 | Pseudo Reward Hard Raw | 硬阈值原始伪奖励（未标准化） | `reward_mean` | 报告 Best Model |
| A4 | Convergence Score | 复合收敛分数 | critic 相对改善 + critic CV + entropy gap MA | 报告表格 |
| A5 | TD Error MA | TD 误差移动平均 | `|Q_target - Q_current|` 的指数移动平均 | 报告表格 |
| A6 | Q-Value CV | Q 值变异系数 | `std(Q_values) / mean(Q_values)` | 报告表格 |
| A7 | Action=1 Ratio | 策略选择性 | `count(action=1) / total_frames` | PNG Panel 5, 报告表格 |
| A8 | Conditional Raw Mean | action=1 时的平均奖励 | `mean(reward | action=1)` | PNG Panel 6, 报告表格 |
| A9 | Conditional Lift Mean | action=1 时的提升量 | `mean(reward | action=1) - baseline_mean` | PNG Panel 6, 报告表格 |
| A10 | Positive Outcome Ratio | action=1 中正奖励比例 | `count(reward>0 & action=1) / count(action=1)` | PNG Panel 5, 报告表格 |
| A11 | Epsilon | 探索率 | DQN ε-greedy 的 ε 值 | 报告（eval_log 中） |
| A12 | Training Step | 训练步数 | 训练迭代次数 | 横轴 |
| A13 | Best Step | 最佳模型步数 | `argmax(Hard Lift)` | 报告 Best Model |
| A14 | Best Value (各项) | 最佳模型各指标值 | 最佳步数对应的各指标 | 报告 Best Model |

---

## B. 神经活动指标（来自 H5 信号矩阵）

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| B1 | Population Mean | 群体平均神经活动 | `nanmean(signal_mat, axis=1)` 每帧 | PNG Panel 1, HTML Panel 8 |
| B2 | Neurons Recorded | 记录到的神经元数 | `unique_ids` 数量 | 报告 |
| B3 | Total Frames | 实验总帧数 | `len(unique_times)` | 报告 |
| B4 | Pre-RL Pop Activity ON | 训练阶段灯亮时群体活动 | `mean(pop_mean[pre_mask & light_on])` | 报告 |
| B5 | Pre-RL Pop Activity OFF | 训练阶段灯灭时群体活动 | `mean(pop_mean[pre_mask & ~light_on])` | 报告 |
| B6 | Pre-RL Pop Activity Delta | 训练阶段灯亮 vs 灯灭差值 | `ON - OFF` | 报告 |
| B7 | RL Pop Activity ON | RL 阶段灯亮时群体活动 | 同上，RL 阶段 | 报告 |
| B8 | RL Pop Activity OFF | RL 阶段灯灭时群体活动 | 同上 | 报告 |
| B9 | RL Pop Activity Delta | RL 阶段灯亮 vs 灯灭差值 | `ON - OFF` | 报告 |
| B10 | Light-On Indicator (scaled) | 二值光刺激指示（缩放显示） | `light * (max-min) * 0.12 + min` | HTML Panel 8 |

---

## C. 距离/目标指标（PCA 空间中）

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| C1 | Distance to Target | Legacy 20260430 PCA/vector target L2 distance, not the current AVA target distance | `||state - target||_2` | HTML Panel 5, JSON |
| C2 | Distance Rolling Mean | 距离的滑动均值 | `rolling_mean(dist, window=25)` | HTML Panel 5 |
| C3 | Mean Distance Pre-RL | 训练阶段平均距离 | `nanmean(dist[pre_mask])` | JSON |
| C4 | Mean Distance RL | RL 阶段平均距离 | `nanmean(dist[rl_mask])` | JSON |
| C5 | RL Start Window Mean | RL 前 50 帧平均距离 | `mean(dist[rl_start_0:50])` | JSON |
| C6 | RL End Window Mean | RL 后 50 帧平均距离 | `mean(dist[rl_end_-50:])` | JSON |
| C7 | RL Start→End Improvement | RL 始末距离改善 | `start_window_mean - end_window_mean` | JSON, HTML subtitle |
| C8 | RL Min Distance | RL 阶段最小距离 | `min(dist[rl_mask])` | JSON |
| C9 | Reward-like Improvement (h=3) | 3 步前瞻距离改善 | `dist[t] - dist[t+3]` | JSON |
| C10 | Light-On Improvement Mean | 灯亮时改善均值 | `mean(improvement[light>0.5])` | JSON |
| C11 | Light-Off Improvement Mean | 灯灭时改善均值 | `mean(improvement[light<=0.5])` | JSON |
| C12 | RL Light-On Improvement Mean | RL 阶段灯亮时改善 | 同上加 RL mask | JSON |
| C13 | RL Light-Off Improvement Mean | RL 阶段灯灭时改善 | 同上加 RL mask | JSON |

---

## D. 事件指标（逐光刺激事件分析）

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| D1 | Pre-RL Event Count | 训练阶段刺激事件数 | `len(intervals[start<969])` | PNG Panel 2, 报告 |
| D2 | RL Event Count | RL 阶段刺激事件数 | `len(intervals[start>=1163])` | PNG Panel 2, 报告 |
| D3 | Pre-RL Event Rate | 训练阶段刺激频率 | `count / duration * 60` (次/分钟) | 报告 |
| D4 | RL Event Rate | RL 阶段刺激频率 | 同上 | 报告 |
| D5 | Stimulation Frequency Increase | 频率增幅 | `RL_rate / Pre-RL_rate` | 报告 |
| D6 | Pre-RL Duration Mean | 训练阶段平均刺激时长 | `mean(end - start)` | PNG Panel 3, 报告 |
| D7 | Pre-RL Duration Std | 训练阶段刺激时长标准差 | `std(end - start)` | PNG Panel 3 |
| D8 | RL Duration Mean | RL 阶段平均刺激时长 | `mean(end - start)` | PNG Panel 3, 报告 |
| D9 | RL Duration Std | RL 阶段刺激时长标准差 | `std(end - start)` | PNG Panel 3 |
| D10 | Pre-RL Duty Cycle | 训练阶段灯亮时间占比 | `light_on_frames / total_frames` | 报告 |
| D11 | RL Duty Cycle | RL 阶段灯亮时间占比 | 同上 | 报告 |
| D12 | Distance Before Event | 事件前距离 | `mean(dist[event_start-3 : event_start])` | HTML Panel 7, JSON |
| D13 | Distance During Event | 事件中距离 | `mean(dist[event_start : event_end])` | JSON |
| D14 | Distance After Event | 事件后距离 | `mean(dist[event_end : event_end+5])` | HTML Panel 7, JSON |
| D15 | Distance Min During Event | 事件中最短距离 | `min(dist[event_start : event_end])` | JSON |
| D16 | Improvement Before→After | 事件前后距离改善 | `before - after` | HTML Panel 6/7, JSON |
| D17 | Improvement Before→Min | 事件前到最小距离改善 | `before - min_during` | JSON |
| D18 | Pre-RL Improvement Mean | 训练阶段平均改善 | `mean(improvement[pre_events])` | JSON |
| D19 | RL Improvement Mean | RL 阶段平均改善 | `mean(improvement[rl_events])` | JSON, HTML subtitle |
| D20 | Pre-RL Positive Improvement Ratio | 训练阶段正向改善比例 | `count(improvement>0) / count(pre_events)` | JSON |
| D21 | RL Positive Improvement Ratio | RL 阶段正向改善比例 | `count(improvement>0) / count(rl_events)` | JSON, HTML subtitle |
| D22 | Per-Event Neural Response (Pre-RL) | 训练阶段每次刺激的神经响应 | `mean(after) - mean(before)` 窗口 5/3 | PNG Panel 7 |
| D23 | Per-Event Neural Response (RL) | RL 阶段每次刺激的神经响应 | 同上 | PNG Panel 7 |
| D24 | Per-Event Response Pre-RL Mean/Std/N | 训练阶段神经响应统计 | 描述性统计 | 报告 |
| D25 | Per-Event Response RL Mean/Std/N | RL 阶段神经响应统计 | 描述性统计 | 报告 |

---

## E. 延迟扫描指标（事件后时序分析）

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| E1 | Lags | 延迟帧列表 | `range(0, 61)` | HTML Panel 3/4, JSON |
| E2 | Mean Distance at Lag (Train) | 训练阶段各延迟的平均距离 | 按 phase 和 lag 分组求 mean(dist[start+lag]) | HTML Panel 3, JSON |
| E3 | Mean Distance at Lag (RL) | RL 阶段各延迟的平均距离 | 同上 | HTML Panel 3, JSON |
| E4 | Mean Improvement at Lag (Train) | 训练阶段各延迟的平均改善 | `mean(before - dist[start+lag])` | HTML Panel 4, JSON |
| E5 | Mean Improvement at Lag (RL) | RL 阶段各延迟的平均改善 | 同上 | HTML Panel 4, JSON |
| E6 | Best Lag by Min Distance (Train) | 训练阶段最小距离对应的最佳延迟 | `argmin(mean_distance)` | JSON |
| E7 | Best Lag by Min Distance (RL) | RL 阶段最小距离对应的最佳延迟 | 同上 | JSON, HTML subtitle |
| E8 | Best Min Distance (Train) | 训练阶段最佳延迟下的距离 | 对应值 | JSON |
| E9 | Best Min Distance (RL) | RL 阶段最佳延迟下的距离 | 对应值 | JSON |
| E10 | Best Lag by Max Improvement (Train) | 训练阶段最大改善对应的最佳延迟 | `argmax(mean_improvement)` | JSON |
| E11 | Best Lag by Max Improvement (RL) | RL 阶段最大改善对应的最佳延迟 | 同上 | JSON |
| E12 | Best Max Improvement (Train) | 训练阶段最佳延迟下的改善 | 对应值 | JSON |
| E13 | Best Max Improvement (RL) | RL 阶段最佳延迟下的改善 | 对应值 | JSON |
| E14 | Event Count per Lag (Train) | 训练阶段各延迟的有效事件数 | 分组计数 | JSON |
| E15 | Event Count per Lag (RL) | RL 阶段各延迟的有效事件数 | 同上 | JSON |

---

## F. 统计检验

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| F1 | Welch t-statistic | 双样本异方差 t 检验 | `scipy.stats.ttest_ind(rl_resp, pre_resp, equal_var=False)` | PNG Panel 7, 报告 |
| F2 | Welch p-value | 显著性水平 | 同上 | PNG Panel 7, 报告 |
| F3 | Significant Difference | 是否显著 | `p < 0.05` | 报告 Conclusion |

---

## G. 参考基线指标（来自 pseudo_reward_reference.json）

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| G1 | Baseline Raw Mean | 基线原始奖励均值 | 无策略时所有帧的 reward 均值 | 报告 |
| G2 | Baseline Raw Std | 基线原始奖励标准差 | 无策略时所有帧的 reward 标准差 | 报告 |
| G3 | Baseline Positive Ratio | 基线正奖励比例 | `count(reward>0) / total` | 报告 |
| G4 | Baseline Eval Steps | 基线评估步数 | 参考文件中的步数 | 报告 |

---

## H. PCA 指标

| # | 指标名 | 含义 | 计算方式 | 输出位置 |
|---|--------|------|----------|----------|
| H1 | PCA Explained Variance Ratio (×6) | 各 PC 解释方差比 | `pca.explained_variance_ratio_` | HTML Panel 1, JSON |
| H2 | PCA Cumulative Variance | 累积解释方差 | `sum(explained_variance_ratio_)` | JSON |
| H3 | PC Scores (Raw) | 原始 PC 投影值 | `pca.transform(signal)` | HTML hover, JSON |
| H4 | PC Scores (Shifted) | 瀑布图偏移后的 PC 值 | `centered + offsets` | HTML Panel 1 |
| H5 | PC Centers (Median) | 各 PC 中位数 | `median(pc_scores)` | JSON |
| H6 | PC Offsets | 瀑布图垂直偏移量 | `median(robust_range) * 1.6` | JSON |
| H7 | Target Current PC Values | 目标状态的 PC 坐标 | `target[-1].reshape(stack, pca)[-1]` | HTML Panel 1 dashed line, JSON |
| H8 | Target State PC Stack | 完整堆叠目标 PC 值 | `target.reshape(stack_frames, pca_dim)` | JSON |
| H9 | 3D Trajectory (PC1-3) | PCA 空间3D轨迹 | 按 phase 颜色编码 | HTML Panel 2 |
| H10 | RL Light-On 3D Markers | RL 阶段灯亮帧的3D标记 | 黄色钻石标记 | HTML Panel 2 |
| H11 | Target 3D Marker | 目标状态3D标记 | 绿色钻石+文字 | HTML Panel 2 |
| H12 | PC Waterfall Source | 瀑布图数据来源 | "closed-loop raw signal projected with training PCA" | JSON |
| H13 | Phase Labels (train/gap/RL) | 每帧的阶段标签 | 按帧时间分类 | HTML legend |

---

## I. 实验元数据

| # | 指标名 | 含义 | 输出位置 |
|---|--------|------|----------|
| I1 | signal_source | 信号来源 (green/red/ratio) | JSON |
| I2 | signal_field | 信号字段名 (all_raw_signals only) | JSON |
| I3 | pca_dim | PCA 维度 | JSON |
| I4 | stack_frames | 帧堆叠数 | JSON |
| I5 | target_mode | 目标选择模式 (mean_last/index/file) | JSON |
| I6 | target_mean_last_k | mean_last 模式取最后 K 帧 | JSON |
| I7 | train_cutoff_frame | 训练截止帧 (971) | JSON |
| I8 | rl_test_start_frame | RL 测试开始帧 (1163) | JSON |
| I9 | training_frames | 训练帧数 | JSON |
| I10 | closed_loop_frames | 闭环实验总帧数 | JSON |
| I11 | neurons | 神经元数量 | JSON |
| I12 | replay_buffer_size | 经验池大小 | 报告 |
| I13 | batch_size | 训练批大小 | 报告 |
| I14 | reward_horizon | 奖励前瞻步数 (3) | 代码常量 |
| I15 | eval_every | 评估间隔 | 隐含 |

---

**总计: ~110 个独立指标，分布在 8 个类别中**
