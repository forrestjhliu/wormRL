from pathlib import Path
from typing import Literal, Optional
import time

import numpy as np
import pandas as pd
import h5py
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pykalman import KalmanFilter
from scipy.ndimage import median_filter as nd_median_filter
from scipy.signal import butter, filtfilt, savgol_filter, wiener


DEFAULT_FILE_PATH = Path(
	r"G:\F_Disk\CYK\data\analyze_results\Ikrma\20260316\w4\offline_analyze_result\20260317_17-01-37\data_loader_saved.h5"
)
DEFAULT_HDF_KEY = "/data_loader/dataframes/green/ori_dataframe/table"
OUTPUT_DIR = Path(__file__).resolve().parent / "filter_outputs"


def _infer_pivot_group_from_key(hdf_key: str) -> str:
	key = hdf_key.strip("/")
	parts = key.split("/")
	if len(parts) < 3:
		raise ValueError(f"无法从 hdf_key 推断 pivot 路径: {hdf_key}")
	dataframes_root = "/".join(parts[:3])
	return f"{dataframes_root}/pivots/all_raw_signals"


def load_signal_series(file_path: Path, hdf_key: str) -> pd.Series:
	try:
		df = pd.read_hdf(file_path, key=hdf_key)
		if {"id", "time"}.issubset(df.columns):
			df = df.set_index(["id", "time"])
		if isinstance(df.index, pd.MultiIndex) and "all_raw_signals" in df.columns:
			return df["all_raw_signals"].sort_index()
		raise ValueError("read_hdf 成功但数据结构不符合预期。")
	except Exception as exc:
		print(f"[Info] read_hdf 失败，使用 h5py 回退加载: {exc}")

	pivot_group = _infer_pivot_group_from_key(hdf_key)
	with h5py.File(file_path, "r") as h5f:
		if pivot_group not in h5f:
			raise KeyError(f"未找到 pivot 路径: {pivot_group}")
		pivot = h5f[pivot_group]
		time_values = pivot["axis1"][:]
		id_values = pivot["block0_items_level1"][:]
		value_matrix = pivot["block0_values"][:]

	value_df = pd.DataFrame(value_matrix, index=time_values, columns=id_values)
	signal_series = value_df.stack(future_stack=True).rename("all_raw_signals")
	signal_series.index = signal_series.index.set_names(["time", "id"])
	signal_series = signal_series.reorder_levels(["id", "time"]).sort_index()
	return signal_series.dropna()


def moving_average(signal: np.ndarray, window: int = 9) -> np.ndarray:
	return pd.Series(signal).rolling(window=window, center=True, min_periods=1).mean().to_numpy()


def exponential_smoothing(signal: np.ndarray, span: int = 12) -> np.ndarray:
	return pd.Series(signal).ewm(span=span, adjust=False).mean().to_numpy()


def median_filter(
	signal: np.ndarray,
	kernel_size: int = 7,
	mode: Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "nearest",
	cval: float = 0.0,
) -> np.ndarray:
	if kernel_size % 2 == 0:
		kernel_size += 1
	return nd_median_filter(signal, size=kernel_size, mode=mode, cval=cval)


def savgol_denoise(signal: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
	if len(signal) <= 2:
		return np.asarray(signal, dtype=float).copy()
	if window_length % 2 == 0:
		window_length += 1
	if window_length > len(signal):
		window_length = len(signal) if len(signal) % 2 == 1 else len(signal) - 1
	window_length = max(3, window_length)
	if window_length > len(signal):
		return np.asarray(signal, dtype=float).copy()
	if window_length <= polyorder:
		polyorder = max(1, window_length - 2)
	return savgol_filter(signal, window_length=window_length, polyorder=polyorder, mode="interp")


def lowpass_butterworth(signal: np.ndarray, cutoff_ratio: float = 0.08, order: int = 3) -> np.ndarray:
	cutoff_ratio = min(max(cutoff_ratio, 0.001), 0.95)
	b, a = butter(order, cutoff_ratio, btype="low")
	pad_len = 3 * max(len(a), len(b))
	if len(signal) <= pad_len:
		return signal.copy()
	return filtfilt(b, a, signal)


def wiener_denoise(signal: np.ndarray, mysize: int = 9) -> np.ndarray:
	with np.errstate(divide="ignore", invalid="ignore"):
		filtered = wiener(signal, mysize=mysize)
	return np.nan_to_num(filtered, nan=float(np.nanmean(signal)), posinf=float(np.nanmax(signal)), neginf=float(np.nanmin(signal)))


def kalman_denoise(signal: np.ndarray) -> np.ndarray:
	kf = KalmanFilter(
		transition_matrices=[1],
		observation_matrices=[1],
		initial_state_mean=float(signal[0]),
		initial_state_covariance=1.0,
		observation_covariance=1.0,
		transition_covariance=0.01,
	)
	state_means, _ = kf.smooth(signal)
	return state_means[:, 0]


def median_then_filter(signal: np.ndarray, second_filter_func) -> np.ndarray:
	first_pass = median_filter(signal)
	return second_filter_func(first_pass)


def select_ids(all_ids: np.ndarray, fixed_ids: list[int], random_count: int = 3, seed: int = 42) -> list[int]:
	available_ids = set(all_ids.tolist())
	selected = [item for item in fixed_ids if item in available_ids]
	remaining = sorted(list(available_ids - set(selected)))
	if remaining and random_count > 0:
		rng = np.random.default_rng(seed)
		random_pick = rng.choice(remaining, size=min(random_count, len(remaining)), replace=False)
		selected.extend(sorted(random_pick.tolist()))
	return sorted(selected)


def compute_metrics(raw: np.ndarray, denoised: np.ndarray) -> dict:
	raw_diff_std = np.std(np.diff(raw)) + 1e-12
	den_diff_std = np.std(np.diff(denoised)) + 1e-12
	corr = np.corrcoef(raw, denoised)[0, 1] if len(raw) > 1 else np.nan
	return {
		"noise_reduction_ratio": raw_diff_std / den_diff_std,
		"signal_corr_with_raw": corr,
		"std_after": float(np.std(denoised)),
	}


def main(file_path: Path = DEFAULT_FILE_PATH, hdf_key: str = DEFAULT_HDF_KEY) -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

	signal_series = load_signal_series(file_path=file_path, hdf_key=hdf_key)
	all_ids = signal_series.index.get_level_values("id").unique().to_numpy()
	selected_ids = select_ids(all_ids, fixed_ids=[0, 3, 81, 90], random_count=3, seed=42)
	if not selected_ids:
		raise ValueError("没有可用 id 可供分析。")

	denoise_methods = {
		"Raw": lambda x: x,
		"MovingAverage": moving_average,
		"ExpSmoothing": exponential_smoothing,
		"Median": median_filter,
		"SavitzkyGolay": savgol_denoise,
		"Butterworth": lowpass_butterworth,
		"Wiener": wiener_denoise,
		"Kalman": kalman_denoise,
		"Median+MovingAverage": lambda x: median_then_filter(x, moving_average),
		"Median+ExpSmoothing": lambda x: median_then_filter(x, exponential_smoothing),
		"Median+SavitzkyGolay": lambda x: median_then_filter(x, savgol_denoise),
		"Median+Butterworth": lambda x: median_then_filter(x, lowpass_butterworth),
		"Median+Wiener": lambda x: median_then_filter(x, wiener_denoise),
		"Median+Kalman": lambda x: median_then_filter(x, kalman_denoise),
	}

	plot_records: list[dict] = []
	metric_records: list[dict] = []

	for sample_id in selected_ids:
		single = signal_series.xs(sample_id, level="id").dropna().sort_index()
		raw = single.to_numpy(dtype=float)
		if len(raw) < 20:
			continue

		time_values = single.index.to_numpy()
		for method_name, method_func in denoise_methods.items():
			denoised = np.asarray(method_func(raw), dtype=float)
			denoised = np.nan_to_num(denoised, nan=float(np.nanmean(raw)), posinf=float(np.nanmax(raw)), neginf=float(np.nanmin(raw)))
			metric = compute_metrics(raw, denoised)
			metric_records.append(
				{
					"id": int(sample_id),
					"method": method_name,
					**metric,
				}
			)

			for time_item, value in zip(time_values, denoised):
				plot_records.append(
					{
						"id": int(sample_id),
						"time": time_item,
						"method": method_name,
						"signal": float(value),
					}
				)

	plot_df = pd.DataFrame(plot_records)
	metrics_df = pd.DataFrame(metric_records)
	if plot_df.empty:
		raise ValueError("可绘图数据为空，可能是样本太短或数据缺失。")

	metrics_df.to_csv(OUTPUT_DIR / "denoise_metrics.csv", index=False)

	line_fig = px.line(
		plot_df,
		x="time",
		y="signal",
		color="method",
		color_discrete_map={"Raw": "#C0C0C0"},
		facet_col="id",
		facet_col_wrap=1,
		facet_row_spacing=0.0,
		title="Signal Comparison Across Denoising Methods",
		template="plotly_white",
	)
	line_fig.for_each_annotation(lambda ann: ann.update(text=ann.text.replace("id=", "id = ")))
	line_fig.update_layout(
		height=max(1300, 650 * len(selected_ids)),
		legend_title_text="Method",
		margin={"l": 50, "r": 20, "t": 70, "b": 30},
	)
	line_fig.write_html(OUTPUT_DIR / "denoise_line_compare.html", include_plotlyjs="cdn")

	two_stage_focus_methods = [
		"Raw",
		"Median",
		"Median+MovingAverage",
		"Median+ExpSmoothing",
		"Median+SavitzkyGolay",
		"Median+Butterworth",
		"Median+Wiener",
		"Median+Kalman",
	]
	two_stage_df = plot_df[plot_df["method"].isin(two_stage_focus_methods)].copy()
	if not two_stage_df.empty:
		two_stage_fig = px.line(
			two_stage_df,
			x="time",
			y="signal",
			color="method",
			color_discrete_map={"Raw": "#C0C0C0"},
			facet_col="id",
			facet_col_wrap=1,
			facet_row_spacing=0.0,
			title="Two-Stage Smoothing: Median Then Other Filters",
			template="plotly_white",
		)
		two_stage_fig.for_each_annotation(lambda ann: ann.update(text=ann.text.replace("id=", "id = ")))
		two_stage_fig.update_layout(
			height=max(1300, 650 * len(selected_ids)),
			legend_title_text="Method",
			margin={"l": 50, "r": 20, "t": 70, "b": 30},
		)
		two_stage_fig.write_html(OUTPUT_DIR / "median_two_stage_compare.html", include_plotlyjs="cdn")

	metric_summary = (
		metrics_df[metrics_df["method"] != "Raw"]
		.groupby("method", as_index=False)
		.agg(
			noise_reduction_ratio=("noise_reduction_ratio", "mean"),
			signal_corr_with_raw=("signal_corr_with_raw", "mean"),
			std_after=("std_after", "mean"),
		)
	)

	metric_left = metric_summary.sort_values("noise_reduction_ratio", ascending=False)
	metric_right = metric_summary.sort_values("signal_corr_with_raw", ascending=False)

	metric_fig = make_subplots(
		rows=1,
		cols=2,
		subplot_titles=(
			"Denoising Strength (higher means smoother)",
			"Correlation with Raw Signal (higher means higher fidelity)",
		),
	)
	metric_fig.add_trace(
		go.Bar(x=metric_left["method"], y=metric_left["noise_reduction_ratio"], name="Noise Reduction Ratio"),
		row=1,
		col=1,
	)
	metric_fig.add_trace(
		go.Bar(x=metric_right["method"], y=metric_right["signal_corr_with_raw"], name="Signal Correlation"),
		row=1,
		col=2,
	)
	metric_fig.update_layout(
		title="Denoising Metrics Comparison (averaged over selected IDs)",
		template="plotly_white",
		height=520,
		showlegend=False,
	)
	metric_fig.update_xaxes(tickangle=35, row=1, col=1)
	metric_fig.update_xaxes(tickangle=35, row=1, col=2)
	metric_fig.write_html(OUTPUT_DIR / "denoise_metrics_compare.html", include_plotlyjs="cdn")

	print(f"已完成降噪对比，输出目录: {OUTPUT_DIR}")
	print(f"分析 id: {selected_ids}")
	print("指标文件: denoise_metrics.csv")
	print("图像文件: denoise_line_compare.html, denoise_metrics_compare.html, median_two_stage_compare.html")


if __name__ == "__main__":
	main()


def denoise_signal_median_savgol(
	signal: np.ndarray,
	median_kernel: int = 7,
	savgol_window: int = 11,
	savgol_polyorder: int = 3,
	median_mode: Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "nearest",
	median_cval: float = 0.0,
) -> np.ndarray:
	"""
	Two-stage signal denoising: Median filter followed by Savitzky-Golay filter.
	
	This method combines the shape-preserving properties of median filtering with the smoothness of Savitzky-Golay filtering.
	It's effective for preserving important signal features while reducing noise.
	
	Parameters
	----------
	signal : np.ndarray
		Input signal to be denoised.
	median_kernel : int, optional
		Kernel size for median filter. Must be odd. Default is 7.
	savgol_window : int, optional
		Window length for Savitzky-Golay filter. Must be odd. Default is 11.
	savgol_polyorder : int, optional
		Polynomial order for Savitzky-Golay filter. Default is 3.
	median_mode : {"reflect", "constant", "nearest", "mirror", "wrap"}, optional
		Boundary handling mode for median filter. Default is "nearest".
	median_cval : float, optional
		Constant value used when median_mode="constant". Default is 0.0.
	
	Returns
	-------
	np.ndarray
		Denoised signal after two-stage processing.
	
	Examples
	--------
	>>> import numpy as np
	>>> signal = np.random.randn(1000)  # 1000-point noisy signal
	>>> denoised = denoise_signal_median_savgol(signal)
	>>> # With custom parameters:
	>>> denoised = denoise_signal_median_savgol(signal, median_kernel=5, savgol_window=9, savgol_polyorder=2)
	>>> denoised = denoise_signal_median_savgol(signal, median_mode="reflect")
	"""
	first_pass = median_filter(signal, kernel_size=median_kernel, mode=median_mode, cval=median_cval)
	denoised = savgol_denoise(first_pass, window_length=savgol_window, polyorder=savgol_polyorder)
	denoised = np.nan_to_num(denoised, nan=float(np.nanmean(signal)), posinf=float(np.nanmax(signal)), neginf=float(np.nanmin(signal)))
	return denoised


def batch_denoise_median_sg(
    features: np.ndarray,
    median_kernel: int = 7,
    savgol_window: int = 11,
    savgol_polyorder: int = 3,
) -> np.ndarray:
    """
    对 2D [T, F] 数组进行批处理降噪：Median + Savitzky-Golay 沿时间轴 (axis=0)。

    - NaN 自动做 column-mean 填补
    - 窗口大小自适应（当 T 小于窗口时自动缩小）
    - 与逐神经元 OnlineMedianSGDenoiser 结果等价，但利用 scipy 向量化加速

    参数
    ----------
    features : np.ndarray
        形状 [T, F]，T 为时间帧数，F 为特征/神经元数。
    median_kernel : int
        Median 滤波核大小（沿时间轴），自动调整为奇数。
    savgol_window : int
        Savitzky-Golay 窗口长度（沿时间轴），自动调整为奇数。
    savgol_polyorder : int
        Savitzky-Golay 多项式阶数。

    返回
    -------
    np.ndarray
        降噪后的数组，形状与输入相同 [T, F]。
    """
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"batch_denoise_median_sg 需要 2D 输入 [T, F]，得到 shape={features.shape}")

    x = features.copy()
    T = x.shape[0]

    # ---- NaN 填补（column-mean）----
    nan_mask = ~np.isfinite(x)
    if nan_mask.any():
        col_mean = np.nanmean(x, axis=0)
        col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0).astype(np.float32)
        rows, cols = np.where(nan_mask)
        x[rows, cols] = col_mean[cols]
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # ---- Median 滤波（沿时间轴，不跨神经元）----
    med_k = max(1, median_kernel)
    med_k = med_k if med_k % 2 == 1 else med_k + 1
    med_k = min(med_k, T)
    if med_k >= 3:
        x = nd_median_filter(x, size=(med_k, 1), mode="nearest")

    # ---- Savitzky-Golay 滤波（沿时间轴）----
    sg_w = max(3, savgol_window)
    sg_w = sg_w if sg_w % 2 == 1 else sg_w + 1
    sg_w = min(sg_w, T)
    poly = min(savgol_polyorder, max(1, sg_w - 2))
    if sg_w >= 3:
        x = savgol_filter(x, window_length=sg_w, polyorder=poly, mode="interp", axis=0)

    return x.astype(np.float32)


class OnlineMedianSGDenoiser:
	def __init__(
		self,
		median_kernel: int = 7,
		savgol_window: int = 11,
		savgol_polyorder: int = 3,
		median_mode: Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "nearest",
		median_cval: float = 0.0,
	) -> None:
		self.median_kernel = self._ensure_odd(max(1, int(median_kernel)))
		self.savgol_window = self._ensure_odd(max(3, int(savgol_window)))
		self.savgol_polyorder = int(savgol_polyorder)
		self.median_mode = median_mode
		self.median_cval = float(median_cval)

		self.raw_buffer: list[float] = []
		self.median_buffer: list[float] = []
		self.result_buffer: list[float] = []
		self.time_buffer: list[object] = []
		self.last_result_update_range: tuple[int, int] = (0, 0)

	@staticmethod
	def _ensure_odd(value: int) -> int:
		return value if value % 2 == 1 else value + 1

	@staticmethod
	def _profile_now_ms() -> float:
		return time.perf_counter() * 1000.0

	@staticmethod
	def _init_profile_dict() -> dict:
		return {
			"denoise_preprocess_ms": 0.0,
			"denoise_validate_ms": 0.0,
			"denoise_extend_buffers_ms": 0.0,
			"denoise_median_filter_ms": 0.0,
			"denoise_median_writeback_ms": 0.0,
			"denoise_savgol_filter_ms": 0.0,
			"denoise_result_writeback_ms": 0.0,
			"denoise_total_ms": 0.0,
		}

	@staticmethod
	def _to_1d_float_array(points, allow_nonfinite: bool = False) -> np.ndarray:
		if np.isscalar(points):
			arr = np.asarray([points], dtype=float)
		else:
			arr = np.asarray(points, dtype=float).reshape(-1)
		if arr.size == 0:
			return np.empty(0, dtype=float)
		if (not allow_nonfinite) and (not np.all(np.isfinite(arr))):
			raise ValueError("update 输入包含非有限值 (NaN/Inf)。")
		return arr

	@staticmethod
	def _to_1d_time_array(times) -> np.ndarray:
		if np.isscalar(times):
			arr = np.asarray([times], dtype=object)
		else:
			arr = np.asarray(list(times), dtype=object).reshape(-1)
		if arr.size == 0:
			return np.empty(0, dtype=object)
		return arr

	def _is_missing_time(self, time_value) -> bool:
		if time_value is None:
			return True
		if isinstance(time_value, (float, np.floating)):
			return not np.isfinite(float(time_value))
		return False

	def _append_auto_times(self, count: int) -> None:
		if count <= 0:
			return
		if len(self.time_buffer) == 0:
			start = 0.0
		else:
			last_time = self.time_buffer[-1]
			if isinstance(last_time, (int, float, np.integer, np.floating)) and np.isfinite(float(last_time)):
				start = float(last_time) + 1.0
			else:
				start = float(len(self.time_buffer))
		self.time_buffer.extend((start + np.arange(count, dtype=float)).tolist())

	def _update_internal(
		self,
		new_points: np.ndarray,
		new_times: Optional[np.ndarray] = None,
		return_profile: bool = False,
	):
		profile = self._init_profile_dict()
		t_start = self._profile_now_ms()
		if new_points.size == 0:
			result = np.asarray(self.result_buffer, dtype=float)
			self.last_result_update_range = (len(self.result_buffer), len(self.result_buffer))
			profile["denoise_total_ms"] = self._profile_now_ms() - t_start
			return (result, profile) if return_profile else result

		if new_times is not None and new_times.size != new_points.size:
			raise ValueError("new_times 与 new_points 长度不一致。")

		t0 = self._profile_now_ms()
		old_len = len(self.raw_buffer)
		self.raw_buffer.extend(new_points.tolist())
		if new_times is None:
			self._append_auto_times(new_points.size)
		else:
			self.time_buffer.extend(new_times.tolist())

		n = len(self.raw_buffer)

		if len(self.time_buffer) != n:
			raise RuntimeError("time_buffer 与 raw_buffer 长度不一致。")

		if len(self.median_buffer) < n:
			self.median_buffer.extend([float("nan")] * (n - len(self.median_buffer)))
		if len(self.result_buffer) < n:
			self.result_buffer.extend([float("nan")] * (n - len(self.result_buffer)))
		profile["denoise_extend_buffers_ms"] += self._profile_now_ms() - t0

		t0 = self._profile_now_ms()
		raw_np = np.asarray(self.raw_buffer, dtype=float)
		median_half = self.median_kernel // 2
		if n <= self.median_kernel:
			median_update_from = 0
		else:
			median_update_from = max(0, old_len - median_half)

		median_local_start = max(0, median_update_from - median_half)
		median_local = median_filter(
			raw_np[median_local_start:n],
			kernel_size=self.median_kernel,
			mode=self.median_mode,
			cval=self.median_cval,
		)
		profile["denoise_median_filter_ms"] += self._profile_now_ms() - t0

		t0 = self._profile_now_ms()
		self._overwrite_range(
			self.median_buffer,
			median_local,
			median_update_from,
			n,
			source_offset=median_local_start,
		)
		profile["denoise_median_writeback_ms"] += self._profile_now_ms() - t0

		t0 = self._profile_now_ms()
		sg_half = self.savgol_window // 2
		sg_influence = median_half + self.savgol_window + sg_half
		if n <= self.savgol_window:
			result_update_from = 0
		else:
			result_update_from = max(0, old_len - sg_influence)

		sg_local_start = max(0, result_update_from - self.savgol_window)
		sg_input = np.asarray(self.median_buffer[sg_local_start:n], dtype=float)
		sg_local = savgol_denoise(
			sg_input,
			window_length=self.savgol_window,
			polyorder=self.savgol_polyorder,
		)
		profile["denoise_savgol_filter_ms"] += self._profile_now_ms() - t0

		t0 = self._profile_now_ms()
		self._overwrite_range(
			self.result_buffer,
			sg_local,
			result_update_from,
			n,
			source_offset=sg_local_start,
		)
		self.last_result_update_range = (result_update_from, n)
		result = np.asarray(self.result_buffer, dtype=float)
		profile["denoise_result_writeback_ms"] += self._profile_now_ms() - t0
		profile["denoise_total_ms"] += self._profile_now_ms() - t_start
		return (result, profile) if return_profile else result

	def _overwrite_range(
		self,
		target: list[float],
		source: np.ndarray,
		start: int,
		end: int,
		source_offset: int = 0,
	) -> None:
		if end <= start:
			return
		local_start = max(0, start - source_offset)
		local_end = max(local_start, end - source_offset)
		target[start:end] = source[local_start:local_end].tolist()

	def update(self, points, return_profile: bool = False):
		t_start = self._profile_now_ms()
		profile = self._init_profile_dict()
		t0 = self._profile_now_ms()
		new_points = self._to_1d_float_array(points)
		profile["denoise_preprocess_ms"] += self._profile_now_ms() - t0
		result = self._update_internal(new_points, new_times=None, return_profile=return_profile)
		if return_profile:
			denoised, internal_profile = result
			for key, value in internal_profile.items():
				profile[key] = profile.get(key, 0.0) + float(value)
			profile["denoise_total_ms"] = self._profile_now_ms() - t_start
			return denoised, profile
		return result

	def update_with_time(self, times, points, return_profile: bool = False):
		t_start = self._profile_now_ms()
		profile = self._init_profile_dict()
		t0 = self._profile_now_ms()
		time_array = self._to_1d_time_array(times)
		point_array = self._to_1d_float_array(points, allow_nonfinite=True)
		profile["denoise_preprocess_ms"] += self._profile_now_ms() - t0

		if time_array.size != point_array.size:
			raise ValueError("times 与 points 长度不一致。")

		if time_array.size == 0:
			result = np.asarray(self.result_buffer, dtype=float)
			profile["denoise_total_ms"] = self._profile_now_ms() - t_start
			return (result, profile) if return_profile else result

		t0 = self._profile_now_ms()
		valid_times: list[object] = []
		valid_points: list[float] = []
		for time_value, point_value in zip(time_array.tolist(), point_array.tolist()):
			if self._is_missing_time(time_value):
				continue
			if not np.isfinite(float(point_value)):
				continue
			valid_times.append(time_value)
			valid_points.append(float(point_value))
		profile["denoise_validate_ms"] += self._profile_now_ms() - t0

		if len(valid_points) == 0:
			result = np.asarray(self.result_buffer, dtype=float)
			self.last_result_update_range = (len(self.result_buffer), len(self.result_buffer))
			profile["denoise_total_ms"] = self._profile_now_ms() - t_start
			return (result, profile) if return_profile else result

		result = self._update_internal(
			new_points=np.asarray(valid_points, dtype=float),
			new_times=np.asarray(valid_times, dtype=object),
			return_profile=return_profile,
		)
		if return_profile:
			denoised, internal_profile = result
			for key, value in internal_profile.items():
				profile[key] = profile.get(key, 0.0) + float(value)
			profile["denoise_total_ms"] = self._profile_now_ms() - t_start
			return denoised, profile
		return result

	def get_raw(self) -> np.ndarray:
		return np.asarray(self.raw_buffer, dtype=float)

	def get_median(self) -> np.ndarray:
		return np.asarray(self.median_buffer, dtype=float)

	def get_result(self) -> np.ndarray:
		return np.asarray(self.result_buffer, dtype=float)

	def get_last_result_update_range(self) -> tuple[int, int]:
		return self.last_result_update_range

	def get_time(self) -> np.ndarray:
		return np.asarray(self.time_buffer, dtype=object)

	def get_plot_dataframe(self) -> pd.DataFrame:
		return pd.DataFrame(
			{
				"time": self.get_time(),
				"raw": self.get_raw(),
				"median": self.get_median(),
				"denoised": self.get_result(),
			}
		)

	def reset(self) -> None:
		self.raw_buffer.clear()
		self.median_buffer.clear()
		self.result_buffer.clear()
		self.time_buffer.clear()
		self.last_result_update_range = (0, 0)