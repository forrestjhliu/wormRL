"""State buffer for online RL with PCA projection and frame stacking."""
import numpy as np
import torch
from typing import Optional


class TorchPCA:
    """Small PCA implementation that avoids the local NumPy/SciPy LAPACK crash."""

    def __init__(self, n_components: int, device: Optional[str] = None):
        self.n_components = int(n_components)
        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def fit(self, signals: np.ndarray):
        x_np = np.asarray(signals, dtype=np.float32)
        if x_np.ndim != 2:
            raise ValueError(f"Expected 2D signals (T, N), got {x_np.shape}")
        if self.n_components <= 0 or self.n_components > min(x_np.shape):
            raise ValueError(f"Invalid n_components={self.n_components} for shape={x_np.shape}")

        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device)
        mean = x.mean(dim=0)
        centered = x - mean
        cov = centered.T.mm(centered) / max(int(x.shape[0]) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        order = torch.argsort(eigenvalues, descending=True)[: self.n_components]

        selected_values = eigenvalues[order].clamp_min(0)
        total_variance = eigenvalues.clamp_min(0).sum().clamp_min(torch.finfo(torch.float32).eps)
        components = eigenvectors[:, order].T.contiguous()

        self.mean_ = mean.cpu().numpy().astype(np.float32)
        self.components_ = components.cpu().numpy().astype(np.float32)
        self.explained_variance_ = selected_values.cpu().numpy().astype(np.float32)
        self.explained_variance_ratio_ = (selected_values / total_variance).cpu().numpy().astype(np.float32)
        return self

    def transform(self, signals: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA must be fitted before transform().")

        x_np = np.asarray(signals, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)
        if x_np.ndim != 2:
            raise ValueError(f"Expected 2D signals, got {x_np.shape}")
        if x_np.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"Signal dim mismatch: expected {self.mean_.shape[0]}, got {x_np.shape[1]}")

        if np.any(~np.isfinite(x_np)):
            x_np = x_np.copy()
            row_idx, col_idx = np.where(~np.isfinite(x_np))
            x_np[row_idx, col_idx] = self.mean_[col_idx]

        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device)
        mean = torch.as_tensor(self.mean_, dtype=torch.float32, device=self.device)
        components = torch.as_tensor(self.components_, dtype=torch.float32, device=self.device)
        z = (x - mean).mm(components.T)
        return z.cpu().numpy().astype(np.float32)

    def fit_transform(self, signals: np.ndarray) -> np.ndarray:
        return self.fit(signals).transform(signals)


class OnlineStateBuffer:
    """Ring buffer for PCA projection and frame stacking for online RL."""

    def __init__(
        self,
        n_neurons: int,
        pca_dim: int = 6,
        stack_frames: int = 5,
        pca_model: Optional[TorchPCA] = None,
    ):
        self.n_neurons = n_neurons
        self.pca_dim = pca_dim
        self.stack_frames = stack_frames
        self.state_dim = pca_dim * stack_frames

        # Ring buffer for raw signals (T x N)
        self.signal_buffer = np.zeros((stack_frames, n_neurons), dtype=np.float32)
        self.pca_buffer = np.zeros((stack_frames, pca_dim), dtype=np.float32)
        self.buffer_pos = 0
        self.frame_count = 0

        # PCA model (fit offline or online)
        self.pca_model = pca_model
        self.pca_fitted = pca_model is not None

    def set_pca_model(self, pca_model: TorchPCA):
        """Set pre-fitted PCA model."""
        self.pca_model = pca_model
        self.pca_fitted = True

    def append(self, frame_signal: np.ndarray):
        """
        Append a new frame and return the stacked state.

        Args:
            frame_signal: (N,) raw signal for current frame

        Returns:
            state: (state_dim,) PCA-stacked state, or None if not enough frames
        """
        frame_signal = np.asarray(frame_signal, dtype=np.float32).flatten()
        if frame_signal.shape[0] != self.n_neurons:
            raise ValueError(
                f"Signal dim mismatch: expected {self.n_neurons}, got {frame_signal.shape[0]}"
            )

        # Update raw signal buffer
        self.signal_buffer[self.buffer_pos] = frame_signal
        self.buffer_pos = (self.buffer_pos + 1) % self.stack_frames
        self.frame_count += 1

        if not self.pca_fitted:
            return None

        # Project each frame in buffer through PCA
        for i in range(self.stack_frames):
            idx = (self.buffer_pos - self.stack_frames + i) % self.stack_frames
            raw = self.signal_buffer[idx]
            if np.any(~np.isfinite(raw)):
                raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            self.pca_buffer[i] = self.pca_model.transform(raw.reshape(1, -1)).flatten()

        # Stack frames in temporal order (oldest first)
        ordered_indices = [
            (self.buffer_pos - self.stack_frames + i) % self.stack_frames
            for i in range(self.stack_frames)
        ]
        state = self.pca_buffer[ordered_indices].flatten().astype(np.float32)

        return state

    def reset(self):
        """Reset the buffer."""
        self.signal_buffer.fill(0)
        self.pca_buffer.fill(0)
        self.buffer_pos = 0
        self.frame_count = 0

    @property
    def is_ready(self) -> bool:
        """Check if we have enough frames for a full state."""
        return self.frame_count >= self.stack_frames and self.pca_fitted


class OfflineStateProcessor:
    """Fit PCA on offline data and provide projection for online use."""

    def __init__(
        self,
        pca_dim: int = 6,
        stack_frames: int = 5,
    ):
        self.pca_dim = pca_dim
        self.stack_frames = stack_frames
        self.state_dim = pca_dim * stack_frames
        self.pca: Optional[TorchPCA] = None
        self.n_neurons: Optional[int] = None

    def fit(self, signals: np.ndarray):
        """
        Fit PCA on offline neural signals.

        Args:
            signals: (T, N) raw signals
        """
        signals = np.asarray(signals, dtype=np.float32)
        if signals.ndim != 2:
            raise ValueError(f"Expected 2D signals (T, N), got {signals.shape}")

        self.n_neurons = signals.shape[1]

        # Handle NaN values
        if np.any(~np.isfinite(signals)):
            col_mean = np.nanmean(signals, axis=0)
            col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
            row_idx, col_idx = np.where(~np.isfinite(signals))
            signals = signals.copy()
            signals[row_idx, col_idx] = col_mean[col_idx]

        self.pca = TorchPCA(n_components=self.pca_dim)
        self.pca.fit(signals)
        print(f"[OfflineStateProcessor] PCA fitted: {self.n_neurons} -> {self.pca_dim} dims on {self.pca.device}")
        print(f"[OfflineStateProcessor] Explained variance ratio: {self.pca.explained_variance_ratio_.sum():.3f}")

        return self

    def build_states(self, signals: np.ndarray) -> np.ndarray:
        """Project all frames with the fitted PCA and stack temporal windows."""
        if self.pca is None:
            raise RuntimeError("Must call fit() before build_states()")

        z_t = self.pca.transform(signals)
        t, pca_dim = z_t.shape
        states = np.full((t, self.state_dim), np.nan, dtype=np.float32)
        for i in range(self.stack_frames - 1, t):
            states[i] = z_t[i - self.stack_frames + 1 : i + 1].reshape(-1).astype(np.float32)
        return states

    def create_online_buffer(self) -> OnlineStateBuffer:
        """Create an online state buffer with this processor's PCA."""
        if self.pca is None or self.n_neurons is None:
            raise RuntimeError("Must call fit() before create_online_buffer()")

        return OnlineStateBuffer(
            n_neurons=self.n_neurons,
            pca_dim=self.pca_dim,
            stack_frames=self.stack_frames,
            pca_model=self.pca,
        )
