from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sac.config import DEFAULT_TRAIN_CONFIG

SMOOTHED_SIGNAL_FIELD = "smoothed_signals"

DEFAULT_AVA_H5_INPUT_PATH = (
    Path("outputs")
    / "closed_loop_data"
    / "post_analyze_full_20260519_21-59-46"
    / "data_loader_saved.h5"
)
DEFAULT_PCA_OUTPUT_DIR = Path("outputs") / "PCA"
DEFAULT_ALIGNMENT_OUTPUT_DIR = Path("outputs") / "alignment"
DEFAULT_AVA_HTML_FILENAME = "ava_point_cloud.html"
DEFAULT_AVA_JSON_FILENAME = "ava_identification.json"


@dataclass(frozen=True)
class AvaIdentificationConfig:
    """Configuration for anatomy-guided AVA candidate identification."""

    signal_source: str = "green"
    signal_field: str = SMOOTHED_SIGNAL_FIELD
    before_frames: int = int(DEFAULT_TRAIN_CONFIG.analysis_event_before_frames)
    after_frames: int = int(DEFAULT_TRAIN_CONFIG.analysis_event_after_frames)
    top_n: int = 15
    n_clusters: int = 3
    max_pairs: int = 3
    cluster_standardize: bool = False
    random_state: int = 0
    kmeans_n_init: int = 20
    pair_score_epsilon: float = 1e-6

    def validate(self) -> None:
        if self.signal_field != SMOOTHED_SIGNAL_FIELD:
            raise ValueError(
                "AVA alignment must use the original H5 smoothed signal field "
                f"{SMOOTHED_SIGNAL_FIELD!r}; got {self.signal_field!r}"
            )
        if self.before_frames < 1 or self.after_frames < 1:
            raise ValueError(
                "before_frames and after_frames must be >= 1, got "
                f"{self.before_frames}, {self.after_frames}"
            )
        if self.top_n < 2:
            raise ValueError(f"top_n must be >= 2, got {self.top_n}")
        if self.n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {self.n_clusters}")
        if self.max_pairs < 1:
            raise ValueError(f"max_pairs must be >= 1, got {self.max_pairs}")
        if self.pair_score_epsilon <= 0:
            raise ValueError(
                f"pair_score_epsilon must be > 0, got {self.pair_score_epsilon}"
            )
