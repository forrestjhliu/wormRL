from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    DEFAULT_ALIGNMENT_OUTPUT_DIR,
    DEFAULT_AVA_H5_INPUT_PATH,
    DEFAULT_AVA_JSON_FILENAME,
    AvaIdentificationConfig,
)
from .improvement import compute_light_end_improvement
from .io import load_ava_h5_data


@dataclass(frozen=True)
class AvaPairCandidate:
    ids: tuple[int, int]
    columns: tuple[int, int]
    cluster: int
    score: float
    dxy: float
    dz: float
    d3: float
    improvement: tuple[float, float]
    mean_improvement: float
    coordinates: tuple[tuple[float, float, float], tuple[float, float, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ids": list(self.ids),
            "columns": list(self.columns),
            "cluster": int(self.cluster),
            "score": float(self.score),
            "dxy": float(self.dxy),
            "dz": float(self.dz),
            "d3": float(self.d3),
            "improvement": [float(v) for v in self.improvement],
            "mean_improvement": float(self.mean_improvement),
            "coordinates": [list(p) for p in self.coordinates],
        }


@dataclass(frozen=True)
class AvaIdentificationResult:
    status: str
    ava_pair: AvaPairCandidate | None
    selected_pairs: list[AvaPairCandidate]
    all_pair_candidates: list[AvaPairCandidate]
    top_neurons: list[dict[str, Any]]
    cluster_diagnostics: list[dict[str, Any]]
    event_summary: dict[str, Any]
    config: AvaIdentificationConfig
    source_metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ava_pair": None if self.ava_pair is None else self.ava_pair.to_dict(),
            "selected_pairs": [pair.to_dict() for pair in self.selected_pairs],
            "all_pair_candidates": [pair.to_dict() for pair in self.all_pair_candidates],
            "top_neurons": self.top_neurons,
            "cluster_diagnostics": self.cluster_diagnostics,
            "event_summary": self.event_summary,
            "config": {
                "signal_source": self.config.signal_source,
                "signal_field": self.config.signal_field,
                "before_frames": int(self.config.before_frames),
                "after_frames": int(self.config.after_frames),
                "top_n": int(self.config.top_n),
                "n_clusters": int(self.config.n_clusters),
                "max_pairs": int(self.config.max_pairs),
                "cluster_standardize": bool(self.config.cluster_standardize),
                "random_state": int(self.config.random_state),
                "kmeans_n_init": int(self.config.kmeans_n_init),
                "pair_score_epsilon": float(self.config.pair_score_epsilon),
            },
            "source_metadata": self.source_metadata,
        }


def identify_ava_pair(
    h5_path: str | Path = DEFAULT_AVA_H5_INPUT_PATH,
    config: AvaIdentificationConfig | None = None,
) -> AvaIdentificationResult:
    """Identify an AVA pair candidate from one worm H5 file."""

    cfg = config or AvaIdentificationConfig()
    cfg.validate()
    data = load_ava_h5_data(
        h5_path,
        signal_source=cfg.signal_source,
        signal_field=cfg.signal_field,
    )
    event_result = compute_light_end_improvement(
        data.signal,
        data.times,
        data.intervals,
        before_frames=cfg.before_frames,
        after_frames=cfg.after_frames,
    )
    top_columns = _select_top_positive_columns(event_result.mean_improvement, cfg.top_n)
    if top_columns.shape[0] < 2:
        return AvaIdentificationResult(
            status="no_candidate",
            ava_pair=None,
            selected_pairs=[],
            all_pair_candidates=[],
            top_neurons=_top_neuron_rows(
                top_columns,
                neuron_ids=data.neuron_ids,
                coordinates=data.coordinates,
                improvement=event_result.mean_improvement,
                labels=None,
            ),
            cluster_diagnostics=[],
            event_summary=_event_summary(event_result.event_rows, cfg),
            config=cfg,
            source_metadata={**data.metadata, "path": str(data.path)},
        )

    labels = _cluster_top_coordinates(
        data.coordinates[top_columns],
        n_clusters=min(cfg.n_clusters, int(top_columns.shape[0])),
        standardize=cfg.cluster_standardize,
        random_state=cfg.random_state,
        n_init=cfg.kmeans_n_init,
    )
    all_pairs = _build_pair_candidates(
        top_columns,
        labels,
        neuron_ids=data.neuron_ids,
        coordinates=data.coordinates,
        improvement=event_result.mean_improvement,
        epsilon=cfg.pair_score_epsilon,
    )
    selected_pairs = _select_non_overlapping_pairs(all_pairs, max_pairs=cfg.max_pairs)
    ava_pair = (
        max(selected_pairs, key=lambda pair: pair.mean_improvement)
        if selected_pairs
        else None
    )
    status = "ok" if len(selected_pairs) >= cfg.max_pairs else "ambiguous"

    return AvaIdentificationResult(
        status=status,
        ava_pair=ava_pair,
        selected_pairs=selected_pairs,
        all_pair_candidates=all_pairs,
        top_neurons=_top_neuron_rows(
            top_columns,
            neuron_ids=data.neuron_ids,
            coordinates=data.coordinates,
            improvement=event_result.mean_improvement,
            labels=labels,
        ),
        cluster_diagnostics=_cluster_diagnostics(
            top_columns,
            labels,
            neuron_ids=data.neuron_ids,
            coordinates=data.coordinates,
            improvement=event_result.mean_improvement,
        ),
        event_summary=_event_summary(event_result.event_rows, cfg),
        config=cfg,
        source_metadata={**data.metadata, "path": str(data.path)},
    )


def write_ava_identification_json(
    h5_path: str | Path = DEFAULT_AVA_H5_INPUT_PATH,
    *,
    output_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_ALIGNMENT_OUTPUT_DIR,
    case_name: str | None = None,
    result: AvaIdentificationResult | None = None,
    config: AvaIdentificationConfig | None = None,
) -> Path:
    """Write the core AVA identification result as JSON."""

    identification = result or identify_ava_pair(h5_path, config=config)
    out_path = Path(output_path) if output_path is not None else _default_json_path(
        h5_path,
        output_dir=output_dir,
        case_name=case_name,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(identification.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def _select_top_positive_columns(improvement: np.ndarray, top_n: int) -> np.ndarray:
    values = np.asarray(improvement, dtype=np.float32).reshape(-1)
    valid = np.flatnonzero(np.isfinite(values) & (values > 0.0))
    if valid.size == 0:
        return np.empty((0,), dtype=np.int64)
    order = valid[np.argsort(values[valid])[::-1]]
    return order[: int(top_n)].astype(np.int64)


def _cluster_top_coordinates(
    top_coordinates: np.ndarray,
    *,
    n_clusters: int,
    standardize: bool,
    random_state: int,
    n_init: int,
) -> np.ndarray:
    coords = np.asarray(top_coordinates, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"top_coordinates must have shape [n, 3], got {coords.shape}")
    if coords.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    if n_clusters <= 1 or coords.shape[0] == 1:
        return np.zeros((coords.shape[0],), dtype=np.int64)

    features = _standardize(coords) if standardize else coords.astype(np.float32, copy=True)
    return _kmeans_labels(
        features,
        n_clusters=int(n_clusters),
        random_state=int(random_state),
        n_init=int(n_init),
    )


def _standardize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    mean = np.nanmean(arr, axis=0, keepdims=True)
    std = np.nanstd(arr, axis=0, keepdims=True)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    return ((arr - mean) / std).astype(np.float32)


def _kmeans_labels(
    features: np.ndarray,
    *,
    n_clusters: int,
    random_state: int,
    n_init: int,
    max_iter: int = 100,
) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    n_samples = int(x.shape[0])
    if n_clusters <= 1 or n_samples <= 1:
        return np.zeros((n_samples,), dtype=np.int64)
    if n_clusters > n_samples:
        raise ValueError(f"n_clusters={n_clusters} exceeds n_samples={n_samples}")

    rng = np.random.default_rng(int(random_state))
    best_labels: np.ndarray | None = None
    best_inertia = float("inf")
    for _ in range(max(1, int(n_init))):
        centers = x[rng.choice(n_samples, size=n_clusters, replace=False)].copy()
        labels = np.zeros((n_samples,), dtype=np.int64)
        for _iter in range(int(max_iter)):
            dist2 = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(dist2, axis=1).astype(np.int64)
            if np.array_equal(new_labels, labels) and _iter > 0:
                break
            labels = new_labels
            for cluster in range(n_clusters):
                members = x[labels == cluster]
                if members.shape[0] > 0:
                    centers[cluster] = members.mean(axis=0)
                else:
                    farthest = int(np.argmax(np.min(dist2, axis=1)))
                    centers[cluster] = x[farthest]
        inertia = float(np.min(((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    if best_labels is None:
        return np.zeros((n_samples,), dtype=np.int64)
    return best_labels.astype(np.int64)


def _build_pair_candidates(
    top_columns: np.ndarray,
    labels: np.ndarray,
    *,
    neuron_ids: np.ndarray,
    coordinates: np.ndarray,
    improvement: np.ndarray,
    epsilon: float,
) -> list[AvaPairCandidate]:
    pairs: list[AvaPairCandidate] = []
    top_columns = np.asarray(top_columns, dtype=np.int64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    for cluster in sorted(np.unique(labels).tolist()):
        cluster_positions = np.flatnonzero(labels == int(cluster))
        cluster_columns = top_columns[cluster_positions]
        if cluster_columns.shape[0] < 2:
            continue
        for i in range(cluster_columns.shape[0]):
            for j in range(i + 1, cluster_columns.shape[0]):
                col_a = int(cluster_columns[i])
                col_b = int(cluster_columns[j])
                coord_a = np.asarray(coordinates[col_a], dtype=np.float32)
                coord_b = np.asarray(coordinates[col_b], dtype=np.float32)
                delta = coord_a - coord_b
                dxy = float(np.linalg.norm(delta[:2]))
                dz = float(abs(delta[2]))
                d3 = float(np.linalg.norm(delta))
                score = float(dz / (dxy + float(epsilon)))
                imp_a = float(improvement[col_a])
                imp_b = float(improvement[col_b])
                pairs.append(
                    AvaPairCandidate(
                        ids=(int(neuron_ids[col_a]), int(neuron_ids[col_b])),
                        columns=(col_a, col_b),
                        cluster=int(cluster),
                        score=score,
                        dxy=dxy,
                        dz=dz,
                        d3=d3,
                        improvement=(imp_a, imp_b),
                        mean_improvement=float(np.nanmean([imp_a, imp_b])),
                        coordinates=(
                            tuple(float(v) for v in coord_a.tolist()),
                            tuple(float(v) for v in coord_b.tolist()),
                        ),
                    )
                )

    return sorted(
        pairs,
        key=lambda pair: (pair.score, pair.mean_improvement),
        reverse=True,
    )


def _select_non_overlapping_pairs(
    pairs: list[AvaPairCandidate],
    *,
    max_pairs: int,
) -> list[AvaPairCandidate]:
    selected: list[AvaPairCandidate] = []
    used: set[int] = set()
    for pair in pairs:
        if pair.columns[0] in used or pair.columns[1] in used:
            continue
        selected.append(pair)
        used.update(pair.columns)
        if len(selected) >= int(max_pairs):
            break
    return selected


def _top_neuron_rows(
    top_columns: np.ndarray,
    *,
    neuron_ids: np.ndarray,
    coordinates: np.ndarray,
    improvement: np.ndarray,
    labels: np.ndarray | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    label_values = None if labels is None else np.asarray(labels, dtype=np.int64).reshape(-1)
    for rank, col in enumerate(np.asarray(top_columns, dtype=np.int64).tolist(), start=1):
        coord = np.asarray(coordinates[int(col)], dtype=np.float32)
        row = {
            "rank": int(rank),
            "id": int(neuron_ids[int(col)]),
            "column": int(col),
            "improvement": float(improvement[int(col)]),
            "coordinate": [float(v) for v in coord.tolist()],
        }
        if label_values is not None:
            row["cluster"] = int(label_values[rank - 1])
        rows.append(row)
    return rows


def _cluster_diagnostics(
    top_columns: np.ndarray,
    labels: np.ndarray,
    *,
    neuron_ids: np.ndarray,
    coordinates: np.ndarray,
    improvement: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cluster in sorted(np.unique(labels).tolist()):
        cluster_positions = np.flatnonzero(labels == int(cluster))
        cols = np.asarray(top_columns, dtype=np.int64)[cluster_positions]
        coords = np.asarray(coordinates[cols], dtype=np.float32)
        imps = np.asarray(improvement[cols], dtype=np.float32)
        rows.append(
            {
                "cluster": int(cluster),
                "count": int(cols.shape[0]),
                "ids": [int(v) for v in neuron_ids[cols].tolist()],
                "mean_improvement": float(np.nanmean(imps)),
                "centroid": [float(v) for v in np.nanmean(coords, axis=0).tolist()],
                "range": [float(v) for v in np.nanmax(coords, axis=0) - np.nanmin(coords, axis=0)],
            }
        )
    return rows


def _event_summary(
    event_rows: list[dict[str, Any]],
    cfg: AvaIdentificationConfig,
) -> dict[str, Any]:
    used = [row for row in event_rows if row.get("used")]
    skipped = [row for row in event_rows if not row.get("used")]
    return {
        "definition": (
            "mean(activity frames after light end) - "
            "mean(activity frames before light end), per neuron, averaged over events"
        ),
        "before_frames": int(cfg.before_frames),
        "after_frames": int(cfg.after_frames),
        "event_count": int(len(event_rows)),
        "used_event_count": int(len(used)),
        "skipped_event_count": int(len(skipped)),
        "events": event_rows,
    }


def _default_json_path(
    h5_path: str | Path,
    *,
    output_dir: str | Path,
    case_name: str | None,
) -> Path:
    name = case_name or Path(h5_path).parent.name or Path(h5_path).stem
    return Path(output_dir) / _safe_path_name(name) / DEFAULT_AVA_JSON_FILENAME


def _safe_path_name(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in "_.-" else "_" for char in str(value).strip())
    return safe or "ava_alignment"
