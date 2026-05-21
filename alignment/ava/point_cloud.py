from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import plotly.graph_objects as go

from .config import (
    DEFAULT_ALIGNMENT_OUTPUT_DIR,
    DEFAULT_AVA_H5_INPUT_PATH,
    DEFAULT_AVA_HTML_FILENAME,
    DEFAULT_PCA_OUTPUT_DIR,
    AvaIdentificationConfig,
)
from .coordinates import nanmedian_no_warning
from .identify import AvaIdentificationResult, identify_ava_pair, write_ava_identification_json
from .io import DEFAULT_COORDINATE_KEYS, load_ava_h5_data


OUTPUT_FONT_SIZE = 24
OUTPUT_TITLE_FONT_SIZE = 32
AXIS_TICK_FONT_SIZE = 12


def build_ava_point_cloud_figure(
    h5_path: str | Path = DEFAULT_AVA_H5_INPUT_PATH,
    *,
    result: AvaIdentificationResult | None = None,
    config: AvaIdentificationConfig | None = None,
    reference_ava_ids: Iterable[int] | None = None,
    coordinate_mode: str = "centered_median",
    selected_timepoint: int | None = None,
    title: str | None = None,
) -> go.Figure:
    """Build an interactive 3D neuron point-cloud figure for AVA review."""

    cfg = config or AvaIdentificationConfig()
    data = load_ava_h5_data(
        h5_path,
        signal_source=cfg.signal_source,
        signal_field=cfg.signal_field,
    )
    identification = result or identify_ava_pair(h5_path, cfg)
    coordinates, coordinate_label = _plot_coordinates(
        h5_path,
        fallback_coordinates=data.coordinates,
        coordinate_mode=coordinate_mode,
        selected_timepoint=selected_timepoint,
    )

    neuron_ids = np.asarray(data.neuron_ids, dtype=np.int64).reshape(-1)
    id_to_col = {int(neuron_id): col for col, neuron_id in enumerate(neuron_ids.tolist())}
    top_by_id = {int(row["id"]): row for row in identification.top_neurons}
    selected_pair_ids = {neuron_id for pair in identification.selected_pairs for neuron_id in pair.ids}
    ava_pair_ids = set(identification.ava_pair.ids) if identification.ava_pair is not None else set()
    reference_ids = {int(item) for item in (reference_ava_ids or [])}

    fig = go.Figure()
    fig.add_trace(_all_neuron_trace(neuron_ids, coordinates, top_by_id))

    top_ids = [int(row["id"]) for row in identification.top_neurons]
    if top_ids:
        fig.add_trace(_top_neuron_trace(top_ids, id_to_col, coordinates, top_by_id))

    for pair_idx, pair in enumerate(identification.selected_pairs, start=1):
        fig.add_trace(_pair_line_trace(pair_idx, pair.ids, id_to_col, coordinates, pair is identification.ava_pair))

    if selected_pair_ids:
        pair_only = sorted(selected_pair_ids - ava_pair_ids)
        if pair_only:
            fig.add_trace(
                _highlight_trace(
                    "selected non-AVA pair neurons",
                    pair_only,
                    id_to_col,
                    coordinates,
                    color="#f59e0b",
                    symbol="diamond",
                    size=8,
                )
            )

    if ava_pair_ids:
        fig.add_trace(
            _highlight_trace(
                "algorithm AVA pair",
                sorted(ava_pair_ids),
                id_to_col,
                coordinates,
                color="#dc2626",
                symbol="diamond",
                size=11,
            )
        )

    if reference_ids:
        fig.add_trace(
            _highlight_trace(
                "reference AVA id",
                sorted(reference_ids),
                id_to_col,
                coordinates,
                color="#06b6d4",
                symbol="cross",
                size=12,
            )
        )

    auto_title = _figure_title(
        h5_path,
        identification,
        coordinate_label=coordinate_label,
        reference_ids=sorted(reference_ids),
    )
    fig.update_layout(
        title=title or auto_title,
        template="plotly_dark",
        paper_bgcolor="black",
        plot_bgcolor="black",
        font={"size": OUTPUT_FONT_SIZE},
        legend_title_text="Point sets",
        legend={
            "x": 1.04,
            "y": 0.99,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": "rgba(0,0,0,0.35)",
            "font": {"size": OUTPUT_FONT_SIZE},
            "title": {"font": {"size": OUTPUT_FONT_SIZE}},
        },
        title_font={"size": OUTPUT_TITLE_FONT_SIZE},
        hoverlabel={"font_size": OUTPUT_FONT_SIZE},
        margin={"l": 220, "r": 260, "t": 120, "b": 0},
        height=820,
        scene={
            "xaxis": _scene_axis("X", coordinates[:, 0]),
            "yaxis": _scene_axis("Y", coordinates[:, 1]),
            "zaxis": _scene_axis("Z", coordinates[:, 2]),
            "aspectmode": "data",
        },
    )
    return fig


def write_ava_point_cloud_html(
    h5_path: str | Path = DEFAULT_AVA_H5_INPUT_PATH,
    *,
    output_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_ALIGNMENT_OUTPUT_DIR,
    case_name: str | None = None,
    result: AvaIdentificationResult | None = None,
    config: AvaIdentificationConfig | None = None,
    reference_ava_ids: Iterable[int] | None = None,
    coordinate_mode: str = "centered_median",
    selected_timepoint: int | None = None,
    include_plotlyjs: bool | str = True,
) -> Path:
    """Write an interactive AVA point-cloud HTML file."""

    fig = build_ava_point_cloud_figure(
        h5_path,
        result=result,
        config=config,
        reference_ava_ids=reference_ava_ids,
        coordinate_mode=coordinate_mode,
        selected_timepoint=selected_timepoint,
    )
    out_path = Path(output_path) if output_path is not None else _default_html_path(
        h5_path,
        output_dir=output_dir,
        case_name=case_name,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs=include_plotlyjs)
    return out_path


def write_pca_log_point_cloud_htmls(
    pca_output_dir: str | Path = DEFAULT_PCA_OUTPUT_DIR,
    *,
    output_dir: str | Path = DEFAULT_ALIGNMENT_OUTPUT_DIR,
    config: AvaIdentificationConfig | None = None,
    coordinate_mode: str = "centered_median",
    selected_timepoint: int | None = None,
    include_plotlyjs: bool | str = True,
) -> list[Path]:
    """Generate one point-cloud HTML per PCA diagnostics JSON file."""

    paths: list[Path] = []
    for diagnostics_path in sorted(Path(pca_output_dir).glob("*/ava_pca_diagnostics.json")):
        payload = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        h5_path = Path(payload["h5_path"])
        ava_id = int(payload["ava_id"])
        case_name = diagnostics_path.parent.name
        out_path = write_ava_point_cloud_html(
            h5_path,
            output_dir=output_dir,
            case_name=case_name,
            config=config,
            reference_ava_ids=[ava_id],
            coordinate_mode=coordinate_mode,
            selected_timepoint=selected_timepoint,
            include_plotlyjs=include_plotlyjs,
        )
        paths.append(out_path)
    return paths


def write_pca_log_alignment_outputs(
    pca_output_dir: str | Path = DEFAULT_PCA_OUTPUT_DIR,
    *,
    output_dir: str | Path = DEFAULT_ALIGNMENT_OUTPUT_DIR,
    config: AvaIdentificationConfig | None = None,
    coordinate_mode: str = "centered_median",
    selected_timepoint: int | None = None,
    include_plotlyjs: bool | str = True,
) -> list[dict[str, Path]]:
    """Generate JSON and point-cloud HTML outputs for every PCA diagnostics JSON file."""

    outputs: list[dict[str, Path]] = []
    for diagnostics_path in sorted(Path(pca_output_dir).glob("*/ava_pca_diagnostics.json")):
        payload = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        h5_path = Path(payload["h5_path"])
        ava_id = int(payload["ava_id"])
        outputs.append(
            write_ava_alignment_outputs(
                h5_path,
                output_dir=output_dir,
                case_name=diagnostics_path.parent.name,
                config=config,
                reference_ava_ids=[ava_id],
                coordinate_mode=coordinate_mode,
                selected_timepoint=selected_timepoint,
                include_plotlyjs=include_plotlyjs,
            )
        )
    return outputs


def write_ava_alignment_outputs(
    h5_path: str | Path = DEFAULT_AVA_H5_INPUT_PATH,
    *,
    output_dir: str | Path = DEFAULT_ALIGNMENT_OUTPUT_DIR,
    case_name: str | None = None,
    config: AvaIdentificationConfig | None = None,
    reference_ava_ids: Iterable[int] | None = None,
    coordinate_mode: str = "centered_median",
    selected_timepoint: int | None = None,
    include_plotlyjs: bool | str = True,
) -> dict[str, Path]:
    """Write both the AVA JSON result and interactive point-cloud HTML."""

    result = identify_ava_pair(h5_path, config=config)
    json_path = write_ava_identification_json(
        h5_path,
        output_dir=output_dir,
        case_name=case_name,
        result=result,
        config=config,
    )
    html_path = write_ava_point_cloud_html(
        h5_path,
        output_dir=output_dir,
        case_name=case_name,
        result=result,
        config=config,
        reference_ava_ids=reference_ava_ids,
        coordinate_mode=coordinate_mode,
        selected_timepoint=selected_timepoint,
        include_plotlyjs=include_plotlyjs,
    )
    return {"json": json_path, "html": html_path}


def _plot_coordinates(
    h5_path: str | Path,
    *,
    fallback_coordinates: np.ndarray,
    coordinate_mode: str,
    selected_timepoint: int | None,
) -> tuple[np.ndarray, str]:
    mode = str(coordinate_mode).strip().lower()
    if mode in {"centered_median", "centered-median", "median"}:
        return np.asarray(fallback_coordinates, dtype=np.float32), "centered median coordinates"
    if mode in {"raw_mean", "absolute_mean", "mean"}:
        coord_arrays = _load_raw_coordinate_arrays(h5_path)
        coords = np.stack(
            [np.nanmean(arr, axis=1) for arr in coord_arrays],
            axis=1,
        ).astype(np.float32)
        return coords, "raw mean coordinates"
    if mode in {"raw_median", "absolute_median"}:
        coord_arrays = _load_raw_coordinate_arrays(h5_path)
        coords = np.stack(
            [nanmedian_no_warning(arr, axis=1) for arr in coord_arrays],
            axis=1,
        ).astype(np.float32)
        return coords, "raw median coordinates"
    if mode != "timepoint":
        raise ValueError(
            "coordinate_mode must be 'centered_median', 'raw_mean', 'raw_median', "
            f"or 'timepoint', got {coordinate_mode!r}"
        )

    cx, cy, cz = _load_raw_coordinate_arrays(h5_path)
    if cx.shape != cy.shape or cx.shape != cz.shape:
        raise ValueError(f"coordinate arrays do not share a shape: {cx.shape}, {cy.shape}, {cz.shape}")

    timepoint = int(selected_timepoint if selected_timepoint is not None else cx.shape[1] // 2)
    if timepoint < 0 or timepoint >= cx.shape[1]:
        raise ValueError(f"selected_timepoint out of range: {timepoint}, valid=[0,{cx.shape[1] - 1}]")
    coords = np.stack([cx[:, timepoint], cy[:, timepoint], cz[:, timepoint]], axis=1).astype(np.float32)
    return coords, f"timepoint {timepoint}"


def _load_raw_coordinate_arrays(h5_path: str | Path) -> list[np.ndarray]:
    with h5py.File(h5_path, "r") as h5f:
        return [np.asarray(h5f[key][:], dtype=np.float32) for key in DEFAULT_COORDINATE_KEYS]


def _all_neuron_trace(
    neuron_ids: np.ndarray,
    coordinates: np.ndarray,
    top_by_id: dict[int, dict],
) -> go.Scatter3d:
    custom = []
    for neuron_id in neuron_ids.tolist():
        top = top_by_id.get(int(neuron_id), {})
        custom.append(
            [
                int(neuron_id),
                top.get("rank", ""),
                top.get("improvement", float("nan")),
                top.get("cluster", ""),
            ]
        )
    return go.Scatter3d(
        x=coordinates[:, 0],
        y=coordinates[:, 1],
        z=coordinates[:, 2],
        mode="markers",
        name="all neurons",
        marker={"size": 4, "color": "rgba(180,180,180,0.34)"},
        text=[str(int(item)) for item in neuron_ids.tolist()],
        customdata=custom,
        hovertemplate=(
            "ID=%{customdata[0]}<br>"
            "X=%{x:.2f}<br>Y=%{y:.2f}<br>Z=%{z:.2f}<br>"
            "top rank=%{customdata[1]}<br>"
            "improvement=%{customdata[2]:.4f}<br>"
            "cluster=%{customdata[3]}<extra></extra>"
        ),
    )


def _top_neuron_trace(
    top_ids: list[int],
    id_to_col: dict[int, int],
    coordinates: np.ndarray,
    top_by_id: dict[int, dict],
) -> go.Scatter3d:
    ids = [neuron_id for neuron_id in top_ids if neuron_id in id_to_col]
    cols = [id_to_col[neuron_id] for neuron_id in ids]
    improvements = [float(top_by_id[neuron_id]["improvement"]) for neuron_id in ids]
    ranks = [int(top_by_id[neuron_id]["rank"]) for neuron_id in ids]
    custom = [[neuron_id, rank, imp, top_by_id[neuron_id].get("cluster", "")] for neuron_id, rank, imp in zip(ids, ranks, improvements)]
    return go.Scatter3d(
        x=coordinates[cols, 0],
        y=coordinates[cols, 1],
        z=coordinates[cols, 2],
        mode="markers+text",
        name="top improvement neurons",
        marker={
            "size": 7,
            "color": improvements,
            "colorscale": "Viridis",
            "colorbar": {
                "title": {"text": "improvement", "font": {"size": OUTPUT_FONT_SIZE}},
                "tickfont": {"size": OUTPUT_FONT_SIZE},
                "x": -0.12,
                "xanchor": "right",
                "y": 0.5,
                "yanchor": "middle",
                "len": 0.82,
            },
            "line": {"color": "white", "width": 0.5},
        },
        text=[str(neuron_id) for neuron_id in ids],
        textfont={"size": OUTPUT_FONT_SIZE},
        textposition="top center",
        customdata=custom,
        hovertemplate=(
            "ID=%{customdata[0]}<br>"
            "rank=%{customdata[1]}<br>"
            "improvement=%{customdata[2]:.4f}<br>"
            "cluster=%{customdata[3]}<br>"
            "X=%{x:.2f}<br>Y=%{y:.2f}<br>Z=%{z:.2f}<extra></extra>"
        ),
    )


def _pair_line_trace(
    pair_idx: int,
    ids: tuple[int, int],
    id_to_col: dict[int, int],
    coordinates: np.ndarray,
    is_ava_pair: bool,
) -> go.Scatter3d:
    cols = [id_to_col[int(neuron_id)] for neuron_id in ids if int(neuron_id) in id_to_col]
    color = "#dc2626" if is_ava_pair else "#f59e0b"
    width = 7 if is_ava_pair else 4
    return go.Scatter3d(
        x=coordinates[cols, 0],
        y=coordinates[cols, 1],
        z=coordinates[cols, 2],
        mode="lines",
        name=f"{'AVA ' if is_ava_pair else ''}pair {pair_idx}: {ids[0]}-{ids[1]}",
        line={"color": color, "width": width},
        hovertemplate=f"pair {pair_idx}: {ids[0]}-{ids[1]}<extra></extra>",
    )


def _highlight_trace(
    name: str,
    ids: list[int],
    id_to_col: dict[int, int],
    coordinates: np.ndarray,
    *,
    color: str,
    symbol: str,
    size: int,
) -> go.Scatter3d:
    present_ids = [int(neuron_id) for neuron_id in ids if int(neuron_id) in id_to_col]
    cols = [id_to_col[neuron_id] for neuron_id in present_ids]
    if not cols:
        return go.Scatter3d(x=[], y=[], z=[], mode="markers", name=name)
    return go.Scatter3d(
        x=coordinates[cols, 0],
        y=coordinates[cols, 1],
        z=coordinates[cols, 2],
        mode="markers+text",
        name=name,
        marker={
            "size": size,
            "color": color,
            "symbol": symbol,
            "line": {"color": "white", "width": 1.5},
        },
        text=[str(neuron_id) for neuron_id in present_ids],
        textfont={"size": OUTPUT_FONT_SIZE},
        textposition="bottom center",
        customdata=present_ids,
        hovertemplate=(
            f"{name}<br>ID=%{{customdata}}<br>"
            "X=%{x:.2f}<br>Y=%{y:.2f}<br>Z=%{z:.2f}<extra></extra>"
        ),
    )


def _figure_title(
    h5_path: str | Path,
    result: AvaIdentificationResult,
    *,
    coordinate_label: str,
    reference_ids: list[int],
) -> str:
    ava_pair = list(result.ava_pair.ids) if result.ava_pair is not None else None
    reference = f", reference_ava={reference_ids}" if reference_ids else ""
    qc = result.source_metadata.get("coordinate_qc", {})
    qc_status = qc.get("status") if isinstance(qc, dict) else None
    qc_ratio = qc.get("jitter_to_nearest_neighbor_median") if isinstance(qc, dict) else None
    qc_text = ""
    if qc_status:
        qc_text = f", coord_qc={qc_status}"
        if isinstance(qc_ratio, (float, int)) and np.isfinite(float(qc_ratio)):
            qc_text += f", jitter/NN={float(qc_ratio):.3f}"
    return (
        f"AVA candidate point cloud: {Path(h5_path).parent.name}"
        f"<br><sup>status={result.status}, ava_pair={ava_pair}{reference}, "
        f"signal_field={result.config.signal_field}, {coordinate_label}{qc_text}</sup>"
    )


def _axis_range(values: np.ndarray) -> list[float]:
    finite = np.asarray(values, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return [0.0, 1.0]
    low = float(np.nanmin(finite))
    high = float(np.nanmax(finite))
    pad = max((high - low) * 0.05, 1.0)
    return [low - pad, high + pad]


def _scene_axis(title: str, values: np.ndarray) -> dict:
    return {
        "title": {"text": title, "font": {"size": OUTPUT_FONT_SIZE}},
        "tickfont": {"size": AXIS_TICK_FONT_SIZE},
        "range": _axis_range(values),
    }


def _default_html_path(
    h5_path: str | Path,
    *,
    output_dir: str | Path,
    case_name: str | None,
) -> Path:
    name = case_name or Path(h5_path).parent.name or Path(h5_path).stem
    return Path(output_dir) / _safe_path_name(name) / DEFAULT_AVA_HTML_FILENAME


def _safe_path_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return safe or "ava_point_cloud"
