#!/usr/bin/env python3
"""Segment a registered lattice CT and detect anomalous struts and nodes.

The analysis is performed in full-resolution voxel coordinates.  Only the
interactive HTML payload is downsampled.  JSON positions are XYZ, while TIFF
and NumPy arrays are ZYX.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import tifffile
from mcp.server.fastmcp import FastMCP
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.measure import marching_cubes


HERE = Path(__file__).resolve().parent
DEFAULT_TIFF = HERE.parent / "tif_stacks" / (
    "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif"
)
DEFAULT_JSON = HERE.parent / "registered_jsons" / (
    "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.json"
)

ANALYSIS_VERSION = "1.0"
OTSU_SAMPLE_STEP = 8
LONGITUDINAL_SAMPLES = 31
END_TRIM_FRACTION = 0.15
STRUT_RADIUS = 12.0
CROSS_SECTION_STEP = 2.0
NODE_RADIUS = 12.0
NODE_SAMPLE_STEP = 2
HIGH_Z = 6.0
CANDIDATE_Z = 4.0
mcp = FastMCP("CT Defect Analysis Tools")


@mcp.tool()
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiff", type=Path, default=DEFAULT_TIFF)
    parser.add_argument("--registration", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--threshold", type=int, help="Override sampled Otsu")
    parser.add_argument("--reuse-segmentation", action="store_true")
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--skip-html", action="store_true")
    return parser.parse_args()


@mcp.tool()
def json_dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@mcp.tool()
def load_registration(path: Path, shape_zyx: tuple[int, int, int]) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("junctions", "struts"):
        if not isinstance(data.get(key), list) or not data[key]:
            raise ValueError(f"Registration must contain a nonempty {key!r} list")

    junction_ids = [int(item["id"]) for item in data["junctions"]]
    strut_ids = [int(item["id"]) for item in data["struts"]]
    if len(junction_ids) != len(set(junction_ids)):
        raise ValueError("Registration contains duplicate junction IDs")
    if len(strut_ids) != len(set(strut_ids)):
        raise ValueError("Registration contains duplicate strut IDs")

    known = set(junction_ids)
    for strut in data["struts"]:
        for endpoint in ("junction0", "junction1"):
            if int(strut[endpoint]) not in known:
                raise ValueError(
                    f"Strut {strut['id']} references unknown {endpoint}={strut[endpoint]}"
                )

    positions = np.asarray([item["position"] for item in data["junctions"]], dtype=float)
    if positions.shape != (len(junction_ids), 3) or not np.isfinite(positions).all():
        raise ValueError("Every junction position must be a finite XYZ triplet")
    shape_xyz = np.asarray(shape_zyx[::-1], dtype=float)
    bad = np.any((positions < 0) | (positions >= shape_xyz), axis=1)
    if np.any(bad):
        bad_id = junction_ids[int(np.flatnonzero(bad)[0])]
        raise ValueError(f"Junction {bad_id} is outside TIFF bounds {shape_xyz.tolist()}")
    return data


@mcp.tool()
def inspect_tiff(path: Path) -> tuple[tuple[int, int, int], np.dtype]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with tifffile.TiffFile(path) as tif:
        shape = tuple(int(v) for v in tif.series[0].shape)
        dtype = np.dtype(tif.series[0].dtype)
    if len(shape) != 3:
        raise ValueError(f"Expected a 3D TIFF stack, received {shape}")
    if not np.issubdtype(dtype, np.integer):
        raise ValueError(f"Expected an integer CT volume, received {dtype}")
    return shape, dtype


@mcp.tool()
def segment_tiff(
    tiff_path: Path,
    mask_path: Path,
    metrics_path: Path,
    threshold_override: int | None = None,
) -> dict[str, Any]:
    source = tifffile.memmap(tiff_path)
    if source.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF stack, received {source.shape}")
    sample = np.asarray(source[::OTSU_SAMPLE_STEP, ::OTSU_SAMPLE_STEP, ::OTSU_SAMPLE_STEP])
    threshold = int(threshold_otsu(sample)) if threshold_override is None else int(threshold_override)
    info = np.iinfo(source.dtype)
    if threshold < info.min or threshold > info.max:
        raise ValueError(f"Threshold {threshold} is outside {source.dtype} range")

    mask = np.lib.format.open_memmap(mask_path, mode="w+", dtype=np.uint8, shape=source.shape)
    foreground = 0
    for z in range(source.shape[0]):
        plane = np.asarray(source[z]) > threshold
        mask[z] = plane
        foreground += int(plane.sum())
    mask.flush()
    total = int(source.size)
    metrics = {
        "analysis_version": ANALYSIS_VERSION,
        "input_tiff": str(tiff_path.resolve()),
        "segmentation": str(mask_path.resolve()),
        "shape_zyx": list(map(int, source.shape)),
        "input_dtype": str(source.dtype),
        "output_dtype": "uint8",
        "method": f"global Otsu threshold from a regular {OTSU_SAMPLE_STEP}x sample",
        "threshold_rule": f"intensity > {threshold}",
        "threshold": threshold,
        "foreground_voxels": foreground,
        "background_voxels": total - foreground,
        "foreground_fraction": foreground / total,
    }
    json_dump(metrics_path, metrics)
    return metrics


@mcp.tool()
def validate_mask(path: Path, shape: tuple[int, int, int]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    mask = np.load(path, mmap_mode="r", allow_pickle=False)
    if mask.shape != shape or mask.dtype != np.uint8:
        raise ValueError(f"Segmentation contract mismatch: {mask.shape}, {mask.dtype}")
    sample = np.unique(mask[::17, ::17, ::17])
    if not set(sample.tolist()).issubset({0, 1}):
        raise ValueError("Segmentation is not binary")
    return mask


@mcp.tool()
def orthonormal_basis(direction_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    direction = direction_xyz / np.linalg.norm(direction_xyz)
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(direction, seed))) > 0.85:
        seed = np.array([0.0, 1.0, 0.0])
    first = np.cross(direction, seed)
    first /= np.linalg.norm(first)
    second = np.cross(direction, first)
    return first, second


@mcp.tool()
def cross_section_uv(radius: float, step: float) -> np.ndarray:
    axis = np.arange(-radius, radius + step * 0.5, step, dtype=np.float32)
    u, v = np.meshgrid(axis, axis, indexing="ij")
    uv = np.column_stack((u.ravel(), v.ravel()))
    return uv[np.sum(uv * uv, axis=1) <= radius * radius]


@mcp.tool()
def longest_false_run(values: np.ndarray) -> int:
    best = current = 0
    for value in values.tolist():
        current = 0 if value else current + 1
        best = max(best, current)
    return best


@mcp.tool()
def sample_struts(mask: np.ndarray, registration: dict[str, Any]) -> list[dict[str, Any]]:
    positions = {
        int(item["id"]): np.asarray(item["position"], dtype=np.float64)
        for item in registration["junctions"]
    }
    uv = cross_section_uv(STRUT_RADIUS, CROSS_SECTION_STEP)
    t = np.linspace(END_TRIM_FRACTION, 1.0 - END_TRIM_FRACTION, LONGITUDINAL_SAMPLES)
    shape_xyz = np.asarray(mask.shape[::-1], dtype=np.int64)
    pixel_area = CROSS_SECTION_STEP**2
    records: list[dict[str, Any]] = []

    for strut in registration["struts"]:
        start = positions[int(strut["junction0"])]
        end = positions[int(strut["junction1"])]
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length <= 0:
            raise ValueError(f"Strut {strut['id']} has zero length")
        basis_u, basis_v = orthonormal_basis(direction)
        centers = start[None, :] + t[:, None] * direction[None, :]
        offsets = uv[:, 0, None] * basis_u + uv[:, 1, None] * basis_v
        xyz = centers[:, None, :] + offsets[None, :, :]
        indices = np.rint(xyz).astype(np.int64)
        valid = np.all((indices >= 0) & (indices < shape_xyz), axis=2)
        values = np.zeros(valid.shape, dtype=bool)
        flat = indices[valid]
        values[valid] = mask[flat[:, 2], flat[:, 1], flat[:, 0]] != 0
        areas = values.sum(axis=1).astype(float) * pixel_area
        # A few isolated segmented samples are usually noise, not support.
        supported = areas >= 3.0 * pixel_area
        offsets_magnitude = np.zeros(len(centers), dtype=float)
        for index, row in enumerate(values):
            if np.any(row):
                centroid_uv = uv[row].mean(axis=0)
                offsets_magnitude[index] = float(np.linalg.norm(centroid_uv))
            else:
                offsets_magnitude[index] = STRUT_RADIUS

        records.append(
            {
                "id": int(strut["id"]),
                "junction0": int(strut["junction0"]),
                "junction1": int(strut["junction1"]),
                "unit_cell_edge_idx": int(strut.get("unit_cell_edge_idx", -1)),
                "length_voxels": length,
                "midpoint_xyz": ((start + end) / 2.0).tolist(),
                "support_fraction": float(supported.mean()),
                "longest_unsupported_fraction": longest_false_run(supported) / len(supported),
                "median_cross_section_area": float(np.median(areas)),
                "mean_cross_section_area": float(np.mean(areas)),
                "area_cv": float(np.std(areas) / max(np.mean(areas), 1.0)),
                "median_lateral_offset": float(np.median(offsets_magnitude)),
            }
        )
    return records


@mcp.tool()
def robust_center_scale(
    values: Iterable[float], minimum_scale: float = 1.0
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    center = float(np.median(array))
    mad = float(np.median(np.abs(array - center)))
    scale = max(1.4826 * mad, 0.05 * abs(center), minimum_scale)
    return center, scale


@mcp.tool()
def classify_struts(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["unit_cell_edge_idx"]].append(record)

    baselines: dict[str, Any] = {}
    for group_id, group in groups.items():
        healthy = [
            row for row in group
            if row["support_fraction"] >= 0.80
            and row["longest_unsupported_fraction"] <= 0.10
        ]
        if len(healthy) < max(10, len(group) // 20):
            healthy = group
        area_center, area_scale = robust_center_scale(
            row["median_cross_section_area"] for row in healthy
        )
        offset_center, offset_scale = robust_center_scale(
            row["median_lateral_offset"] for row in healthy
        )
        baselines[str(group_id)] = {
            "peer_count": len(group),
            "baseline_count": len(healthy),
            "area_median": area_center,
            "area_scale": area_scale,
            "offset_median": offset_center,
            "offset_scale": offset_scale,
        }

    for record in records:
        baseline = baselines[str(record["unit_cell_edge_idx"])]
        area_z = (
            record["median_cross_section_area"] - baseline["area_median"]
        ) / baseline["area_scale"]
        offset_z = (
            record["median_lateral_offset"] - baseline["offset_median"]
        ) / baseline["offset_scale"]
        record["area_robust_z"] = float(area_z)
        record["offset_robust_z"] = float(offset_z)

        high: list[str] = []
        candidate: list[str] = []
        support = record["support_fraction"]
        gap = record["longest_unsupported_fraction"]
        if support < 0.20:
            high.append("missing")
        elif support < 0.50:
            candidate.append("missing")
        if gap > 0.25:
            high.append("broken/disconnected")
        elif gap > 0.15:
            candidate.append("broken/disconnected")
        if area_z <= -HIGH_Z:
            high.append("thin")
        elif area_z <= -CANDIDATE_Z:
            candidate.append("thin")
        if offset_z >= HIGH_Z:
            high.append("bent/displaced")
        elif offset_z >= CANDIDATE_Z:
            candidate.append("bent/displaced")
        if area_z >= HIGH_Z:
            high.append("excess-material/dross")
        elif area_z >= CANDIDATE_Z:
            candidate.append("excess-material/dross")

        if high:
            record["tier"] = "high"
            record["categories"] = sorted(set(high + candidate))
        elif candidate:
            record["tier"] = "candidate"
            record["categories"] = sorted(set(candidate))
        else:
            record["tier"] = "normal"
            record["categories"] = []
    return baselines


@mcp.tool()
def sphere_offsets(radius: float, step: int) -> np.ndarray:
    axis = np.arange(-math.floor(radius), math.floor(radius) + 1, step, dtype=np.int16)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    return xyz[np.sum(xyz.astype(float) ** 2, axis=1) <= radius * radius]


@mcp.tool()
def sample_and_classify_nodes(
    mask: np.ndarray,
    registration: dict[str, Any],
    struts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    incident: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for strut in struts:
        incident[strut["junction0"]].append(strut)
        incident[strut["junction1"]].append(strut)

    offsets = sphere_offsets(NODE_RADIUS, NODE_SAMPLE_STEP)
    shape_xyz = np.asarray(mask.shape[::-1], dtype=np.int64)
    records: list[dict[str, Any]] = []
    for junction in registration["junctions"]:
        node_id = int(junction["id"])
        position = np.asarray(junction["position"], dtype=float)
        indices = np.rint(position[None, :] + offsets).astype(np.int64)
        valid = np.all((indices >= 0) & (indices < shape_xyz), axis=1)
        valid_indices = indices[valid]
        occupancy = float(
            np.mean(mask[valid_indices[:, 2], valid_indices[:, 1], valid_indices[:, 0]] != 0)
        )
        connected = incident[node_id]
        records.append(
            {
                "id": node_id,
                "position_xyz": position.tolist(),
                "degree": len(connected),
                "local_occupancy": occupancy,
                "incident_high_strut_ids": sorted(s["id"] for s in connected if s["tier"] == "high"),
                "incident_candidate_strut_ids": sorted(
                    s["id"] for s in connected if s["tier"] == "candidate"
                ),
            }
        )

    by_degree: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_degree[record["degree"]].append(record)
    baselines: dict[str, Any] = {}
    for degree, group in by_degree.items():
        center, scale = robust_center_scale(
            (row["local_occupancy"] for row in group), minimum_scale=1e-4
        )
        baselines[str(degree)] = {
            "count": len(group),
            "occupancy_median": center,
            "occupancy_scale": scale,
        }

    for record in records:
        baseline = baselines[str(record["degree"])]
        z_score = (
            record["local_occupancy"] - baseline["occupancy_median"]
        ) / baseline["occupancy_scale"]
        record["occupancy_robust_z"] = float(z_score)
        reasons: list[str] = []
        local_tier = "normal"
        if z_score <= -HIGH_Z:
            local_tier = "high"
            reasons.append("missing-local-material")
        elif z_score <= -CANDIDATE_Z:
            local_tier = "candidate"
            reasons.append("low-local-material")
        if record["incident_high_strut_ids"]:
            reasons.append("endpoint-of-high-confidence-strut")
            tier = "high"
        elif local_tier == "high":
            tier = "high"
        elif record["incident_candidate_strut_ids"]:
            reasons.append("endpoint-of-candidate-strut")
            tier = "candidate"
        else:
            tier = local_tier
        record["tier"] = tier
        record["reasons"] = reasons
    return records, baselines


@mcp.tool()
def write_text_report(
    path: Path,
    segmentation: dict[str, Any],
    struts: list[dict[str, Any]],
    nodes: list[dict[str, Any]],
) -> None:
    lines = [
        "Registered lattice CT defect detection",
        "======================================",
        f"Segmentation threshold: {segmentation['threshold']} ({segmentation['threshold_rule']})",
        "",
    ]
    for tier, label in (("high", "HIGH-CONFIDENCE"), ("candidate", "CANDIDATE")):
        strut_ids = [str(row["id"]) for row in struts if row["tier"] == tier]
        node_ids = [str(row["id"]) for row in nodes if row["tier"] == tier]
        lines.extend(
            [
                f"{label} STRUT IDS ({len(strut_ids)})",
                " ".join(strut_ids) if strut_ids else "None",
                "",
                f"{label} NODE IDS ({len(node_ids)})",
                " ".join(node_ids) if node_ids else "None",
                "",
            ]
        )
    lines.extend([
        "STRUT DETAILS",
        "id\ttier\tcategories\tjunction0\tjunction1\tsupport\tmax_gap\tarea_z\toffset_z",
    ])
    for row in struts:
        if row["tier"] != "normal":
            lines.append(
                f"{row['id']}\t{row['tier']}\t{','.join(row['categories'])}\t"
                f"{row['junction0']}\t{row['junction1']}\t{row['support_fraction']:.4f}\t"
                f"{row['longest_unsupported_fraction']:.4f}\t{row['area_robust_z']:.3f}\t"
                f"{row['offset_robust_z']:.3f}"
            )
    lines.extend([
        "",
        "NODE DETAILS",
        "id\ttier\treasons\tlocal_occupancy\toccupancy_z\tincident_high\tincident_candidate",
    ])
    for row in nodes:
        if row["tier"] != "normal":
            lines.append(
                f"{row['id']}\t{row['tier']}\t{','.join(row['reasons'])}\t"
                f"{row['local_occupancy']:.5f}\t{row['occupancy_robust_z']:.3f}\t"
                f"{','.join(map(str, row['incident_high_strut_ids']))}\t"
                f"{','.join(map(str, row['incident_candidate_strut_ids']))}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@mcp.tool()
def separated_lines(
    struts: Iterable[dict[str, Any]], positions: dict[int, np.ndarray]
) -> tuple[list[float | None], list[float | None], list[float | None], list[list[Any] | None]]:
    x: list[float | None] = []
    y: list[float | None] = []
    z: list[float | None] = []
    custom: list[list[Any] | None] = []
    for row in struts:
        start = positions[row["junction0"]]
        end = positions[row["junction1"]]
        detail = [row["id"], row["tier"], ", ".join(row["categories"]) or "normal", row["midpoint_xyz"][2]]
        x.extend((float(start[0]), float(end[0]), None))
        y.extend((float(start[1]), float(end[1]), None))
        z.extend((float(start[2]), float(end[2]), None))
        custom.extend((detail, detail, None))
    return x, y, z, custom


@mcp.tool()
def image_data_url(array: np.ndarray, mode: str = "L") -> str:
    stream = io.BytesIO()
    Image.fromarray(array, mode=mode).save(stream, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


@mcp.tool()
def build_slice_payload(
    tiff_path: Path,
    mask: np.ndarray,
    xy_step: int = 4,
    z_step: int = 2,
) -> dict[str, Any]:
    source = tifffile.memmap(tiff_path)
    sample = np.asarray(source[::8, ::8, ::8], dtype=np.float32)
    low, high = np.percentile(sample, (1.0, 99.8))
    scale = 255.0 / max(float(high - low), 1.0)
    frames = []
    for z in range(0, source.shape[0], z_step):
        raw = np.asarray(source[z, ::xy_step, ::xy_step], dtype=np.float32)
        raw8 = np.clip((raw - low) * scale, 0, 255).astype(np.uint8)
        sampled_mask = np.asarray(mask[z, ::xy_step, ::xy_step] != 0, dtype=np.uint8)
        alpha = sampled_mask * 105
        rgba = np.zeros((*sampled_mask.shape, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = 45
        rgba[..., 2] = 45
        rgba[..., 3] = alpha
        frames.append({"z": z, "raw": image_data_url(raw8), "mask": image_data_url(rgba, "RGBA")})
    return {
        "frames": frames,
        "shape_zyx": list(map(int, source.shape)),
        "xy_step": xy_step,
        "z_step": z_step,
        "contrast_limits": [float(low), float(high)],
    }


@mcp.tool()
def create_3d_figure(
    mask: np.ndarray,
    registration: dict[str, Any],
    struts: list[dict[str, Any]],
    nodes: list[dict[str, Any]],
    surface_step: int = 6,
) -> go.Figure:
    sampled = np.asarray(mask[::surface_step, ::surface_step, ::surface_step], dtype=np.uint8)
    sampled = np.pad(sampled, 1)
    vertices_zyx, faces, _, _ = marching_cubes(sampled, 0.5)
    vertices_xyz = (vertices_zyx - 1.0)[:, ::-1] * surface_step
    positions = {
        int(item["id"]): np.asarray(item["position"], dtype=float)
        for item in registration["junctions"]
    }
    figure = go.Figure()
    vx, vy, vz = vertices_xyz.T
    fi, fj, fk = faces.T
    figure.add_trace(go.Mesh3d(
        x=vx, y=vy, z=vz, i=fi, j=fj, k=fk,
        name="Segmented CT", color="#5b8db8", opacity=0.22,
        hoverinfo="skip", flatshading=False,
    ))
    styles = {
        "normal": ("Registered normal struts", "#38bdf8", 1.2, 0.28),
        "candidate": ("Candidate struts", "#f59e0b", 4.0, 0.95),
        "high": ("High-confidence struts", "#ef4444", 5.0, 1.0),
    }
    for tier in ("normal", "candidate", "high"):
        selected = [row for row in struts if row["tier"] == tier]
        x, y, z, custom = separated_lines(selected, positions)
        name, color, width, opacity = styles[tier]
        figure.add_trace(go.Scatter3d(
            x=x, y=y, z=z, customdata=custom, mode="lines", name=f"{name} ({len(selected):,})",
            line=dict(color=color, width=width), opacity=opacity,
            hovertemplate="Strut %{customdata[0]}<br>Tier: %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
        ))
    node_styles = {
        "normal": ("Normal nodes", "#a7f3d0", 2.0, 0.25),
        "candidate": ("Candidate nodes", "#fde047", 4.0, 0.95),
        "high": ("High-confidence nodes", "#fb7185", 5.0, 1.0),
    }
    for tier in ("normal", "candidate", "high"):
        selected = [row for row in nodes if row["tier"] == tier]
        name, color, size, opacity = node_styles[tier]
        figure.add_trace(go.Scatter3d(
            x=[row["position_xyz"][0] for row in selected],
            y=[row["position_xyz"][1] for row in selected],
            z=[row["position_xyz"][2] for row in selected],
            customdata=[[row["id"], row["tier"], ", ".join(row["reasons"]) or "normal", row["position_xyz"][2]] for row in selected],
            mode="markers", name=f"{name} ({len(selected):,})",
            marker=dict(color=color, size=size, opacity=opacity),
            hovertemplate="Node %{customdata[0]}<br>Tier: %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
        ))
    figure.update_layout(
        title="Registered lattice defect detection",
        template="plotly_dark", paper_bgcolor="#0b1220", plot_bgcolor="#0b1220",
        margin=dict(l=0, r=0, t=48, b=0),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(11,18,32,0.75)"),
        scene=dict(aspectmode="data", xaxis_title="X", yaxis_title="Y", zaxis_title="Z"),
        uirevision="keep-camera",
    )
    return figure


@mcp.tool()
def create_html(
    output_path: Path,
    tiff_path: Path,
    mask: np.ndarray,
    registration: dict[str, Any],
    struts: list[dict[str, Any]],
    nodes: list[dict[str, Any]],
) -> None:
    figure = create_3d_figure(mask, registration, struts, nodes)
    plot = pio.to_html(
        figure, include_plotlyjs=True, full_html=False, div_id="lattice-3d",
        config={"displaylogo": False, "scrollZoom": True, "responsive": True},
    )
    slices = build_slice_payload(tiff_path, mask)
    positions = {int(j["id"]): j["position"] for j in registration["junctions"]}
    slice_struts = [{
        "id": row["id"], "tier": row["tier"], "a": positions[row["junction0"]],
        "b": positions[row["junction1"]], "categories": row["categories"],
    } for row in struts]
    slice_nodes = [{
        "id": row["id"], "tier": row["tier"], "p": row["position_xyz"],
        "reasons": row["reasons"],
    } for row in nodes]
    findings = [
        {"kind": "strut", "id": row["id"], "tier": row["tier"], "z": row["midpoint_xyz"][2], "detail": ", ".join(row["categories"])}
        for row in struts if row["tier"] != "normal"
    ] + [
        {"kind": "node", "id": row["id"], "tier": row["tier"], "z": row["position_xyz"][2], "detail": ", ".join(row["reasons"])}
        for row in nodes if row["tier"] != "normal"
    ]
    payload = json.dumps({"slices": slices, "struts": slice_struts, "nodes": slice_nodes, "findings": findings}, separators=(",", ":"))
    css = """
body{margin:0;background:#0b1220;color:#e5edf6;font:14px system-ui,sans-serif}header{padding:12px 18px;border-bottom:1px solid #263449}main{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(360px,1fr);height:calc(100vh - 61px)}#lattice-3d{min-height:520px}.panel{padding:12px;border-left:1px solid #263449;overflow:auto}.controls{display:grid;grid-template-columns:1fr auto;gap:8px;align-items:center}.canvas-wrap{position:relative;margin-top:10px;background:#000}.canvas-wrap canvas{position:absolute;inset:0;width:100%;height:100%}.canvas-wrap img{display:block;width:100%;image-rendering:auto}select,input[type=range]{width:100%}label{white-space:nowrap}.muted{color:#9fb0c4}.key{display:flex;gap:14px;margin:8px 0}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}@media(max-width:900px){main{display:block;height:auto}.panel{border-left:0}.canvas-wrap{min-height:400px}}
"""
    script = """
const DATA=__PAYLOAD__;const img=document.getElementById('slice-image'),maskImg=document.getElementById('mask-image');
const canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),slider=document.getElementById('z-slider'),zLabel=document.getElementById('z-label'),finding=document.getElementById('finding');
function nearestFrame(z){return Math.max(0,Math.min(DATA.slices.frames.length-1,Math.round(z/DATA.slices.z_step)));}
function projectAtZ(a,b,z){const dz=b[2]-a[2];if(Math.abs(dz)<1e-8)return Math.abs(a[2]-z)<=DATA.slices.z_step/2?[a,b]:null;const t=(z-a[2])/dz;if(t<0||t>1)return null;const p=[a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])];const vx=b[0]-a[0],vy=b[1]-a[1],n=Math.hypot(vx,vy)||1,s=7;return [[p[0]-s*vx/n,p[1]-s*vy/n,z],[p[0]+s*vx/n,p[1]+s*vy/n,z]];}
function redraw(){const idx=nearestFrame(+slider.value),frame=DATA.slices.frames[idx],z=frame.z;img.src=frame.raw;maskImg.src=frame.mask;maskImg.style.display=document.getElementById('show-mask').checked?'block':'none';zLabel.textContent=`Z ${z} / ${DATA.slices.shape_zyx[0]-1}`;const w=img.naturalWidth||Math.ceil(DATA.slices.shape_zyx[2]/DATA.slices.xy_step),h=img.naturalHeight||Math.ceil(DATA.slices.shape_zyx[1]/DATA.slices.xy_step);canvas.width=w;canvas.height=h;ctx.clearRect(0,0,w,h);if(!document.getElementById('show-json').checked)return;for(const s of DATA.struts){const q=projectAtZ(s.a,s.b,z);if(!q)continue;ctx.strokeStyle=s.tier==='high'?'#ef4444':s.tier==='candidate'?'#f59e0b':'rgba(56,189,248,.38)';ctx.lineWidth=s.tier==='normal'?0.7:2.2;ctx.beginPath();ctx.moveTo(q[0][0]/DATA.slices.xy_step,q[0][1]/DATA.slices.xy_step);ctx.lineTo(q[1][0]/DATA.slices.xy_step,q[1][1]/DATA.slices.xy_step);ctx.stroke();}for(const n of DATA.nodes){if(Math.abs(n.p[2]-z)>DATA.slices.z_step/2)continue;ctx.fillStyle=n.tier==='high'?'#fb7185':n.tier==='candidate'?'#fde047':'#a7f3d0';ctx.beginPath();ctx.arc(n.p[0]/DATA.slices.xy_step,n.p[1]/DATA.slices.xy_step,n.tier==='normal'?1.2:3,0,Math.PI*2);ctx.fill();}}
img.onload=redraw;slider.max=DATA.slices.shape_zyx[0]-1;slider.step=DATA.slices.z_step;slider.addEventListener('input',redraw);document.getElementById('show-mask').addEventListener('change',redraw);document.getElementById('show-json').addEventListener('change',redraw);
for(const f of DATA.findings){const o=document.createElement('option');o.value=f.z;o.textContent=`${f.tier.toUpperCase()} ${f.kind} ${f.id} — ${f.detail}`;finding.appendChild(o);}finding.addEventListener('change',()=>{slider.value=finding.value;redraw();});
document.getElementById('lattice-3d').on('plotly_click',event=>{const d=event.points[0].customdata;if(d&&d.length>=4){slider.value=d[3];redraw();}});redraw();
""".replace("__PAYLOAD__", payload)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Lattice defect detection</title><style>{css}</style></head><body><header><strong>Registered lattice defect detection</strong><div class="muted">Full-resolution analysis; browser views are downsampled.</div></header><main>{plot}<section class="panel"><h2>Linked CT slice inspector</h2><div class="controls"><input id="z-slider" type="range" value="0"><strong id="z-label"></strong><select id="finding"><option value="0">Jump to a finding…</option></select><span></span></div><div class="key"><label><input id="show-mask" type="checkbox" checked> Segmentation</label><label><input id="show-json" type="checkbox" checked> Registered JSON</label></div><div class="canvas-wrap"><img id="slice-image" alt="CT slice"><img id="mask-image" style="position:absolute;inset:0" alt="Segmentation"><canvas id="overlay"></canvas></div><p class="muted">Red: high confidence · amber: candidate · cyan: registered normal. Click a flagged feature in 3D or select a finding to navigate.</p></section></main><script>{script}</script></body></html>"""
    output_path.write_text(html, encoding="utf-8")


@mcp.tool()
def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = args.output_dir / "segmentation.npy"
    segmentation_metrics_path = args.output_dir / "segmentation_metrics.json"
    defect_metrics_path = args.output_dir / "defect_metrics.json"
    report_path = args.output_dir / "defect_ids.txt"
    html_path = args.output_dir / "defect_overlay.html"

    shape, _ = inspect_tiff(args.tiff)
    registration = load_registration(args.registration, shape)
    if args.html_only:
        mask = validate_mask(mask_path, shape)
        results = json.loads(defect_metrics_path.read_text(encoding="utf-8"))
        segmentation = results["segmentation"]
        struts = results["struts"]
        nodes = results["nodes"]
    else:
        if args.reuse_segmentation and mask_path.exists() and segmentation_metrics_path.exists():
            mask = validate_mask(mask_path, shape)
            segmentation = json.loads(segmentation_metrics_path.read_text(encoding="utf-8"))
        else:
            segmentation = segment_tiff(args.tiff, mask_path, segmentation_metrics_path, args.threshold)
            mask = validate_mask(mask_path, shape)
        struts = sample_struts(mask, registration)
        strut_baselines = classify_struts(struts)
        nodes, node_baselines = sample_and_classify_nodes(mask, registration, struts)
        results = {
            "analysis_version": ANALYSIS_VERSION,
            "input_tiff": str(args.tiff.resolve()),
            "registration_json": str(args.registration.resolve()),
            "segmentation": segmentation,
            "configuration": {
                "longitudinal_samples": LONGITUDINAL_SAMPLES,
                "end_trim_fraction": END_TRIM_FRACTION,
                "strut_radius_voxels": STRUT_RADIUS,
                "cross_section_step_voxels": CROSS_SECTION_STEP,
                "node_radius_voxels": NODE_RADIUS,
                "node_sample_step_voxels": NODE_SAMPLE_STEP,
                "high_confidence_robust_z": HIGH_Z,
                "candidate_robust_z": CANDIDATE_Z,
                "high_support_fraction": 0.20,
                "candidate_support_fraction": 0.50,
                "high_gap_fraction": 0.25,
                "candidate_gap_fraction": 0.15,
            },
            "summary": {
                "strut_count": len(struts),
                "high_struts": sum(row["tier"] == "high" for row in struts),
                "candidate_struts": sum(row["tier"] == "candidate" for row in struts),
                "node_count": len(nodes),
                "high_nodes": sum(row["tier"] == "high" for row in nodes),
                "candidate_nodes": sum(row["tier"] == "candidate" for row in nodes),
            },
            "strut_baselines": strut_baselines,
            "node_baselines": node_baselines,
            "struts": struts,
            "nodes": nodes,
        }
        json_dump(defect_metrics_path, results)
        write_text_report(report_path, segmentation, struts, nodes)

    if not args.skip_html:
        create_html(html_path, args.tiff, mask, registration, struts, nodes)
    print(json.dumps(results["summary"], indent=2))
    for path in (mask_path, segmentation_metrics_path, defect_metrics_path, report_path, html_path):
        if path.exists():
            print(f"Created: {path}")


if __name__ == "__main__":
    main()
