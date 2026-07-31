#!/usr/bin/env python3
"""Visualize defect_metrics.json as classified 3D geometry in Napari."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import napari
import numpy as np

from mcp.server.fastmcp import FastMCP
mcp = FastMCP("CT Visualization Tools")

HERE = Path(__file__).resolve().parent
DEFAULT_METRICS = HERE / "defect_metrics.json"
TIER_STYLES = {
    "normal": {"color": "#38bdf8", "width": 0.7, "opacity": 0.18, "visible": False},
    "candidate": {"color": "#f59e0b", "width": 2.2, "opacity": 0.90, "visible": True},
    "high": {"color": "#ef4444", "width": 3.0, "opacity": 1.00, "visible": True},
}
NODE_COLORS = {"normal": "#a7f3d0", "candidate": "#fde047", "high": "#fb7185"}


@mcp.tool()
def load_metrics(path: Path) -> dict:
    metrics = json.loads(path.read_text(encoding="utf-8"))
    for key in ("struts", "nodes", "segmentation", "summary"):
        if key not in metrics:
            raise ValueError(f"Missing required metrics key: {key}")
    return metrics


@mcp.tool()
def node_positions(metrics: dict) -> dict[int, np.ndarray]:
    return {
        int(node["id"]): np.asarray(node["position_xyz"], dtype=np.float32)
        for node in metrics["nodes"]
    }


@mcp.tool()
def strut_vectors_and_features(
    rows: list[dict], positions: dict[int, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    vectors = np.empty((len(rows), 2, 3), dtype=np.float32)
    for index, row in enumerate(rows):
        start = positions[int(row["junction0"])][::-1]
        end = positions[int(row["junction1"])][::-1]
        vectors[index, 0] = start
        vectors[index, 1] = end - start
    features = {
        "strut_id": np.asarray([row["id"] for row in rows], dtype=np.int32),
        "categories": np.asarray([", ".join(row["categories"]) or "normal" for row in rows]),
        "junction0": np.asarray([row["junction0"] for row in rows], dtype=np.int32),
        "junction1": np.asarray([row["junction1"] for row in rows], dtype=np.int32),
        "support_fraction": np.asarray([row["support_fraction"] for row in rows]),
        "longest_gap": np.asarray([row["longest_unsupported_fraction"] for row in rows]),
        "area_robust_z": np.asarray([row["area_robust_z"] for row in rows]),
        "offset_robust_z": np.asarray([row["offset_robust_z"] for row in rows]),
    }
    return vectors, features


@mcp.tool()
def node_points_and_features(rows: list[dict]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    points = np.asarray([node["position_xyz"][::-1] for node in rows], dtype=np.float32)
    features = {
        "node_id": np.asarray([node["id"] for node in rows], dtype=np.int32),
        "reasons": np.asarray([", ".join(node["reasons"]) or "normal" for node in rows]),
        "degree": np.asarray([node["degree"] for node in rows], dtype=np.int16),
        "local_occupancy": np.asarray([node["local_occupancy"] for node in rows]),
        "occupancy_robust_z": np.asarray([node["occupancy_robust_z"] for node in rows]),
    }
    return points, features


@mcp.tool()
def build_viewer(metrics_path: Path) -> napari.Viewer:
    metrics = load_metrics(metrics_path)
    positions = node_positions(metrics)
    mask_path = Path(metrics["segmentation"]["segmentation"])
    mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
    if mask.ndim != 3 or mask.dtype != np.uint8:
        raise ValueError(f"Unexpected segmentation: {mask.shape}, {mask.dtype}")

    summary = metrics["summary"]
    viewer = napari.Viewer(
        ndisplay=3,
        title=(
            "Defect metrics — "
            f"{summary['high_struts']:,} high / {summary['candidate_struts']:,} candidate struts"
        ),
        axis_labels=("Z", "Y", "X"),
    )
    # Downsample only the context layer to keep the interactive 3D view responsive.
    viewer.add_labels(
        mask[::2, ::2, ::2],
        name="Segmented CT context (2× downsampled)",
        scale=(2.0, 2.0, 2.0),
        opacity=0.12,
        blending="translucent",
    )

    for tier in ("normal", "candidate", "high"):
        style = TIER_STYLES[tier]
        strut_rows = [row for row in metrics["struts"] if row["tier"] == tier]
        vectors, strut_features = strut_vectors_and_features(strut_rows, positions)
        layer = viewer.add_vectors(
            vectors,
            name=f"{tier.title()} struts ({len(strut_rows):,})",
            features=strut_features,
            edge_color=style["color"],
            edge_width=style["width"],
            vector_style="line",
            opacity=style["opacity"],
            blending="translucent",
            visible=style["visible"],
        )
        layer.text = {
            "string": "{strut_id}: {categories}",
            "size": 8,
            "color": style["color"],
            "visible": False,
        }

        node_rows = [row for row in metrics["nodes"] if row["tier"] == tier]
        points, point_features = node_points_and_features(node_rows)
        point_layer = viewer.add_points(
            points,
            name=f"{tier.title()} nodes ({len(node_rows):,})",
            features=point_features,
            size=2.0 if tier == "normal" else 5.0,
            face_color=NODE_COLORS[tier],
            border_width=0,
            opacity=style["opacity"],
            blending="translucent",
            visible=style["visible"],
        )
        point_layer.text = {
            "string": "{node_id}: {reasons}",
            "size": 8,
            "color": NODE_COLORS[tier],
            "visible": False,
        }

    viewer.reset_view()
    return viewer


@mcp.tool()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="?", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()
    build_viewer(args.metrics)
    napari.run()


if __name__ == "__main__":
    main()
