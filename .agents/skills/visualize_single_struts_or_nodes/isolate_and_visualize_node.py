#!/usr/bin/env python3
"""Isolate a registered junction and all struts directly connected to it."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import ball

from mcp.server.fastmcp import FastMCP
mcp = FastMCP("CT Visualization Tools")


DEFAULT_NODE_ID = 7826
CAPSULE_RADIUS = 12.0
CROP_MARGIN = 14

@mcp.tool()
def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@mcp.tool()
def isolate_node(
    source_path: Path,
    registration_path: Path,
    output_dir: Path,
    node_id: int,
    radius: float,
    margin: int,
) -> tuple[Path, Path, dict]:
    with registration_path.open() as file:
        lattice = json.load(file)

    positions = {
        junction["id"]: np.asarray(junction["position"], dtype=np.float64)
        for junction in lattice["junctions"]
    }
    if node_id not in positions:
        raise ValueError(f"Registered junction ID {node_id} was not found")

    connected = [
        strut
        for strut in lattice["struts"]
        if node_id in (strut["junction0"], strut["junction1"])
    ]
    if not connected:
        raise RuntimeError(f"Junction {node_id} has no connected struts")

    node_xyz = positions[node_id]
    other_ids = [
        strut["junction1"] if strut["junction0"] == node_id else strut["junction0"]
        for strut in connected
    ]
    all_positions = np.stack([node_xyz, *(positions[item] for item in other_ids)])

    with tifffile.TiffFile(source_path) as source:
        volume_shape_zyx = np.asarray(source.series[0].shape, dtype=np.int64)
        shape_xyz = volume_shape_zyx[::-1]
        low_xyz = np.maximum(
            np.floor(all_positions.min(axis=0) - margin).astype(np.int64), 0
        )
        high_xyz = np.minimum(
            np.ceil(all_positions.max(axis=0) + margin + 1).astype(np.int64),
            shape_xyz,
        )
        crop = np.stack(
            [
                source.pages[z].asarray()[
                    low_xyz[1] : high_xyz[1], low_xyz[0] : high_xyz[0]
                ]
                for z in range(low_xyz[2], high_xyz[2])
            ]
        )

    isolation_script = source_path.parent.parent / "isolate_registered_strut.py"
    isolation = load_module("registered_strut_geometry", isolation_script)
    distances = [
        isolation.capsule_distance(
            crop.shape, low_xyz, node_xyz, positions[other_id]
        )
        for other_id in other_ids
    ]
    minimum_distance = np.minimum.reduce(distances)
    capsule_union = minimum_distance <= radius
    threshold = int(threshold_otsu(crop[capsule_union]))
    candidate = (crop >= threshold) & capsule_union
    closed = ndimage.binary_closing(candidate, structure=ball(1))

    labels, label_count = ndimage.label(closed)
    core_labels = np.unique(labels[(minimum_distance <= min(4.0, radius / 2.0)) & closed])
    core_labels = core_labels[core_labels != 0]
    if core_labels.size == 0:
        raise RuntimeError("No component intersects the registered strut centerlines")

    mask = np.isin(labels, core_labels).astype(np.uint8)
    isolated = np.where(mask, crop, 0).astype(crop.dtype, copy=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    intensity_path = output_dir / f"node_{node_id}_intensity.tif"
    mask_path = output_dir / f"node_{node_id}_mask.tif"
    metadata = {
        "axes": "ZYX",
        "source": source_path.name,
        "node_id": node_id,
        "connected_strut_ids": [strut["id"] for strut in connected],
        "connected_junction_ids": other_ids,
        "crop_origin_xyz": low_xyz.tolist(),
        "crop_stop_xyz_exclusive": high_xyz.tolist(),
        "node_xyz": node_xyz.tolist(),
        "capsule_radius_voxels": radius,
        "threshold": threshold,
    }
    tifffile.imwrite(
        intensity_path,
        isolated,
        compression="zlib",
        photometric="minisblack",
        metadata=metadata,
    )
    tifffile.imwrite(
        mask_path,
        mask,
        compression="zlib",
        photometric="minisblack",
        metadata=metadata,
    )

    summary = {
        **metadata,
        "shape_zyx": list(isolated.shape),
        "foreground_voxels": int(mask.sum()),
        "candidate_components": int(label_count),
        "selected_components": core_labels.tolist(),
    }
    return intensity_path, mask_path, summary


@mcp.tool()
def validate_outputs(intensity_path: Path, mask_path: Path, npy_path: Path) -> None:
    intensity = tifffile.imread(intensity_path)
    mask = tifffile.imread(mask_path)
    npy_intensity = np.load(npy_path)
    if intensity.shape != mask.shape or intensity.shape != npy_intensity.shape:
        raise RuntimeError("Intensity, mask, and NumPy shapes do not match")
    if intensity.ndim != 3 or intensity.dtype != np.uint16 or mask.dtype != np.uint8:
        raise RuntimeError("Expected matching 3-D uint16 intensity and uint8 mask")
    if set(np.unique(mask).tolist()) != {0, 1}:
        raise RuntimeError("Mask is not binary")
    if not np.array_equal(intensity, npy_intensity):
        raise RuntimeError("TIFF and NumPy intensity volumes differ")
    if np.any(intensity[mask == 0] != 0) or not np.any(mask):
        raise RuntimeError("Intensity and mask support are inconsistent")

@mcp.tool()
def segment_and_visualize_node() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-id", type=int, default=DEFAULT_NODE_ID)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    skill_dir = Path(__file__).resolve().parent
    repository_root = skill_dir.parents[2]
    output_dir = (
        repository_root
        / "data/missing_struts/visualization"
        / f"isolated_structure_{args.node_id}"
    )
    source_path = repository_root / (
        "data/missing_struts/tif_stacks/"
        "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif"
    )
    registration_path = repository_root / (
        "data/missing_struts/registered_jsons/"
        "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.json"
    )
    visualization_tools = (
        repository_root / ".agents/skills/visualize_3d/tiff_in_napari_tools.py"
    )
    visualization = load_module("ct_visualization_tools", visualization_tools)

    intensity_path, mask_path, summary = isolate_node(
        source_path,
        registration_path,
        output_dir,
        args.node_id,
        CAPSULE_RADIUS,
        CROP_MARGIN,
    )
    npy_path = output_dir / f"node_{args.node_id}_intensity.npy"
    visualization.tiff_to_npy(str(intensity_path), str(npy_path))
    validate_outputs(intensity_path, mask_path, npy_path)

    print(json.dumps(summary, indent=2))
    print("Validation passed")
    print(f"Intensity TIFF: {intensity_path}")
    print(f"Binary mask: {mask_path}")
    print(f"NumPy intensity: {npy_path}")
    if args.visualize:
        visualization.visualize_npy_in_napari(str(npy_path))


if __name__ == "__main__":
    segment_and_visualize_node()
