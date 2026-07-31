#!/usr/bin/env python3
"""Isolate, validate, and optionally visualize a registered lattice strut."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import tifffile

from mcp.server.fastmcp import FastMCP
mcp = FastMCP("CT Visualization Tools")


DEFAULT_STRUT_ID = 17
CAPSULE_RADIUS = 12.0
CROP_MARGIN = 14
NODE_EXCLUSION = 10.0

# Increase NODE_EXCLUSION if node material remains. Increase CYLINDER_RADIUS if the sides of the strut are being clipped.

@mcp.tool()
def load_module(module_name: str, path: Path):
    """Load a Python module directly from a repository file."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@mcp.tool()
def validate_outputs(
    intensity_path: Path,
    mask_path: Path,
    npy_path: Path,
    expected_shape_zyx: tuple[int, int, int],
) -> None:
    """Verify the output shape, data types, mask, and NumPy conversion."""
    intensity = tifffile.imread(intensity_path)
    mask = tifffile.imread(mask_path)
    npy_intensity = np.load(npy_path)

    if intensity.shape != mask.shape or intensity.shape != npy_intensity.shape:
        raise RuntimeError("Intensity, mask, and NumPy shapes do not match")
    if intensity.shape != expected_shape_zyx:
        raise RuntimeError(
            f"Expected shape {expected_shape_zyx}, received {intensity.shape}"
        )
    if intensity.dtype != np.uint16 or mask.dtype != np.uint8:
        raise RuntimeError("Expected uint16 intensity and uint8 mask outputs")
    if set(np.unique(mask).tolist()) != {0, 1}:
        raise RuntimeError("Mask is not binary")
    if not np.array_equal(intensity, npy_intensity):
        raise RuntimeError("TIFF and NumPy intensity volumes differ")
    if np.any(intensity[mask == 0] != 0):
        raise RuntimeError("Nonzero intensity exists outside the strut mask")
    if not np.any(mask):
        raise RuntimeError("The strut mask is empty")

    print("Validation passed")
    print(f"Shape (ZYX): {intensity.shape}")
    print(f"Intensity range: {intensity.min()} to {intensity.max()}")
    print(f"Foreground voxels: {int(mask.sum()):,}")


@mcp.tool()
def segment_and_visualize_strut() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strut-id",
        type=int,
        default=DEFAULT_STRUT_ID,
        help=f"Registered strut ID to isolate (default: {DEFAULT_STRUT_ID}).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open the isolated intensity volume in a 3-D Napari viewer.",
    )
    args = parser.parse_args()

    # output_dir = Path(__file__).resolve().parent
    # repository_root = output_dir.parents[3]
    skill_dir = Path(__file__).resolve().parent
    repository_root = skill_dir.parents[2]
    output_dir = repository_root / (
        f"data/missing_struts/visualization/strut_{args.strut_id}_isolated"
    )
    source_path = repository_root / (
        "data/missing_struts/tif_stacks/"
        "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif"
    )
    registration_path = repository_root / (
        "data/missing_struts/registered_jsons/"
        "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.json"
    )
    # isolation_script = (
    #     repository_root / ".agents/skills/visualize_single_struts_or_nodes/isolate_registered_strut.py"
    # )
    isolation_script = repository_root / (
        ".agents/skills/visualize_single_struts_or_nodes/"
        "isolate_and_crop_registered_strut.py"
    )
    visualization_tools = (
        repository_root / ".agents/skills/visualize_3d/tiff_in_napari_tools.py"
    )

    isolation = load_module("registered_strut_isolation", isolation_script)
    visualization = load_module("ct_visualization_tools", visualization_tools)

    intensity_path, mask_path, summary = isolation.isolate_strut(
        source_path=source_path,
        registration_path=registration_path,
        output_dir=output_dir,
        strut_id=args.strut_id,
        radius=CAPSULE_RADIUS,
        margin=CROP_MARGIN,
    )
    npy_path = output_dir / f"strut_{args.strut_id}_intensity.npy"
    visualization.tiff_to_npy(str(intensity_path), str(npy_path))
    validate_outputs(
        intensity_path,
        mask_path,
        npy_path,
        tuple(summary["shape_zyx"]),
    )

    print(f"Segmentation threshold: {summary['threshold']:,}")
    print(f"Intensity TIFF: {intensity_path}")
    print(f"Binary mask: {mask_path}")
    print(f"NumPy intensity: {npy_path}")

    if args.visualize:
        visualization.visualize_npy_in_napari(str(npy_path))


if __name__ == "__main__":
    segment_and_visualize_strut()
