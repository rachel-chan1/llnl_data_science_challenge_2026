#!/usr/bin/env python3
"""Isolate selected registered struts and display them together in Napari."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import tifffile

from mcp.server.fastmcp import FastMCP
mcp = FastMCP("CT Visualization Tools")

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
SOURCE = REPOSITORY_ROOT / "data/missing_struts/tif_stacks" / (
    "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif"
)
REGISTRATION = REPOSITORY_ROOT / "data/missing_struts/registered_jsons" / (
    "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.json"
)
ISOLATION_MODULE = REPOSITORY_ROOT / "data/missing_struts/isolate_registered_strut.py"
DEFAULT_IDS = (85, 88, 95, 96, 97, 98, 99)
RADIUS = 12.0
MARGIN = 14
COLORS = ("#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6", "#a855f7")


@mcp.tool()
def load_isolation_module():
    spec = importlib.util.spec_from_file_location("registered_strut_isolation", ISOLATION_MODULE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {ISOLATION_MODULE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@mcp.tool()
def validate_outputs(intensity_path: Path, mask_path: Path, npy_path: Path) -> tuple[int, ...]:
    intensity = tifffile.imread(intensity_path)
    mask = tifffile.imread(mask_path)
    npy_intensity = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    if intensity.ndim != 3 or intensity.shape != mask.shape or intensity.shape != npy_intensity.shape:
        raise RuntimeError(f"Shape mismatch for {intensity_path.parent}")
    if intensity.dtype != np.uint16 or mask.dtype != np.uint8:
        raise RuntimeError(f"Unexpected dtype for {intensity_path.parent}")
    if not set(np.unique(mask).tolist()).issubset({0, 1}) or not np.any(mask):
        raise RuntimeError(f"Mask is empty or nonbinary for {intensity_path.parent}")
    if not np.array_equal(intensity, npy_intensity):
        raise RuntimeError(f"TIFF/NPY mismatch for {intensity_path.parent}")
    if np.any(intensity[mask == 0] != 0):
        raise RuntimeError(f"Intensity outside mask for {intensity_path.parent}")
    return intensity.shape


@mcp.tool()
def isolate(ids: list[int], reuse: bool) -> list[dict]:
    isolation = load_isolation_module()
    summaries = []
    for strut_id in ids:
        output_dir = HERE / f"isolated_structure_{strut_id}"
        intensity_path = output_dir / f"strut_{strut_id}_intensity.tif"
        mask_path = output_dir / f"strut_{strut_id}_mask.tif"
        npy_path = output_dir / f"strut_{strut_id}_intensity.npy"
        metadata_path = output_dir / f"strut_{strut_id}_metadata.json"
        if reuse and all(path.exists() for path in (intensity_path, mask_path, npy_path, metadata_path)):
            summary = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            intensity_path, mask_path, summary = isolation.isolate_strut(
                source_path=SOURCE,
                registration_path=REGISTRATION,
                output_dir=output_dir,
                strut_id=strut_id,
                radius=RADIUS,
                margin=MARGIN,
            )
            np.save(npy_path, tifffile.imread(intensity_path), allow_pickle=False)
            metadata_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        shape = validate_outputs(intensity_path, mask_path, npy_path)
        summary["intensity_tif"] = str(intensity_path.resolve())
        summary["intensity_npy"] = str(npy_path.resolve())
        summary["mask_tif"] = str(mask_path.resolve())
        summary["validated_shape_zyx"] = list(shape)
        summaries.append(summary)
        print(
            f"Strut {strut_id}: shape={shape}, threshold={summary['threshold']}, "
            f"foreground={summary['foreground_voxels']:,}"
        )
    manifest = {
        "source_tiff": str(SOURCE.resolve()),
        "registration_json": str(REGISTRATION.resolve()),
        "strut_ids": ids,
        "capsule_radius_voxels": RADIUS,
        "crop_margin_voxels": MARGIN,
        "struts": summaries,
    }
    (HERE / "selected_struts_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return summaries


@mcp.tool()
def visualize(summaries: list[dict]) -> None:
    import napari

    displayed_ids = ", ".join(str(item["strut_id"]) for item in summaries)
    viewer = napari.Viewer(
        ndisplay=3,
        title=f"Isolated registered struts {displayed_ids}",
        axis_labels=("Z", "Y", "X"),
    )
    for index, summary in enumerate(summaries):
        strut_id = int(summary["strut_id"])
        intensity = np.load(summary["intensity_npy"], mmap_mode="r", allow_pickle=False)
        # The traceable masks are zlib-compressed TIFFs and therefore cannot
        # be memory-mapped. Crops are small enough to load directly.
        mask = tifffile.imread(summary["mask_tif"])
        translate_zyx = tuple(float(v) for v in summary["crop_origin_xyz"][::-1])
        nonzero = np.asarray(intensity[mask != 0])
        limits = tuple(float(v) for v in np.percentile(nonzero, (1.0, 99.5)))
        viewer.add_image(
            intensity,
            name=f"Strut {strut_id} intensity",
            colormap="gray",
            rendering="translucent",
            contrast_limits=limits,
            opacity=0.75,
            blending="translucent",
            translate=translate_zyx,
        )
        viewer.add_labels(
            mask,
            name=f"Strut {strut_id} mask",
            opacity=0.30,
            blending="translucent",
            translate=translate_zyx,
            visible=False,
        )
        start_zyx = np.asarray(summary["start_xyz"], dtype=float)[::-1]
        end_zyx = np.asarray(summary["end_xyz"], dtype=float)[::-1]
        viewer.add_shapes(
            [np.stack((start_zyx, end_zyx))],
            shape_type="line",
            name=f"Strut {strut_id} registered centerline",
            edge_color=COLORS[index % len(COLORS)],
            edge_width=2.5,
        )
    viewer.reset_view()
    napari.run()


@mcp.tool()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strut-ids", nargs="+", type=int, default=list(DEFAULT_IDS))
    parser.add_argument("--reuse", action="store_true", help="Reuse validated existing crops")
    parser.add_argument("--isolate-only", action="store_true", help="Do not launch Napari")
    args = parser.parse_args()
    summaries = isolate(args.strut_ids, args.reuse)
    if not args.isolate_only:
        visualize(summaries)


if __name__ == "__main__":
    main()
