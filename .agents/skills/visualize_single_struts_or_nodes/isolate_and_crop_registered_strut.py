#!/usr/bin/env python3
"""Isolate and crop one registered lattice strut with flat endpoint cuts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import napari
import numpy as np
import tifffile
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import ball

DEFAULT_SOURCE = Path(
    "data/missing_struts/tif_stacks/"
    "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif"
)
DEFAULT_REGISTRATION = Path(
    "data/missing_struts/registered_jsons/"
    "210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.json"
)
DEFAULT_OUTPUT_DIR = Path("data/missing_struts/isolated_struts/")

def load_registered_strut(
    registration_path: Path, strut_id: int
) -> tuple[dict, np.ndarray, np.ndarray]:
    with registration_path.open() as file:
        lattice = json.load(file)

    positions = {
        junction["id"]: np.asarray(junction["position"], dtype=np.float64)
        for junction in lattice["junctions"]
    }
    try:
        strut = next(item for item in lattice["struts"] if item["id"] == strut_id)
    except StopIteration as error:
        raise ValueError(f"Registered strut ID {strut_id} was not found") from error

    start_xyz = positions[strut["junction0"]]
    end_xyz = positions[strut["junction1"]]
    return strut, start_xyz, end_xyz

def crop_bounds_xyz(
    start_xyz: np.ndarray,
    end_xyz: np.ndarray,
    margin: int,
    volume_shape_zyx: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    shape_xyz = np.asarray(volume_shape_zyx[::-1], dtype=np.int64)
    low = np.floor(np.minimum(start_xyz, end_xyz) - margin).astype(np.int64)
    high = np.ceil(np.maximum(start_xyz, end_xyz) + margin + 1).astype(np.int64)
    return np.maximum(low, 0), np.minimum(high, shape_xyz)

# def capsule_distance(
#     shape_zyx: tuple[int, int, int],
#     origin_xyz: np.ndarray,
#     start_xyz: np.ndarray,
#     end_xyz: np.ndarray,
# ) -> np.ndarray:
#     z, y, x = np.indices(shape_zyx, dtype=np.float32)
#     points = np.stack(
#         (x + origin_xyz[0], y + origin_xyz[1], z + origin_xyz[2]), axis=-1
#     )
#     direction = end_xyz - start_xyz
#     fraction = np.clip(
#         np.sum((points - start_xyz) * direction, axis=-1)
#         / np.dot(direction, direction),
#         0.0,
#         1.0,
#     )
#     nearest = start_xyz + fraction[..., np.newaxis] * direction
#     return np.linalg.norm(points - nearest, axis=-1)

def cylinder_distance(
    shape_zyx: tuple[int, int, int],
    origin_xyz: np.ndarray,
    start_xyz: np.ndarray,
    end_xyz: np.ndarray,
) -> np.ndarray:
    """Return radial distance inside a finite cylinder with flat end cuts."""
    z, y, x = np.indices(shape_zyx, dtype=np.float32)
    points = np.stack(
        (x + origin_xyz[0], y + origin_xyz[1], z + origin_xyz[2]), axis=-1
    )
    direction = end_xyz - start_xyz
    length_squared = float(np.dot(direction, direction))
    if length_squared == 0.0:
        raise ValueError("The strut endpoints must be different")

    fraction = (
        np.sum((points - start_xyz) * direction, axis=-1) / length_squared
    )
    projected = start_xyz + fraction[..., np.newaxis] * direction
    radial_distance = np.linalg.norm(points - projected, axis=-1)
    inside_length = (fraction >= 0.0) & (fraction <= 1.0)
    return np.where(inside_length, radial_distance, np.inf)

def isolate_strut(
    source_path: Path,
    registration_path: Path,
    output_dir: Path,
    strut_id: int,
    radius: float,
    margin: int,
    node_exclusion: float = 12.0,
) -> tuple[Path, Path, dict]:
    strut, start_xyz, end_xyz = load_registered_strut(registration_path, strut_id)

    with tifffile.TiffFile(source_path) as source:
        volume_shape = tuple(int(value) for value in source.series[0].shape)
        if len(volume_shape) != 3:
            raise ValueError(f"Expected a 3-D TIFF, received shape {volume_shape}")
        low_xyz, high_xyz = crop_bounds_xyz(
            start_xyz, end_xyz, margin, volume_shape
        )
        crop = np.stack(
            [
                source.pages[z].asarray()[
                    low_xyz[1] : high_xyz[1], low_xyz[0] : high_xyz[0]
                ]
                for z in range(low_xyz[2], high_xyz[2])
            ]
        )

    direction = end_xyz - start_xyz
    length = float(np.linalg.norm(direction))
    if length <= 2.0 * node_exclusion:
        raise ValueError("Strut is too short for the selected node exclusion")
    unit_direction = direction / length
    trimmed_start_xyz = start_xyz + node_exclusion * unit_direction
    trimmed_end_xyz = end_xyz - node_exclusion * unit_direction

    # distance = capsule_distance(crop.shape, low_xyz, start_xyz, end_xyz)
    distance = cylinder_distance(
        crop.shape, low_xyz, trimmed_start_xyz, trimmed_end_xyz
    )
    # capsule = distance <= radius
    cylinder = distance <= radius
    # threshold = int(threshold_otsu(crop[capsule]))
    threshold = int(threshold_otsu(crop[cylinder]))
    # candidate = (crop >= threshold) & capsule
    candidate = (crop >= threshold) & cylinder
    closed = ndimage.binary_closing(candidate, structure=ball(1))

    labels, label_count = ndimage.label(closed)
    core_labels = labels[(distance <= min(4.0, radius / 2.0)) & closed]
    core_labels = np.unique(core_labels[core_labels != 0])
    if core_labels.size == 0:
        raise RuntimeError("No thresholded component intersects the strut centerline")

    sizes = ndimage.sum(closed, labels, index=core_labels)
    selected_label = int(core_labels[int(np.argmax(sizes))])
    mask = (labels == selected_label).astype(np.uint8)
    isolated = np.where(mask, crop, 0).astype(crop.dtype, copy=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    intensity_path = output_dir / f"strut_{strut_id}_intensity.tif"
    mask_path = output_dir / f"strut_{strut_id}_mask.tif"
    metadata = {
        "axes": "ZYX",
        "source": source_path.name,
        "strut_id": strut_id,
        "junction0": strut["junction0"],
        "junction1": strut["junction1"],
        "crop_origin_xyz": low_xyz.tolist(),
        "crop_stop_xyz_exclusive": high_xyz.tolist(),
        "start_xyz": start_xyz.tolist(),
        "end_xyz": end_xyz.tolist(),
        # "capsule_radius_voxels": radius,
        "cylinder_radius_voxels": radius,
        "node_exclusion_voxels": node_exclusion,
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

    if isolated.ndim != 3 or mask.shape != isolated.shape:
        raise RuntimeError("Output arrays are not matching 3-D volumes")
    if isolated.dtype != np.uint16 or mask.dtype != np.uint8:
        raise RuntimeError("Output data types do not match uint16/uint8 contract")
    if not np.array_equal(np.unique(mask), np.array([0, 1], dtype=np.uint8)):
        raise RuntimeError("Mask is not binary")
    if np.any(isolated[mask == 0] != 0):
        raise RuntimeError("Intensity data exists outside the binary mask")

    summary = {
        **metadata,
        "shape_zyx": list(isolated.shape),
        "foreground_voxels": int(mask.sum()),
        "candidate_components": int(label_count),
        "selected_component": selected_label,
    }
    return intensity_path, mask_path, summary

def visualize(intensity_path: Path, mask_path: Path) -> None:
    intensity = tifffile.imread(intensity_path)
    mask = tifffile.imread(mask_path)
    nonzero = intensity[mask != 0]
    contrast_limits = tuple(
        float(value) for value in np.percentile(nonzero, (1.0, 99.5))
    )

    viewer = napari.Viewer(
        ndisplay=3,
        title=f"Isolated {intensity_path.stem}",
        axis_labels=("Z", "Y", "X"),
    )
    viewer.add_image(
        intensity,
        name="Isolated strut intensity",
        colormap="gray",
        rendering="translucent",
        contrast_limits=contrast_limits,
        opacity=0.8,
        blending="translucent",
    )
    viewer.add_labels(
        mask,
        name="Isolated strut mask",
        opacity=0.35,
    )
    viewer.reset_view()
    napari.run()

def isolate_registered_strut() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--registration", type=Path, default=DEFAULT_REGISTRATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--strut-id", type=int, default=7373)
    parser.add_argument("--radius", type=float, default=12.0)
    parser.add_argument("--margin", type=int, default=14)
    parser.add_argument("--node-exclusion", type=float, default=12.0)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    intensity_path, mask_path, summary = isolate_strut(
        args.source,
        args.registration,
        args.output_dir,
        args.strut_id,
        args.radius,
        args.margin,
        args.node_exclusion,
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved intensity: {intensity_path}")
    print(f"Saved mask: {mask_path}")
    if args.visualize:
        visualize(intensity_path, mask_path)


if __name__ == "__main__":
    isolate_registered_strut()
