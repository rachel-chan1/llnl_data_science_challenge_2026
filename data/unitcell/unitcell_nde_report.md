# Non-Destructive Evaluation Report: Unit Cell

## Scope and inputs

This report evaluates the compatible unit-cell NumPy datasets found under `data/`. The analyzed files are:

- Original CT volume: `unitcell.npy`
- Segmentation mask: `unitcell_mask_threshold_0_005.npy`
- Skeleton: `unitcell_skeleton_threshold_0_005.npy`

All three arrays have shape `256 × 256 × 256`. The mask exactly matches a threshold of `CT intensity >= 0.005`, and it is identical to `unitcell_segmented_threshold_0_005.npy`.

## Summary metrics

| Source | Metric | Result |
|---|---:|---:|
| Volume | Data type | `float32` |
| Volume | Intensity range | `-0.003129` to `0.015258` |
| Volume | Mean intensity, full volume | `0.000539` |
| Volume + mask | Mean intensity, material ROI | `0.011661` |
| Volume + mask | Mean intensity, background | `0.000039` |
| Mask | Material voxels | `721,774` |
| Mask | Material volume fraction | `4.302%` |
| Mask | 26-connected components | `1` |
| Skeleton | Skeleton voxels (length proxy) | `3,173` |
| Skeleton | Skeleton-to-mask voxel ratio | `0.440%` |
| Skeleton | Endpoints | `47` |
| Skeleton | Branch voxels | `168` |
| Skeleton | 26-connected components | `1` |

Endpoints and branch voxels were classified from each skeleton voxel's 26-neighborhood: endpoints have one neighboring skeleton voxel, while branch voxels have more than two. These are voxel-based complexity measures rather than graph-collapsed node counts or physical lengths because voxel spacing was not supplied.

## Visual gallery

### View A — elevation 30°, azimuth 45°

![Unit-cell segmentation and skeleton, view A](unitcell_nde_view_a.png)

### View B — elevation 60°, azimuth 45°

![Unit-cell segmentation and skeleton, view B](unitcell_nde_view_b.png)

The translucent surface is the binary segmentation; the red overlay is the extracted skeleton. Rendering used a downsampling factor of 2 and an isosurface level of 0.5.

## Analysis

The segmentation is internally consistent with the source volume: there are zero mismatched voxels between the stored mask and a fresh `>= 0.005` threshold, and zero mismatches between the boolean mask and stored `uint8` segmentation. The material ROI mean intensity (`0.011661`) is substantially higher than the background mean (`0.000039`), indicating strong intensity separation at the selected threshold.

The mask forms one 26-connected component. Its skeleton also forms one 26-connected component, and all `3,173` skeleton voxels lie inside the mask. Together, these checks show that the skeleton preserves global connectivity and is spatially aligned with the segmented material. The `47` endpoint voxels and `168` branch voxels indicate a connected, branching lattice centerline. Determining whether individual struts are missing, thin, bent, or broken would require comparison against the design geometry and calibrated voxel spacing; those conclusions are not inferred from this triplet alone.

## Data coverage note

Other folders under `data/` contain TIFF, JSON, STL, or reference-image inputs, but no complete raw-volume/mask/skeleton `.npy` triplet. They were therefore excluded from this report rather than mixed with incompatible modalities.
