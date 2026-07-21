# NDE Report: Unit-Cell CT Dataset

## Dataset

This report analyzes the complete volume–mask–skeleton triplet found under `data/unitcell`:

- Raw volume: `data/unitcell/unitcell.npy`
- Segmented mask: `data/unitcell/unitcell_segmented.npy`
- Skeleton: `data/unitcell/unitcell_skeleton.npy`

All three arrays have shape **256 × 256 × 256** and are therefore spatially compatible.

## Summary

| Data product | Type | Shape | Primary metric | Value |
|---|---:|---:|---|---:|
| Raw CT volume | `float32` | 256 × 256 × 256 | Total voxels | 16,777,216 |
| Raw CT volume | `float32` | 256 × 256 × 256 | Mean intensity | 0.0005391 |
| Raw CT volume | `float32` | 256 × 256 × 256 | Intensity range | −0.0031288 to 0.0152577 |
| Segmented mask | `uint8` | 256 × 256 × 256 | ROI volume | 721,774 voxels |
| Segmented mask | `uint8` | 256 × 256 × 256 | ROI occupancy | 4.3021% |
| Segmented mask | `uint8` | 256 × 256 × 256 | Mean intensity inside ROI | 0.0116610 |
| Segmented mask | `uint8` | 256 × 256 × 256 | Mean intensity outside ROI | 0.0000391 |
| Skeleton | `bool` | 256 × 256 × 256 | Skeleton voxels | 3,173 |
| Skeleton | `bool` | 256 × 256 × 256 | Skeleton/ROI voxel ratio | 0.4396% |
| Skeleton | `bool` | 256 × 256 × 256 | Endpoints (26-neighborhood) | 47 |
| Skeleton | `bool` | 256 × 256 × 256 | Branch voxels (degree ≥ 3) | 168 |
| Skeleton | `bool` | 256 × 256 × 256 | Mean neighbor degree | 2.0580 |

## Visual Gallery

### View A — elevation 30°, azimuth 45°

![Unit-cell segmented isosurface with skeleton, view A](images/unitcell_nde_view_a.png)

### View B — elevation 60°, azimuth 45°

![Unit-cell segmented isosurface with skeleton, view B](images/unitcell_nde_view_b.png)

The surface was extracted from the binary segmented mask at an isovalue of 0.5 after 2× downsampling. The red overlay shows skeleton coordinates scaled into the downsampled surface coordinate system.

## Analysis

The mask is strongly intensity-selective: mean raw intensity inside the ROI is approximately **298×** the background mean. This large separation supports the segmentation's correspondence with the high-density lattice structure.

Mask-to-skeleton alignment is exact at voxel level: **3,173 of 3,173 skeleton voxels (100%)** fall inside the segmented ROI. There are no isolated skeleton voxels under 26-neighborhood connectivity. The mean neighbor degree is close to two, consistent with a network dominated by line-like struts, while 168 voxels with degree three or greater identify junction regions. The 47 detected endpoints may represent boundary terminations, discretization effects, or incomplete local connectivity and should be reviewed if a fully closed ideal unit cell is expected.

## Method Notes

- Mask and skeleton membership were evaluated as values greater than zero.
- Endpoint and branch counts are voxel-based, using all 26 adjacent voxels. Adjacent branch voxels can belong to one physical junction, so the branch-voxel count is not a count of unique junction objects.
- Voxel spacing was not supplied; consequently, volume is reported in voxels and skeleton length is represented by skeleton voxel count rather than calibrated physical units.
- Other folders under `data` contain TIFF, STL, or JSON inputs but do not contain a complete `.npy` volume–mask–skeleton triplet, so they are outside this report's feature-extraction scope.
