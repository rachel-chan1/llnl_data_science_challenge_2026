# Threshold Optimization Report

## Input

- Volume: `unitcell.npy`
- Shape: `256 × 256 × 256`
- Data type: `float32`
- Intensity range: `-0.00312875` to `0.01525769`
- Segmentation rule: foreground where intensity is greater than or equal to the candidate threshold

## Candidate comparison

| Threshold | Output file | Foreground voxels | Foreground fraction | 26-connected components | IoU with established mask | Differing voxels |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.003 | `mask_threshold_0.003.npy` | 780,596 | 4.652715% | 17 | 0.924645 | 58,822 |
| **0.005** | `mask_threshold_0.005.npy` | **721,774** | **4.302108%** | **1** | **1.000000** | **0** |
| 0.007 | `mask_threshold_0.007.npy` | 712,688 | 4.247952% | 1 | 0.987412 | 9,086 |

## Selection

The optimized threshold is **0.005**. It produces a single connected lattice component and exactly reproduces the established `unitcell_segmented.npy` project mask. The 0.003 candidate admits 58,822 additional voxels and creates 16 additional disconnected components, consistent with background/noise inclusion. The 0.007 candidate remains connected but removes 9,086 voxels relative to the established segmentation, consistent with erosion of lower-intensity material boundaries.

The selected mask is also saved as `unitcell_optimized_segmentation.npy`.
