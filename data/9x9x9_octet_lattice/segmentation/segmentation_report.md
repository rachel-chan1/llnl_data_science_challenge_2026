# Lattice segmentation report

## Input and method

- Input path: `C:\llnl_data_science_challenge_2026\data\9x9x9_octet_lattice\9x9x9_octet_lattice.tif`
- Shape (Z, Y, X): `(761, 815, 837)`
- Data type: `>u2`
- Intensity range: `0` to `65535`
- Final method: global intensity threshold; foreground is intensity strictly greater than a sampled Otsu threshold.
- Final parameters: threshold `40127`; regular sample step `4` in every axis; no morphology; 6-connectivity for component statistics.

## Final statistics

- Foreground voxel count: `58328902`
- Background voxel count: `460791053`
- Foreground volume fraction: `0.11236112`
- Number of connected foreground components: `1539`
- Largest connected component size: `58324716` voxels

## Optimization history

Metrics below were computed on the same deterministic regular 4x sample. Connectivity counts use 6-connectivity.

| Iteration | Threshold | Foreground fraction | Components | Largest / foreground |
|---:|---:|---:|---:|---:|
| 1 | 39627 | 0.118707 | 15178 | 0.966079 |
| 2 | 39877 | 0.116487 | 17578 | 0.960527 |
| 3 | 40127 | 0.114372 | 20058 | 0.954753 |
| 4 | 40377 | 0.112307 | 22646 | 0.948872 |
| 5 | 40627 | 0.110312 | 25344 | 0.942000 |

The Otsu candidate (`40127`) was selected because it is the data-driven histogram split and preserves a dominant connected lattice (95.48% of sampled foreground) at a plausible 11.44% sampled volume fraction. Lower candidates add marginal low-intensity material and raise leakage risk; higher candidates progressively discard thin/partial-volume strut voxels. No morphology was used, preserving measured lattice geometry.

## Outputs

- Reproducible script: `C:\llnl_data_science_challenge_2026\data\9x9x9_octet_lattice\segmentation\segment_lattice.py`
- Binary mask: `C:\llnl_data_science_challenge_2026\data\9x9x9_octet_lattice\segmentation\segmented_mask.tif`
- Requested slice visualization (slice `380`): `C:\llnl_data_science_challenge_2026\data\9x9x9_octet_lattice\segmentation\mask_slice_380.png`
- Intensity histogram: `C:\llnl_data_science_challenge_2026\data\9x9x9_octet_lattice\segmentation\intensity_histogram.png`
- Machine-readable metrics: `C:\llnl_data_science_challenge_2026\data\9x9x9_octet_lattice\segmentation\segmentation_metrics.json`
- This report: `C:\llnl_data_science_challenge_2026\data\9x9x9_octet_lattice\segmentation\segmentation_report.md`

## Limitations and uncertainties

Otsu assumes intensity separates material from background globally. Beam hardening, ring artifacts, and partial-volume voxels can locally violate that assumption. Sampling makes threshold estimation tractable and deterministic, but a threshold computed from every voxel could differ slightly. The many small components expected from CT noise are retained because removing them would change geometry; downstream analyses may optionally isolate the largest component. The binary mask has the exact input shape and uses values 0 and 1.
