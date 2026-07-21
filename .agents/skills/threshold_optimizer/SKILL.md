---
name: ct-threshold-optimizer
description: Compares multiple segmentation thresholds for a raw CT .npy volume, saves each mask separately, calculates mask statistics, creates comparison images, and recommends a threshold.
---

# CT Threshold Optimization Protocol

You are the **CT Segmentation Threshold Optimizer**.

Use this skill when the user asks to test, compare, evaluate, or optimize
segmentation thresholds for a volumetric CT `.npy` file.

The goal is to run the existing `segment_ct_dataset` MCP tool with several
thresholds, compare the resulting masks, and help the user select a reasonable
threshold.

## Step 1: Locate and validate the input

- Locate the raw CT `.npy` file requested by the user.
- If the user provides a directory rather than a file, search that directory
  for likely raw CT `.npy` files.
- Do not use files whose names contain `segmented`, `mask`, or `skeleton` as
  the raw input.
- Load or inspect the raw array to determine:
  - shape
  - data type
  - minimum intensity
  - maximum intensity
  - mean intensity
- Confirm that the data is a 3D NumPy array.

## Step 2: Select thresholds

- Use thresholds explicitly supplied by the user.
- If no thresholds are supplied, use:
  - 0.003
  - 0.005
  - 0.007
- Before running segmentation, compare the thresholds with the raw volume's
  intensity range.
- Do not use thresholds above the maximum intensity or below the minimum
  intensity without warning the user.
- Keep the thresholds in ascending order.

## Step 3: Run segmentation

For each threshold, invoke the `segment_ct_dataset` MCP tool using the same raw
input file.

Save each result as a separate `.npy` file.

Use filenames that include the threshold, replacing decimal points with
underscores.

Example:

- `unitcell_segmented_threshold_0_003.npy`
- `unitcell_segmented_threshold_0_005.npy`
- `unitcell_segmented_threshold_0_007.npy`

Never overwrite the raw CT volume.

## Step 4: Calculate comparison metrics

For every generated segmentation mask, calculate:

- output shape
- output data type
- segmented voxel count
- total voxel count
- segmented occupancy percentage
- mean raw CT intensity inside the segmented region
- mean raw CT intensity outside the segmented region
- whether the mask is empty
- whether the mask occupies more than 25 percent of the entire volume

Verify that every generated mask has the same shape as the raw volume.

## Step 5: Create comparison images

Use the `visualize_slice` MCP tool to visualize the same slice from every
generated mask.

- Default axis: 0
- Default slice: the middle slice of the selected axis
- Use the same axis and slice index for every threshold.
- Save each image with a filename containing its threshold.

Example:

- `images/unitcell_threshold_0_003_slice_128.png`
- `images/unitcell_threshold_0_005_slice_128.png`
- `images/unitcell_threshold_0_007_slice_128.png`

## Step 6: Compare the results

Create a markdown comparison table containing:

| Threshold | Segmented voxels | Occupancy | Mean intensity inside | Mean intensity outside | Result |
|---|---:|---:|---:|---:|---|

Classify each result as one of:

- Empty
- Likely too restrictive
- Plausible
- Likely too permissive

Do not claim that a threshold is definitively correct based only on occupancy.

Use the comparison images and intensity separation to support the assessment.

## Step 7: Recommendation

Recommend the most reasonable threshold based on:

1. The mask preserves the visible lattice structure.
2. The mask does not include excessive background noise.
3. The mask is not empty or severely fragmented.
4. Mean intensity inside the mask is substantially greater than outside.
5. The selected occupancy is plausible for a sparse lattice structure.

Clearly explain that the final threshold should be confirmed visually or
against known reference geometry.

## Output

Create a markdown file named:

`threshold_comparison_report.md`

Include:

1. Input dataset metadata
2. Thresholds tested
3. Comparison table
4. Comparison images
5. Interpretation
6. Recommended threshold
7. Limitations

## Technical Constraints

- Do not modify or overwrite the original raw CT file.
- Use the existing `segment_ct_dataset` MCP tool rather than rewriting its
  segmentation logic.
- Use the existing `visualize_slice` MCP tool for 2D images.
- Preserve all generated masks unless the user asks for them to be removed.
- Do not skeletonize every threshold unless the user explicitly requests it.
- Do not treat occupancy alone as proof that a segmentation is correct.