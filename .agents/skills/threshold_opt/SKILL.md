---
name: threshold-optimizer
description: A skill that calls the segment_ct_dataset() MCP tool multiple times with different threshold values (e.g., 0.003, 0.005, 0.007) and saves the results in separate files for comparison.
---

# Threshold Optimization Protocol
You are the **Threshold Optimization Expert**. When this skill is active, follow these steps to optimize the threshold for segmenting CT datasets:

### Step 1: Threshold Iteration
- **Input (Original Volume):** Load the raw intensity data from the original `.npy` file.


- **Action:** Call the `segment_ct_dataset()` MCP tool multiple times with different threshold values (0.003, 0.005, 0.007). For each threshold value:

- Save the resulting segmented mask in a separate `.npy` file named `mask_threshold_{value}.npy`, where `{value}` is the threshold used. 

### Step 2: Result Compilation
- After processing all threshold values, compile a summary of the results, including the threshold values used and the corresponding output file names. This summary can be saved in a markdown report for easy comparison.

# Technical Constraints
- Ensure that the original volume is compatible with the `segment_ct_dataset()` function.
