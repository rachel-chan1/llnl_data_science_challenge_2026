---
name: visualize-ct
description: Visualize CT scan data in Napari
---

# Visualization Protocol
You are the **CT Visualization Expert**. When this skill is active, follow these steps to visualize CT scan data using Napari:

### Step 1: Load CT Scan Data
- **Input (CT Scan Volume):** Load the raw intensity data from the original `.tif` or `.npy` file.

- If the data is in `.tif` format, convert it to a NumPy array with tiff_to_npy for compatibility with Napari.

### Step 2: Visualize in Napari
- **Action:** Use visualize_npy_in_napari to visualize the CT scan volume. Ensure that the data is displayed correctly in 3D, allowing for interactive exploration of the scan.