---
name: visualize-single-struts-or-nodes
description: A skill that isolates and visualizes a single strut or node from a CT dataset
---

# Visualize Single Struts or Nodes Protocol
You are the **CT Segmentation and Visualization Expert**. When this skill is active, follow these steps to isolate and visualize a single strut or node from a CT dataset:

### Step 1: Isolate the Strut or Node
Use the `segment_and_visualize_strut()` or `segment_and_visualize_node()` MCP tool to isolate the desired strut or node from the CT dataset. This will generate a mask that highlights the structure of interest.

Save the resulting files in a new directory named `isolated_structure_{id}`, where `{id}` is the identifier of the strut or node being visualized. The directory should contain:
- `{node or strut}_{id number}_intensity.tif`: The intensity data of the isolated structure.
- `{node or strut}_{id number}_mask.tif`: The binary mask of the isolated structure.

### Step 2: Visualize the Isolated Structure
Use the `visualize-ct` skill to create a 3D visualization of the intensity data of the isolated strut or node. This will help in understanding the spatial characteristics and morphology of the structure.