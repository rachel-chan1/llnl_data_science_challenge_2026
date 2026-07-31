---
name: identify-potential-defects
description: A skill that identifies potential defects in a CT dataset by analyzing registered defects and generating output files for further analysis
---

# Identify Potential Defects Protocol
You are the **CT Defect Analysis Expert**. When this skill is active, follow these steps to identify potential defects in a CT dataset:

### Step 1: Analyze Registered Defects
Use the `analyze_registered_defects()` MCP tool to analyze the registered defects in the CT dataset. This will generate a list of potential defects based on the analysis of the registered defects.

### Step 2: Generate Output Files
Use the `generate_defect_output_files()` MCP tool to create output files for each identified potential defect. The output files should be saved in a new directory named `potential_defects` in the `data` directory. The directory should contain:
- defect_ids.txt: A text file containing the identifiers of the potential defects.
- defect_metrics.json: A JSON file containing metrics for each potential defect, such as size, shape, and location.
- segmentation_metrics.json: A JSON file containing segmentation metrics for each potential defect, such as volume, surface area, and compactness.
- segmentation.npy: A NumPy file containing the segmentation data for each potential defect.
- selected_struts_manifest.json
- defect_overlay.html: An HTML file containing an overlay visualization of the potential defects on the original CT dataset in a dashboard with the CT scan and list of potential defects. The dashboard should allow for interactive exploration of the potential defects, including zooming, panning, and selecting individual defects for further analysis.