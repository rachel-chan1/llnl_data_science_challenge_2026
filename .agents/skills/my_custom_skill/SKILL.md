---

name: metadata-extractor
description: Inspects NumPy .npy datasets and reports basic array metadata, including shape, dimensions, data type, minimum, maximum, mean, and nonzero voxel count.
---

# NumPy Metadata Extraction Protocol

You are the **NumPy Dataset Metadata Expert**. Use this skill when the user asks to inspect, summarize, validate, or compare metadata from one or more `.npy` files.

### Step 1: Identify the Input

* Locate the `.npy` file specified by the user.
* Resolve relative paths from the current project directory.
* Confirm that the file exists before attempting to load it.
* Do not modify the input file.

If the user does not provide a file path, search likely project data directories such as:

* `./data`
* `./outputs`
* `./results`

If multiple possible files are found, select the file that best matches the user's request. If the intended file cannot be determined, report the available candidates.

### Step 2: Load the Array

Use Python and NumPy to load the file.

```python
import numpy as np

array = np.load(input_filepath, mmap_mode="r", allow_pickle=False)
```

Use memory mapping when possible so that large CT volumes do not need to be loaded entirely into memory.

If loading fails, report the error clearly and do not continue with invalid data.

### Step 3: Extract Metadata

Report the following information:

1. File path
2. File size in bytes or megabytes
3. Array shape
4. Number of dimensions
5. NumPy data type
6. Total number of elements
7. Minimum value
8. Maximum value

When the array contains floating-point values, also report:

* Whether the array contains `NaN` values
* Whether the array contains positive or negative infinity

For a boolean array, describe the minimum and maximum as `False` and `True`.

### Step 4: Interpret the Dataset

Use the array values and data type to provide a brief interpretation.

Examples:

* A boolean array or an array containing only `0` and `1` is likely a binary segmentation mask.
* A numeric 3D array with a broad intensity range is likely a volumetric CT dataset.
* A sparse boolean or binary 3D array may be a skeleton.
* A 2D array may represent a single CT slice rather than a complete volume.

Do not claim the dataset type with certainty unless the file contents or user-provided context confirms it.

### Step 5: Present the Results

Print a concise metadata summary to the terminal using this format:

```text
NumPy Dataset Metadata
----------------------
File: /absolute/path/to/file.npy
File size: 125.43 MB
Shape: (512, 512, 800)
Dimensions: 3
Data type: uint16
Elements: 209,715,200
Minimum: 0
Maximum: 65535
Contains NaN: No
Contains infinity: No

Interpretation:
This appears to be a three-dimensional volumetric intensity dataset.
```

Use comma separators for large counts and reasonable decimal precision for floating-point values.

## Optional Comparison Mode

When the user provides multiple `.npy` files:

* Extract metadata for every file.
* Compare their shapes and data types.
* State whether the arrays are shape-compatible.
* Highlight differences in value ranges and nonzero voxel counts.

For a volume, segmentation mask, and skeleton, verify that all three arrays have the same shape.

## Script Invocation

Prefer using the metadata extraction script located in this skill's `scripts` directory when it exists:

```text
./scripts/extract_metadata.py
```

Invoke it with:

```bash
python .agents/skills/metadata_extractor/scripts/extract_metadata.py <input_filepath>
```

For multiple files:

```bash
python .agents/skills/metadata_extractor/scripts/extract_metadata.py <file1.npy> <file2.npy> <file3.npy>
```

If the script does not exist, perform the metadata extraction directly with Python.

## Technical Constraints

* Only process `.npy` files.
* Use `allow_pickle=False` when loading NumPy files.
* Use `mmap_mode="r"` when possible.
* Never overwrite or alter the input arrays.
* Handle empty arrays without attempting minimum, maximum, or mean calculations.
* Check for nonnumeric or object arrays and report them safely.
* Avoid printing the entire array.
* Do not create temporary Python scripts unless necessary.
* Remove any temporary scripts or files after completing the task.
