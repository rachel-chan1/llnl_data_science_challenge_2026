import numpy as np
import tifffile
import napari
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("CT Visualization Tools")

#tif_path = "/Users/caseyansen/Coding/2026dsc/llnl_data_science_challenge_2026/data/missing_struts/tif_stacks/210127_Brian_Tran_strut_lattices_0point5dash1 1 Slices.tif"
#npy_path = "/Users/caseyansen/Coding/2026dsc/llnl_data_science_challenge_2026/data/missing_struts/visualization/lattice_volume.npy"


@mcp.tool()
def tiff_to_npy(tif_path, npy_path):
    """
    Convert a 3D TIFF stack to a NumPy array and save it as a .npy file.

    Args:
        tiff_path: Path to the input TIFF file.
        npy_path: Path where the output .npy file will be saved.

    Returns:
        A status message indicating success or an error message.
    """

    
    volume = tifffile.imread(tif_path)

    if volume.ndim != 3:
        raise ValueError(
        f"Expected a 3D TIFF stack, but received shape {volume.shape}"
        )

    np.save(npy_path, volume)

    print("Shape:", volume.shape)
    print("Data type:", volume.dtype)
    print("Saved:", npy_path)


    return f"Successfully converted {tif_path} to {npy_path}."


@mcp.tool()
def visualize_npy_in_napari(npy_path):
    """
    Visualize a 3D NumPy array in Napari.

    Args:
        npy_path: Path to the .npy file containing the 3D data.
    """
    # Memory-map the potentially large volume.
    volume = np.load(npy_path, mmap_mode="r")

    print("Shape:", volume.shape)
    print("Type:", volume.dtype)
    print("Range:", volume.min(), volume.max())

    viewer = napari.Viewer(
        ndisplay=3,
        title="Lattice CT Volume",
        axis_labels=("Z", "Y", "X"),
    )

    layer = viewer.add_image(
        volume,
        name="Lattice volume",
        colormap="gray",
        rendering="mip",
    )

    napari.run()
    return f"Visualization of {npy_path} completed in Napari."