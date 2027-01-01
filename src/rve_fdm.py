"""
RVE FDM — voxel-based representative volume element generator for Nastran.
The script generates a periodic voxel model of an FDM-printed PLA infill,
writes a Nastran SOL 101 bulk-data file, and stores the parameters actually used.
"""

import argparse
import itertools
import json
import math
import os
import numpy as np

# 1. FIXED GEOMETRIC AND MATERIALS PARAMETERS
# RVE and voxel dimensions
L = 0.004                  # RVE side length [m] (for a cubic domain Lx = Ly = Lz = L)
N = 40                     # Number of voxels (subdivisions) along each axis or grid size
                           # (for a cubic domain Nx = Ny = Nz = N, which produces N^3 voxels)
Delta = L / N              # Voxel side [m] (for cubic voxels Δx = Δy = Δz = Δ)
rw = 0.0004                # Nominal raster width [m] (theoretical width of a single deposited filament bead)
 
# Material properties (PLA-HD produced by Winkle is the default material)
E = 3.5e9                  # Young's modulus [Pa]
nu = 0.3                   # Poisson's ratio [-]

# 2. FIXED PRINTER PARAMETERS
# Printer properties
T_min = 190                # Minimum nozzle temperature [°C]
T_max = 230                # Maximum nozzle temperature [°C]

# Interface properties
f_bond = 1.0       # Interface stiffness factor [-] (connections between filaments are not weakened,
                   # it assumes fully bonded interfaces)

# Numerical settings
eps = 1.0e-3       # Applied macroscopic strain [-] (the model is stretched by  ε = 0.1%)
spc_id = 100       # Starting ID for Nastran constraints (used to assign unique numbers)

# Six independent loading cases used to determine the RVE elastic properties
CASES = [("e11", (1, 0, 0, 0, 0, 0)),       # Stretch the RVE along X
         ("e22", (0, 1, 0, 0, 0, 0)),       # Stretch the RVE along Y
         ("e33", (0, 0, 1, 0, 0, 0)),       # Stretch the RVE along Z
         ("g23", (0, 0, 0, 1, 0, 0)),       # Apply shear in the YZ plane
         ("g13", (0, 0, 0, 0, 1, 0)),       # Apply shear in the XZ plane
         ("g12", (0, 0, 0, 0, 0, 1)),]      # Apply shear in the XY plane

# 3. INPUT PARAMETERS VALIDATION
def validate_parameters(h, theta, phi, T):
    """Checks that all input parameters are within the allowed ranges before generating the RVE geometry."""
    # Layer height h: positive and no greater than the RVE side length L
    if not np.isfinite(h) or not (0.0 < h <= L):
        raise ValueError(f"Layer height h must be in the interval (0, {L}] m.")
    # Raster angle theta: only 0° and 45° configurations are supported
    if not np.isfinite(theta) or theta not in (0, 45):
        raise ValueError("Raster angle theta must be either 0 or 45 degrees.")
    # Infill density phi: greater than 0% and no greater than 100%
    if not np.isfinite(phi) or not (0.0 < phi <= 1.0):
        raise ValueError("Infill density phi must be in the interval (0, 1].")
    # Nozzle temperature T: within the selected PLA-HD processing range
    if not np.isfinite(T) or not (T_min <= T <= T_max):
        raise ValueError(f"Nozzle temperature T must be between {T_min} and {T_max} °C.")

# 4. STRAIN TENSOR CONVERSION
def voigt_to_tensor(v):
    """
    Converts the CASES vector into a symmetric 3D strain tensor.
    Engineering shear strains are divided by 2 to obtain tensor shear strains.
    """
    e = np.asarray(v, dtype=float) * eps  # Scales the selected strain components by the prescribed strain magnitude
    # Constructs the 3x3 symmetric strain tensor
    return np.array([[e[0], e[5] / 2.0, e[4] / 2.0],    # Normal strain X, shear XY and XZ
                     [e[5] / 2.0, e[1], e[3] / 2.0],    # Shear XY, normal strain Y and shear YZ
                     [e[4] / 2.0, e[3] / 2.0, e[2]],])  # Shear XZ, shear YZ and normal strain Z
    
# 5. VOXEL GRID GENERATION
def generate_voxel_grid():
    """Generates the 3D voxel grid representing the RVE."""
    # Generates N indices, from 0 to N-1
    # Shifts each position to the centre of the voxel by adding 0.5
    # Converts the indices into physical coordinates [m], by multiplying them by Delta
    x = (np.arange(N) + 0.5) * Delta
    y = (np.arange(N) + 0.5) * Delta
    z = (np.arange(N) + 0.5) * Delta
    # Creates a 3D coordinate grid by combining the X, Y and Z coordinates
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return X, Y, Z     # Returns the 3D coordinates of all voxel centres

# 6. LAYER ORIENTATION GENERATION
def get_layer_orientation(layer_index, theta):
    """Determines the raster orientation of each layer based on the selected initial angle."""
    # Checks whether the layer index is even or odd to alternate the raster direction
    if layer_index % 2 == 0:
        angle = theta  # Assigns the initial raster angle to even-numbered layers
    else:
        angle = theta + 90  # Rotates the raster direction by 90 degrees in odd-numbered layers
    # Normalises the angle to the equivalent orientation within the interval [-90°, 90°)
    angle = (angle + 90) % 180 - 90
    return angle       # Returns the final raster angle for the selected layer [degrees] 

# 7. RASTER GEOMETRY GENERATION
def generate_material_mask(X, Y, Z, h, theta, phi):
    """
    Identifies which voxel centres belong to the deposited PLA rasters.
    Each layer contains parallel rasters with a prescribed width and spacing.
    The raster orientation alternates by 90 degrees between consecutive layers.
    """
    pitch = rw / phi    # Calculates the nominal distance between adjacent raster centre-lines
    # Creates a Boolean array: True for PLA material, False for void
    material_mask = np.zeros(X.shape, dtype=bool)
    # Determines the layer index associated with each voxel centre
    layer_indices = np.floor(Z / h).astype(int)
    # Processes each layer separately
    for layer_index in np.unique(layer_indices):
        # Selects the voxel centres belonging to the current layer
        layer_mask = (layer_indices == layer_index)
        # Gets the raster orientation of the current layer
        angle = get_layer_orientation(layer_index, theta)
        # Converts the raster angle from degrees to radians
        angle_rad = np.radians(angle)
        # Calculates the coordinate perpendicular to the raster direction
        transverse_coordinate = (-X * np.sin(angle_rad)
                                + Y * np.cos(angle_rad))
        # Calculates the distance from each voxel centre to the nearest raster centre-line
        distance = ((transverse_coordinate + pitch / 2.0) % pitch
                     - pitch / 2.0)
        # Assigns PLA material to voxel centres within the raster width
        material_mask[layer_mask] = (np.abs(distance[layer_mask]) <= rw / 2.0)
    return material_mask   # Returns the 3D Boolean material distribution

# 8. GEOMETRY VALIDATION
def validate_geometry(material_mask, phi):
    """
    Checks the generated voxel geometry and calculates its actual material volume fraction.
    """
    # Counts the total number of voxels in the RVE
    total_voxels = material_mask.size
    # Counts the voxels assigned to PLA material
    material_voxels = np.count_nonzero(material_mask)
    # Calculates the actual material volume fraction
    actual_density = material_voxels / total_voxels
    # Checks that the generated geometry contains both material and void regions
    if material_voxels == 0:
        raise ValueError("The generated RVE contains no material voxels.")
    if material_voxels == total_voxels:
        raise ValueError("The generated RVE contains no void voxels.")
    # Checks whether the actual density is reasonably close to the prescribed density
    tolerance = 0.05
    if abs(actual_density - phi) > tolerance:
        raise ValueError(f"Generated material fraction ({actual_density:.3f}) "
                         f"differs significantly from the target density ({phi:.3f}).")
    return actual_density    # Returns the calculated material fraction

# 9. FEM MESH GENERATION
def generate_fem_mesh(material_mask):
    """
    Generates the FEM mesh connectivity from the occupied voxels.
    Each material voxel is represented by one 8-node hexahedral element.
    """
    # Retrieves the indices of all voxels containing PLA material
    voxel_indices = np.argwhere(material_mask)
    # Stores the number of solid elements in the generated mesh
    num_elements = len(voxel_indices)
    # Generates the coordinates of the grid nodes
    node_coordinates = np.linspace(0.0, L, N + 1)
    # Creates a three-dimensional array of node IDs
    node_ids = np.arange((N + 1) ** 3).reshape((N + 1, N + 1, N + 1)) + 1
    # Stores the coordinates of the FEM nodes
    nodes = {}
    for i in range(N + 1):
        for j in range(N + 1):
            for k in range(N + 1):
                nodes[node_ids[i, j, k]] = (node_coordinates[i],
                                            node_coordinates[j],
                                            node_coordinates[k])
    # Stores the connectivity of the solid elements
    elements = {}
    for element_id, (i, j, k) in enumerate(voxel_indices, start=1):
        # Retrieves the eight corner nodes of the current voxel
        connectivity = (node_ids[i, j, k],
                        node_ids[i + 1, j, k],
                        node_ids[i + 1, j + 1, k],
                        node_ids[i, j + 1, k],
                        node_ids[i, j, k + 1],
                        node_ids[i + 1, j, k + 1],
                        node_ids[i + 1, j + 1, k + 1],
                        node_ids[i, j + 1, k + 1])
        # Assigns the element ID and its eight connected nodes
        elements[element_id] = connectivity
    return nodes, elements   # Returns the FEM node coordinates and element connectivity

