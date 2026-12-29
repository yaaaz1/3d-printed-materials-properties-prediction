"""
RVE FDM — voxel-based representative volume element generator for Nastran.

The script generates a periodic voxel model of an FDM-printed PLA infill,
writes a Nastran SOL 101 bulk-data file, and stores the parameters actually used.

IMPORTANT:
- The generated BDF has not been validated against every Nastran dialect.
- The OP2 post-processing function is intentionally not implemented.
- Strength values are illustrative placeholders, not design allowables.
- The geometrical raster model is an idealisation of printed roads.
"""

import argparse
import itertools
import json
import math
import os

import numpy as np



# 1. FIXED PARAMETERS

# RVE and voxel dimensions
L = 0.004                  # RVE side length [m] (for a cubic domain Lx = Ly = Lz = L)
N = 40                     # number of voxels (subdivisions) along each axis or grid size
                           # (for a cubic domain Nx = Ny = Nz = N, which produces N^3 = 64000 elements)
Delta = L / N              # voxel side [m] (for cubic voxels Δx = Δy = Δz = Δ)
rw = 0.0004                # nominal raster width [m] (theoretical width of a single deposited filament bead)
 
# Material properties (PLA-HD produced by Winkle)
E = 3.5e9                  # Young's modulus [Pa]
nu = 0.3                   # Poisson's ratio [-]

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
CASES = [
    ("e11", (1, 0, 0, 0, 0, 0)),       # Stretch the RVE along X
    ("e22", (0, 1, 0, 0, 0, 0)),       # Stretch the RVE along Y
    ("e33", (0, 0, 1, 0, 0, 0)),       # Stretch the RVE along Z
    ("g23", (0, 0, 0, 1, 0, 0)),       # Apply shear in the YZ plane
    ("g13", (0, 0, 0, 0, 1, 0)),       # Apply shear in the XZ plane
    ("g12", (0, 0, 0, 0, 0, 1)),       # Apply shear in the XY plane
]

# 2. INPUT PARAMETER VALIDATION

def validate_parameters(h, theta, phi, T):
    """Check that all input parameters are within the allowed ranges before generating the RVE geometry."""

    # Layer height h: positive and no greater than the RVE side length L
    if not np.isfinite(h) or not (0.0 < h <= L):
        raise ValueError(f"Layer height h must be in the interval (0, {L}] m.")

    # Raster angle theta: only 0° and 45° configurations are supported
    if theta not in (0, 45):
        raise ValueError("Raster angle theta must be either 0 or 45 degrees.")

    # Infill density phi: greater than 0% and no greater than 100%
    if not np.isfinite(phi) or not (0.0 < phi <= 1.0):
        raise ValueError("Infill density phi must be in the interval (0, 1].")

    # Nozzle temperature T: within the selected PLA-HD processing range
    if not np.isfinite(T) or not (T_min <= T <= T_max):
        raise ValueError(
            f"Nozzle temperature T must be between {T_min} and {T_max} °C."
        )


# 3. STRAIN TENSOR CONVERSION

def voigt_to_tensor(v):
    """
    Convert the CASES vector into a symmetric 3D strain tensor.
    Engineering shear strains are divided by 2 to obtain tensor shear strains.
    """

    # Scale the selected strain components by the prescribed strain magnitude
    e = np.asarray(v, dtype=float) * eps

    # Build the 3x3 symmetric strain tensor
    return np.array([
        [e[0], e[5] / 2.0, e[4] / 2.0],  # Normal strain X, shear XY and XZ
        [e[5] / 2.0, e[1], e[3] / 2.0],  # Shear XY, normal strain Y and shear YZ
        [e[4] / 2.0, e[3] / 2.0, e[2]],  # Shear XZ, shear YZ and normal strain Z
    ])


