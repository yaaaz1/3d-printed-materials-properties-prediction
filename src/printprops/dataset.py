"""
# This file builds the big table of results.
# Each row says: "this point, at this moment, was this hot and had these properties".
"""
# Modern rules for type names. You do not need to change it.
from __future__ import annotations

# "Path" helps the programme work with folders and files.
from pathlib import Path

# numpy does fast calculations on lists of numbers.
import numpy as np

# pandas works with tables, like a spreadsheet inside Python.
import pandas as pd

# The Alloy class (from material.py) knows the properties of the material.
from .material import Alloy

# N_LAGS = 5 means: for each point we keep the temperature of the last 5 time steps.
# They are called T_1 (one step ago) up to T_5 (five steps ago).
N_LAGS = 5

# COLUMNS is the list of column names, in the order they appear in the table.
COLUMNS = ["node", "t", "T", "x", "y", "z", "T_1", "T_2", "T_3", "T_4", "T_5",
           "youngs_modulus_GPa", "yield_strength_MPa", "dist_track", "layer"]


def build_table(times, node_ids, T, coords, alloy: Alloy, track_y: float,
                layer_thickness: float) -> pd.DataFrame:
    # This function builds the table. It receives the following:
    #   times:      the moments in time, in seconds, one per time step
    #   node_ids:   the number of each point (node) of the part
    #   T:          the temperature of each point at each moment, in kelvin
    #   coords:     the position (x, y, z) of every point in the part
    #   alloy:      the material, with its properties
    #   track_y:    the position of the laser track across the part (y)
    #   layer_thickness: how thick one layer is, in metres

    # Make sure "times" is a list of decimal numbers (floats).
    times = np.asarray(times, float)

    # Make sure the temperatures are decimal numbers too.
    T = np.asarray(T, float)

    # Read the shape of T: "n_times" is the number of time steps,
    # "n_nodes" is the number of points.
    n_times, n_nodes = T.shape

    # Make an empty box for the lagged temperatures.
    # It has one value for each time step, each point and each lag (1 to 5).
    # "np.nan" means "no value", used for the first time steps where there is no past.
    lag = np.full((n_times, n_nodes, N_LAGS), np.nan)

    # Fill the box: for each lag k, shift the temperatures forward by k time steps.
    for k in range(1, N_LAGS + 1):
        # At time step k and later, the value is the temperature of k steps earlier.
        lag[k:, :, k - 1] = T[:-k, :]

    # Take the (x, y, z) position of each point we are using.
    # The node numbers start at 1, but Python lists start at 0, so we subtract 1.
    xyz = coords[np.asarray(node_ids) - 1]

    # The Young's modulus (stiffness) of each point, at each time step, in gigapascals (GPa).
    # We divide by 1e9 to go from pascal to gigapascal.
    E = alloy.youngs_modulus(T) / 1e9

    # The yield strength (strength) of each point, in megapascals (MPa).
    # We divide by 1e6 to go from pascal to megapascal.
    sy = alloy.yield_strength(T) / 1e6

    # Work out the layer number of each point, counting from 1 at the bottom.
    # "+ 1e-9" is a tiny number that avoids rounding mistakes at the edges of a layer.
    layer = np.floor(xyz[:, 2] / layer_thickness + 1e-9).astype(int) + 1

    # How far each point is from the laser track, across the part (in metres).
    # "abs" means we only care about the distance, not the direction.
    dist = np.abs(xyz[:, 1] - track_y)

    # This empty list will hold one small table for each time step.
    rows = []

    # Go through every time step, one by one.
    for ti in range(n_times):

        # Make a small table for this time step, with one row per point.
        block = pd.DataFrame({
            "node": np.asarray(node_ids, int),      # the number of the point
            "t": times[ti],                          # the time of this step
            "T": T[ti],                              # the temperature of each point
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],   # the position of each point
            "T_1": lag[ti, :, 0], "T_2": lag[ti, :, 1], "T_3": lag[ti, :, 2],
            "T_4": lag[ti, :, 3], "T_5": lag[ti, :, 4],       # the temperatures of the past steps
            "youngs_modulus_GPa": E[ti],             # the stiffness of each point
            "yield_strength_MPa": sy[ti],            # the strength of each point
            "dist_track": dist,                      # the distance from the laser track
            "layer": layer,                          # the layer each point belongs to
        })

        # Put this small table in the list.
        rows.append(block)

    # Glue all the small tables together, one under the other, into one big table.
    # "ignore_index=True" renumbers the rows from 0.
    # "[COLUMNS]" puts the columns in the order we wrote in the COLUMNS list.
    return pd.concat(rows, ignore_index=True)[COLUMNS]


def write_table(df: pd.DataFrame, path) -> Path:
    # This function saves the table to a file on your computer.

    # Turn the file name into a real path.
    path = Path(path)

    # Create the folder where the file will go, if it does not exist yet.
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save the table as a CSV file: a plain text file that Excel can open.
    # "index=False" means: do not add an extra numbered column at the start.
    df.to_csv(path, index=False)

    # Give back the path of the saved file.
    return path