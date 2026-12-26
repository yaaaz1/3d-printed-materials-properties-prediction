# This file builds the mesh of the part.
# The mesh is the grid of small cubes that the computer uses for its calculations.
# Think of it as a 3D box made of LEGO bricks: each brick is a cube (called an element),
# and each corner of a brick is a point (called a node).

# Modern rules for type names. You do not need to change it.
from __future__ import annotations

# "dataclass" is a shortcut for writing a simple class that just holds some values.
from dataclasses import dataclass

# numpy does fast calculations on lists of numbers.
import numpy as np

# From config.py we take the Specimen settings: the size of the block and how many cubes it has.
from .config import Specimen


# "@dataclass" makes HexMesh a simple container: it holds the mesh information in one place.
@dataclass
class HexMesh:
    # The position (x, y, z) of every point of the mesh.
    # "(n_nodes, 3)" means: one row per point, with three numbers: x, y and z.
    coords: np.ndarray       # (n_nodes, 3)

    # The 8 corner points of every cube.
    # "(n_elem, 8)" means: one row per cube, with 8 point numbers.
    hexes: np.ndarray        # (n_elem, 8) node ids, Nastran CHEXA order

    # The centre point of every cube, as (x, y, z).
    centroids: np.ndarray    # (n_elem, 3)

    # The size of one cube: its length in x, y and z (dx, dy, dz), in metres.
    cell: tuple[float, float, float]  # element size dx, dy, dz

    # A "property": a small function that works like a value.
    # It gives back the number of points in the mesh.
    @property
    def n_nodes(self) -> int:
        # "len" counts the rows of the coords table, one row for each point.
        return len(self.coords)

    # Another property: it gives back the number of cubes in the mesh.
    @property
    def n_elem(self) -> int:
        # "len" counts the rows of the hexes table, one row for each cube.
        return len(self.hexes)


def build_hex_mesh(spec: Specimen) -> HexMesh:
    # This function builds the mesh of the block, from the size and the number of cubes in "spec".

    # Make the list of x positions of the grid lines, from 0 to the length of the block.
    # "n_x + 1" positions give "n_x" cubes, because the lines are at the edges of the cubes.
    xs = np.linspace(0.0, spec.length, spec.n_x + 1)

    # The same for the y direction, across the width of the block.
    ys = np.linspace(0.0, spec.width, spec.n_y + 1)

    # The same for the z direction, from the bottom to the top of the block.
    zs = np.linspace(0.0, spec.height, spec.n_z + 1)

    # Note: each point gets a number, from 1 upwards, in a fixed order.
    # The formula below gives the number of the point at position (i, j, k).
    # node id = k*(n_y+1)*(n_x+1) + j*(n_x+1) + i + 1

    # Create three grids with the coordinates of every point.
    # "indexing='ij'" sets the order of the grids, so they match the formula above.
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    # Put the X, Y and Z values of every point into one table with three columns.
    # "ravel()" flattens each grid into a single line of numbers.
    coords = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    # A small helper function: it gives the number of the point at grid position (i, j, k).
    # "i" goes along x, "j" along y, "k" along z.
    def nid(i: int, j: int, k: int) -> int:
        # The formula from the note above. The "+ 1" makes the first point number 1, not 0.
        return k * (spec.n_y + 1) * (spec.n_x + 1) + j * (spec.n_x + 1) + i + 1

    # The size of one cube in x, y and z: the total length divided by the number of cubes.
    dx, dy, dz = spec.length / spec.n_x, spec.width / spec.n_y, spec.height / spec.n_z

    # Two empty lists: one for the corner points of each cube, one for each cube's centre.
    hexes, centroids = [], []

    # Go through every layer, from the bottom (k = 0) to the top.
    for k in range(spec.n_z):

        # Go through every row in the y direction.
        for j in range(spec.n_y):

            # Go through every cube in the x direction.
            for i in range(spec.n_x):

                # Add the 8 corner points of this cube to the list.
                # The first four are the bottom face, the last four are the top face.
                # The order is important: Nastran expects the points in this exact order.
                hexes.append([
                    nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                    nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1),
                ])

                # Add the centre of this cube to the list.
                # "+ 0.5" moves from the corner of the cube to its middle.
                centroids.append([(i + 0.5) * dx, (j + 0.5) * dy, (k + 0.5) * dz])

    # Build the final mesh and give it back.
    # "np.array(..., dtype=int)" turns the list of cube corners into a table of whole numbers.
    return HexMesh(coords=coords, hexes=np.array(hexes, dtype=int),
                   centroids=np.array(centroids), cell=(dx, dy, dz))