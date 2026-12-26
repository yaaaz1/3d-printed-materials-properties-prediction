# This file answers two questions:
#   1. Where is the laser at each moment?
#   2. Which small cubes does the laser heat at that moment?

# Modern rules for type names. You do not need to change it.
from __future__ import annotations

# numpy does fast calculations on lists of numbers.
import numpy as np

# From config.py we take the laser settings (speed, power, track...).
from .config import Process

# From mesh.py we take the type that describes the grid of small cubes.
from .mesh import HexMesh


def torch_x_positions(proc: Process) -> np.ndarray:
    # This function gives the position of the laser along x, at the start of each time step.
    # The laser starts at track_start_x and stops at track_end_x.

    # Distance the laser moves in one time step, in metres.
    # Speed (m/s) times time step (s) gives metres per step.
    step = proc.speed * proc.time_step

    # How many positions there are: the length of the track divided by the step, rounded up.
    # "+ 1" includes the very first position.
    n = int(np.ceil((proc.track_end_x - proc.track_start_x) / step)) + 1

    # Make the list of positions: start from track_start_x and add one step each time.
    xs = proc.track_start_x + step * np.arange(n)

    # Keep only the positions that are not beyond the end of the track.
    # "+ 1e-12" is a tiny margin that avoids rounding mistakes at the very end.
    return xs[xs <= proc.track_end_x + 1e-12]


def top_layer_mask(mesh: HexMesh, specimen_height: float) -> np.ndarray:
    # This function says YES or NO for each cube: "is this cube in the top layer?"
    # The laser only heats the top layer, so we need this list.

    # The height of one cube, in metres. "mesh.cell" holds (dx, dy, dz), so [2] is dz.
    dz = mesh.cell[2]

    # Each cube has a centre point. We check its height (z).
    # A cube is in the top layer if its centre is above (height minus half a cube).
    # "- 1e-12" is a tiny margin that avoids rounding mistakes.
    # The answer is a list of True (yes) and False (no), one for each cube.
    return mesh.centroids[:, 2] >= specimen_height - 0.5 * dz - 1e-12


def elements_under_torch(mesh: HexMesh, top: np.ndarray, x: float, proc: Process):
    # This function finds the cubes that are under the laser at one position.
    # It gives back two things:
    #   1. the numbers of those cubes (counting from 0, Python style)
    #   2. "fallback": True if no cube was exactly under the laser,
    #      so we had to take the nearest one instead.

    # For each top-layer cube, work out the squared distance between its centre and the laser.
    # The laser is at (x, track_y). We use the squared distance because it is quicker.
    d2 = (mesh.centroids[:, 0] - x) ** 2 + (mesh.centroids[:, 1] - proc.track_y) ** 2

    # Find the cubes that are both in the top layer AND inside the laser spot.
    # "d2 <= spot_radius squared" means: the distance is smaller than the spot radius.
    # "np.where(...)[0]" gives the numbers of those cubes.
    inside = np.where(top & (d2 <= proc.spot_radius ** 2))[0]

    # If at least one cube is inside the spot, give those cubes back.
    # "False" means: no fallback was needed.
    if inside.size:
        return inside, False

    # Otherwise, make a list of all the top-layer cubes.
    candidates = np.where(top)[0]

    # Take the one top-layer cube that is closest to the laser.
    # "argmin" gives the position of the smallest distance in the list.
    # We put it in a list with [ ... ] because the caller expects a list.
    # "True" means: we used the fallback.
    return np.array([candidates[np.argmin(d2[candidates])]]), True


def pulse_table(step: int, dt: float, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    # This function makes an "on or off" table for one time step.
    # The heat is ON (1) during this step and OFF (0) at all other times.
    # Nastran reads these tables to switch the laser on and off.
    # The times must always go up, one after another: this is what "strictly increasing" means.

    # A very small number, used to make the switch from ON to OFF happen in a tiny moment.
    eps = 1e-6

    # The very first step starts at time 0, so it is treated in a special way.
    if step == 0:
        # Times: 0, dt, dt plus a tiny bit, and the end of the calculation.
        # Values: ON at 0, ON at dt, then OFF just after dt, and OFF at the end.
        return np.array([0.0, dt, dt + eps, t_end]), np.array([1.0, 1.0, 0.0, 0.0])

    # For any other step, find the moment when this step starts: step number times step length.
    t0 = step * dt

    # Times: 0, the start of this step, the end of this step, a tiny bit later, and the end.
    # Values: OFF at 0, ON at the start, still ON at the end, then OFF just after, and OFF at the end.
    return (np.array([0.0, t0, t0 + dt, t0 + dt + eps, t_end]),
            np.array([0.0, 1.0, 1.0, 0.0, 0.0]))