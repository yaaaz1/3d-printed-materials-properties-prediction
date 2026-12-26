"""
 This file holds all the settings of the project, in one place.
 To change the size of the part, the laser speed or the power,
 change the numbers in this file
"""

from __future__ import annotations
# allows Python to handle type annotations without evaluating them immediately

from dataclasses import dataclass
# "dataclass" is a shortcut that lets us write a simple list of settings without writing a lot of extra code

# "@dataclass(frozen=True)" means: once the settings are created,
# nobody can change them by mistake while the programme is running
@dataclass(frozen=True)
class Specimen:
    """
    Block that is printed, units are in metres
    """

    length: float = 0.04              # length of the block, along the x direction [m]
    width: float = 0.02               # width of the block, along the y direction [m]
    height: float = 0.004             # height of the block, along the z direction [m]
    n_x: int = 20                     # number of small cubes the block is split into along the x direction [m]
    n_y: int = 10                     # number of small cubes along the y direction [m]
    n_z: int = 4                      # number of small cubes along the z direction [m]


@dataclass(frozen=True)
class Process:
    """
    Describes how the laser moves and how strong it is.
    Single straight track on the top layer, units follow the international system of units
    """

    track_start_x: float = 0.005      # where the laser track starts along x [m]
    track_end_x: float = 0.035        # where the laser track ends along x [m]
    track_y: float = 0.01             # position of the track across the block along y [m]
    speed: float = 0.015              # laser speed [m/s]
    power: float = 4500.0             # laser power [W]
    absorptivity: float = 0.9         # power actually absorbed by the material [90%]
    spot_radius: float = 0.004        # diameter of the circular heat spot [m]
    time_step: float = 0.05           # time duration of each step [s]
    ambient: float = 293.15           # room temperature = initial temperature of the part [K]