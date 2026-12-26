"""
This file talks to Nastran.
# It does two things:
#   1. starts Nastran on a deck (the instruction file)
#   2. reads the results that Nastran saves and gives them back as numbers Python can use
"""
# Modern rules for type names. You do not need to change it.
from __future__ import annotations

# "os" lets us read the settings of the computer, such as the environment variable NASTRAN_EXE.
import os

# "shutil" can search for a program, to check whether Nastran is really there.
import shutil

# "subprocess" lets Python start another program, here Nastran, and wait for it to finish.
import subprocess

# "Path" helps us work with files and folders.
from pathlib import Path

# numpy does fast calculations on lists of numbers.
import numpy as np

# The column number of the von Mises stress in Nastran's stress table.
# Counting starts at 0, so column 9 is the tenth column.
VON_MISES_COLUMN = 9


def find_solver() -> str:
    # This function finds the Nastran program on the computer.

    # Read the setting called NASTRAN_EXE. If it is not set, use the simple word "nastran".
    name = os.environ.get("NASTRAN_EXE", "nastran")

    # Look for the program: first in the list of known programs (PATH), then as a full path.
    # If nothing is found, "found" stays empty (None).
    found = shutil.which(name) or (name if Path(name).exists() else None)

    # If Nastran was not found, stop the programme and show a clear message.
    if found is None:
        raise FileNotFoundError(
            "MSC Nastran not found. Set NASTRAN_EXE to the full path of nastran.exe."
        )

    # Otherwise, give back the path of the program.
    return found


def run_deck(deck: str | Path, timeout: int = 6 * 3600) -> Path:
    # This function runs Nastran on one deck file and waits until it finishes.
    # "timeout" is the longest time we wait, in seconds: 6 * 3600 is 6 hours.

    # Turn the file name into a full path, so Nastran can find it from any folder.
    deck = Path(deck).resolve()

    # Start Nastran with these options:
    #   the deck file to run
    #   "batch=no" means: run without asking questions
    #   "scratch=yes" means: use temporary files, which are deleted afterwards
    #   "old=no" means: do not reuse files from an old run
    # "cwd" means: run inside the folder of the deck.
    # "capture_output" keeps what Nastran writes, so we can read it if something goes wrong.
    proc = subprocess.run([find_solver(), str(deck), "batch=no", "scratch=yes", "old=no"],
                          cwd=deck.parent, capture_output=True, text=True, timeout=timeout)

    # The two files Nastran writes: the results file (.op2) and the report file (.f06).
    # "with_suffix" changes the ending of the deck name, for example "thermal.bdf" becomes "thermal.op2".
    op2, f06 = deck.with_suffix(".op2"), deck.with_suffix(".f06")

    # If Nastran reported an error, or the results file is missing, something went wrong.
    if proc.returncode != 0 or not op2.exists():

        # Read the end of the report file, to find out what happened.
        # If there is no report file, read the end of the messages from the program instead.
        detail = f06.read_text(errors="replace")[-2000:] if f06.exists() else proc.stderr[-2000:]

        # Stop the programme and show the error, with the last part of the report.
        raise RuntimeError(f"Nastran failed on {deck.name} (exit code {proc.returncode}).\n{detail}")

    # Everything went well: give back the path of the results file.
    return op2


def _load(op2_path: str | Path):
    # This function opens a results file (.op2) and gives back its content.

    # Import the tool that reads .op2 files. It is imported here, only when it is needed.
    from pyNastran.op2.op2 import OP2

    # Create the reader. "debug=False" means: do not print extra messages.
    op2 = OP2(debug=False)

    # Read the whole file into memory.
    op2.read_op2(str(op2_path))

    # Give back the content, ready to be looked at.
    return op2


def _first(results: dict):
    # A results file can hold several sets of results, each with a number (called a subcase).
    # This function picks the first one, the one with the smallest number.

    # "sorted(results)" lists the numbers from smallest to largest.
    # "[0]" takes the first number, and we return the result that belongs to it.
    return results[sorted(results)[0]]


def read_temperatures(op2_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # This function reads the temperatures of every point, at every time step.
    # It gives back three things:
    #   times: the moments in time, in seconds
    #   node ids: the number of each point
    #   temperatures: the temperature of each point at each moment, in kelvin

    # Open the results file and take the first set of temperature results.
    obj = _first(_load(op2_path).temperatures)

    # Take the temperature numbers from the result.
    data = np.asarray(obj.data)

    # Sometimes the numbers come in three dimensions, with one extra column of size 1.
    # If so, remove that extra column, to keep only (time, point).
    if data.ndim == 3:
        data = data[:, :, 0]

    # Take the number of each point. It is in the first column of "node_gridtype".
    # "astype(int)" makes sure the numbers are whole numbers.
    node_ids = np.asarray(obj.node_gridtype)[:, 0].astype(int)

    # Find the list of times. Depending on the version of the tool, it is called "_times" or "dt".
    times = getattr(obj, "_times", None)

    # If "_times" was not found, try the other name, "dt".
    if times is None:
        times = getattr(obj, "dt", None)

    # If neither name exists, we cannot know the times, so stop with an error.
    if times is None:
        raise AttributeError("time values not found on the temperature result")

    # Give back the times, the point numbers and the temperatures.
    return np.asarray(times, float), node_ids, data


def read_peak_temperatures(op2_path) -> dict[int, float]:
    # This function finds the highest temperature that each point reached during the whole heating.
    # It gives back a dictionary: the point number on the left, its highest temperature on the right.

    # Read the temperatures. We do not need the times here, so we use "_" to ignore them.
    _, node_ids, T = read_temperatures(op2_path)

    # For each point, take the highest temperature over all the time steps.
    # "T.max(axis=0)" looks down the columns: one maximum for each point.
    # "zip" pairs each point number with its maximum temperature.
    return {int(n): float(p) for n, p in zip(node_ids, T.max(axis=0))}


def read_von_mises(op2_path) -> tuple[np.ndarray, np.ndarray]:
    # This function reads the von Mises stress of every cube (element), at every time step.
    # The von Mises stress is one number that tells how much a part is stressed.
    # It gives back two things:
    #   element ids: the number of each cube
    #   von Mises stress: the stress of each cube at each moment, in pascal

    # Open the results file and take the first set of stress results.
    obj = _first(_load(op2_path).chexa_stress)

    # Take the stress numbers from the result.
    data = np.asarray(obj.data)

    # Take the element and node table. Each row says which cube and which point it refers to.
    element_node = np.asarray(obj.element_node)

    # Nastran stores the stress at the corners of each cube, and also at its centre.
    # The centre is marked with node number 0. "centroid" is True for those centre rows only.
    centroid = element_node[:, 1] == 0

    # Give back the cube numbers (only the centre rows), and their von Mises stress values.
    # "data[:, centroid, VON_MISES_COLUMN]" takes the von Mises column, for the centre rows, at all times.
    return element_node[centroid, 0].astype(int), data[:, centroid, VON_MISES_COLUMN]