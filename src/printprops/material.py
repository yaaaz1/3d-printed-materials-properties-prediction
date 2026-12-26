# This file reads the material data (for example AlSi10Mg) and answers questions like:
# "How stiff is this material at 500 K?" or "How strong is it at 300 K?"
# The data are stored in the folder data/materials/, one JSON file per material.

# Modern rules for type names. You do not need to change it.
from __future__ import annotations

# "json" lets us read the material files, which are written in the JSON format.
import json

# "dataclass" is a shortcut for writing a simple class that just holds some values.
from dataclasses import dataclass

# "Path" helps us work with folders and files.
from pathlib import Path

# numpy does fast calculations on lists of numbers.
import numpy as np

# The folder where the material files are kept.
# "__file__" is the path of this file. "parents[2]" goes up two folders,
# to the main project folder, and then into "data/materials".
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "materials"

# The difference between the two temperature scales: 0 °C is the same as 273.15 K.
KELVIN_OFFSET = 273.15


def _T(section):
    # This small function reads the temperatures of one table and converts them to kelvin.
    # The material files store temperatures in °C, as datasheets do.
    # "section" is one part of the file, for example the "elastic" part.

    # Take the list of temperatures in °C and make it a list of decimal numbers.
    # Then add 273.15 to every number, so it becomes kelvin.
    return np.asarray(section["T_C"], dtype=float) + KELVIN_OFFSET


def _sorted_table(T, values):
    # This function prepares a table so that it can be used safely.
    # It sorts the temperatures from low to high, and removes repeated temperatures.

    # Make the temperatures a list of decimal numbers.
    T = np.asarray(T, dtype=float)

    # Make the values a list of decimal numbers too.
    values = np.asarray(values, dtype=float)

    # Work out the order that puts the temperatures from low to high.
    # "stable" keeps the original order when two temperatures are the same.
    order = np.argsort(T, kind="stable")

    # Put both lists in that order.
    T, values = T[order], values[order]

    # Keep only one copy of each temperature.
    # "first" remembers the position of the first copy, so we keep its value.
    T_unique, first = np.unique(T, return_index=True)

    # Give back the cleaned temperatures and their values.
    return T_unique, values[first]


# "@dataclass" makes this class a simple container of values.
@dataclass
class Alloy:
    # The name of the material, for example "AlSi10Mg".
    name: str

    # The density of the material, in kilograms per cubic metre (kg/m^3). It is a single number.
    density: float  # kg/m^3, constant

    # This special function runs when you create an Alloy. It reads the material file.
    # "name" is the material name. "data_dir" is the folder where the file is.
    def __init__(self, name: str, data_dir: Path = DATA_DIR):

        # Build the file name, for example "alsi10mg.json", and read the whole file.
        # "lower()" turns the name into small letters, so "AlSi10Mg" finds "alsi10mg.json".
        raw = json.loads((Path(data_dir) / f"{name.lower()}.json").read_text(encoding="utf-8"))

        # Save the material name as written inside the file.
        self.name = raw["alloy"]

        # Save the density as a decimal number.
        self.density = float(raw["density_kg_m3"])

        # "tables" is the part of the file that holds all the property tables.
        tb = raw["tables"]

        # Young's modulus (stiffness): temperatures in kelvin, values in pascal.
        self._T_E, self._E = _sorted_table(_T(tb["elastic"]), tb["elastic"]["E_Pa"])

        # Poisson's ratio: how much the material gets thinner when it is stretched.
        self._T_nu, self._nu = _sorted_table(_T(tb["elastic"]), tb["elastic"]["nu"])

        # Yield strength (strength). The plastic part of the file has several rows
        # for each temperature. We want the row with the smallest plastic strain,
        # because that is the point where the material starts to bend permanently.
        pl = tb["plastic"]

        # Read the temperatures (in kelvin), the plastic strains and the stresses.
        T_p, eps_p, sig_p = _T(pl), np.array(pl["eps_p"]), np.array(pl["sigma_Pa"])

        # Two empty lists, one for the temperatures and one for the yield strengths.
        Ts, ys = [], []

        # Go through each different temperature, one by one.
        for T in np.unique(T_p):

            # Find all the rows that belong to this temperature.
            idx = np.where(T_p == T)[0]

            # Among those rows, find the one with the smallest plastic strain.
            best = idx[np.argmin(eps_p[idx])]

            # Save this temperature and its yield strength.
            Ts.append(T)
            ys.append(sig_p[best])

        # Turn the two lists into tables.
        self._T_y, self._sy = np.array(Ts), np.array(ys)

        # Thermal conductivity: how well the material carries heat.
        self._T_k, self._k = _sorted_table(_T(tb["conductivity"]), tb["conductivity"]["k_W_mK"])

        # Specific heat: how much heat is needed to warm the material up.
        self._T_cp, self._cp = _sorted_table(_T(tb["specific_heat"]), tb["specific_heat"]["cp_J_kgK"])

        # Thermal expansion: how much the material grows when it is heated.
        self._T_a, self._alpha = _sorted_table(_T(tb["expansion"]), tb["expansion"]["alpha_1_K"])

    # ----- Functions that give a property at a given temperature (in kelvin) -----

    # Give the Young's modulus at temperature T.
    def youngs_modulus(self, T):
        # np.interp finds the value between the two nearest temperatures in the table.
        return np.interp(T, self._T_E, self._E)

    # Give Poisson's ratio at temperature T.
    def poisson_ratio(self, T):
        return np.interp(T, self._T_nu, self._nu)

    # Give the yield strength at temperature T.
    def yield_strength(self, T):
        return np.interp(T, self._T_y, self._sy)

    # Give the thermal conductivity at temperature T.
    def conductivity(self, T):
        return np.interp(T, self._T_k, self._k)

    # Give the specific heat at temperature T.
    def specific_heat(self, T):
        return np.interp(T, self._T_cp, self._cp)

    # Give the thermal expansion at temperature T.
    def expansion(self, T):
        return np.interp(T, self._T_a, self._alpha)

    # ----- The raw tables, used to write the Nastran material cards -----

    # Give back the two lists (temperatures and values) of one property, by its name.
    def table(self, name: str) -> tuple[np.ndarray, np.ndarray]:

        # A small dictionary: the name on the left, the pair of lists on the right.
        # "[name]" picks the pair that matches the name we asked for.
        return {
            "youngs_modulus": (self._T_E, self._E),
            "poisson_ratio": (self._T_nu, self._nu),
            "conductivity": (self._T_k, self._k),
            "specific_heat": (self._T_cp, self._cp),
            "expansion": (self._T_a, self._alpha),
        }[name]