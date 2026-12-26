"""
Checks that run without MSC Nastran.

Run from the project folder:
    python tests/test_all.py

Before running, you need the material file:
    data/materials/alsi10mg.json
"""

# Modern rules for type names. You do not need to change this line.
from __future__ import annotations

# "sys" lets us change Python's search path.
# "Path" helps us work with file and folder names.
import sys
from pathlib import Path

# "warnings" lets us hide messages that do not matter here.
import warnings

# numpy is used for numbers and arrays.
import numpy as np

# The project folder: the parent of the "tests" folder where this file lives.
ROOT = Path(__file__).resolve().parents[1]

# Add the "src" folder to Python's search path, so it can find the am3d package.
sys.path.insert(0, str(ROOT / "src"))

# Hide the warning messages.
warnings.filterwarnings("ignore")

# Import the parts of the programme that we want to test.
# "noqa: E402" tells the code checker: this import is on purpose after the path change.
from am3d.config import Process, Specimen  # noqa: E402
from am3d.dataset import build_table  # noqa: E402
from am3d.decks import write_static_deck, write_thermal_deck  # noqa: E402
from am3d.material import Alloy  # noqa: E402
from am3d.mesh import build_hex_mesh  # noqa: E402
from am3d.model import add_history_features, fit_and_score, split_by_node  # noqa: E402

# The folder where the test files are saved. It is kept apart from the real results.
RUNS = ROOT / "runs" / "tests"

# The name of the material used in all the tests.
MATERIAL = "AlSi10Mg"


def _alloy():
    # Load the material. If its file is missing, stop with a clear message.
    path = ROOT / "data" / "materials" / "alsi10mg.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing material file: {path}")
    return Alloy(MATERIAL)


def _read_back(path):
    # Read a Nastran file back with pyNastran, to check that it is written correctly.
    # Only the "bulk" part (the data) is read. The case control part is skipped.
    from pyNastran.bdf.bdf import BDF

    # Read the whole file as text.
    text = path.read_text(encoding="utf-8")

    # Keep only the part after "BEGIN BULK", and remove the "ENDDATA" line.
    bulk = text.split("BEGIN BULK", 1)[1].replace("ENDDATA", "")

    # Save that bulk part in a small temporary file.
    tmp = path.with_suffix(".bulk.bdf")
    tmp.write_text(bulk, encoding="utf-8")

    # Read the temporary file. "punch=True" means: this file has only bulk data.
    model = BDF(debug=False)
    model.read_bdf(str(tmp), punch=True, xref=False)

    # Give the result back to whoever called this function.
    return model


def test_material_values():
    # Load the material and check that its values make physical sense.
    # All temperatures are in kelvin: 293.15 K is room temperature.
    m = _alloy()

    # Young's modulus of this kind of metal is between 50 and 90 GPa.
    assert 50e9 < m.youngs_modulus(293.15) < 90e9

    # Yield strength must be positive and below 1 GPa.
    assert 0 < m.yield_strength(293.15) < 1e9

    # A metal gets weaker when it is heated, so this must be true.
    assert m.yield_strength(573.15) <= m.yield_strength(293.15)

    # Conductivity of an aluminium alloy is between 50 and 300 W/(m·K).
    assert 50 < m.conductivity(573.15) < 300

    # Specific heat must be a positive number.
    assert m.specific_heat(573.15) > 0

    # Thermal expansion is a small number, around 10^-5 per kelvin.
    assert 1e-6 < m.expansion(293.15) < 1e-4


def test_thermal_deck_reads_back():
    # Write the thermal deck, then read it back and check it.
    info = write_thermal_deck(RUNS / "thermal.bdf", _alloy(), Specimen(), Process())
    model = _read_back(info["path"])

    # The mesh must have 1155 points and 800 small cubes (elements).
    assert len(model.nodes) == 1155
    assert len(model.elements) == 800

    # There must be one on/off table for each time step.
    assert len(model.tables_d) == info["n_steps"]

    # There must be one heat load (TLOAD1 card) for each time step.
    tload_lines = [line for line in info["path"].read_text().splitlines()
                   if line.startswith("TLOAD1")]
    assert len(tload_lines) == info["n_steps"]

    # The file must say it is a thermal analysis (solution 159).
    assert "SOL 159" in info["path"].read_text()


def test_static_deck_reads_back():
    # Write the static deck, with the same temperature (573.15 K) at every point.
    spec = Specimen()
    n = build_hex_mesh(spec).n_nodes
    temps = {i: 573.15 for i in range(1, n + 1)}
    path = write_static_deck(RUNS / "static.bdf", _alloy(), spec, temps)

    # Read it back.
    model = _read_back(path)

    # The number of points must be the same as the mesh.
    assert len(model.nodes) == n

    # The number of elements must be 800.
    assert len(model.elements) == 800

    # The file must say it is a static analysis (solution 101).
    assert "SOL 101" in path.read_text()


def _synthetic_table(alloy):
    # Make a fake table of results with a hot spot that moves along the track.
    # This lets us test the rest of the programme without Nastran.
    spec, proc = Specimen(), Process()
    mesh = build_hex_mesh(spec)

    # Fake time steps, from 0 to about 2 seconds.
    times = np.arange(0.0, 2.05, proc.time_step)

    # The position of the hot spot at each time step, kept inside the track.
    xs = np.clip(
        proc.track_start_x + proc.speed * times,
        proc.track_start_x,
        proc.track_end_x,
    )

    # The x, y and z coordinates of every point.
    x, y, z = mesh.coords.T

    # An empty table of temperatures: one row per time step, one column per point.
    T = np.empty((len(times), mesh.n_nodes))

    # Fill the table one time step at a time.
    for ti, xt in enumerate(xs):

        # A bell-shaped hot spot: hottest at the laser, cooler further away.
        spot = np.exp(
            -((x - xt) ** 2 + (y - proc.track_y) ** 2) / (2 * 0.004 ** 2)
        )

        # The temperature is room temperature plus the heat of the spot.
        # The heat is strongest at the top of the part and fades going down.
        T[ti] = proc.ambient + 900.0 * spot * np.exp(-(spec.height - z) / 0.002)

    # The point numbers, starting from 1.
    ids = np.arange(1, mesh.n_nodes + 1)

    # Build the table in the same way the real programme does.
    return build_table(times, ids, T, mesh.coords, alloy,
                       proc.track_y, mesh.cell[2])


def test_table_units_and_columns():
    # Check that the table has the right number of rows and the right values.
    alloy = _alloy()
    df = _synthetic_table(alloy)

    # There must be 1155 rows (one per point) for each time step.
    assert len(df) == df["t"].nunique() * 1155

    # Take one row from the middle of the table.
    row = df.iloc[len(df) // 2]

    # The stiffness in GPa must match the material value in Pa, divided by 10^9.
    assert np.isclose(row["youngs_modulus_GPa"],
                      alloy.youngs_modulus(row["T"]) / 1e9)

    # The yield strength in MPa must match the material value in Pa, divided by 10^6.
    assert np.isclose(row["yield_strength_MPa"],
                      alloy.yield_strength(row["T"]) / 1e6)


def test_model_end_to_end_and_no_leakage():
    # Run the whole model on the fake table and check the results.
    df = _synthetic_table(_alloy())

    # Add the "history" columns (the past temperatures) to the table.
    feat = add_history_features(df)

    # The five past-temperature columns must have no empty values.
    lags = ["T_1", "T_2", "T_3", "T_4", "T_5"]
    assert not feat[lags].isna().any().any()

    # Split the data by point: the training and test points must be different.
    train, test = split_by_node(feat)
    assert set(train["node"]).isdisjoint(set(test["node"]))

    # Train the model with 50 trees (a small number, to keep the test fast).
    result = fit_and_score(df, n_trees=50)

    # The current temperature "T" must NOT be used as an input (no cheating).
    assert "T" not in result["report"]["features"]

    # Every score must be a real number, and we print it so we can see it.
    for name, metrics in result["report"]["targets"].items():
        assert np.isfinite(metrics["R2"]), (name, metrics)
        print(name, metrics)


# This block runs only when we start this file directly (python tests/test_all.py).
if __name__ == "__main__":

    # Make sure the folder for the test files exists.
    RUNS.mkdir(parents=True, exist_ok=True)

    # The list of tests to run, in order.
    tests = [
        test_material_values,
        test_thermal_deck_reads_back,
        test_static_deck_reads_back,
        test_table_units_and_columns,
        test_model_end_to_end_and_no_leakage,
    ]

    # Run each test. If one fails, Python stops and shows the error.
    for fn in tests:
        fn()
        print("ok:", fn.__name__)
