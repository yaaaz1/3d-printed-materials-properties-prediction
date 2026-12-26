# This file trains the machine learning model.
# The model learns from the table of results and then tries to predict
# two things: the stiffness (Young's modulus) and the strength (yield strength).

# Modern rules for type names. You do not need to change it.
from __future__ import annotations

# "math" gives us basic maths, such as square roots and rounding up.
import math

# numpy does fast calculations on lists of numbers.
import numpy as np

# pandas works with tables, like a spreadsheet inside Python.
import pandas as pd

# ExtraTreesRegressor is the model: many decision trees that vote together.
from sklearn.ensemble import ExtraTreesRegressor

# These are the tools that measure how good the predictions are.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# The two things the model must predict. These names are the column names in the table.
TARGETS = ["youngs_modulus_GPa", "yield_strength_MPa"]

# The information the model is allowed to use to make its predictions.
# Notice: the temperature "T" is NOT in this list, on purpose.
# The model only sees the history of the temperature (T_1 to T_5, and the rest).
FEATURES = ["t", "x", "y", "z", "T_1", "T_2", "T_3", "T_4", "T_5", "dist_track", "layer",
            "cooling_rate", "peak_lag"]


def add_history_features(df: pd.DataFrame, ambient: float = 293.15) -> pd.DataFrame:
    # This function adds some new columns to the table, based on the history of temperatures.
    # "ambient" is the room temperature in kelvin: 293.15 K, which is 20 °C.

    # Make a copy of the table, so the original is not changed.
    out = df.copy()

    # The names of the five history columns.
    lag_cols = ["T_1", "T_2", "T_3", "T_4", "T_5"]

    # The very first time steps have no past, so their history is empty (NaN).
    # We fill those empty spots with the room temperature.
    out[lag_cols] = out[lag_cols].fillna(ambient)  # first steps have no history

    # The cooling rate: how much the temperature changed since the previous step.
    # A large number means the point is cooling or heating very fast.
    out["cooling_rate"] = out["T_1"] - out["T_2"]

    # The highest temperature of the last five steps, for each row.
    # "axis=1" means: look across the row, not down the column.
    out["peak_lag"] = out[lag_cols].max(axis=1)

    # Give back the table with the new columns added.
    return out


def split_by_node(df: pd.DataFrame, test_fraction: float = 0.2, seed: int = 42):
    # This function splits the table into two parts: one for training and one for testing.
    # It splits by POINT (node), not by row. So a point is either in training or in testing,
    # never in both. This is fair: the model is tested on points it has never seen.

    # The random number generator. "seed" makes the random choice the same every time you run it.
    rng = np.random.default_rng(seed)

    # The list of all different point numbers in the table.
    nodes = df["node"].unique()

    # How many points go to the test part: 20 % of all points, but at least one.
    n_test = max(1, round(test_fraction * len(nodes)))

    # Randomly choose which points go to the test part, without repeating any point.
    test_nodes = rng.choice(nodes, size=n_test, replace=False)

    # Mark every row that belongs to one of the test points: True means "test", False means "train".
    mask = df["node"].isin(test_nodes)

    # Give back two tables: the training rows (not in mask), and the test rows (in mask).
    # "reset_index" renumbers the rows from 0 in each new table.
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def _round_up(value: float, digits: int = 4) -> float:
    # This function rounds a number UP to a set number of decimal digits.
    # It is used to report the scores in a simple way.

    # The smallest step we care about: for 4 digits, the step is 0.0001.
    step = 10 ** -digits

    # Round up to the next multiple of the step, then round to the right number of digits.
    return round(math.ceil(value / step) * step, digits)


def score(y_true, y_pred) -> dict:
    # This function measures how good the predictions are.
    # "y_true" are the real values, and "y_pred" are the values the model predicted.

    # The RMSE is a typical size of the error, in the same unit as the values.
    # It is the square root of the average squared error.
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))

    # Give back three scores in a small dictionary:
    #   R2   = how well the model follows the real values: 1.0 is perfect, 0 is no better than guessing the average
    #   MAE  = the average error, ignoring its sign
    #   RMSE = the typical error, in the same unit as the values
    return {"R2": _round_up(r2_score(y_true, y_pred)),
            "MAE": _round_up(mean_absolute_error(y_true, y_pred)),
            "RMSE": _round_up(rmse)}


def fit_and_score(df: pd.DataFrame, n_trees: int = 300, seed: int = 300) -> dict:
    # This is the main function. It trains one model for each target and scores it.

    # First, add the history columns to the table.
    df = add_history_features(df)

    # Then split the table into training rows and test rows, by point.
    train, test = split_by_node(df)

    # The report starts with the list of features, and how many rows are in each part.
    # "targets" will be filled in below, with the scores of each model.
    report = {"features": FEATURES, "rows_train": len(train), "rows_test": len(test), "targets": {}}

    # An empty dictionary, to keep the trained models.
    models = {}

    # Train one model for each target: first stiffness, then strength.
    for target in TARGETS:

        # Create the model: "n_estimators" is the number of trees.
        # "n_jobs=-1" uses all the processor cores, to go faster.
        # "random_state" makes the result the same every time you run it.
        model = ExtraTreesRegressor(n_estimators=n_trees, n_jobs=-1, random_state=seed)

        # Teach the model: look at the training rows (FEATURES) and learn the answers (target).
        model.fit(train[FEATURES], train[target])

        # Ask the model to predict the test rows, and compare with the real answers.
        # The scores go into the report under the name of this target.
        report["targets"][target] = score(test[target], model.predict(test[FEATURES]))

        # Keep the trained model, in case we want to use it later.
        models[target] = model

    # Give back the report (for saving) and the models (for using).
    return {"report": report, "models": models}