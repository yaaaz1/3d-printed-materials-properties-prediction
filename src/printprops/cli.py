"""
 COMMAND-LINE INTERFACE

 This file contains the commands used to run the programme.
 Run all commands from the main project folder using the terminal.

 IMPORTANT: Before running the programme, tell Python where to find the
 source files:

    macOS / Linux:
        export PYTHONPATH=src

    Windows:
        set PYTHONPATH=src

 Once this is done, you can run the following commands:

    python -m am3d.cli decks --alloy AlSi10Mg --out runs/AlSi10Mg
    python -m am3d.cli solve --out runs/AlSi10Mg
    python -m am3d.cli train --out runs/AlSi10Mg

 WHAT EACH COMMAND DOES

    "decks"   creates the input file needed for the thermal analysis
    "solve"   runs the Nastran analyses and saves the results in tables
    "train"   trains the machine learning model and checks how well it works

 NOTE:
 The "solve" command requires Nastran to be installed and the NASTRAN_EXE
 environment variable to be set
"""

from __future__ import annotations
# allows Python to handle type annotations without evaluating them immediately

import argparse
# reads the commands and options entered by the user in the terminal

import json
# allows the programme to save results in JSON format
# JSON is a simple format for storing organised information

from pathlib import Path
# helps the programme work with file and folder locations

from .config import Process, Specimen
# imports the settings for the manufacturing process and the specimen

from .material import Alloy
# imports the selected material and its properties


def _paths(out: Path) -> dict[str, Path]:
    """
    - defines the names and locations of the output files;
    - does not create any files or folders;
    - tells the programme where each output file should be saved.
    """

    return {
        "thermal": out / "thermal.bdf",
        # Nastran input file for the thermal analysis

        "static": out / "static.bdf",
        # Nastran input file for the structural analysis

        "table": out / "history_table.csv",
        # CSV file containing the temperature data

        "stress": out / "von_mises_peak.csv",
        # CSV file containing the maximum von Mises stress for each element

        "report": out / "report.json",
        # JSON file containing the machine learning model's evaluation results
    }


def cmd_decks(a) -> None:
    """
    Creates the Nastran input file needed for the thermal analysis.
    """

    from .decks import write_thermal_deck
    # imports the function that prepares the thermal analysis input file
    # this function is imported here because it's only needed for this command

    out = Path(a.out)
    # gets the output folder specified by the user in the terminal

    out.mkdir(parents=True, exist_ok=True)
    # creates the output folder if it doesn't already exist
    # if the folder already exists, it's left unchanged

    info = write_thermal_deck(
        _paths(out)["thermal"],
        Alloy(a.alloy),
        Specimen(),
        Process()
    )
    # creates the thermal Nastran input file
    # the function receives:
    # - the location where the input file will be saved
    # - the selected material
    # - the specimen settings
    # - the manufacturing process settings

    print(
        f"thermal deck: {info['path']} "
        f"({info['n_steps']} steps, {info['t_end']:.2f} s)"
    )
    # displays the location of the input file, the number of calculation
    # steps and the total simulation time

    print("static deck is written after the thermal run (it needs the temperatures).")
    # explains that the structural input file is created later,
    # because it needs the temperature results from the thermal analysis


def cmd_solve(a) -> None:
    """
    Runs the thermal and structural analyses using Nastran

    It also collects the simulation results and saves them in CSV tables
    """

    from .decks import write_static_deck
    # imports the function that creates the structural analysis input file

    from .dataset import build_table, write_table
    # imports the functions used to organise the simulation data
    # into a table and save it as a CSV file

    from .mesh import build_hex_mesh
    # imports the function that creates the three-dimensional mesh
    # of the specimen

    from .solver import (
        read_peak_temperatures,
        read_temperatures,
        read_von_mises,
        run_deck
    )
    # imports the functions needed to:
    # - run a Nastran analysis
    # - read the temperature results
    # - find the highest temperatures
    # - read the von Mises stress results

    import pandas as pd
    # imports pandas, a Python library used to organise data into tables

    out = Path(a.out)
    # gets the output folder specified by the user

    p = _paths(out)
    # gets the locations of all the output files

    spec, proc, alloy = Specimen(), Process(), Alloy(a.alloy)
    # loads the specimen settings, manufacturing process settings
    # and selected material

    mesh = build_hex_mesh(spec)
    # creates the three-dimensional mesh of the specimen
    # the mesh defines the nodes and elements used in the simulation

    thermal_op2 = run_deck(p["thermal"])
    # runs the thermal analysis using Nastran
    # the results are saved in an OP2 file

    times, node_ids, T = read_temperatures(thermal_op2)
    # reads the temperature results from the OP2 file
    # it returns:
    # - times: the simulation times
    # - node_ids: the identification numbers of the mesh nodes
    # - T: the temperature values at each node and time step

    table = build_table(
        times,
        node_ids,
        T,
        mesh.coords,
        alloy,
        track_y=proc.track_y,
        layer_thickness=mesh.cell[2]
    )
    # organises the temperature results into a table
    # includes the node coordinates and material information

    write_table(table, p["table"])
    # saves the table as a CSV file.
    # will later be used to train the machine learning model

    write_static_deck(
        p["static"],
        alloy,
        spec,
        read_peak_temperatures(thermal_op2)
    )
    # creates the structural analysis input file
    # uses the highest temperatures from the thermal analysis
    # as input for the structural calculation

    static_op2 = run_deck(p["static"])
    # runs the structural analysis using Nastran
    # the results are saved in another OP2 file

    eids, vm = read_von_mises(static_op2)
    # reads the von Mises stress results from the structural analysis
    # eids contains the identification numbers of the elements
    # vm contains the corresponding stress values

    pd.DataFrame({
        "element": eids,
        "von_mises_peak_Pa": vm.max(axis=0)
    }).to_csv(p["stress"], index=False)
    # creates a table containing the maximum von Mises stress
    # for each element and saves it as a CSV file
    # index=False prevents pandas from adding an extra numbered column

    print(f"table: {p['table']}\nstress: {p['stress']}")
    # displays the locations of the two output tables


def cmd_train(a) -> None:
    """
    - trains the machine learning model using the simulation data
    - evaluates the model and saves the results in a report
    """

    import pandas as pd
    # imports pandas to read the simulation data from the CSV file

    from .model import fit_and_score
    # imports the function that trains the machine learning model
    # and checks how accurately it predicts the target values

    p = _paths(Path(a.out))
    # gets the locations of the input and output files

    result = fit_and_score(
        pd.read_csv(p["table"]),
        n_trees=a.trees
    )
    # reads the simulation data from the CSV file
    # uses this data to train and evaluate the machine learning model
    # n_trees specifies how many trees are used by the model

    p["report"].write_text(
        json.dumps(result["report"], indent=2),
        encoding="utf-8"
    )
    # saves the evaluation results in a JSON file
    # indent=2 makes the file easier to read

    print(json.dumps(result["report"]["targets"], indent=2))
    # displays the evaluation results for each predicted quantity
    # directly in the terminal


def main(argv=None) -> None:
    """
    - main function of the command-line interface
    - identifies which command the user has entered
    and runs the corresponding function
    """

    ap = argparse.ArgumentParser(prog="printprops")
    # creates the main command parser
    # 'printprops' is the name used to identify the programme

    sub = ap.add_subparsers(dest="cmd", required=True)
    # creates a separate section for each available command:
    # decks, solve and train
    # required=True means that the user must choose one of them

    d = sub.add_parser("decks", help="write the thermal deck")
    # adds the 'decks' command

    d.add_argument("--alloy", default="AlSi10Mg")
    # allows the user to select the material
    # if no material is specified, AlSi10Mg is used by default

    d.add_argument("--out", default="runs/AlSi10Mg")
    # allows the user to choose where the output files will be saved
    # if no folder is specified, runs/AlSi10Mg is used

    d.set_defaults(fn=cmd_decks)
    # connects the 'decks' command to the cmd_decks() function


    s = sub.add_parser(
        "solve",
        help="run thermal and static analyses, build the table"
    )
    # adds the 'solve' command

    s.add_argument("--alloy", default="AlSi10Mg")
    # allows the user to select the material
    # AlSi10Mg as the default value, if no other material is specified

    s.add_argument("--out", default="runs/AlSi10Mg")
    # sets the default folder for the simulation results

    s.set_defaults(fn=cmd_solve)
    # connects the 'solve' command to the cmd_solve() function


    t = sub.add_parser("train", help="train the model on the table")
    # adds the 'train' command.

    t.add_argument("--out", default="runs/AlSi10Mg")
    # sets the folder containing the simulation data
    # and where the final report will be saved

    t.add_argument("--trees", type=int, default=300)
    # allows the user to choose the number of trees used by the model
    # the default value is 300

    t.set_defaults(fn=cmd_train)
    # connects the 'train' command to the cmd_train() function


    a = ap.parse_args(argv)
    # reads the command and options entered by the user

    a.fn(a)
    # runs the function connected to the selected command


if __name__ == "__main__":
    main()
    # starts the programme when this file is run as a module