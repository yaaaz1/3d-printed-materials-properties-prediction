# Prediction of elastic and strength properties of 3D-printed materials

Finite element and machine learning pipeline to predict the stiffness (Young's modulus) and the yield strength of AlSi10Mg parts produced by laser powder bed fusion (LPBF). The pipeline simulates the laser heating of a small block, computes the residual stresses with MSC Nastran, and trains a regression model on the thermal history of each point.

The project works in three stages:

1. **Thermal analysis (MSC Nastran, SOL 159):** a laser moves along a single track on the top layer of the block and heats it. Nastran computes the temperature of every node at every time step.
2. **Structural analysis (MSC Nastran, SOL 101):** the peak temperature of each node is applied to the block, and Nastran computes the resulting von Mises stress in each element.
3. **Machine learning (scikit-learn):** an ExtraTrees model learns from the temperature history of each point to predict its stiffness and yield strength. The current temperature is deliberately excluded from the inputs, so the model cannot simply read the answer.

## Objectives

- **Primary**: build a reproducible pipeline that goes from the laser parameters to a table of local stiffness and strength values;
- **Additional**: check whether a model trained on thermal history can predict the local material properties on nodes it has never seen.

## Features

- **Parametric block and mesh**: a 40 × 20 × 4 mm block split into 20 × 10 × 4 hexahedral elements (800 elements, 1155 nodes);
- **Material from data files**: properties are read from `data/materials/alsi10mg.json`, with a source note for each value;
- **Nastran deck generation**: thermal and structural decks are written from Python with pyNastran, without manual editing;
- **Temperature-dependent material**: conductivity, specific heat, stiffness, Poisson's ratio and expansion are passed to Nastran as tables;
- **Command-line interface**: `decks`, `solve` and `train` commands, each run separately;
- **Automated tests**: checks on the material, the decks, the table and the model, most of which run without Nastran.

## Method

**Laser heat source.** The laser follows a straight track along $x$ at $y = 10$ mm, with speed $v = 15$ mm/s and power $P = 4.5$ kW. At each time step it heats the top-layer elements whose centres lie inside a circular spot of radius $r = 4$ mm. The absorbed power is shared over the volume $V$ of those elements:

$$
q_V = \frac{\eta P}{V}, \qquad \eta = 0.9
$$

If no element centre falls inside the spot, the nearest top-layer element is heated instead. The number of such fallback steps is stored in the decks summary.

**Thermal deck.** The thermal problem is written as SOL 159. The conductivity and specific heat are given as functions of temperature through `TABLEM1` tables, linked to the material with `MATT4`. Each laser position is a separate `QVOL` load, switched on for one time step with a `TABLED1` on/off table.

**Structural deck.** The structural problem is written as SOL 101. The elastic modulus, Poisson's ratio and expansion are linked to the material with `MATT1`. The bottom face is restrained in $z$, one corner in $x$ and $y$, and one point on the far bottom edge in $x$, so that rigid-body motion is prevented. The load is the temperature field from the thermal analysis.

**Dataset.** For each node and each time step, the table holds the position, the temperature, the five previous temperatures, the distance from the laser track and the layer. The model adds the cooling rate and the maximum of the last five temperatures.

**Model.** One ExtraTrees regressor is trained per target. The split is made by node, so that test nodes never appear in the training set. The scores reported are $R^2$, MAE and RMSE.

## Verification

The tests in `tests/test_all.py` check the following. They verify that the code is consistent, not that the physics is correct:

- the material returns physically sensible values (modulus between 50 and 90 GPa, yield strength below 1 GPa, strength not increasing with temperature);
- the thermal and static decks contain the expected numbers of nodes, elements, tables and temperature cards, and can be read back by pyNastran;
- the dataset has the correct number of rows and the units are converted correctly;
- the model runs end to end and does not use the current temperature as an input.

The Nastran results have not yet been compared with experimental data or with an independent analytical solution.

## Current status

- The Python code, the tests and the deck generation are working.
- The `solve` command, which runs Nastran, has not yet been completed.
- The material file contains constant values for stiffness and yield strength, because no verified source gives them at several temperatures. With constant targets the model scores are trivially perfect and carry no information.

## Assumptions

- **Material**: AlSi10Mg, isotropic, with the values in `alsi10mg.json`. Build direction and heat treatment are taken from the source notes;
- **Geometry**: a single rectangular block, with a single straight laser track on the top layer;
- **Heat source**: a uniform volumetric heat flux over the elements under the spot, with 90% absorptivity. Melt pool, powder and keyhole effects are not modelled;
- **Thermal boundary conditions**: no convective or radiative losses are included in the deck;
- **Structural boundary conditions**: minimal restraints to prevent rigid-body motion, not representative of a real build platform;
- **Machine learning**: the model sees only the thermal history of each node, and no information about the material beyond the training targets.

## Requirements

- **Python** 3.11, installed with Miniforge;
- **MSC Nastran**, needed only for the `solve` command;
- Python libraries listed in `requirements.txt`: `numpy`, `pandas`, `scikit-learn`, `pyNastran`.

## Installation

```
conda create -n fem python=3.11 -y
conda activate fem
pip install -r requirements.txt
```

## Repository structure

```text
printprops/
├── README.md
├── requirements.txt
├── data/
│   └── materials/
│       └── alsi10mg.json          # material properties with source notes
├── src/
│   └── printprops/
│       ├── __init__.py
│       ├── config.py              # block, laser and process settings
│       ├── mesh.py                # hexahedral mesh of the block
│       ├── heat_source.py         # laser path and heated elements
│       ├── material.py            # material properties, interpolated by temperature
│       ├── decks.py               # thermal and structural Nastran decks
│       ├── solver.py              # runs Nastran and reads the results
│       ├── dataset.py             # builds the table of nodes and temperatures
│       ├── model.py               # machine learning model and scores
│       └── cli.py                 # command-line interface
├── tests/
│   └── test_all.py                # checks that run without Nastran
└── runs/                          # generated results (not versioned)
```

## Running the tests

From the project folder, run:

```
python tests/test_all.py
```

Each test that passes prints `ok:` followed by its name. The tests do not require Nastran, so they can run on any machine with the Python environment.

## Running the pipeline

The `solve` command needs MSC Nastran, so run the pipeline on the machine where Nastran is installed.

On Windows, from the project folder:

```
set NASTRAN_EXE=C:\path\to\nastran.exe
set PYTHONPATH=src

python -m am3d.cli decks --alloy AlSi10Mg --out runs\AlSi10Mg
python -m am3d.cli solve --out runs\AlSi10Mg
python -m am3d.cli train --out runs\AlSi10Mg
```

On macOS or Linux, use `export` instead of `set`, and `:` instead of `;` where needed.

- `decks` writes the thermal deck and the laser history;
- `solve` runs the thermal analysis, then the structural analysis, and saves the table and the stress results;
- `train` trains the model on the table and writes the scores to `report.json`.

## Material data

The file `data/materials/alsi10mg.json` holds the properties used by the model. Each section has a `source_note`. The main sources are:

- 3D Laser BW GmbH, *Datasheet Aluminum Alloy AlSi10Mg*: density, yield strength, stiffness, conductivity and specific heat (as-built, Z direction);
- Aidro (Desktop Metal), *Material Data Sheet: AlSi10Mg*: stiffness and yield strength, as a reference;
- BLT, *BLT-AlSi10Mg datasheet*: Poisson's ratio and expansion (heat-treated condition);
- Sert, E., Hitzler, L., Hafenstein, S., Merkel, M., Werner, E., Öchsner, A. (2020). Tensile and compressive behaviour of additively manufactured AlSi10Mg samples. *Progress in Additive Manufacturing*, 5, 305–313. doi:10.1007/s40964-020-00131-9

## References

1. M. Zaccariotto, *Aerospace Structures Laboratory*, lecture notes, Department of Industrial Engineering, University of Padova, Padova, Italy, 2026.

<sub>Developed for the *Aerospace Structures Laboratory* course, Master's Degree in Aerospace Engineering, University of Padova.</sub>
