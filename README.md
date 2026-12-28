# rve_fdm: simulating 3D-printed PLA

## What it is for

This program builds a **virtual model** of a small piece of 3D-printed PLA.
The model is then given to **Nastran**, a programme that simulates how the material
behaves when it is pulled or squashed.

The results we want are:
- **how stiff** the material is (the modulus E);
- **how much load it takes** before it breaks (the strength, as an estimate).

The programme **does not yet read Nastran's final results**. That part still needs to be written.

---

## What to install

- Python 3
- the `numpy` library

To install it, open the terminal and type:

```
pip install numpy
```

---

## How the folders are organised

```
project/
├── README_simple_en.md    ← this file
├── src/
│   └── rve_fdm.py         ← the programme
└── results/               ← the results, created by the programme
```

The **code** lives in `src`. The **results** go into `results`.
Always run the commands from the main `project` folder.

---

## The 4 parameters you can change

These are the printing settings.

| Parameter | What it is | How to write it | Values |
|---|---|---|---|
| **layer height** | thickness of each printed layer | `--h` | `0.0002` = 0.2 mm |
| **angle** | direction of the printed lines | `--theta` | `0` or `45` |
| **infill** | how solid the inside is | `--phi` | from `0.1` (almost empty) to `1` (fully solid) |
| **temperature** | nozzle temperature | `--T` | `483.15` = 210 °C |

The units are metres and Kelvin. To convert:
- millimetres → metres: divide by 1000 (0.2 mm = 0.0002 m)
- degrees Celsius → Kelvin: add 273.15 (210 °C = 483.15 K)

---

## The commands

Write all commands in the `project` folder.

### 1. Initial check (do this first)

```
python src/rve_fdm.py test --out results/test_iso
```

Builds a **completely solid** block. It checks that the model is correct.
The programme prints a table of reference numbers: you will compare them with Nastran's results later.

### 2. One model

```
python src/rve_fdm.py gen --h 0.0002 --theta 45 --phi 0.6 --T 483.15 --out results/run01
```

Builds one model with the parameters you choose. Here: 0.2 mm layers, lines at 45°, 60 % infill, 210 °C.

### 3. Many models at once

```
python src/rve_fdm.py doe --n 10 --seed 1 --out results/doe01
```

Builds 20 models with different combinations of parameters. `--n 10` means 10 for each angle.
`--seed 1` keeps the combinations the same every time, so you can repeat the work.

### 4. Strength check

```
python src/rve_fdm.py test-strength
```

Creates no files. It only checks that the strength calculation works. Every line should say **PASS**.

---

## What you find in the results

Inside each folder (for example `results/run01`):

- **`model.bdf`**: the file you give to Nastran. Do not edit it by hand.
- **`params.json`**: the values really used. The most important is `phi_real`:
  it is the infill actually obtained, and you should use it instead of the value you typed,
  because the programme rounds it.

---

## What to do with Nastran

1. Run the initial check: `python src/rve_fdm.py test --out results/test_iso`
2. Have Nastran calculate `results/test_iso/model.bdf`.
3. Open the report file Nastran creates (extension `.f06`) and search for **FATAL** or **ERROR**.
   - If you find them, the model has a problem: do not go on.
   - If you do not, the model is valid.
4. Only after the check can you create more models with `gen` or `doe`.

---

## Limits to keep in mind

- The model represents **only the inside** of the part. It has no top and bottom skin layers
  and no side walls. These affect the real strength a lot.
- The angle can only be 0° or 45°.
- Some values are **provisional**: Poisson's ratio and the shear strength.
  They are not yet taken from a study.
- The strength is an **estimate**, not a value to use in a real design.

---

## What is still missing

- [ ] Read Nastran's results and calculate E, G and ν
- [ ] Find a shear strength value in a study
- [ ] Find a Poisson's ratio value in a study
- [ ] Add the top and bottom skin layers to the model
- [ ] Build the final statistical model from the DOE results

---

# Prediction of elastic and strength properties of 3D-printed materials

## References
1. I. V. Sherrill, P. L. Bishay, "Effects of Infill Architecture, Density, and Wall Thickness on the Effective Mechanical Properties of 3D-Printed PLA" *Polymers*, vol. 18, no. 23: 3004, 2026.
2. M. Zaccarriotto, *Aerospace Structures Laboratory*, lecture notes, Department of Industrial Engineering, University of Padova, Padova, 2026.

<sub>Developed for the *Aerospace Structures Laboratory* course, Master's Degree in Aerospace Engineering, University of Padova.</sub>
