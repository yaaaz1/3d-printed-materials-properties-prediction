"""
RVE FDM — voxel-based representative volume element generator for Nastran.

The script generates a periodic voxel model of an FDM-printed PLA infill,
writes a Nastran SOL 101 bulk-data file, and stores the parameters actually used.

IMPORTANT:
- The generated BDF has not been validated against every Nastran dialect.
- The OP2 post-processing function is intentionally not implemented.
- Strength values are illustrative placeholders, not design allowables.
- The geometrical raster model is an idealisation of printed roads.
"""

import argparse
import itertools
import json
import math
import os

import numpy as np



# 1. FIXED PARAMETERS

L = 0.004                  # RVE side length [m] (for a cubic domain Lx = Ly = Lz = L)
N = 40                     # number of voxels (subdivisions) along each axis or grid size
                           # (for a cubic domain Nx = Ny = Nz = N, which produces N^3 = 640000 elements)
Delta = L / N              # voxel side [m] (for cubic voxels Δx = Δy = Δz = Δ)
rw = 0.0004                # nominal raster width [m] (theoretical width of a single deposited filament bead)

E_BULK = 3.0e9             # solid PLA Young's modulus [Pa]; literature-based estimate
NU_BULK = 0.36              # Poisson's ratio; provisional value

T_MIN = 463.15             # 190 °C [K]
T_MAX = 503.15             # 230 °C [K]
F_BOND_MIN = 1.0           # provisional interface stiffness factor

EPS = 1.0e-3               # imposed macroscopic strain magnitude
SPC_BASE = 100             # SPC set ID offset

CASES = [
    ("e11", (1, 0, 0, 0, 0, 0)),
    ("e22", (0, 1, 0, 0, 0, 0)),
    ("e33", (0, 0, 1, 0, 0, 0)),
    ("g23", (0, 0, 0, 1, 0, 0)),
    ("g13", (0, 0, 0, 0, 1, 0)),
    ("g12", (0, 0, 0, 0, 0, 1)),
]


def validate_parameters(h, theta, phi, temperature):
    """Check input parameters before building the geometry."""
    if not np.isfinite(h) or not (0.0 < h <= L):
        raise ValueError(f"Layer height h must be in the interval (0, {L}] m.")
    if theta not in (0, 45):
        raise ValueError("Raster angle theta must be either 0 or 45 degrees.")
    if not np.isfinite(phi) or not (0.0 < phi <= 1.0):
        raise ValueError("Infill density phi must be in the interval (0, 1].")
    if not np.isfinite(temperature) or not (T_MIN <= temperature <= T_MAX):
        raise ValueError(f"Nozzle temperature T must be between {T_MIN} and {T_MAX} K.")


def voigt_to_tensor(v):
    """
    Convert [e11,e22,e33,gamma23,gamma13,gamma12] to a symmetric
    small-strain tensor. Engineering shear strains are halved.
    """
    e = np.asarray(v, dtype=float) * EPS
    return np.array([
        [e[0], e[5] / 2.0, e[4] / 2.0],
        [e[5] / 2.0, e[1], e[3] / 2.0],
        [e[4] / 2.0, e[3] / 2.0, e[2]],
    ])


# 2. VOXEL GEOMETRY

def bond_factor(temperature):
    """Linear temperature law for interface stiffness (currently unity)."""
    x = np.clip((temperature - T_MIN) / (T_MAX - T_MIN), 0.0, 1.0)
    return float(F_BOND_MIN + x * (1.0 - F_BOND_MIN))


def n_roads(phi, theta):
    """Return the integer number of raster roads across the RVE."""
    if not (0.0 < phi <= 1.0):
        raise ValueError("phi must be in the interval (0, 1].")
    if theta not in (0, 45):
        raise ValueError("theta must be either 0 or 45 degrees.")
    diagonal_factor = math.sqrt(2.0) if theta == 45 else 1.0
    return max(1, math.ceil(phi * L / (W_ROAD * diagonal_factor) - 1e-9))


def family_mask(alpha, X, Y, spacing):
    """Boolean mask identifying voxels covered by one raster-road family."""
    a = alpha % 180
    if a == 0:
        coord, half_width = Y, W_ROAD / 2.0
    elif a == 90:
        coord, half_width = X, W_ROAD / 2.0
    elif a == 45:
        coord, half_width = X - Y, W_ROAD / 2.0 * math.sqrt(2.0)
    elif a == 135:
        coord, half_width = X + Y, W_ROAD / 2.0 * math.sqrt(2.0)
    else:
        raise ValueError(f"Raster angle not supported: {alpha}")

    distance = np.mod(coord, spacing)
    distance = np.minimum(distance, spacing - distance)
    return distance <= half_width


def enforce_face_match(solid):
    """
    Make opposite voxel faces identical, iterating because edge/corner changes
    on one pair of faces can propagate to another pair.
    """
    changed = True
    while changed:
        changed = False
        for axis in range(3):
            lo = np.take(solid, 0, axis=axis)
            hi = np.take(solid, N - 1, axis=axis)
            common = lo | hi
            if not (np.array_equal(lo, common) and np.array_equal(hi, common)):
                changed = True
                i0 = [slice(None)] * 3
                i1 = [slice(None)] * 3
                i0[axis] = 0
                i1[axis] = N - 1
                solid[tuple(i0)] = common
                solid[tuple(i1)] = common
    return solid


def voxelize(h, theta, phi, temperature):
    """
    Build material map:
      0 = void
      1 = bulk PLA
      2 = layer-interface material
    """
    validate_parameters(h, theta, phi, temperature)

    # Use an even number of layers so alternating raster directions repeat.
    n_layers = max(2, 2 * round(L / (2.0 * h)))
    h_real = L / n_layers
    n_road = n_roads(phi, theta)
    spacing = L / n_road

    centres = (np.arange(N) + 0.5) * DELTA
    X, Y, Z = np.meshgrid(centres, centres, centres, indexing="ij")
    layer_index = np.floor(Z / h_real).astype(int)
    layer_index = np.clip(layer_index, 0, n_layers - 1)

    solid = np.zeros((N, N, N), dtype=bool)
    for family, angle in ((0, theta), (1, theta + 90)):
        selected = (layer_index % 2) == family
        solid |= selected & family_mask(angle, X, Y, spacing)

    solid = enforce_face_match(solid)

    # Voxel centres are half a voxel away from a layer interface when the
    # interface is aligned with the voxel grid. Use half a voxel tolerance.
    z_local = np.mod(Z, h_real)
    interface = np.minimum(z_local, h_real - z_local) <= (DELTA / 2.0 + 1e-12)

    material = np.where(solid, np.where(interface, 2, 1), 0).astype(np.int8)

    info = {
        "n_layers": int(n_layers),
        "h_real": float(h_real),
        "n_roads": int(n_road),
        "road_spacing": float(spacing),
        "phi_real": float(np.mean(solid)),
        "f_bond": bond_factor(temperature),
    }
    return material, info



# 3. FINITE-ELEMENT MESH AND PERIODIC NODE PAIRS

def build_mesh(material):
    """Convert each non-void voxel into one CHEXA element."""
    voxel_indices = np.argwhere(material > 0)

    used = np.zeros((N + 1, N + 1, N + 1), dtype=bool)
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        used[
            voxel_indices[:, 0] + dx,
            voxel_indices[:, 1] + dy,
            voxel_indices[:, 2] + dz,
        ] = True

    nodes = np.argwhere(used)
    ids = np.zeros((N + 1, N + 1, N + 1), dtype=int)
    ids[tuple(nodes.T)] = np.arange(1, len(nodes) + 1)

    elements = []
    for eid, (i, j, k) in enumerate(voxel_indices, start=1):
        grid_ids = [
            ids[i, j, k],
            ids[i + 1, j, k],
            ids[i + 1, j + 1, k],
            ids[i, j + 1, k],
            ids[i, j, k + 1],
            ids[i + 1, j, k + 1],
            ids[i + 1, j + 1, k + 1],
            ids[i, j + 1, k + 1],
        ]
        elements.append((eid, int(material[i, j, k]), [int(x) for x in grid_ids]))

    return nodes, ids, elements, used


def periodic_pairs(nodes, ids, used):
    """Pair every node on a high face with its periodic image on a low face."""
    dependent = []
    for a, b, c in nodes:
        if a == N or b == N or c == N:
            image = (a % N, b % N, c % N)
            if not used[image]:
                raise RuntimeError(f"Periodic image missing for node {(a, b, c)}.")
            shift = (int(a == N), int(b == N), int(c == N))
            dependent.append((int(ids[a, b, c]), int(ids[image]), shift))
    return dependent



# 4. NASTRAN BDF WRITER

def fmt(value):
    """Format a floating-point value for a Nastran free-field entry."""
    return f"{float(value):.8e}"


def write_bdf(path, nodes, ids, elements, dependent, combos,
              dummy_ids, pin_id, f_bond, title):
    """
    Write a SOL 101 model with periodic MPC equations.

    Each dummy node gets SPC1 (fix all three directions) and SPCD (the imposed value).
    This is the usual way to prescribe motion in Nastran. Verify it on the first test run.
    """
    lines = []
    add = lines.append

    add("$ RVE FDM model generated by rve_fdm.py")
    add("$ Check the file with the target Nastran solver before production use.")
    add("SOL 101")
    add("CEND")
    add(f"TITLE = {title}")
    add("ECHO = NONE")
    add("MPC = 1")

    for q, (name, _) in enumerate(CASES, start=1):
        sid = SPC_BASE + q
        add(f"SUBCASE {q}")
        add(f"  LABEL = {name}")
        add(f"  SPC = {sid}")
        add("  MPC = 1")
        add("  DISPLACEMENT = ALL")
        add("  STRESS = ALL")

    add("BEGIN BULK")
    add("PARAM,POST,-1")
    add(f"MAT1,1,{fmt(E_BULK)},,{fmt(NU_BULK)}")
    add(f"MAT1,2,{fmt(E_BULK * f_bond)},,{fmt(NU_BULK)}")
    add("PSOLID,1,1")
    add("PSOLID,2,2")

    for a, b, c in nodes:
        add(f"GRID,{ids[a, b, c]},,{fmt(a * DELTA)},{fmt(b * DELTA)},{fmt(c * DELTA)}")

    for shift in combos:
        add(f"GRID,{dummy_ids[shift]},,0.,0.,0.")

    for eid, pid, grid_ids in elements:
        add("CHEXA," + ",".join(str(x) for x in [eid, pid] + grid_ids))

    # u_far - u_image - u_dummy = 0
    for dependent_id, image_id, shift in dependent:
        dummy = dummy_ids[shift]
        for component in (1, 2, 3):
            add(
                f"MPC,1,{dependent_id},{component},1.0,"
                f"{image_id},{component},-1.0,{dummy},{component},-1.0"
            )

    # One SPC set per load case: pin the origin and prescribe dummy-node motion.
    for q, (_, load_vector) in enumerate(CASES, start=1):
        sid = SPC_BASE + q
        macro_strain = voigt_to_tensor(load_vector)

        # Remove the three rigid-body translations at one physical corner.
        add(f"SPC1,{sid},123,{pin_id}")

        for shift in combos:
            dummy = dummy_ids[shift]
            add(f"SPC1,{sid},123,{dummy}")
            displacement = macro_strain @ (np.asarray(shift, dtype=float) * L)
            for component in (1, 2, 3):
                value = displacement[component - 1]
                add(f"SPCD,{sid},{dummy},{component},{fmt(value)}")

    add("ENDDATA")
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def gen(h, theta, phi, temperature, out):
    """Generate one RVE, its BDF file, and a JSON parameter record."""
    validate_parameters(h, theta, phi, temperature)
    os.makedirs(out, exist_ok=True)

    material, info = voxelize(h, theta, phi, temperature)
    nodes, ids, elements, used = build_mesh(material)
    dependent = periodic_pairs(nodes, ids, used)

    combos = sorted({shift for _, _, shift in dependent})
    base_id = int(ids.max())
    dummy_ids = {shift: base_id + 1 + i for i, shift in enumerate(combos)}

    interior_nodes = [node for node in nodes if max(node) < N]
    if not interior_nodes:
        raise RuntimeError("No interior node is available to remove rigid-body motion.")
    pin_id = int(ids[tuple(interior_nodes[0])])

    write_bdf(
        os.path.join(out, "model.bdf"),
        nodes, ids, elements, dependent, combos, dummy_ids,
        pin_id, info["f_bond"],
        title=f"RVE h={h:g} theta={theta} phi={phi:g} T={temperature:g}",
    )

    params = {
        "h_in": float(h),
        "theta_in": int(theta),
        "phi_in": float(phi),
        "T_in": float(temperature),
        **info,
        "n_nodes": int(len(nodes)),
        "n_elements": int(len(elements)),
        "n_periodic_nodes": int(len(dependent)),
        "n_mpc": int(3 * len(dependent)),
        "L": L,
        "N": N,
        "delta": DELTA,
        "eps": EPS,
        "cases": [name for name, _ in CASES],
    }

    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as file:
        json.dump(params, file, indent=2)

    return params



# 5. POST-PROCESSING

def average_stress_from_op2(op2_path, subcase):
    """
    Read average CHEXA stress from an OP2 file.

    TODO: implement using pyNastran. The result must be returned in the order:
    [sigma_x, sigma_y, sigma_z, tau_yz, tau_xz, tau_xy].

    This function is deliberately explicit about being unfinished: the current
    program generates BDF files but does not yet extract Nastran results.
    """
    raise NotImplementedError(
        "OP2 reading is not implemented. Add pyNastran stress extraction here."
    )


def stiffness_from_stresses(stress_columns):
    """
    Build the 6x6 constitutive stiffness matrix from six average-stress vectors.
    Each vector corresponds to a unit engineering-strain load case of magnitude EPS.
    """
    if len(stress_columns) != 6:
        raise ValueError("Exactly six stress vectors are required.")
    columns = [np.asarray(vector, dtype=float).reshape(6) for vector in stress_columns]
    return np.column_stack(columns) / EPS


def engineering_constants(C):
    """Extract engineering constants from a symmetric 6x6 stiffness matrix."""
    C = np.asarray(C, dtype=float)
    if C.shape != (6, 6):
        raise ValueError("C must be a 6x6 matrix.")
    if not np.all(np.isfinite(C)):
        raise ValueError("C contains non-finite values.")

    S = np.linalg.inv(C)
    return {
        "E1": float(1.0 / S[0, 0]),
        "E2": float(1.0 / S[1, 1]),
        "E3": float(1.0 / S[2, 2]),
        "nu12": float(-S[0, 1] / S[0, 0]),
        "nu13": float(-S[0, 2] / S[0, 0]),
        "nu23": float(-S[1, 2] / S[1, 1]),
        "G23": float(1.0 / S[3, 3]),
        "G13": float(1.0 / S[4, 4]),
        "G12": float(1.0 / S[5, 5]),
    }


def isotropic_C(E, nu):
    """Return the 3D isotropic stiffness matrix in engineering Voigt notation."""
    if E <= 0.0 or not (-1.0 < nu < 0.5):
        raise ValueError("Require E > 0 and -1 < nu < 0.5.")

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))

    C = np.zeros((6, 6), dtype=float)
    C[:3, :3] = lam
    np.fill_diagonal(C[:3, :3], lam + 2.0 * mu)
    C[3, 3] = C[4, 4] = C[5, 5] = mu
    return C



# 6. DESIGN OF EXPERIMENTS

def lhs(n, dimensions, rng):
    """Generate an n-point Latin hypercube sample in the unit hypercube."""
    if n < 1 or dimensions < 1:
        raise ValueError("n and dimensions must be positive integers.")
    sample = np.empty((n, dimensions), dtype=float)
    for j in range(dimensions):
        sample[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return sample


def doe(n_per_theta, seed, out_root):
    """Generate n_per_theta models for each of the two raster angles."""
    if n_per_theta < 1:
        raise ValueError("--n must be a positive integer.")

    rng = np.random.default_rng(seed)
    os.makedirs(out_root, exist_ok=True)
    rows = []

    for theta in (0, 45):
        samples = lhs(n_per_theta, 3, rng)
        for sample in samples:
            h = 1.0e-4 + 2.0e-4 * sample[0]
            phi = 0.1 + 0.9 * sample[1]
            temperature = T_MIN + (T_MAX - T_MIN) * sample[2]

            name = f"t{theta:02d}_{len(rows):03d}"
            params = gen(h, theta, phi, temperature, os.path.join(out_root, name))
            params["name"] = name
            rows.append(params)

    with open(os.path.join(out_root, "doe.json"), "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)

    return rows



# 7. STRENGTH ESTIMATION

STRENGTH = {
    # Solid PLA. Sn = 35 MPa: vendor X-Y strength 35 +/- 4 MPa (Bambu), consistent with
    # Sherrill & Bishay 2026 (about 33 MPa, grid at 100 %). Ss = 30 MPa: PLACEHOLDER.
    1: {"Sn": 35.0e6, "Ss": 30.0e6},
    # Layer boundary. Sn = 19 MPa: von Windheim et al. 2021 report UTS of 41.9-53.9 MPa
    # along the layers (XY) and 20.1-33.8 MPa across them (YZ). YZ/XY = 0.48-0.63,
    # so 0.55 x 35 MPa = 19 MPa. Ss = 15 MPa: PLACEHOLDER.
    2: {"Sn": 19.0e6, "Ss": 15.0e6},
}

LOAD_MODES = {
    "sigma_x": [1, 0, 0, 0, 0, 0],
    "sigma_y": [0, 1, 0, 0, 0, 0],
    "sigma_z": [0, 0, 1, 0, 0, 0],
    "tau_yz":  [0, 0, 0, 1, 0, 0],
    "tau_xz":  [0, 0, 0, 0, 1, 0],
    "tau_xy":  [0, 0, 0, 0, 0, 1],
}


def macro_strengths(stress_by_case, C, element_material):
    """
    Estimate first-ply/first-element failure using a maximum-component-stress rule.

    stress_by_case: six arrays, each (number_of_elements, 6), from the six unit
                    strain analyses.
    C:              homogenised 6x6 stiffness matrix.
    element_material: material ID for each element.
    """
    element_material = np.asarray(element_material, dtype=int)
    M = len(element_material)

    if len(stress_by_case) != 6:
        raise ValueError("Six local stress result arrays are required.")

    stress_arrays = [np.asarray(x, dtype=float) for x in stress_by_case]
    if any(x.shape != (M, 6) for x in stress_arrays):
        raise ValueError("Each local stress array must have shape (n_elements, 6).")

    capacities = np.zeros((M, 6), dtype=float)
    for material_id, properties in STRENGTH.items():
        selected = element_material == material_id
        capacities[selected, :3] = properties["Sn"]
        capacities[selected, 3:] = properties["Ss"]

    if np.any(capacities <= 0.0):
        raise ValueError("Missing or non-positive strength values for an element material.")

    compliance = np.linalg.inv(np.asarray(C, dtype=float))
    output = {}

    for mode, stress_direction in LOAD_MODES.items():
        unit_stress = np.asarray(stress_direction, dtype=float)
        macro_strain = compliance @ unit_stress

        local_stress = sum(
            macro_strain[q] * stress_arrays[q] for q in range(6)
        ) / EPS

        ratios = np.abs(local_stress) / capacities
        element_index, component_index = np.unravel_index(
            np.argmax(ratios), ratios.shape
        )
        maximum_ratio = float(ratios[element_index, component_index])

        if maximum_ratio <= 0.0:
            raise RuntimeError(f"Invalid failure index for load mode {mode}.")

        output[mode] = {
            "strength_Pa": float(1.0 / maximum_ratio),
            "critical_element": int(element_index + 1),
            "critical_material": int(element_material[element_index]),
            "critical_component": int(component_index + 1),
        }

    return output


def elem_materials(elements):
    """Return element material IDs in element order."""
    return np.asarray([material_id for _, material_id, _ in elements], dtype=int)


def test_strength():
    """Check the strength routine against a uniform uniaxial/shear stress state."""
    C = isotropic_C(E_BULK, NU_BULK)
    number_of_elements = 5
    element_material = np.ones(number_of_elements, dtype=int)
    stress_by_case = [
        np.tile(C[:, q] * EPS, (number_of_elements, 1))
        for q in range(6)
    ]

    results = macro_strengths(stress_by_case, C, element_material)
    passed = True

    for mode, result in results.items():
        expected = STRENGTH[1]["Sn"] if mode.startswith("sigma") else STRENGTH[1]["Ss"]
        actual = result["strength_Pa"]
        ok = math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-6)
        passed &= ok
        print(
            f"{mode:8s} -> {actual:.6e} Pa "
            f"(expected {expected:.6e} Pa) {'PASS' if ok else 'FAIL'}"
        )

    if not passed:
        raise RuntimeError("Strength sanity check failed.")


# 8. COMMAND-LINE INTERFACE

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    generate_parser = subparsers.add_parser("gen", help="build one RVE model")
    generate_parser.add_argument("--h", type=float, required=True, help="layer height [m]")
    generate_parser.add_argument("--theta", type=int, choices=[0, 45], required=True)
    generate_parser.add_argument("--phi", type=float, required=True, help="infill fraction (0, 1]")
    generate_parser.add_argument("--T", type=float, required=True, help="nozzle temperature [K]")
    generate_parser.add_argument("--out", required=True, help="output directory")

    test_parser = subparsers.add_parser("test", help="generate a nominally solid isotropic test RVE")
    test_parser.add_argument("--out", required=True, help="output directory")

    subparsers.add_parser("test-strength", help="run the strength-code sanity check")

    doe_parser = subparsers.add_parser("doe", help="generate a design-of-experiments batch")
    doe_parser.add_argument("--n", type=int, default=10, help="points per raster angle")
    doe_parser.add_argument("--seed", type=int, default=1)
    doe_parser.add_argument("--out", required=True, help="output directory")

    args = parser.parse_args()

    if args.cmd == "gen":
        result = gen(args.h, args.theta, args.phi, args.T, args.out)

    elif args.cmd == "test":
        # A 100% infill case is used as a geometry sanity check. Whether it is
        # truly fully solid must be confirmed from phi_real in params.json.
        result = gen(0.0002, 0, 1.0, T_MAX, args.out)
        print("Isotropic reference stiffness matrix [Pa]:")
        print(np.array2string(isotropic_C(E_BULK, NU_BULK), precision=3))
        print(f"Generated voxel infill fraction: {result['phi_real']:.6f}")
        if not math.isclose(result["phi_real"], 1.0, abs_tol=1e-12):
            print("WARNING: generated geometry is not fully solid; this is not a valid solid-block test.")

    elif args.cmd == "test-strength":
        test_strength()
        return

    elif args.cmd == "doe":
        results = doe(args.n, args.seed, args.out)
        print(f"{len(results)} models written to: {args.out}")
        return

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
