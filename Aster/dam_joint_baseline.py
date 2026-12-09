"""Cracking baseline for the dam, following Code_Aster's own dam-joint test SSNP142.

SSNP142 ("filling of a dam", share/aster/tests/ssnp142b.comm) is EDF's validation
case for the dam joint laws of R7.01.25: a dam on its ground with a layer of joint
elements at the contact, self-weight applied in full, the reservoir raised in
steps, solved dry and with water pressure in the joint. This module transfers that
recipe to the dam model and changes only what the dam forces:

* the joint layer replaces the linear springs at the wall / concrete-foundation
  contact (the contact is already meshed on both sides with matching triangles);
* volumes stay linear tetrahedra and the joints are prism (PENTA6) ``3D_JOINT``
  cells with ``JOINT_MECA_RUPT``, the element types of ssnp142b itself;
* nonlinear solver settings are those of ssnp142b.

Every departure from the test is listed in ``DEPARTURES`` and written into each
run's report. Nothing here is engineering-validated: a converged run shows how
this model responds, not that the dam is safe or unsafe.

Run from the Gairezi directory (PowerShell)::

    .venv\\Scripts\\python.exe -m Aster.dam_joint_baseline fixture
    .venv\\Scripts\\python.exe -m Aster.dam_joint_baseline run reference_dry --job <job directory>
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT_ROOT = ROOT / "Aster" / "results" / "dam_joint_baseline"
ARRAYS_NAME = "three_body_mesh_arrays.npz"
MANIFEST_NAME = "mesh_manifest.json"
CASE_NAME = "case.comm"
META_NAME = "joint_case.json"
STEPS_NAME = "joint_steps.npz"
STATUS_NAME = "joint_status.json"
REPORT_NAME = "joint_report.json"
# The app's stage: these cases in this order, summarised together in STAGE_REPORT_NAME.
STAGE_CASES = (("dry", "friction_configured_dry"), ("water_in_joint", "friction_configured_uplift"))
STAGE_REPORT_NAME = "joint_opening_report.json"
# R7.01.25, table "Valeur conseillee pour le barrage en beton".
RECOMMENDED_K_N_PA_PER_M = 3.0e12
RECOMMENDED_SIGM_MAX_PA = 5.0e4
# The same table gives 1 as the default rupture penalty; Code_Aster 17.4 requires it to be given.
RECOMMENDED_PENA_RUPTURE = 1.0
# ssnp142b.comm: zero tensile strength with this rupture penalty.
TEST_PENA_RUPTURE = 0.2
# R7.01.25, same table, for the friction law JOINT_MECA_FROT (the law of ssnp142d): friction
# coefficient 1 and a tangential hardening of (K_N + K_T) * 1e-6.
RECOMMENDED_FRICTION = 1.0
RECOMMENDED_PENA_TANG_FACTOR = 1.0e-6
# The table's default adhesion is 0, but a joint with no adhesion has no stiffness in its
# unloaded state and the first solve is singular (checked on the two-block case). ssnp142d
# uses 1000 Pa; with friction 1 that is a tensile strength of 1 kPa.
TEST_ADHESION_PA = 1000.0
# ssnp142d.comm hardens a sliding joint by a tenth of its tangential stiffness ("ecrouissage").
TEST_PENA_TANG_FACTOR = 0.1
# A joint that never breaks, for the control run (peak elastic contact tension is about 1 MPa).
UNBREAKABLE_SIGM_MAX_PA = 0.3e6
# Reservoir filling: weight alone at instant 1, then the head raised in equal steps.
FILL_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
# PROVISIONAL, not site data. Thermal expansion of concrete: the generic 1e-5 per kelvin used
# where no measurement exists.
PROVISIONAL_EXPANSION_PER_K = 1.0e-5
# Closure temperature of the wall: the temperature at which it is taken to be free of thermal
# stress. Set by the project owner on 12 November 2026; the project holds no construction record.
CLOSURE_TEMPERATURE_C = 16.0
# Lowest figure of the climate statistics for Nyanga quoted by the project owner (8 minimum,
# 26 maximum, degrees Celsius). It is an air temperature, so it bounds how cold the wall can get.
COLDEST_AIR_TEMPERATURE_C = 8.0
# Wall temperatures solved once the reservoir is full, from the closure temperature down to
# that figure. Each is about a minute of solving on the dam; three fit a ten-minute limit with
# water in the joint.
WALL_TEMPERATURES_C = (12.0, 10.0, COLDEST_AIR_TEMPERATURE_C)


def cooling_note(cooling: dict) -> str:
    """What the temperature load of a run is, and which of its inputs are not established."""
    return (
        "Temperature load, not part of ssnp142: once the reservoir is full the wall alone is cooled uniformly "
        f"through its thickness, in steps, from its closure temperature of {cooling['closure_temperature_c']:g} C "
        f"to {cooling['wall_temperatures_c'][-1]:g} C. The closure temperature is an input set by the project "
        "owner, not a construction record. Whether the wall as a whole reaches the lowest temperature is not "
        f"established. PROVISIONAL: the expansion coefficient ({cooling['expansion_per_k']:g} per kelvin) is the "
        "generic value for concrete. The foundation keeps its temperature and no gradient through the wall is "
        "applied.")


OPEN_TOLERANCE_M = 1.0e-6
MEMORY_LIMIT_MB = 8192

CASES = {
    "control": {
        "purpose": "Joint elements with the configured spring stiffness and a joint that cannot break: "
                   "must reproduce the elastic baseline, so the element swap itself changes nothing",
        "stiffness": "configured", "sigm_max_pa": UNBREAKABLE_SIGM_MAX_PA, "pena_rupture": RECOMMENDED_PENA_RUPTURE,
        "uplift": False},
    "reference_dry": {
        "purpose": "Code_Aster's recommended joint values for a concrete dam (R7.01.25), no water in the joint",
        "stiffness": RECOMMENDED_K_N_PA_PER_M, "sigm_max_pa": RECOMMENDED_SIGM_MAX_PA,
        "pena_rupture": RECOMMENDED_PENA_RUPTURE, "uplift": False},
    "reference_uplift": {
        "purpose": "Code_Aster's recommended joint values with water pressure in the joint, as ssnp142b",
        "stiffness": RECOMMENDED_K_N_PA_PER_M, "sigm_max_pa": RECOMMENDED_SIGM_MAX_PA,
        "pena_rupture": RECOMMENDED_PENA_RUPTURE, "uplift": True},
    "selected_dry": {
        "purpose": "Zero tensile strength as ssnp142b, with the stiffness configured in config.json, no water in the joint",
        "stiffness": "configured", "sigm_max_pa": 0.0, "pena_rupture": TEST_PENA_RUPTURE, "uplift": False},
    "selected_uplift": {
        "purpose": "Zero tensile strength as ssnp142b, configured stiffness, water pressure in the joint",
        "stiffness": "configured", "sigm_max_pa": 0.0, "pena_rupture": TEST_PENA_RUPTURE, "uplift": True},
    # The friction law of ssnp142d: no tension (zero adhesion) and Coulomb friction, so the shear a
    # closed contact carries falls continuously to zero as it opens.
    "friction_reference_dry": {
        "purpose": "Friction law with Code_Aster's recommended values for a concrete dam (R7.01.25), no water in the joint",
        "law": "JOINT_MECA_FROT", "stiffness": RECOMMENDED_K_N_PA_PER_M, "friction_coefficient": RECOMMENDED_FRICTION,
        "adhesion_pa": TEST_ADHESION_PA, "uplift": False},
    "friction_reference_uplift": {
        "purpose": "Friction law with Code_Aster's recommended values, water pressure in the joint",
        "law": "JOINT_MECA_FROT", "stiffness": RECOMMENDED_K_N_PA_PER_M, "friction_coefficient": RECOMMENDED_FRICTION,
        "adhesion_pa": TEST_ADHESION_PA, "uplift": True},
    "friction_configured_dry": {
        "purpose": "Friction law with the stiffness configured in config.json and the sliding hardening of "
                   "ssnp142d, no water in the joint",
        "law": "JOINT_MECA_FROT", "stiffness": "configured", "friction_coefficient": RECOMMENDED_FRICTION,
        "adhesion_pa": TEST_ADHESION_PA, "pena_tang_factor": TEST_PENA_TANG_FACTOR, "uplift": False},
    "friction_configured_uplift": {
        "purpose": "Friction law with the configured stiffness and the sliding hardening of ssnp142d, "
                   "water pressure in the joint",
        "law": "JOINT_MECA_FROT", "stiffness": "configured", "friction_coefficient": RECOMMENDED_FRICTION,
        "adhesion_pa": TEST_ADHESION_PA, "pena_tang_factor": TEST_PENA_TANG_FACTOR, "uplift": True},
    # Not part of ssnp142 and not run by the app: the two cases above, then the wall cooled at full reservoir.
    "friction_configured_dry_cooling": {
        "purpose": "As friction_configured_dry, then at full reservoir the wall cooled uniformly in steps below "
                   "its closure temperature (expansion coefficient PROVISIONAL, not site data)",
        "law": "JOINT_MECA_FROT", "stiffness": "configured", "friction_coefficient": RECOMMENDED_FRICTION,
        "adhesion_pa": TEST_ADHESION_PA, "pena_tang_factor": TEST_PENA_TANG_FACTOR, "uplift": False,
        "cooling": {"expansion_per_k": PROVISIONAL_EXPANSION_PER_K, "closure_temperature_c": CLOSURE_TEMPERATURE_C,
                    "wall_temperatures_c": list(WALL_TEMPERATURES_C)}},
    "friction_configured_uplift_cooling": {
        "purpose": "As friction_configured_uplift, then at full reservoir the wall cooled uniformly in steps below "
                   "its closure temperature (expansion coefficient PROVISIONAL, not site data)",
        "law": "JOINT_MECA_FROT", "stiffness": "configured", "friction_coefficient": RECOMMENDED_FRICTION,
        "adhesion_pa": TEST_ADHESION_PA, "pena_tang_factor": TEST_PENA_TANG_FACTOR, "uplift": True,
        "cooling": {"expansion_per_k": PROVISIONAL_EXPANSION_PER_K, "closure_temperature_c": CLOSURE_TEMPERATURE_C,
                    "wall_temperatures_c": list(WALL_TEMPERATURES_C)}},
}

DEPARTURES = (
    "Joint cells have zero thickness (the contact is meshed with coincident nodes); ssnp142b's are 1 mm thick. "
    "Their node order is set explicitly, so ORIE_FISSURE is not used.",
    "Weight alone is solved first, then the reservoir is raised in four equal steps of head; ssnp142b applies "
    "weight and the first water level in the same step. The weight is ramped up during that first instant "
    "(and is constant afterwards) so that Code_Aster's step cutting can reduce the increment; a constant "
    "weight, as in ssnp142b, makes a cut step identical to the full one.",
    "Each water level is its own STAT_NON_LINE call continuing the previous one, so a level that does not "
    "converge still leaves the earlier levels as results; ssnp142b uses one call.",
    "Water pressure in the joint varies across the base from reservoir head at the upstream edge to tailwater "
    "head at the downstream edge at each elevation; ssnp142b's varies along one axis to zero.",
    "The concrete foundation rests on the existing distributed bedrock springs, which still hold tension; "
    "ssnp142b's ground is a meshed block with a fixed boundary.",
    "The spring cells of the elastic baseline stay in the mesh file but are given no model, so they carry nothing.",
    "A wall with thickness steps is meshed in parts with horizontal joints between them. Those joints keep the "
    "linear springs of the elastic baseline, which hold tension; only the wall/foundation contact can open.",
    "Friction-law runs use the manual's friction coefficient of 1 with ssnp142d's adhesion of 1000 Pa "
    "(a 1 kPa tensile strength); the manual's default adhesion of 0 makes the first solve singular.",
)


class JointCaseError(RuntimeError):
    """The joint case cannot be prepared from these inputs."""


# ------------------------------------------------------------------ progress

# A cracking run that needs longer than this is not worth having (project decision, 11 Nov 2026).
MAXIMUM_TIME_LIMIT_S = 7200
_progress_log: Path | None = None
_progress_echo = False
_NEWTON_ROW = re.compile(r"^\|\s+(\d+)\s+[XE]?\s*\|\s*([0-9.]+E[+-]\d+)")
_STEP_LINE = re.compile(r"^DAM_JOINT_STEP (start|done|failed|outoftime) instant=(\S+)(?: seconds=(\S+))?")
_CUT_LINE = re.compile(r"^Instant de calcul:\s*(\S+) - Niveau de d.coupe:\s*(\d+)")


def set_progress_log(path: Path | None, echo: bool = False) -> None:
    """Append a timestamped line to ``path`` for every stage of a run (None switches it off).

    With ``echo`` the same lines go to standard output, which is the stage log when the app runs this.
    """
    global _progress_log, _progress_echo
    _progress_log, _progress_echo = path, echo


def progress(message: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {message}"
    if _progress_log is not None:
        with _progress_log.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    if _progress_echo:
        print(line, flush=True)


def progress_message(line: str, levels: dict) -> str | None:
    """What a line of Code_Aster's live output means for someone watching the run, or None."""
    line = line.strip()
    step = _STEP_LINE.match(line)
    if step:
        state, instant, seconds = step.group(1), float(step.group(2)), step.group(3)
        index = levels["instants"].index(instant)
        cooled = -(levels.get("temperature_change_k") or [0.0] * len(levels["instants"]))[index]
        label = f"level {index + 1} of {len(levels['instants'])} " + (
            f"(full reservoir, wall at {levels['wall_temperature_c'][index]:g} C, {cooled:g} K below closure)"
            if cooled else
            f"(reservoir at {levels['upstream_level_m'][index]:.2f} m, {levels['fill_fraction'][index]:.0%} of the head)")
        if state == "start":
            return f"Solving {label}" + (": self-weight only" if index == 0 else "")
        if state == "done":
            return f"Converged {label} in {float(seconds):.0f} s"
        if state == "outoftime":
            return f"Ran out of the time limit at {label}; the levels before it are kept"
        return f"Did NOT converge at {label}"
    cut = _CUT_LINE.match(line)
    if cut and int(cut.group(2)) > 1:
        return f"    step cut (depth {cut.group(2)}): trying up to instant {float(cut.group(1)):g}"
    row = _NEWTON_ROW.match(line)
    if row:
        return f"    Newton iteration {row.group(1)}: relative residual {float(row.group(2)):.1e} (target 1e-05)"
    return None


def _follow(path: Path, finished: threading.Event, levels: dict) -> None:
    """Copy the meaningful lines of the solver's live log into the progress log while it runs."""
    position, pending = 0, ""
    while True:
        last_pass = finished.is_set()
        if path.is_file():
            with path.open("r", encoding="utf-8", errors="replace") as stream:
                stream.seek(position)
                pending += stream.read()
                position = stream.tell()
            *lines, pending = pending.split("\n")
            for line in lines:
                message = progress_message(line, levels)
                if message:
                    progress(message)
        if last_pass:
            return
        finished.wait(1.0)


# ------------------------------------------------------------------ mesh

_TET_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def _body_nodes(arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    """Which nodes belong to wall/crest cells and which to foundation cells."""
    node_count = len(arrays["nodes"])
    in_wall = np.zeros(node_count, dtype=bool)
    in_foundation = np.zeros(node_count, dtype=bool)
    if "tetra4_concrete" in arrays:
        cells = np.asarray(arrays["tetra4_concrete"], dtype=np.int64)
        is_wall = np.asarray(arrays["concrete_body_ids"]) == 1
        in_wall[cells[is_wall]] = True
        in_foundation[cells[~is_wall]] = True
        return in_wall, in_foundation
    wall_keys = (
        "tetra4_wall", "hexa8_wall", "hexa20_wall",
        "tetra4_crest", "hexa8_crest", "hexa20_crest",
    )
    foundation_keys = ("tetra4_foundation", "hexa8_foundation", "hexa20_foundation")
    for key in wall_keys:
        if key in arrays:
            in_wall[np.asarray(arrays[key], dtype=np.int64)] = True
    for key in foundation_keys:
        if key in arrays:
            in_foundation[np.asarray(arrays[key], dtype=np.int64)] = True
    if not in_wall.any() or not in_foundation.any():
        raise JointCaseError("The mesh arrays do not identify wall and foundation volume cells")
    return in_wall, in_foundation


def contact_sides(arrays: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The baseline's matched contact triangles (wall side, other side) and which of them lie on the foundation.

    A wall with thickness steps is meshed in parts. The horizontal joints between the parts are
    listed with the wall/foundation contact, but have wall concrete on both sides.
    """
    nodes = np.asarray(arrays["nodes"], dtype=float)
    wall = np.asarray(arrays["joint_slave_tri3"], dtype=np.int64)
    other = np.asarray(arrays["joint_master_tri3"], dtype=np.int64)
    if wall.shape != other.shape or wall.ndim != 2 or wall.shape[1] != 3 or not len(wall):
        raise JointCaseError("The baseline mesh has no matched wall/foundation contact triangles")
    if not np.allclose(nodes[wall], nodes[other], atol=1e-9, rtol=0.0):
        raise JointCaseError("Wall and foundation contact triangles do not coincide vertex by vertex")
    in_wall, in_foundation = _body_nodes(arrays)
    # A mortar fill on the wall's steps is tied to the wall face it covers: wall on one side, fill on the other.
    in_fill = np.zeros(len(nodes), dtype=bool)
    if "tetra4_mortar" in arrays:
        in_fill[np.asarray(arrays["tetra4_mortar"], dtype=np.int64)] = True
    on_foundation = in_foundation[other].all(axis=1)
    beside_wall = other[~on_foundation]
    if not in_wall[wall].all() or not (in_wall[beside_wall].all(axis=1) | in_fill[beside_wall].all(axis=1)).all():
        raise JointCaseError("A wall contact triangle is not a face of a wall tetrahedron")
    if not on_foundation.any():
        raise JointCaseError("The baseline mesh has no matched wall/foundation contact triangles")
    return wall, other, on_foundation


def joint_cells(arrays: dict) -> np.ndarray:
    """One PENTA6 row per matched contact triangle: foundation triangle, then wall triangle.

    Code_Aster's 3D_JOINT reports an opening as a positive normal jump when the
    first triangle's right-hand normal points away from the second side (the same
    convention as Aster.automatic_cohesive, checked here by the two-block run).
    """
    nodes = np.asarray(arrays["nodes"], dtype=float)
    wall, other, on_foundation = contact_sides(arrays)
    wall, foundation = wall[on_foundation], other[on_foundation]
    if np.intersect1d(wall, foundation).size:
        raise JointCaseError("Wall and foundation contact triangles share nodes")
    a, b, c = (nodes[foundation[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    if "tetra4_concrete" in arrays:
        cells = np.asarray(arrays["tetra4_concrete"], dtype=np.int64)
        body = np.asarray(arrays["concrete_body_ids"])
        wall_cells = cells[body == 1]
        base = len(nodes) + 1

        def codes(triples: np.ndarray) -> np.ndarray:
            ordered = np.sort(triples, axis=1)
            return (ordered[:, 0] * base + ordered[:, 1]) * base + ordered[:, 2]

        face_codes = codes(wall_cells[:, _TET_FACES].reshape(-1, 3))
        order = np.argsort(face_codes, kind="stable")
        position = np.searchsorted(face_codes[order], codes(wall))
        if np.any(position >= len(order)) or np.any(
            face_codes[order][np.minimum(position, len(order) - 1)] != codes(wall)
        ):
            raise JointCaseError("A wall contact triangle is not a face of a wall tetrahedron")
        owners = wall_cells[order[position] // 4]
        toward_wall = nodes[owners].mean(axis=1) - (a + b + c) / 3.0
        flip = np.einsum("ij,ij->i", toward_wall, normal) > 0
    else:
        # A mixed HEXA/TETRA wall has triangulated quadrilateral seat faces rather
        # than one triangle owned by a tetrahedron. The bedrock foundation is
        # below those faces, so the joint normal must always point upward.
        flip = normal[:, 2] > 0.0
        if np.any(np.abs(normal[:, 2]) < 1.0e-10):
            raise JointCaseError(
                "A wall/foundation contact triangle has no vertical normal component"
            )
    foundation, wall = foundation.copy(), wall.copy()
    foundation[flip] = foundation[flip][:, [0, 2, 1]]
    wall[flip] = wall[flip][:, [0, 2, 1]]
    return np.hstack([foundation, wall])


def joint_geometry(arrays: dict, cells: np.ndarray) -> dict:
    """Area, centroid and unit normal (pointing from the foundation into the wall) of each joint cell."""
    nodes = np.asarray(arrays["nodes"], dtype=float)
    a, b, c = (nodes[cells[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2.0
    if np.any(area <= 0):
        raise JointCaseError("A contact triangle has no area")
    return {"area_m2": area, "centroid_m": (a + b + c) / 3.0, "normal": -cross / (2.0 * area[:, None])}


def configured_stiffness(arrays: dict) -> float:
    """The contact stiffness per area configured for the elastic baseline (N/m3), if it is the same in all directions."""
    coefficients = np.asarray(arrays["joint_coefficients_n_per_m3"], dtype=float)
    on_foundation = arrays.get("joint_on_foundation")
    if on_foundation is not None and len(on_foundation) == len(coefficients):
        coefficients = coefficients[np.asarray(on_foundation, dtype=bool)]
    values = np.unique(coefficients)
    if len(values) != 1 or not np.isfinite(values[0]) or values[0] <= 0:
        raise JointCaseError(
            "The configured wall/foundation spring stiffness differs by direction or location; "
            "a joint needs one normal and one tangential value")
    return float(values[0])


_SPRING_PAIR_KEYS = ("seg2_wall_foundation_springs", "wall_foundation_tributary_area_m2",
                     "interface_stiffness_n_per_m", "interface_names")


def with_joints(arrays: dict) -> dict:
    """The mesh arrays of a joint run: joint cells on the wall/foundation contact.

    Spring pairs between the parts of a stepped wall are kept, and are then the only spring pairs
    left: the pairs of the wall/foundation contact are replaced by the joint cells. The pairs that
    tie a mortar fill to the wall face it covers are kept in the same way.
    """
    result = {key: np.asarray(value) for key, value in arrays.items()}
    result["penta6_joints"] = joint_cells(arrays)
    result["joint_on_foundation"] = contact_sides(arrays)[2]
    pairs = np.asarray(arrays["seg2_wall_foundation_springs"], dtype=np.int64)
    internal = ~_body_nodes(arrays)[1][pairs].any(axis=1)
    result["internal_wall_joint_pairs"] = np.asarray(int(internal.sum()))
    if "tetra4_mortar" in result:
        fill_nodes = np.zeros(len(result["nodes"]), dtype=bool)
        fill_nodes[np.asarray(result["tetra4_mortar"], dtype=np.int64)] = True
        result["mortar_fill_tie_pairs"] = np.asarray(int((internal & fill_nodes[pairs].any(axis=1)).sum()))
        result["joint_on_mortar_fill"] = fill_nodes[np.asarray(arrays["joint_master_tri3"], dtype=np.int64)].all(axis=1)
    if internal.any():
        for key in _SPRING_PAIR_KEYS:
            if key in result:
                result[key] = result[key][internal]
    return result


def with_heel_joints(
    arrays: dict,
    target_xyz_m: np.ndarray | tuple[float, float, float],
    crack_length_m: float,
) -> dict:
    """Replace a short upstream-edge base patch centred on a tensile hotspot."""
    nodes = np.asarray(arrays["nodes"], dtype=float)
    result = {key: np.asarray(value) for key, value in arrays.items()}
    wall, unused, on_foundation = contact_sides(arrays)
    all_cells = joint_cells(arrays)
    foundation_contacts = np.flatnonzero(on_foundation)
    upstream = np.unique(
        np.concatenate(
            [
                np.asarray(arrays[key], dtype=np.int64).ravel()
                for key in ("tri3_upstream", "quad4_upstream")
                if key in arrays
            ]
        )
    )
    heel = np.any(np.isin(wall[on_foundation], upstream), axis=1)
    if not heel.any():
        raise JointCaseError("The wall/foundation contact has no upstream heel triangles")
    target = np.asarray(target_xyz_m, dtype=float)
    centroids = np.mean(nodes[wall[on_foundation]], axis=1)
    distance = np.linalg.norm(centroids - target, axis=1)
    local_heel = heel & (distance <= 0.5 * float(crack_length_m))
    if not local_heel.any():
        nearest = int(np.argmin(np.where(heel, distance, np.inf)))
        local_heel[nearest] = True
    result["penta6_joints"] = all_cells[local_heel]
    result["heel_joint_contact_rows"] = foundation_contacts[local_heel]
    pairs = np.asarray(arrays["seg2_wall_foundation_springs"], dtype=np.int64)
    keep_pairs = np.ones(len(pairs), dtype=bool)
    keep_pairs[np.asarray(foundation_contacts[local_heel], dtype=np.int64)] = False
    internal_pairs = ~_body_nodes(arrays)[1][pairs].any(axis=1)
    result["internal_wall_joint_pairs"] = np.asarray(
        int(np.count_nonzero(keep_pairs & internal_pairs))
    )
    for key in _SPRING_PAIR_KEYS:
        if key in result:
            result[key] = result[key][keep_pairs]
    return result


def with_heel_contact(
    arrays: dict,
    target_xyz_m: np.ndarray | tuple[float, float, float],
    crack_length_m: float,
) -> dict:
    """Keep the mesh split locally and define matching heel contact faces."""
    result = {key: np.asarray(value) for key, value in arrays.items()}
    nodes = np.asarray(arrays["nodes"], dtype=float)
    wall, other, on_foundation = contact_sides(arrays)
    foundation_contacts = np.flatnonzero(on_foundation)
    upstream = np.unique(
        np.concatenate(
            [
                np.asarray(arrays[key], dtype=np.int64).ravel()
                for key in ("tri3_upstream", "quad4_upstream")
                if key in arrays
            ]
        )
    )
    candidates = np.asarray(wall[on_foundation], dtype=np.int64)
    heel = np.any(np.isin(candidates, upstream), axis=1)
    target = np.asarray(target_xyz_m, dtype=float)
    centroids = nodes[candidates].mean(axis=1)
    distance = np.linalg.norm(centroids - target, axis=1)
    selected = heel & (distance <= 0.5 * float(crack_length_m))
    if not selected.any():
        nearest = int(np.argmin(np.where(heel, distance, np.inf)))
        selected[nearest] = True
    slave = candidates[selected]
    master = np.asarray(other[on_foundation][selected], dtype=np.int64)
    a, b, c = (nodes[master[:, column]] for column in range(3))
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2.0
    normal = -cross / (2.0 * area[:, None])
    flip = normal[:, 2] < 0.0
    normal[flip] *= -1.0
    pair_rows, pair_keys = [], {}
    normal_rows = []
    for slave_row, master_row, row_normal in zip(slave, master, normal):
        for wall_node, foundation_node in zip(slave_row, master_row):
            key = (int(wall_node), int(foundation_node))
            if key not in pair_keys:
                pair_keys[key] = len(pair_rows)
                pair_rows.append(key)
                normal_rows.append(row_normal)
    result["tri3_heel_wall"] = slave
    result["tri3_heel_foundation"] = master
    result["heel_contact_pairs"] = np.asarray(pair_rows, dtype=np.int64)
    result["heel_contact_normals"] = np.asarray(normal_rows, dtype=float)
    result["heel_joint_contact_rows"] = foundation_contacts[selected]
    result["controlled_crack_spring_rows"] = foundation_contacts[selected]
    result["compact_interface_spring_groups"] = np.asarray(False)
    return result


def upstream_heel_depth_mask(
    faces: np.ndarray,
    nodes_m: np.ndarray,
    upstream_nodes: np.ndarray,
    downstream_nodes: np.ndarray,
    depth_m: float,
) -> tuple[np.ndarray, float]:
    """Select base faces from the full upstream heel inward to a radial depth."""
    faces = np.asarray(faces, dtype=np.int64)
    nodes = np.asarray(nodes_m, dtype=float)
    depth = float(depth_m)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise JointCaseError("Upstream heel contact faces must be triangles")
    if not math.isfinite(depth) or depth < 0.0:
        raise JointCaseError("Heel crack depth must be finite and nonnegative")
    selected = np.zeros(len(faces), dtype=bool)
    if depth == 0.0:
        return selected, 0.0

    upstream = nodes[np.unique(np.asarray(upstream_nodes, dtype=np.int64)), :2]
    downstream = nodes[
        np.unique(np.asarray(downstream_nodes, dtype=np.int64)), :2
    ]
    if len(upstream) < 2 or not len(downstream):
        raise JointCaseError("Upstream heel depth needs both wall edge surfaces")

    upstream_mean = upstream.mean(axis=0)
    unused_u, singular, vh = np.linalg.svd(upstream - upstream_mean, full_matrices=False)
    vertex_depths = None
    is_curved = len(singular) > 1 and singular[1] > max(
        1.0e-9, singular[0] * 1.0e-6
    )
    if is_curved:
        try:
            centre, upstream_radius, misfit = _fit_circle(upstream)
            if misfit <= 0.05:
                vertex_depths = upstream_radius - np.linalg.norm(
                    nodes[faces, :2] - centre, axis=2
                )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            pass
    if vertex_depths is None:
        tangent = vh[0]
        normal = np.asarray([-tangent[1], tangent[0]], dtype=float)
        downstream_mean = downstream.mean(axis=0)
        if np.dot(downstream_mean - upstream_mean, normal) < 0.0:
            normal *= -1.0
        vertex_depths = np.einsum(
            "ijk,k->ij",
            nodes[faces, :2] - upstream_mean,
            normal,
        )

    tolerance = 1.0e-7
    maximum_depth = max(0.0, float(np.nanmax(vertex_depths)))
    if depth > maximum_depth + 1.0e-6:
        raise JointCaseError(
            "Heel crack depth "
            f"{depth:.6g} m exceeds the contact radial width "
            f"{maximum_depth:.6g} m"
        )
    selected = vertex_depths.min(axis=1) <= depth + tolerance
    if not selected.any():
        raise JointCaseError("Heel crack depth does not select any upstream contact faces")
    return selected, maximum_depth


def with_upstream_heel_depth_contact(arrays: dict, depth_m: float) -> dict:
    """Define one full-axis upstream heel crack with a radial depth control."""
    depth = float(depth_m)
    wall, other, on_foundation = contact_sides(arrays)
    wall_faces = np.asarray(wall[on_foundation], dtype=np.int64)
    master_faces = np.asarray(other[on_foundation], dtype=np.int64)
    if not len(wall_faces):
        raise JointCaseError("The controlled heel crack has no foundation contact faces")
    upstream = np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in ("tri3_upstream", "quad4_upstream")
        if key in arrays
    ])
    downstream = np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in ("tri3_downstream", "quad4_downstream")
        if key in arrays
    ])
    selected, maximum_depth = upstream_heel_depth_mask(
        wall_faces,
        arrays["nodes"],
        upstream,
        downstream,
        depth,
    )
    if depth == 0.0:
        selected_rows = np.empty(0, dtype=np.int64)
    else:
        selected_face_rows = np.flatnonzero(selected)
        spring_pairs = np.asarray(
            arrays["seg2_wall_foundation_springs"], dtype=np.int64
        ).reshape(-1, 2)
        spring_row_by_pair = {
            (int(pair[0]), int(pair[1])): row
            for row, pair in enumerate(spring_pairs)
        }
        mapped_rows = {
            spring_row_by_pair[pair]
            for face_row in selected_face_rows
            for pair in zip(
                wall_faces[face_row].tolist(),
                master_faces[face_row].tolist(),
            )
            if pair in spring_row_by_pair
        }
        selected_node_pairs = {
            tuple(map(int, pair))
            for face_row in selected_face_rows
            for pair in zip(
                wall_faces[face_row].tolist(),
                master_faces[face_row].tolist(),
            )
        }
        if len(mapped_rows) != len(selected_node_pairs):
            missing = sorted(
                selected_node_pairs - set(spring_row_by_pair)
            )
            raise JointCaseError(
                "Upstream heel selection cannot be mapped to base contact "
                f"springs; {len(missing)} selected node pairs are missing"
            )
        selected_rows = np.asarray(
            sorted(mapped_rows), dtype=np.int64
        )

    result = {key: np.asarray(value) for key, value in arrays.items()}
    slave = wall_faces[selected]
    master = master_faces[selected]
    result["tri3_controlled_crack_wall"] = slave
    result["tri3_controlled_crack_foundation"] = master
    result["controlled_crack_contact_rows"] = selected_rows
    result["heel_joint_contact_rows"] = selected_rows
    result["controlled_crack_spring_rows"] = selected_rows
    result["compact_interface_spring_groups"] = np.asarray(False)
    result["controlled_crack_depth_m"] = np.asarray(depth)
    result["controlled_crack_max_depth_m"] = np.asarray(maximum_depth)
    nodes = np.asarray(arrays["nodes"], dtype=float)
    if len(master):
        first, second, third = (nodes[master[:, column]] for column in range(3))
        cross = np.cross(second - first, third - first)
        area = np.linalg.norm(cross, axis=1) / 2.0
        if np.any(area <= 0.0):
            raise JointCaseError("Controlled heel crack contains a zero-area face")
        normals = -cross / (2.0 * area[:, None])
        flip = normals[:, 2] < 0.0
        normals[flip] *= -1.0
    else:
        normals = np.empty((0, 3), dtype=float)
    pair_rows, pair_keys = [], {}
    normal_rows = []
    for slave_row, master_row, row_normal in zip(slave, master, normals):
        for wall_node, foundation_node in zip(slave_row, master_row):
            key = (int(wall_node), int(foundation_node))
            if key not in pair_keys:
                pair_keys[key] = len(pair_rows)
                pair_rows.append(key)
                normal_rows.append(row_normal)
    result["controlled_crack_pairs"] = np.asarray(pair_rows, dtype=np.int64).reshape(-1, 2)
    result["controlled_crack_pair_normals"] = np.asarray(
        normal_rows, dtype=float
    ).reshape(-1, 3)
    result["tri3_heel_wall"] = result["tri3_controlled_crack_wall"]
    result["tri3_heel_foundation"] = result["tri3_controlled_crack_foundation"]
    result["heel_contact_pairs"] = result["controlled_crack_pairs"]
    result["heel_contact_normals"] = result["controlled_crack_pair_normals"]
    result["controlled_crack_pair_interfaces"] = np.full(
        len(result["controlled_crack_pairs"]), "upstream_heel", dtype=object
    )
    result["controlled_crack_pair_interface_ids"] = np.ones(
        len(result["controlled_crack_pairs"]), dtype=np.int64
    )
    result["controlled_crack_face_interfaces"] = np.full(
        len(result["tri3_heel_wall"]), "upstream_heel", dtype=object
    )
    result["controlled_crack_face_interface_ids"] = np.ones(
        len(result["tri3_heel_wall"]), dtype=np.int64
    )
    all_joint_cells = joint_cells(arrays)
    result["penta6_joints"] = all_joint_cells[selected]
    result["joint_parent_faces"] = np.arange(
        len(result["penta6_joints"]), dtype=np.int64
    )
    result["controlled_crack_unilateral_joints"] = np.asarray(True)
    result["controlled_crack_joint_cell_count"] = np.asarray(
        len(result["penta6_joints"])
    )
    result["tri3_controlled_crack_slave_faces"] = np.asarray(
        master, dtype=np.int64
    )
    result["controlled_crack_slave_interface_ids"] = np.ones(
        len(master), dtype=np.int64
    )
    result["controlled_crack_joint_cell_interface_ids"] = np.ones(
        len(result["penta6_joints"]), dtype=np.int64
    )
    return result


def vertical_crack_chainages(
    center_chainage_m: float,
    additional_count: int,
    spacing_m: float,
) -> np.ndarray:
    """Requested center crack plus symmetric additional pairs."""
    if (
        isinstance(additional_count, bool)
        or not isinstance(additional_count, (int, np.integer))
        or int(additional_count) < 0
        or int(additional_count) % 2
    ):
        raise JointCaseError(
            "Vertical crack count must be an even nonnegative integer"
        )
    center = float(center_chainage_m)
    spacing = float(spacing_m)
    if not math.isfinite(center):
        raise JointCaseError("Vertical crack chainage must be finite")
    if int(additional_count) and (
        not math.isfinite(spacing) or spacing <= 0.0
    ):
        raise JointCaseError(
            "Vertical crack spacing must be positive when additional "
            "cracks are configured"
        )
    if not math.isfinite(spacing) or spacing < 0.0:
        raise JointCaseError("Vertical crack spacing must be nonnegative")
    pairs = int(additional_count) // 2
    offsets = np.arange(-pairs, pairs + 1, dtype=float) * spacing
    return center + offsets


def lattice_axis_values(
    anchor: float,
    spacing: float,
    minimum: float,
    maximum: float,
) -> np.ndarray:
    """Evenly spaced axis values from a fixed anchor through the domain."""
    center = float(anchor)
    step = float(spacing)
    lower = float(minimum)
    upper = float(maximum)
    if not math.isfinite(center) or not math.isfinite(step):
        raise JointCaseError("Lattice anchor and spacing must be finite")
    if step <= 0.0:
        raise JointCaseError("Downstream lattice spacing must be positive")
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise JointCaseError("Lattice bounds must be finite and ordered")
    if center < lower - 1.0e-9 or center > upper + 1.0e-9:
        raise JointCaseError("Lattice anchor must lie inside the wall extent")
    negative = np.arange(
        math.floor((center - lower) / step),
        0,
        -1,
        dtype=float,
    ) * -step
    positive = np.arange(
        0,
        math.floor((upper - center) / step) + 1,
        dtype=float,
    ) * step
    return center + np.concatenate([negative, positive])


def downstream_wall_lattice_bounds(
    arrays: dict,
    *,
    reference_radius_m: float = 80.0,
) -> tuple[float, float, float, float]:
    nodes = np.asarray(arrays["nodes"], dtype=float)
    downstream = np.unique(np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in ("tri3_downstream", "quad4_downstream")
        if key in arrays
    ]))
    wall_nodes = np.unique(np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in (
            "hexa8_wall", "tetra4_wall", "hexa8_crest", "tetra4_crest"
        )
        if key in arrays and len(arrays[key])
    ]))
    if not len(downstream) or not len(wall_nodes):
        raise JointCaseError(
            "Downstream lattice needs downstream and wall mesh nodes"
        )
    chainage = float(reference_radius_m) * np.arctan2(
        nodes[downstream, 0], nodes[downstream, 1]
    )
    elevation = nodes[wall_nodes, 2]
    return (
        float(chainage.min()),
        float(chainage.max()),
        float(elevation.min()),
        float(elevation.max()),
    )


def _single_downstream_vertical_crack_faces(
    arrays: dict,
    chainage_m: float,
    depth_m: float,
    *,
    reference_radius_m: float = 80.0,
) -> dict:
    """Select native interior faces on the nearest exact radial wall station."""
    from Aster.mixed_topology import mixed_interior_faces, mixed_facet_normals

    requested_chainage = float(chainage_m)
    depth = float(depth_m)
    if not math.isfinite(requested_chainage):
        raise JointCaseError("Vertical crack chainage must be finite")
    if not math.isfinite(depth) or depth <= 0.0:
        raise JointCaseError("Vertical crack depth must be positive and finite")

    quads, quad_owners, triangles, tri_owners, unused = mixed_interior_faces(
        arrays
    )
    nodes = np.asarray(arrays["nodes"], dtype=float)
    planar_faces: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for kind, faces, owners in (
        ("quad", quads, quad_owners),
        ("tri", triangles, tri_owners),
    ):
        if not len(faces):
            continue
        points = nodes[faces]
        station = float(reference_radius_m) * np.arctan2(
            points[..., 0], points[..., 1]
        )
        spread = np.ptp(station, axis=1)
        planar = np.flatnonzero(spread <= 1.0e-6)
        for row in planar:
            planar_faces.append(
                (
                    kind,
                    np.asarray(faces[row], dtype=np.int64),
                    np.asarray(owners[row], dtype=np.int64),
                    float(station[row].mean()),
                )
            )
    if not planar_faces:
        raise JointCaseError("The wall has no exact radial interior face planes")
    planes = np.unique(
        np.round(
            np.asarray([row[3] for row in planar_faces], dtype=float),
            6,
        )
    )
    actual_chainage = float(planes[np.argmin(np.abs(planes - requested_chainage))])

    downstream = np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in ("tri3_downstream", "quad4_downstream")
        if key in arrays
    ])
    downstream_points = nodes[np.unique(downstream)]
    downstream_station = (
        float(reference_radius_m)
        * np.arctan2(
            downstream_points[:, 0],
            downstream_points[:, 1],
        )
    )
    station_downstream = downstream_points[
        np.abs(downstream_station - actual_chainage) <= 1.0e-5
    ]
    if not len(station_downstream):
        raise JointCaseError(
            "The snapped vertical crack plane has no downstream wall edge"
        )
    downstream_radius = float(
        np.median(np.linalg.norm(station_downstream[:, :2], axis=1))
    )

    selected_quads: list[np.ndarray] = []
    selected_quad_owners: list[np.ndarray] = []
    selected_tris: list[np.ndarray] = []
    selected_tri_owners: list[np.ndarray] = []
    for kind, face, owners, station in planar_faces:
        if abs(station - actual_chainage) > 1.0e-5:
            continue
        radial = np.linalg.norm(nodes[face, :2], axis=1)
        face_minimum_depth = float(radial.min() - downstream_radius)
        if face_minimum_depth > depth + 1.0e-7:
            continue
        if kind == "quad":
            selected_quads.append(face)
            selected_quad_owners.append(owners)
        else:
            selected_tris.append(face)
            selected_tri_owners.append(owners)
    if not selected_quads and not selected_tris:
        raise JointCaseError(
            "Vertical crack depth selects no interior wall faces"
        )

    quad = np.asarray(selected_quads, dtype=np.int64).reshape(-1, 4)
    tri = np.asarray(selected_tris, dtype=np.int64).reshape(-1, 3)
    quad_owner = np.asarray(selected_quad_owners, dtype=np.int64).reshape(-1, 2)
    tri_owner = np.asarray(selected_tri_owners, dtype=np.int64).reshape(-1, 2)
    normals = np.concatenate([
        mixed_facet_normals(nodes, quad)
        if len(quad)
        else np.empty((0, 3), dtype=float),
        mixed_facet_normals(nodes, tri)
        if len(tri)
        else np.empty((0, 3), dtype=float),
    ])
    return {
        "quads": quad,
        "quad_owners": quad_owner,
        "triangles": tri,
        "triangle_owners": tri_owner,
        "normals": normals,
        "requested_chainage_m": requested_chainage,
        "actual_chainage_m": actual_chainage,
        "chainage_snap_m": actual_chainage - requested_chainage,
        "depth_m": depth,
        "maximum_contact_depth_m": float(
            max(
                np.linalg.norm(nodes[face, :2], axis=1).max()
                - downstream_radius
                for face in list(quad) + list(tri)
            )
        ),
        "minimum_z_m": float(
            min(
                nodes[face, 2].min()
                for face in list(quad) + list(tri)
            )
        ),
        "maximum_z_m": float(
            max(
                nodes[face, 2].max()
                for face in list(quad) + list(tri)
            )
        ),
    }


def _single_downstream_horizontal_crack_faces(
    arrays: dict,
    elevation_m: float,
    radial_depth_m: float,
    *,
    reference_radius_m: float = 80.0,
    reference_chainage_m: float = 97.0,
    height_relative: bool = False,
) -> dict:
    """Select one nearest-elevation native face per downstream wall column."""
    from Aster.mixed_topology import mixed_interior_faces, mixed_facet_normals

    elevation = float(elevation_m)
    depth = float(radial_depth_m)
    if not math.isfinite(elevation):
        raise JointCaseError("Horizontal crack elevation must be finite")
    if not math.isfinite(depth) or depth <= 0.0:
        raise JointCaseError(
            "Horizontal crack radial depth must be positive and finite"
        )

    quads, quad_owners, triangles, triangle_owners, unused = (
        mixed_interior_faces(arrays)
    )
    nodes = np.asarray(arrays["nodes"], dtype=float)
    downstream = np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in ("tri3_downstream", "quad4_downstream")
        if key in arrays
    ])
    downstream_points = nodes[np.unique(downstream)]
    downstream_radius = float(
        np.median(np.linalg.norm(downstream_points[:, :2], axis=1))
    )

    selected_quads: list[np.ndarray] = []
    selected_quad_owners: list[np.ndarray] = []
    selected_triangles: list[np.ndarray] = []
    selected_triangle_owners: list[np.ndarray] = []
    candidate_records: list[tuple[
        str, np.ndarray, np.ndarray, np.ndarray, float
    ]] = []

    for kind, faces, owners in (
        ("quad", quads, quad_owners),
        ("tri", triangles, triangle_owners),
    ):
        if not len(faces):
            continue
        points = nodes[faces]
        face_normals = mixed_facet_normals(nodes, faces)
        chainage = (
            float(reference_radius_m)
            * np.arctan2(points[..., 0], points[..., 1])
        ).mean(axis=1)
        radial = np.linalg.norm(points[..., :2], axis=2)
        horizontal = np.abs(face_normals[:, 2]) >= 0.75
        eligible = (
            horizontal
            & (radial.min(axis=1) - downstream_radius <= depth + 1.0e-7)
        )
        for row in np.flatnonzero(eligible):
            candidate_records.append((
                kind,
                np.asarray(faces[row], dtype=np.int64),
                np.asarray(owners[row], dtype=np.int64),
                np.asarray(face_normals[row], dtype=float),
                float(points[row, :, 2].mean()),
            ))
    if not candidate_records:
        raise JointCaseError(
            "Horizontal crack limits select no native elevation interfaces"
        )

    columns: dict[tuple[float, float], list[tuple[
        str, np.ndarray, np.ndarray, np.ndarray, float
    ]]] = {}
    for record in candidate_records:
        face = record[1]
        points = nodes[face]
        centroid = points.mean(axis=0)
        face_chainage = (
            float(reference_radius_m)
            * math.atan2(float(centroid[0]), float(centroid[1]))
        )
        radial_minimum = float(
            np.linalg.norm(points[:, :2], axis=1).min()
        )
        key = (round(face_chainage, 5), round(radial_minimum, 5))
        columns.setdefault(key, []).append(record)

    chosen_rows: list[tuple[
        str, np.ndarray, np.ndarray, np.ndarray, float
    ]] = []
    reference_height_fraction: float | None = None
    if height_relative:
        column_records = [
            (
                chainage,
                sorted(
                    records,
                    key=lambda row: (
                        row[4],
                        tuple(sorted(map(int, row[1]))),
                    ),
                ),
            )
            for (chainage, unused_radial), records in columns.items()
        ]
        nearest_chainage = min(
            (row[0] for row in column_records),
            key=lambda value: abs(value - reference_chainage_m),
        )
        fractions = []
        for chainage, records in column_records:
            if abs(chainage - nearest_chainage) > 1.0e-5:
                continue
            chosen_position = min(
                range(len(records)),
                key=lambda index: (
                    abs(records[index][4] - elevation),
                    tuple(sorted(map(int, records[index][1]))),
                ),
            )
            fractions.append(
                chosen_position / (len(records) - 1)
                if len(records) > 1
                else 0.0
            )
        if not fractions:
            raise JointCaseError(
                "Height-relative crack reference has no native columns"
            )
        reference_height_fraction = float(np.median(fractions))
        for unused_chainage, records in column_records:
            chosen_position = int(round(
                reference_height_fraction * (len(records) - 1)
            ))
            chosen_rows.append(records[chosen_position])
    else:
        for records in columns.values():
            chosen_rows.append(min(
                records,
                key=lambda row: (
                    abs(row[4] - elevation),
                    tuple(sorted(map(int, row[1]))),
                ),
            ))

    for chosen in chosen_rows:
        kind, face, owners, normal, face_z = chosen
        if kind == "quad":
            selected_quads.append(face)
            selected_quad_owners.append(owners)
        else:
            selected_triangles.append(face)
            selected_triangle_owners.append(owners)

    quad = np.asarray(selected_quads, dtype=np.int64).reshape(-1, 4)
    triangle = np.asarray(selected_triangles, dtype=np.int64).reshape(-1, 3)
    quad_normals = np.asarray([
        normal
        for kind, face, owners, normal, face_z in chosen_rows
        if kind == "quad"
    ], dtype=float).reshape(-1, 3)
    triangle_normals = np.asarray([
        normal
        for kind, face, owners, normal, face_z in chosen_rows
        if kind == "tri"
    ], dtype=float).reshape(-1, 3)
    selected_faces = list(quad) + list(triangle)
    return {
        "quads": quad,
        "quad_owners": np.asarray(
            selected_quad_owners, dtype=np.int64
        ).reshape(-1, 2),
        "triangles": triangle,
        "triangle_owners": np.asarray(
            selected_triangle_owners, dtype=np.int64
        ).reshape(-1, 2),
        "normals": np.vstack([quad_normals, triangle_normals])
        if len(quad_normals) or len(triangle_normals)
        else np.empty((0, 3), dtype=float),
        "requested_elevation_m": elevation,
        "height_relative": bool(height_relative),
        "reference_chainage_m": float(reference_chainage_m),
        "reference_height_fraction": reference_height_fraction,
        "minimum_actual_elevation_m": float(
            min(nodes[face, 2].min() for face in selected_faces)
        ),
        "maximum_actual_elevation_m": float(
            max(nodes[face, 2].max() for face in selected_faces)
        ),
        "mean_actual_elevation_m": float(
            np.mean([
                nodes[face, 2].mean() for face in selected_faces
            ])
        ),
        "maximum_contact_depth_m": float(
            max(
                np.linalg.norm(nodes[face, :2], axis=1).max()
                - downstream_radius
                for face in selected_faces
            )
        ),
        "depth_m": depth,
    }


def downstream_vertical_crack_faces(
    arrays: dict,
    chainage_m: float,
    depth_m: float,
    additional_count: int = 0,
    spacing_m: float = 0.0,
    *,
    reference_radius_m: float = 80.0,
) -> dict:
    """Select all symmetric vertical crack planes, snapping each independently."""
    requested = vertical_crack_chainages(
        chainage_m,
        additional_count,
        spacing_m,
    )
    selections = [
        _single_downstream_vertical_crack_faces(
            arrays,
            value,
            depth_m,
            reference_radius_m=reference_radius_m,
        )
        for value in requested
    ]
    actual = np.asarray(
        [selection["actual_chainage_m"] for selection in selections],
        dtype=float,
    )
    if len(np.unique(np.round(actual, 6))) != len(actual):
        raise JointCaseError(
            "Multiple requested vertical cracks snap to the same native "
            "mesh interface"
        )
    quads, quad_owners, quad_planes = [], [], []
    triangles, triangle_owners, triangle_planes = [], [], []
    quad_normals, triangle_normals = [], []
    for plane_index, selection in enumerate(selections):
        quad = np.asarray(selection["quads"], dtype=np.int64)
        tri = np.asarray(selection["triangles"], dtype=np.int64)
        quad_count = len(quad)
        quad_planes.extend([plane_index] * quad_count)
        triangle_planes.extend([plane_index] * len(tri))
        quad_normals.extend(selection["normals"][:quad_count])
        triangle_normals.extend(selection["normals"][quad_count:])
        if quad_count:
            quads.extend(quad)
            quad_owners.extend(selection["quad_owners"])
        if len(tri):
            triangles.extend(tri)
            triangle_owners.extend(selection["triangle_owners"])
    quad_faces = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    triangle_faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    return {
        "quads": quad_faces,
        "quad_owners": np.asarray(
            quad_owners, dtype=np.int64
        ).reshape(-1, 2),
        "triangles": triangle_faces,
        "triangle_owners": np.asarray(
            triangle_owners, dtype=np.int64
        ).reshape(-1, 2),
        "normals": np.asarray(
            quad_normals + triangle_normals, dtype=float
        ).reshape(-1, 3),
        "quad_plane_indices": np.asarray(
            quad_planes, dtype=np.int64
        ),
        "triangle_plane_indices": np.asarray(
            triangle_planes, dtype=np.int64
        ),
        "requested_chainages_m": requested,
        "actual_chainages_m": actual,
        "chainage_snaps_m": np.asarray([
            selection["chainage_snap_m"] for selection in selections
        ], dtype=float),
        "requested_chainage_m": float(chainage_m),
        "additional_count": int(additional_count),
        "spacing_m": float(spacing_m),
        "actual_chainage_m": float(
            actual[len(actual) // 2]
        ),
        "chainage_snap_m": float(
            selections[len(selections) // 2]["chainage_snap_m"]
        ),
        "depth_m": float(depth_m),
        "maximum_contact_depth_m": float(max(
            selection["maximum_contact_depth_m"]
            for selection in selections
        )),
        "minimum_z_m": float(min(
            selection["minimum_z_m"] for selection in selections
        )),
        "maximum_z_m": float(max(
            selection["maximum_z_m"] for selection in selections
        )),
        "native_face_counts": np.asarray([
            len(selection["quads"]) + len(selection["triangles"])
            for selection in selections
        ], dtype=np.int64),
    }


def _deduplicate_facet_rows(
    faces: np.ndarray,
    owners: np.ndarray,
    line_indices: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    width = faces.shape[1]
    retained: list[int] = []
    seen: set[tuple[int, ...]] = set()
    for row, face in enumerate(faces):
        key = tuple(sorted(map(int, face)))
        if key in seen:
            continue
        seen.add(key)
        retained.append(row)
    indexes = np.asarray(retained, dtype=np.int64)
    return (
        faces[indexes].reshape(-1, width),
        owners[indexes].reshape(-1, 2),
        line_indices[indexes],
        normals[indexes].reshape(-1, 3),
    )


def downstream_z_contour_crack_faces(
    arrays: dict,
    elevation_m: float,
    radial_depth_m: float,
    *,
    reference_radius_m: float = 80.0,
) -> dict:
    selected = _single_downstream_horizontal_crack_faces(
        arrays,
        elevation_m,
        radial_depth_m,
        reference_radius_m=reference_radius_m,
        reference_chainage_m=97.0,
        height_relative=True,
    )
    face_count = len(selected["quads"]) + len(selected["triangles"])
    return {
        **selected,
        "quad_line_indices": np.zeros(
            len(selected["quads"]), dtype=np.int64
        ),
        "triangle_line_indices": np.zeros(
            len(selected["triangles"]), dtype=np.int64
        ),
        "line_orientations": np.asarray(["z_contour"], dtype=object),
        "line_indices_within_orientation": np.asarray([0], dtype=np.int64),
        "requested_chainages_m": np.empty(0, dtype=float),
        "actual_chainages_m": np.empty(0, dtype=float),
        "requested_chainage_m": 97.0,
        "actual_chainage_m": 97.0,
        "chainage_snaps_m": np.empty(0, dtype=float),
        "chainage_snap_m": 0.0,
        "requested_elevations_m": np.asarray(
            [float(elevation_m)], dtype=float
        ),
        "minimum_actual_elevations_m": np.asarray(
            [selected["minimum_actual_elevation_m"]], dtype=float
        ),
        "maximum_actual_elevations_m": np.asarray(
            [selected["maximum_actual_elevation_m"]], dtype=float
        ),
        "mean_actual_elevations_m": np.asarray(
            [selected["mean_actual_elevation_m"]], dtype=float
        ),
        "minimum_z_m": float(selected["minimum_actual_elevation_m"]),
        "maximum_z_m": float(selected["maximum_actual_elevation_m"]),
        "native_face_counts": np.asarray([face_count], dtype=np.int64),
        "spacing_m": 0.0,
        "additional_count": 0,
        "z_contour": True,
        "height_relative": True,
        "reference_height_fraction": selected[
            "reference_height_fraction"
        ],
    }


def downstream_wall_lattice_faces(
    arrays: dict,
    depth_m: float,
    spacing_m: float,
    *,
    chainage_anchor_m: float = 97.0,
    elevation_anchor_m: float = -20.0,
    reference_radius_m: float = 80.0,
) -> dict:
    """Select vertical and horizontal lines through the full downstream wall."""
    minimum_chainage, maximum_chainage, minimum_z, maximum_z = (
        downstream_wall_lattice_bounds(
            arrays,
            reference_radius_m=reference_radius_m,
        )
    )
    requested_chainages = lattice_axis_values(
        chainage_anchor_m,
        spacing_m,
        minimum_chainage,
        maximum_chainage,
    )
    requested_elevations = lattice_axis_values(
        elevation_anchor_m,
        spacing_m,
        minimum_z,
        maximum_z,
    )
    vertical_selections = [
        _single_downstream_vertical_crack_faces(
            arrays,
            value,
            depth_m,
            reference_radius_m=reference_radius_m,
        )
        for value in requested_chainages
    ]
    actual_chainages = np.asarray(
        [value["actual_chainage_m"] for value in vertical_selections],
        dtype=float,
    )
    if len(np.unique(np.round(actual_chainages, 6))) != len(actual_chainages):
        raise JointCaseError(
            "Multiple downstream lattice chainages snap to the same native "
            "mesh interface"
        )
    horizontal_selections = [
        _single_downstream_horizontal_crack_faces(
            arrays,
            value,
            depth_m,
            reference_radius_m=reference_radius_m,
        )
        for value in requested_elevations
    ]

    selections = [
        *vertical_selections,
        *horizontal_selections,
    ]
    orientations = [
        *(("vertical", index) for index in range(len(vertical_selections))),
        *(("horizontal", index) for index in range(len(horizontal_selections))),
    ]
    quads, quad_owners, quad_lines = [], [], []
    triangles, triangle_owners, triangle_lines = [], [], []
    quad_normals, triangle_normals = [], []
    for line_index, (selection, unused_orientation) in enumerate(
        zip(selections, orientations)
    ):
        quad = np.asarray(selection["quads"], dtype=np.int64)
        tri = np.asarray(selection["triangles"], dtype=np.int64)
        quad_count = len(quad)
        quad_lines.extend([line_index] * quad_count)
        triangle_lines.extend([line_index] * len(tri))
        quad_normals.extend(selection["normals"][:quad_count])
        triangle_normals.extend(selection["normals"][quad_count:])
        if quad_count:
            quads.extend(quad)
            quad_owners.extend(selection["quad_owners"])
        if len(tri):
            triangles.extend(tri)
            triangle_owners.extend(selection["triangle_owners"])
    quad_result = _deduplicate_facet_rows(
        np.asarray(quads, dtype=np.int64).reshape(-1, 4),
        np.asarray(quad_owners, dtype=np.int64).reshape(-1, 2),
        np.asarray(quad_lines, dtype=np.int64),
        np.asarray(quad_normals, dtype=float).reshape(-1, 3),
    )
    triangle_result = _deduplicate_facet_rows(
        np.asarray(triangles, dtype=np.int64).reshape(-1, 3),
        np.asarray(triangle_owners, dtype=np.int64).reshape(-1, 2),
        np.asarray(triangle_lines, dtype=np.int64),
        np.asarray(triangle_normals, dtype=float).reshape(-1, 3),
    )
    native_face_counts = np.zeros(len(selections), dtype=np.int64)
    for face_lines in (quad_result[2], triangle_result[2]):
        native_face_counts += np.bincount(
            face_lines, minlength=len(selections)
        )
    return {
        "quads": quad_result[0],
        "quad_owners": quad_result[1],
        "triangles": triangle_result[0],
        "triangle_owners": triangle_result[1],
        "normals": np.asarray(
            [*quad_result[3], *triangle_result[3]], dtype=float
        ).reshape(-1, 3),
        "quad_line_indices": quad_result[2],
        "triangle_line_indices": triangle_result[2],
        "line_orientations": np.asarray([
            orientation for orientation, unused in orientations
        ], dtype=object),
        "line_indices_within_orientation": np.asarray([
            index for unused, index in orientations
        ], dtype=np.int64),
        "requested_chainages_m": requested_chainages,
        "actual_chainages_m": actual_chainages,
        "requested_chainage_m": float(chainage_anchor_m),
        "actual_chainage_m": float(
            actual_chainages[len(actual_chainages) // 2]
        ),
        "chainage_snaps_m": np.asarray([
            selection["chainage_snap_m"]
            for selection in vertical_selections
        ], dtype=float),
        "chainage_snap_m": float(
            vertical_selections[
                len(vertical_selections) // 2
            ]["chainage_snap_m"]
        ),
        "requested_elevations_m": requested_elevations,
        "minimum_actual_elevations_m": np.asarray([
            selection["minimum_actual_elevation_m"]
            for selection in horizontal_selections
        ], dtype=float),
        "maximum_actual_elevations_m": np.asarray([
            selection["maximum_actual_elevation_m"]
            for selection in horizontal_selections
        ], dtype=float),
        "mean_actual_elevations_m": np.asarray([
            selection["mean_actual_elevation_m"]
            for selection in horizontal_selections
        ], dtype=float),
        "native_face_counts": native_face_counts,
        "spacing_m": float(spacing_m),
        "additional_count": 0,
        "depth_m": float(depth_m),
        "maximum_contact_depth_m": float(max(
            selection["maximum_contact_depth_m"]
            for selection in selections
        )),
        "minimum_chainage_m": minimum_chainage,
        "maximum_chainage_m": maximum_chainage,
        "minimum_z_m": minimum_z,
        "maximum_z_m": maximum_z,
    }


def downstream_wall_all_element_faces(
    arrays: dict,
    depth_m: float,
) -> dict:
    """Select every interior wall facet reached from the downstream face."""
    from Aster.mixed_topology import mixed_interior_faces, mixed_facet_normals

    depth = float(depth_m)
    if not math.isfinite(depth) or depth <= 0.0:
        raise JointCaseError(
            "All-edge downstream cracking requires positive radial depth"
        )
    nodes = np.asarray(arrays["nodes"], dtype=float)
    downstream = np.unique(np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in ("tri3_downstream", "quad4_downstream")
        if key in arrays
    ]))
    downstream_radius = float(
        np.median(np.linalg.norm(nodes[downstream, :2], axis=1))
    )
    quads, quad_owners, triangles, triangle_owners, unused = (
        mixed_interior_faces(arrays)
    )
    selected_quads, selected_quad_owners = [], []
    selected_triangles, selected_triangle_owners = [], []
    for faces, owners, quad_kind in (
        (quads, quad_owners, True),
        (triangles, triangle_owners, False),
    ):
        if not len(faces):
            continue
        radial = np.linalg.norm(nodes[faces, :2], axis=2)
        # A face belongs to the strip when it lies in, or crosses, its
        # downstream boundary at the configured depth.
        selected = radial.min(axis=1) - downstream_radius <= depth + 1.0e-7
        rows = np.asarray(faces, dtype=np.int64)[selected]
        owner_rows = np.asarray(owners, dtype=np.int64)[selected]
        if quad_kind:
            selected_quads = rows
            selected_quad_owners = owner_rows
        else:
            selected_triangles = rows
            selected_triangle_owners = owner_rows
    quad = np.asarray(selected_quads, dtype=np.int64).reshape(-1, 4)
    triangle = np.asarray(selected_triangles, dtype=np.int64).reshape(-1, 3)
    normals = np.vstack([
        mixed_facet_normals(nodes, quad)
        if len(quad)
        else np.empty((0, 3), dtype=float),
        mixed_facet_normals(nodes, triangle)
        if len(triangle)
        else np.empty((0, 3), dtype=float),
    ])
    all_faces = list(quad) + list(triangle)
    if not all_faces:
        raise JointCaseError(
            "All-edge cracking selects no interior wall element interfaces"
        )
    return {
        "quads": quad,
        "quad_owners": np.asarray(
            selected_quad_owners, dtype=np.int64
        ).reshape(-1, 2),
        "triangles": triangle,
        "triangle_owners": np.asarray(
            selected_triangle_owners, dtype=np.int64
        ).reshape(-1, 2),
        "normals": normals,
        "quad_line_indices": np.zeros(len(quad), dtype=np.int64),
        "triangle_line_indices": np.zeros(len(triangle), dtype=np.int64),
        "line_orientations": np.asarray(["all_edges"], dtype=object),
        "line_indices_within_orientation": np.asarray([0], dtype=np.int64),
        "requested_chainages_m": np.empty(0, dtype=float),
        "actual_chainages_m": np.empty(0, dtype=float),
        "requested_chainage_m": 97.0,
        "actual_chainage_m": 97.0,
        "chainage_snaps_m": np.empty(0, dtype=float),
        "chainage_snap_m": 0.0,
        "requested_elevations_m": np.empty(0, dtype=float),
        "minimum_actual_elevations_m": np.empty(0, dtype=float),
        "maximum_actual_elevations_m": np.empty(0, dtype=float),
        "mean_actual_elevations_m": np.empty(0, dtype=float),
        "native_face_counts": np.asarray(
            [len(quad) + len(triangle)], dtype=np.int64
        ),
        "spacing_m": 0.0,
        "additional_count": 0,
        "depth_m": depth,
        "maximum_contact_depth_m": float(max(
            np.linalg.norm(nodes[face, :2], axis=1).max()
            - downstream_radius
            for face in all_faces
        )),
        "minimum_z_m": float(min(
            nodes[face, 2].min() for face in all_faces
        )),
        "maximum_z_m": float(max(
            nodes[face, 2].max() for face in all_faces
        )),
        "all_edges": True,
    }


def controlled_crack_omits_bedrock_faces(
    wall_region_joint_ids: tuple[int, ...] | list[int] = (),
) -> bool:
    """Bedrock face groups are redundant only for 3D_JOINT wall cracks."""
    return not bool(wall_region_joint_ids)


def _remap_surface_faces(
    faces: np.ndarray,
    original: dict,
    changed: dict,
    body_keys: tuple[str, ...],
) -> np.ndarray:
    """Remap matched contact triangles through split concrete cell rows."""
    rows_by_key: list[tuple[np.ndarray, np.ndarray]] = []
    candidates: dict[int, list[tuple[np.ndarray, np.ndarray, int]]] = {}
    for key in body_keys:
        if key not in original or key not in changed:
            continue
        width = 8 if key.startswith("hexa") else 4
        source = np.asarray(original[key], dtype=np.int64).reshape(-1, width)
        target = np.asarray(changed[key], dtype=np.int64).reshape(-1, width)
        if len(source) != len(target):
            raise JointCaseError(
                f"Split changed the number of {key} cells"
            )
        for row_index, (source_row, target_row) in enumerate(zip(source, target)):
            rows_by_key.append((source_row, target_row))
            for node in np.unique(source_row):
                candidates.setdefault(int(node), []).append(
                    (source_row, target_row, row_index)
                )
    remapped = []
    for face in np.asarray(faces, dtype=np.int64).reshape(-1, 3):
        possible = candidates.get(int(face[0]), ())
        matching = None
        wanted = set(map(int, face))
        for source_row, target_row, unused in possible:
            if not wanted.issubset(set(map(int, source_row))):
                continue
            mapping = {
                int(source): int(target)
                for source, target in zip(source_row, target_row)
            }
            mapped = np.asarray(
                [mapping[int(node)] for node in face], dtype=np.int64
            )
            if matching is None or tuple(map(int, mapped)) < tuple(
                map(int, matching)
            ):
                matching = mapped
        if matching is None:
            raise JointCaseError(
                "Controlled contact face cannot be remapped after crack split"
            )
        remapped.append(matching)
    return np.asarray(remapped, dtype=np.int64).reshape(-1, 3)


def with_vertical_downstream_crack(
    arrays: dict,
    chainage_m: float,
    depth_m: float,
    *,
    youngs_modulus_pa: float,
    poisson_ratio: float,
    element_size_m: float,
    prescribed_opening_m: float,
    additional_count: int = 0,
    spacing_m: float = 0.0,
    lattice_enabled: bool = False,
    all_edges_enabled: bool = False,
    z_contour_enabled: bool = False,
    wall_region_joint_ids: tuple[int, ...] | list[int] = (),
    elevation_m: float = -20.0,
    elevation_anchor_m: float = -20.0,
    reference_radius_m: float = 80.0,
) -> dict:
    """Split and weakly reconnect a downstream-starting vertical wall crack."""
    from Aster.automatic_cohesive import (
        integrate_joint_faces,
        relieve_neighbourhoods,
        split_for_joints,
    )
    from Aster.wall_regions import downstream_wall_region_joint_faces

    selected = (
        downstream_wall_all_element_faces(arrays, depth_m)
        if all_edges_enabled
        else
        downstream_wall_region_joint_faces(
            arrays,
            list(wall_region_joint_ids),
            depth_m,
        )
        if wall_region_joint_ids
        else
        downstream_z_contour_crack_faces(
            arrays,
            elevation_m,
            depth_m,
            reference_radius_m=reference_radius_m,
        )
        if z_contour_enabled
        else
        downstream_wall_lattice_faces(
            arrays,
            depth_m,
            spacing_m,
            chainage_anchor_m=chainage_m,
            elevation_anchor_m=elevation_anchor_m,
            reference_radius_m=reference_radius_m,
        )
        if lattice_enabled
        else downstream_vertical_crack_faces(
            arrays,
            chainage_m,
            depth_m,
            additional_count,
            spacing_m,
            reference_radius_m=reference_radius_m,
        )
    )
    existing_pairs = np.asarray(
        arrays.get(
            "heel_contact_pairs",
            np.empty((0, 2), dtype=np.int64),
        ),
        dtype=np.int64,
    ).reshape(-1, 2)
    existing_normals = np.asarray(
        arrays.get(
            "heel_contact_normals",
            np.empty((0, 3), dtype=float),
        ),
        dtype=float,
    ).reshape(-1, 3)
    existing_normal_by_source = {
        int(pair[0]): normal
        for pair, normal in zip(existing_pairs, existing_normals)
    }
    existing_wall_faces = np.asarray(
        arrays.get(
            "tri3_heel_wall",
            np.empty((0, 3), dtype=np.int64),
        ),
        dtype=np.int64,
    ).reshape(-1, 3)
    existing_foundation_faces = np.asarray(
        arrays.get(
            "tri3_heel_foundation",
            np.empty((0, 3), dtype=np.int64),
        ),
        dtype=np.int64,
    ).reshape(-1, 3)
    existing_selected_rows = set(
        np.asarray(
            arrays.get(
                "controlled_crack_spring_rows",
                np.empty(0, dtype=np.int64),
            ),
            dtype=np.int64,
        ).tolist()
    )
    split = split_for_joints(
        arrays,
        {"quad": selected["quads"], "tri": selected["triangles"]},
    )
    integrate_joint_faces(split)
    relieve_neighbourhoods(
        split,
        loaded_tri_keys=(
            "tri3_upstream",
            "tri3_downstream",
            "tri3_crest",
        ),
    )
    split_arrays = split["arrays"]
    quad_joints = np.asarray(
        split.get("quad_joints", np.empty((0, 8), dtype=np.int64)),
        dtype=np.int64,
    ).reshape(-1, 8)
    tri_joints = np.asarray(
        split.get("tri_joints", np.empty((0, 6), dtype=np.int64)),
        dtype=np.int64,
    ).reshape(-1, 6)
    if not len(quad_joints) and not len(tri_joints):
        raise JointCaseError("Vertical crack split produced no paired faces")

    old_nodes = np.asarray(arrays["nodes"], dtype=float)
    old_to_copies: dict[int, np.ndarray] = {}
    source_ids = np.asarray(split_arrays["source_node_ids"], dtype=np.int64)
    selected_source_nodes = np.concatenate([
        selected["quads"].ravel(),
        selected["triangles"].ravel(),
    ])
    for source in np.unique(selected_source_nodes):
        copies = np.flatnonzero(source_ids == int(source) + 1)
        if len(copies):
            old_to_copies[int(source)] = copies
    opening_base_pairs: list[tuple[int, int]] = []
    opening_base_normals: list[np.ndarray] = []

    original_pairs = np.asarray(
        split_arrays["seg2_wall_foundation_springs"], dtype=np.int64
    )
    original_areas = np.asarray(
        split_arrays["wall_foundation_tributary_area_m2"], dtype=float
    )
    original_stiffness = np.asarray(
        split_arrays["interface_stiffness_n_per_m"], dtype=float
    )
    original_names = np.asarray(split_arrays["interface_names"])
    rebuilt_pairs, rebuilt_areas, rebuilt_stiffness, rebuilt_names = (
        [],
        [],
        [],
        [],
    )
    selected_rows: list[int] = []
    selected_pairs: list[tuple[int, int]] = []
    selected_normals: list[np.ndarray] = []
    for original_row, (pair, area, stiffness, name) in enumerate(zip(
        original_pairs, original_areas, original_stiffness, original_names
    )):
        wall_copies = old_to_copies.get(int(pair[0]), np.asarray([pair[0]]))
        if len(wall_copies) == 1:
            rebuilt_pairs.append(np.asarray(pair, dtype=np.int64))
            rebuilt_areas.append(float(area))
            rebuilt_stiffness.append(np.asarray(stiffness, dtype=float))
            rebuilt_names.append(str(name))
            if original_row in existing_selected_rows:
                source_normal = existing_normal_by_source.get(
                    int(pair[0]),
                    np.asarray([0.0, 0.0, 1.0], dtype=float),
                )
                selected_rows.append(len(rebuilt_pairs) - 1)
                selected_pairs.append(tuple(map(int, pair)))
                selected_normals.append(np.asarray(source_normal, dtype=float))
            continue
        for wall_copy in wall_copies:
            rebuilt_pair = np.asarray(
                [int(wall_copy), int(pair[1])], dtype=np.int64
            )
            rebuilt_pairs.append(rebuilt_pair)
            rebuilt_areas.append(float(area) / len(wall_copies))
            rebuilt_stiffness.append(
                np.asarray(stiffness, dtype=float) / len(wall_copies)
            )
            rebuilt_names.append(str(name))
            if original_row in existing_selected_rows:
                source_normal = existing_normal_by_source.get(
                    int(pair[0]),
                    np.asarray([0.0, 0.0, 1.0], dtype=float),
                )
                selected_rows.append(len(rebuilt_pairs) - 1)
                selected_pairs.append(tuple(map(int, rebuilt_pair)))
                selected_normals.append(np.asarray(source_normal, dtype=float))

    pairs: list[tuple[int, int]] = []
    pair_normals: list[np.ndarray] = []
    pair_areas: dict[tuple[int, int], float] = {}
    first_faces: list[np.ndarray] = []
    second_faces: list[np.ndarray] = []
    normal_values = np.asarray(selected["normals"], dtype=float)
    face_plane_indices = np.concatenate([
        np.asarray(
            selected.get(
                "quad_line_indices",
                selected.get("quad_plane_indices", ())
            ),
            dtype=np.int64,
        ),
        np.asarray(
            selected.get(
                "triangle_line_indices",
                selected.get("triangle_plane_indices", ())
            ),
            dtype=np.int64,
        ),
    ])
    node_normals: dict[int, np.ndarray] = {}
    pair_plane_indices: dict[tuple[int, int], int] = {}
    selected_row = 0
    for face_row, joint in enumerate(
        list(quad_joints) + list(tri_joints)
    ):
        width = 4 if face_row < len(quad_joints) else 3
        first = np.asarray(joint[:width], dtype=np.int64)
        second = np.asarray(joint[width:], dtype=np.int64)
        first_faces.append(first)
        second_faces.append(second)
        area = (
            0.5
            * (
                np.linalg.norm(
                    np.cross(
                        split_arrays["nodes"][first[1]]
                        - split_arrays["nodes"][first[0]],
                        split_arrays["nodes"][first[2]]
                        - split_arrays["nodes"][first[0]],
                    )
                )
                + (
                    np.linalg.norm(
                        np.cross(
                            split_arrays["nodes"][first[2]]
                            - split_arrays["nodes"][first[0]],
                            split_arrays["nodes"][first[3]]
                            - split_arrays["nodes"][first[0]],
                        )
                    )
                    if width == 4
                    else 0.0
                )
            )
        )
        normal = normal_values[face_row]
        plane_index = int(face_plane_indices[face_row])
        for node_pair in zip(first, second):
            key = tuple(map(int, node_pair))
            pair_areas[key] = pair_areas.get(key, 0.0) + float(area) / width
            node_normals.setdefault(key[0], np.asarray(normal, dtype=float))
            pair_plane_indices[key] = plane_index
        selected_row += 1

    for key in sorted(pair_areas):
        pairs.append(key)
        pair_normals.append(node_normals[key[0]])
        selected_pairs.append(key)
        selected_normals.append(np.asarray(node_normals[key[0]], dtype=float))

    if wall_region_joint_ids:
        base_areas = np.asarray(
            original_areas, dtype=float
        ).reshape(-1)
        base_stiffness = np.asarray(
            original_stiffness, dtype=float
        ).reshape(-1, 3)
        supported = (
            np.isfinite(base_areas)
            & (base_areas > 0.0)
            & np.isfinite(base_stiffness).all(axis=1)
        )
        if not np.any(supported):
            raise JointCaseError(
                "Vertical region springs require positive foundation "
                "tributary areas"
            )
        stiffness_per_area = np.median(
            base_stiffness[supported] / base_areas[supported, None],
            axis=0,
        )
        if not np.isfinite(stiffness_per_area).all() or np.any(
            stiffness_per_area <= 0.0
        ):
            raise JointCaseError(
                "Vertical region spring stiffness density is invalid"
            )
        for pair in pairs:
            area = float(pair_areas[pair])
            if not math.isfinite(area) or area <= 0.0:
                raise JointCaseError(
                    "Vertical region spring has no positive tributary area"
                )
            joint_id = int(pair_plane_indices[pair]) + 1
            rebuilt_pairs.append(np.asarray(pair, dtype=np.int64))
            rebuilt_areas.append(area)
            rebuilt_stiffness.append(
                np.asarray(area * stiffness_per_area, dtype=float)
            )
            rebuilt_names.append(f"wall_region_joint_{joint_id}")
            selected_rows.append(len(rebuilt_pairs) - 1)

    tip_max_stiffness = max(
        np.asarray(rebuilt_stiffness, dtype=float).max(initial=1.0),
        1.0,
    )
    for original, copy in np.asarray(
        split_arrays.get("tie_node_pairs", np.empty((0, 2), dtype=np.int64)),
        dtype=np.int64,
    ):
        rebuilt_pairs.append(np.asarray([original, copy], dtype=np.int64))
        rebuilt_areas.append(0.0)
        rebuilt_stiffness.append(np.full(3, tip_max_stiffness, dtype=float))
        rebuilt_names.append("vertical_crack_tip_tie")

    split_arrays["nodes"] = np.asarray(split_arrays["nodes"], dtype=float).copy()
    split_arrays["seg2_wall_foundation_springs"] = np.asarray(
        rebuilt_pairs, dtype=np.int64
    )
    split_arrays["wall_foundation_tributary_area_m2"] = np.asarray(
        rebuilt_areas, dtype=float
    )
    split_arrays["interface_stiffness_n_per_m"] = np.asarray(
        rebuilt_stiffness, dtype=float
    )
    split_arrays["interface_names"] = np.asarray(
        rebuilt_names, dtype=object
    )
    split_arrays["controlled_crack_spring_rows"] = np.asarray(
        selected_rows, dtype=np.int64
    )
    split_arrays["controlled_crack_contact_rows"] = np.asarray(
        selected_rows, dtype=np.int64
    )
    split_arrays["compact_interface_spring_groups"] = np.asarray(False)

    triangle_first, triangle_second = [], []
    for face_index, (first, second) in enumerate(
        zip(first_faces, second_faces)
    ):
        if len(first) == 4:
            indexes = ((0, 1, 2), (0, 2, 3))
        else:
            indexes = ((0, 1, 2),)
        for triangle_indexes in indexes:
            triangle_first.append(first[list(triangle_indexes)])
            triangle_second.append(second[list(triangle_indexes)])
    remapped_existing_wall_faces = _remap_surface_faces(
        existing_wall_faces,
        arrays,
        split_arrays,
        (
            "hexa8_wall", "hexa20_wall", "tetra4_wall",
            "hexa8_crest", "hexa20_crest", "tetra4_crest",
        ),
    )
    remapped_existing_foundation_faces = _remap_surface_faces(
        existing_foundation_faces,
        arrays,
        split_arrays,
        ("hexa8_foundation", "hexa20_foundation", "tetra4_foundation"),
    )
    opening_base_pair_rows: dict[tuple[int, int], np.ndarray] = {}
    for original_wall_face, original_foundation_face, wall_face, foundation_face in zip(
        existing_wall_faces,
        existing_foundation_faces,
        remapped_existing_wall_faces,
        remapped_existing_foundation_faces,
    ):
        for original_wall, original_foundation, wall_node, foundation_node in zip(
            original_wall_face,
            original_foundation_face,
            wall_face,
            foundation_face,
        ):
            normal = existing_normal_by_source.get(
                int(original_wall),
                np.asarray([0.0, 0.0, 1.0], dtype=float),
            )
            pair = (int(wall_node), int(foundation_node))
            opening_base_pair_rows.setdefault(
                pair, np.asarray(normal, dtype=float)
            )
    opening_base_pairs = list(sorted(opening_base_pair_rows))
    opening_base_normals = [
        opening_base_pair_rows[pair] for pair in opening_base_pairs
    ]
    split_arrays["tri3_controlled_crack_display_wall"] = np.vstack([
        remapped_existing_wall_faces,
        np.asarray(triangle_first, dtype=np.int64).reshape(-1, 3),
    ])
    split_arrays["tri3_controlled_crack_display_foundation"] = np.vstack([
        remapped_existing_foundation_faces,
        np.asarray(triangle_second, dtype=np.int64).reshape(-1, 3),
    ])
    split_arrays["tri3_heel_wall"] = remapped_existing_wall_faces
    split_arrays["tri3_heel_foundation"] = (
        remapped_existing_foundation_faces
    )
    split_arrays["heel_contact_pairs"] = np.asarray(
        opening_base_pairs + pairs, dtype=np.int64
    ).reshape(-1, 2)
    split_arrays["heel_contact_normals"] = np.asarray(
        opening_base_normals + pair_normals, dtype=float
    ).reshape(-1, 3)
    line_sources = (
        list(zip(
            selected.get("line_orientations", ()),
            selected.get("line_indices_within_orientation", ()),
        ))
        if (
            lattice_enabled
            or z_contour_enabled
            or all_edges_enabled
            or wall_region_joint_ids
        )
        else [
            ("vertical", int(index))
            for index in range(
                len(selected.get("actual_chainages_m", ()))
            )
        ]
    )
    line_names = np.asarray([
        (
            f"downstream_{orientation}_{line_index + 1}"
            if (
                lattice_enabled
                or z_contour_enabled
                or all_edges_enabled
                or wall_region_joint_ids
            )
            else f"vertical_downstream_{line_index + 2}"
        )
        for orientation, line_index in line_sources
    ], dtype=object)
    split_arrays["controlled_crack_pair_interfaces"] = np.asarray(
        [
            *("upstream_heel" for _ in opening_base_pairs),
            *(
                str(line_names[pair_plane_indices[pair]])
                for pair in pairs
            ),
        ],
        dtype=object,
    )
    split_arrays["controlled_crack_pair_interface_ids"] = np.asarray(
        [
            *(1 for _ in opening_base_pairs),
            *(2 + pair_plane_indices[pair] for pair in pairs),
        ],
        dtype=np.int64,
    )
    face_interface_ids = []
    for face_row, first in enumerate(first_faces):
        face_interface_ids.extend(
            [2 + int(face_plane_indices[face_row])]
            * (2 if len(first) == 4 else 1)
        )
    split_arrays["controlled_crack_face_interfaces"] = np.asarray(
        [
            *(str(value) for value in arrays.get(
                "controlled_crack_face_interfaces",
                np.full(len(existing_wall_faces), "upstream_heel", dtype=object),
            )),
            *(
                str(line_names[interface_id - 2])
                for interface_id in face_interface_ids
            ),
        ],
        dtype=object,
    )
    split_arrays["controlled_crack_face_interface_ids"] = np.asarray(
        [
            *(int(value) for value in arrays.get(
                "controlled_crack_face_interface_ids",
                np.ones(len(existing_wall_faces), dtype=np.int64),
            )),
            *face_interface_ids,
        ],
        dtype=np.int64,
    )
    split_arrays["tri3_controlled_crack_slave_faces"] = np.asarray(
        split_arrays["tri3_controlled_crack_display_foundation"],
        dtype=np.int64,
    )
    split_arrays["controlled_crack_slave_interface_ids"] = np.asarray(
        split_arrays["controlled_crack_face_interface_ids"],
        dtype=np.int64,
    )
    quad_joint_interface_ids = [
        2 + int(face_plane_indices[index])
        for index in range(len(quad_joints))
    ]
    tri_joint_interface_ids = [
        2 + int(face_plane_indices[len(quad_joints) + index])
        for index in range(len(tri_joints))
    ]
    if len(remapped_existing_wall_faces):
        contact_arrays = dict(split_arrays)
        contact_arrays["joint_slave_tri3"] = remapped_existing_wall_faces
        contact_arrays["joint_master_tri3"] = (
            remapped_existing_foundation_faces
        )
        heel_joints = joint_cells(contact_arrays)
        regional_joints = np.asarray(
            split_arrays.get(
                "penta6_joints", np.empty((0, 6), dtype=np.int64)
            ),
            dtype=np.int64,
        ).reshape(-1, 6)
        split_arrays["penta6_joints"] = np.vstack([
            regional_joints,
            heel_joints,
        ])
        split_arrays["joint_parent_faces"] = np.arange(
            len(split_arrays.get("hexa8_joints", ()))
            + len(split_arrays["penta6_joints"]),
            dtype=np.int64,
        )
    split_arrays["controlled_crack_joint_cell_interface_ids"] = np.asarray([
        *quad_joint_interface_ids,
        *tri_joint_interface_ids,
        *(1 for _ in range(
            len(split_arrays.get("penta6_joints", ()))
            - len(tri_joints)
        )),
    ], dtype=np.int64)
    split_arrays["controlled_crack_face_stress_pa"] = np.empty(0, dtype=float)
    split_arrays["controlled_crack_all_edges_enabled"] = np.asarray(
        all_edges_enabled
    )
    split_arrays["controlled_crack_z_contour_enabled"] = np.asarray(
        z_contour_enabled
    )
    split_arrays["controlled_crack_wall_region_joint_ids"] = np.asarray(
        selected.get("selected_joint_ids", ()), dtype=np.int64
    )
    split_arrays["controlled_crack_prescribed_opening_m"] = np.asarray(
        prescribed_opening_m, dtype=float
    )
    if z_contour_enabled:
        split_arrays["controlled_crack_reference_height_fraction"] = (
            np.asarray(selected["reference_height_fraction"], dtype=float)
        )
    split_arrays["controlled_crack_unilateral_joints"] = np.asarray(True)
    split_arrays["controlled_crack_omit_redundant_bedrock_faces"] = np.asarray(
        False
    )
    split_arrays["controlled_crack_neighbourhood_relief_copies"] = np.asarray(
        split.get("relief_copies", 0)
    )
    split_arrays["controlled_crack_joint_cell_count"] = np.asarray(
        len(split_arrays.get("hexa8_joints", ()))
        + len(split_arrays.get("penta6_joints", ()))
    )
    split_arrays["controlled_crack_depth_m"] = np.asarray(depth_m)
    split_arrays["controlled_crack_chainage_m"] = np.asarray(
        selected["actual_chainage_m"]
    )
    if "requested_chainages_m" in selected:
        split_arrays["controlled_crack_requested_chainages_m"] = np.asarray(
            selected["requested_chainages_m"], dtype=float
        )
        split_arrays["controlled_crack_actual_chainages_m"] = np.asarray(
            selected["actual_chainages_m"], dtype=float
        )
        split_arrays["controlled_crack_chainage_snaps_m"] = np.asarray(
            selected["chainage_snaps_m"], dtype=float
        )
    if "requested_elevations_m" in selected:
        split_arrays["controlled_crack_requested_elevations_m"] = np.asarray(
            selected["requested_elevations_m"], dtype=float
        )
        split_arrays["controlled_crack_actual_minimum_elevations_m"] = (
            np.asarray(selected["minimum_actual_elevations_m"], dtype=float)
        )
        split_arrays["controlled_crack_actual_maximum_elevations_m"] = (
            np.asarray(selected["maximum_actual_elevations_m"], dtype=float)
        )
        split_arrays["controlled_crack_actual_mean_elevations_m"] = (
            np.asarray(selected["mean_actual_elevations_m"], dtype=float)
        )
        split_arrays["controlled_crack_line_orientations"] = np.asarray(
            selected["line_orientations"], dtype=object
        )
        split_arrays["controlled_crack_line_indices"] = np.asarray(
            selected["line_indices_within_orientation"], dtype=np.int64
        )
    split_arrays["controlled_crack_lattice_enabled"] = np.asarray(
        lattice_enabled
    )
    split_arrays["controlled_crack_native_face_counts"] = np.asarray(
        selected["native_face_counts"], dtype=np.int64
    )
    split_arrays["controlled_crack_additional_count"] = np.asarray(
        selected["additional_count"], dtype=np.int64
    )
    split_arrays["controlled_crack_spacing_m"] = np.asarray(
        selected["spacing_m"], dtype=float
    )
    split_arrays["controlled_crack_requested_chainage_m"] = np.asarray(
        selected["requested_chainage_m"]
    )
    split_arrays["controlled_crack_chainage_snap_m"] = np.asarray(
        selected["chainage_snap_m"]
    )
    split_arrays["controlled_crack_max_depth_m"] = np.asarray(
        selected["maximum_contact_depth_m"]
    )
    split_arrays["controlled_crack_minimum_z_m"] = np.asarray(
        selected["minimum_z_m"]
    )
    split_arrays["controlled_crack_maximum_z_m"] = np.asarray(
        selected["maximum_z_m"]
    )
    split_arrays["controlled_crack_face_count"] = np.asarray(
        len(selected["quads"]) + len(selected["triangles"]),
        dtype=np.int64,
    )
    volume_blocks = [
        np.asarray(split_arrays[key], dtype=np.int64)
        for key in (
            "hexa8_wall", "tetra4_wall", "hexa8_crest", "tetra4_crest"
        )
        if key in split_arrays and len(split_arrays[key])
    ]
    incident: dict[int, list[int]] = {}
    volume_cells: list[np.ndarray] = []
    for block in volume_blocks:
        for cell in block:
            cell_row = np.asarray(cell, dtype=np.int64)
            cell_id = len(volume_cells)
            volume_cells.append(cell_row)
            for node in np.unique(cell_row):
                incident.setdefault(int(node), []).append(cell_id)
    volume_points = np.asarray(split_arrays["nodes"], dtype=float)
    for key, width in (
        ("tri3_upstream", 3),
        ("tri3_downstream", 3),
        ("tri3_crest", 3),
        ("quad4_upstream", 4),
        ("quad4_downstream", 4),
        ("quad4_crest", 4),
    ):
        if key not in split_arrays:
            continue
        faces = np.asarray(
            split_arrays[key], dtype=np.int64
        ).reshape(-1, width)
        oriented = faces.copy()
        for row, face in enumerate(faces):
            candidates = set(incident.get(int(face[0]), ()))
            for node in face[1:]:
                candidates.intersection_update(incident.get(int(node), ()))
            if len(candidates) != 1:
                raise JointCaseError(
                    f"Loaded {key} face {row} has "
                    f"{len(candidates)} split wall owners"
                )
            owner = volume_cells[next(iter(candidates))]
            point_rows = volume_points[face]
            normal = np.cross(
                point_rows[1] - point_rows[0],
                point_rows[2] - point_rows[0],
            )
            toward_owner = (
                volume_points[owner].mean(axis=0)
                - point_rows.mean(axis=0)
            )
            if np.dot(normal, toward_owner) > 0.0:
                oriented[row] = (
                    face[[0, 2, 1]]
                    if width == 3
                    else face[[0, 3, 2, 1]]
                )
        split_arrays[key] = oriented
    return split_arrays


def connected_upstream_tensile_band(
    faces: np.ndarray,
    face_stress_pa: np.ndarray,
    nodes_m: np.ndarray,
    upstream_nodes: np.ndarray,
    threshold_pa: float,
    peak_xyz_m: np.ndarray | tuple[float, float, float],
) -> np.ndarray:
    """Connected upstream contact faces above a tensile limit containing the peak-nearest face."""
    faces = np.asarray(faces, dtype=np.int64)
    stress = np.asarray(face_stress_pa, dtype=float)
    nodes = np.asarray(nodes_m, dtype=float)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or stress.shape != (len(faces),)
        or not np.isfinite(stress).all()
    ):
        raise JointCaseError("Tensile-band faces and stresses must be complete and finite")
    eligible = (
        (stress >= float(threshold_pa))
        & np.any(np.isin(faces, np.asarray(upstream_nodes, dtype=np.int64)), axis=1)
    )
    if not eligible.any():
        raise JointCaseError("No upstream base-contact faces meet the tensile threshold")
    centroids = nodes[faces].mean(axis=1)
    distances = np.linalg.norm(
        centroids - np.asarray(peak_xyz_m, dtype=float), axis=1
    )
    peak_row = int(np.argmin(np.where(eligible, distances, np.inf)))
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for row in np.flatnonzero(eligible):
        face = faces[row]
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(int(row))
    selected = {peak_row}
    pending = [peak_row]
    while pending:
        face = faces[pending.pop()]
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            for neighbor in edge_faces.get(tuple(sorted((int(a), int(b)))), ()):
                if neighbor not in selected:
                    selected.add(neighbor)
                    pending.append(neighbor)
    mask = np.zeros(len(faces), dtype=bool)
    mask[list(selected)] = True
    return mask


def with_controlled_tensile_band_contact(
    arrays: dict,
    wall_cell_stress_pa: np.ndarray,
    wall_tetra_cell_stress_pa: np.ndarray,
    tensile_threshold_pa: float,
    peak_xyz_m: np.ndarray | tuple[float, float, float],
) -> dict:
    """Select a connected upstream base-contact band above a baseline stress limit."""
    threshold = float(tensile_threshold_pa)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise JointCaseError("Controlled crack tensile threshold must be positive and finite")
    wall, other, on_foundation = contact_sides(arrays)
    foundation_rows = np.flatnonzero(on_foundation)
    wall_faces = np.asarray(wall[on_foundation], dtype=np.int64)
    master_faces = np.asarray(other[on_foundation], dtype=np.int64)
    if not len(wall_faces):
        raise JointCaseError("The controlled crack has no foundation contact faces")

    wall_cells = np.asarray(
        arrays["hexa20_wall"] if "hexa20_wall" in arrays else arrays["hexa8_wall"],
        dtype=np.int64,
    )
    wall_tetra = np.asarray(
        arrays.get("tetra4_wall", np.empty((0, 4), dtype=np.int64)),
        dtype=np.int64,
    )
    stress_blocks = (
        (wall_cells, np.asarray(wall_cell_stress_pa, dtype=float)),
        (wall_tetra, np.asarray(wall_tetra_cell_stress_pa, dtype=float)),
    )
    node_cells: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    owner_index = 0
    for cells, stresses in stress_blocks:
        if len(cells) != len(stresses):
            raise JointCaseError(
                "Controlled crack cell stress does not match its wall cell block"
            )
        for cell, tensor in zip(cells, stresses):
            if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
                raise JointCaseError("Controlled crack wall stress is incomplete or nonfinite")
            for node in np.unique(cell):
                node_cells.setdefault(int(node), []).append(
                    (owner_index, cell, tensor)
                )
            owner_index += 1

    face_stress = np.full(len(wall_faces), np.nan)
    for row, face in enumerate(wall_faces):
        candidates = set(entry[0] for entry in node_cells.get(int(face[0]), ()))
        for node in face[1:]:
            candidates.intersection_update(
                entry[0] for entry in node_cells.get(int(node), ())
            )
        owners = [
            tensor
            for owner, cell, tensor in node_cells.get(int(face[0]), ())
            if owner in candidates
        ]
        if not owners:
            raise JointCaseError(
                f"Controlled crack contact face {int(foundation_rows[row])} "
                "has no adjacent wall cell"
            )
        face_stress[row] = max(
            float(np.linalg.eigvalsh(tensor)[-1]) for tensor in owners
        )
    upstream = np.unique(
        np.concatenate([
            np.asarray(arrays[key], dtype=np.int64).ravel()
            for key in ("tri3_upstream", "quad4_upstream")
            if key in arrays
        ])
    )
    selected = connected_upstream_tensile_band(
        wall_faces,
        face_stress,
        arrays["nodes"],
        upstream,
        threshold,
        peak_xyz_m,
    )
    contact_rows = foundation_rows[selected]
    if (
        not len(contact_rows)
        or int(contact_rows.max())
        >= len(arrays["seg2_wall_foundation_springs"])
    ):
        raise JointCaseError(
            "Controlled crack selection cannot be mapped to base contact springs"
        )
    result = {key: np.asarray(value) for key, value in arrays.items()}
    result["tri3_controlled_crack_wall"] = wall_faces[selected]
    result["tri3_controlled_crack_foundation"] = master_faces[selected]
    result["controlled_crack_contact_rows"] = contact_rows
    result["heel_joint_contact_rows"] = contact_rows
    result["controlled_crack_spring_rows"] = contact_rows
    result["compact_interface_spring_groups"] = np.asarray(False)
    result["controlled_crack_face_stress_pa"] = face_stress[selected]
    result["controlled_crack_threshold_pa"] = np.asarray(threshold)
    result["controlled_crack_all_base_face_stress_pa"] = face_stress
    nodes = np.asarray(arrays["nodes"], dtype=float)
    slave, master = wall_faces[selected], master_faces[selected]
    first, second, third = (nodes[master[:, column]] for column in range(3))
    cross = np.cross(second - first, third - first)
    area = np.linalg.norm(cross, axis=1) / 2.0
    if np.any(area <= 0.0):
        raise JointCaseError("Controlled crack contains a zero-area face")
    normals = -cross / (2.0 * area[:, None])
    flip = normals[:, 2] < 0.0
    normals[flip] *= -1.0
    pair_rows, pair_keys = [], {}
    normal_rows = []
    for slave_row, master_row, row_normal in zip(slave, master, normals):
        for wall_node, foundation_node in zip(slave_row, master_row):
            key = (int(wall_node), int(foundation_node))
            if key not in pair_keys:
                pair_keys[key] = len(pair_rows)
                pair_rows.append(key)
                normal_rows.append(row_normal)
    result["controlled_crack_pairs"] = np.asarray(pair_rows, dtype=np.int64)
    result["controlled_crack_pair_normals"] = np.asarray(normal_rows, dtype=float)
    result["tri3_heel_wall"] = result["tri3_controlled_crack_wall"]
    result["tri3_heel_foundation"] = result["tri3_controlled_crack_foundation"]
    result["heel_contact_pairs"] = result["controlled_crack_pairs"]
    result["heel_contact_normals"] = result["controlled_crack_pair_normals"]
    return result


def internal_joint_spring_lines(arrays: dict) -> list[str]:
    """Case-file lines giving the springs between the parts of a stepped wall their baseline stiffness.

    ``arrays`` are those of the joint run (see with_joints). The group names follow
    Aster.convert_three_body_to_med: one group per spring, or one per stiffness value when compact.
    """
    groups: dict[tuple, list[str]] = {}
    for row, stiffness in enumerate(np.asarray(arrays["interface_stiffness_n_per_m"], dtype=float)):
        groups.setdefault(tuple(float(value) for value in stiffness), []).append(f"SPR_WF_{row:05d}")
    compact = bool(arrays.get("compact_spring_groups", False))
    lines = []
    for index, (value, names) in enumerate(groups.items()):
        group = f"K_IF_{index:05d}" if compact else names[0] if len(names) == 1 else tuple(names)
        lines.append(f"        _F(GROUP_MA={group!r}, REPERE='GLOBAL', CARA='K_T_D_L', "
                     f"VALE=({value[0]:.12g}, {value[1]:.12g}, {value[2]:.12g})),")
    return lines


# ------------------------------------------------------------------ water in the joint

def _fit_circle(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    matrix = np.column_stack([2 * points, np.ones(len(points))])
    solution, *_ = np.linalg.lstsq(matrix, (points ** 2).sum(axis=1), rcond=None)
    centre = solution[:2]
    radius = math.sqrt(solution[2] + centre @ centre)
    return centre, radius, float(np.sqrt(np.mean((np.linalg.norm(points - centre, axis=1) - radius) ** 2)))


# Node angles closer than this (radians) lie on the same radial line of the contact mesh.
STRIP_ANGLE_TOLERANCE = 1.0e-6


def _strip_position(arrays: dict, cells: np.ndarray, centre: np.ndarray, r_up: float, tolerance: float) -> dict | None:
    """The position rule of a wall whose thickness is not uniform, read from the contact itself, or None.

    The contact is meshed in radial strips between the upstream and the downstream face. Each
    strip's own downstream end is the downstream edge of the contact there, whatever the shape of
    the wall above it (thickness steps, with or without tapered step ends).
    """
    nodes = np.asarray(arrays["nodes"], dtype=float)
    offset = nodes[cells[:, :3]][..., :2] - centre
    reference = offset.reshape(-1, 2).mean(axis=0)
    if np.linalg.norm(reference) < 1.0e-9:
        return None
    reference = reference / np.linalg.norm(reference)
    angle = np.arctan2(reference[0] * offset[..., 1] - reference[1] * offset[..., 0],
                       reference[0] * offset[..., 0] + reference[1] * offset[..., 1])
    radius = np.linalg.norm(offset, axis=2)
    ordered = np.sort(angle.ravel())
    lines = ordered[np.concatenate([[True], np.diff(ordered) > STRIP_ANGLE_TOLERANCE])]
    if len(lines) < 2 or lines[-1] - lines[0] >= math.pi:
        return None
    strip = np.searchsorted(lines, angle.mean(axis=1)) - 1
    if strip.min() < 0 or strip.max() > len(lines) - 2:
        return None
    # Every cell lies between two neighbouring radial lines.
    if (np.any(angle < lines[strip][:, None] - STRIP_ANGLE_TOLERANCE)
            or np.any(angle > lines[strip + 1][:, None] + STRIP_ANGLE_TOLERANCE)):
        return None
    inner = np.full(len(lines) - 1, np.inf)
    outer = np.zeros(len(lines) - 1)
    np.minimum.at(inner, strip, radius.min(axis=1))
    np.maximum.at(outer, strip, radius.max(axis=1))
    if not np.all(np.isfinite(inner)) or np.any(np.abs(outer - r_up) > tolerance) or np.any(r_up - inner < 0.5):
        return None
    # Each strip must end on the downstream face.
    face = np.linalg.norm(nodes[np.unique(arrays["tri3_downstream"])][:, :2] - centre, axis=1)
    ends = np.unique(np.round(inner, 6))
    if np.any(np.abs(face[:, None] - ends[None, :]).min(axis=0) > tolerance):
        return None
    starts = np.concatenate([[0], np.flatnonzero(np.abs(np.diff(inner)) > tolerance) + 1])
    values = [float(np.median(group)) for group in np.split(inner, starts[1:])]
    return {"kind": "radial_strips", "centre_xy_m": [float(centre[0]), float(centre[1])],
            "upstream_radius_m": float(r_up), "reference_direction": [float(reference[0]), float(reference[1])],
            "downstream_radius_m": values[0],
            "changes": [{"angle_rad": float(lines[start]), "downstream_radius_m": value}
                        for start, value in zip(starts[1:], values[1:])]}


def arch_position(arrays: dict, cells: np.ndarray) -> dict:
    """Where a point of the contact lies between the upstream and downstream edges of a circular arch wall."""
    nodes = np.asarray(arrays["nodes"], dtype=float)
    upstream = nodes[np.unique(arrays["tri3_upstream"])][:, :2]
    downstream = nodes[np.unique(arrays["tri3_downstream"])][:, :2]
    centre, r_up, misfit = _fit_circle(upstream)
    r_down_all = np.linalg.norm(downstream - centre, axis=1)
    r_down = float(np.median(r_down_all))
    joint_r = np.linalg.norm(nodes[np.unique(cells)][:, :2] - centre, axis=1)
    tolerance = 0.05
    if misfit <= 0.02 and np.ptp(r_down_all) > tolerance:
        strips = _strip_position(arrays, cells, centre, r_up, tolerance)
        if strips is not None:
            return strips
    if (misfit > 0.02 or np.ptp(r_down_all) > tolerance or r_up - r_down < 0.5
            or joint_r.min() < r_down - tolerance or joint_r.max() > r_up + tolerance):
        raise JointCaseError(
            "Water pressure in the joint is implemented for a wall on a circular arc, of uniform thickness or "
            "with a contact meshed in radial strips from the upstream to the downstream face; "
            f"this mesh does not fit (upstream misfit {misfit:.3f} m, downstream radius spread "
            f"{np.ptp(r_down_all):.3f} m, contact radii {joint_r.min():.2f} to {joint_r.max():.2f} m "
            f"against {r_down:.2f} to {r_up:.2f} m)")
    return {"kind": "radial", "centre_xy_m": [float(centre[0]), float(centre[1])],
            "upstream_radius_m": float(r_up), "downstream_radius_m": r_down}


def position_expression(position: dict) -> str:
    """Formula text for the fraction of the way from the upstream (0) to the downstream (1) edge."""
    if position["kind"] == "radial":
        xc, yc = position["centre_xy_m"]
        r_up, r_down = position["upstream_radius_m"], position["downstream_radius_m"]
        raw = f"({r_up!r} - sqrt((X - ({xc!r}))**2 + (Y - ({yc!r}))**2)) / {r_up - r_down!r}"
    elif position["kind"] == "radial_strips":
        xc, yc = position["centre_xy_m"]
        ux, uy = position["reference_direction"]
        r_up = position["upstream_radius_m"]
        # Angle around the arch centre, measured from the middle of the contact.
        angle = (f"atan2(({ux!r}) * (Y - ({yc!r})) - ({uy!r}) * (X - ({xc!r})), "
                 f"({ux!r}) * (X - ({xc!r})) + ({uy!r}) * (Y - ({yc!r})))")
        # The downstream radius of the first strip, plus each change beyond the angle where it happens.
        r_down, previous = repr(position["downstream_radius_m"]), position["downstream_radius_m"]
        for change in position["changes"]:
            r_down += f" + ({change['downstream_radius_m'] - previous!r}) * ({angle} > {change['angle_rad']!r})"
            previous = change["downstream_radius_m"]
        raw = f"({r_up!r} - sqrt((X - ({xc!r}))**2 + (Y - ({yc!r}))**2)) / ({r_up!r} - ({r_down}))"
    elif position["kind"] == "x":
        raw = f"(X - ({position['upstream_x_m']!r})) / {position['downstream_x_m'] - position['upstream_x_m']!r}"
    else:
        raise JointCaseError(f"Unknown joint position rule {position['kind']!r}")
    return f"min(max({raw}, 0.0), 1.0)"


def joint_pressure(position: dict, gradient: float, upstream_level: float, downstream_level: float,
                   points: np.ndarray) -> np.ndarray:
    """The joint water pressure the case formula gives at ``points`` (Pa), for checks and reports."""
    x, y, z = np.asarray(points, dtype=float).T
    fraction = eval(position_expression(position), {"sqrt": np.sqrt, "atan2": np.arctan2, "min": np.minimum,
                                                    "max": np.maximum, "X": x, "Y": y, "Z": z})
    return ((1.0 - fraction) * np.maximum(gradient * (upstream_level - z), 0.0)
            + fraction * np.maximum(gradient * (downstream_level - z), 0.0))


# ------------------------------------------------------------------ case file

_ANCHORS = {
    "debut": "DEBUT(LANG='EN')",
    "springs_model": "        _F(GROUP_MA='WALL_FOUNDATION_SPRINGS', PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),\n",
    "chmat": "CHMAT = AFFE_MATERIAU(",
    "concrete_mat": "        _F(GROUP_MA='CONCRETE', MATER=CONCRETE_MAT),\n",
    "solve": "RESU = MECA_STATIQUE(",
}


def water_levels(loads: dict, base_z: float, cooling_steps_k: tuple | list = (),
                 closure_temperature_c: float | None = None) -> dict:
    """Reservoir and tailwater level at each instant: instant 1 is weight alone.

    Each cooling step adds one instant at full reservoir, with the wall that many kelvin below
    its closure temperature. Until then the wall is at its closure temperature.
    """
    fractions = list(FILL_FRACTIONS) + [FILL_FRACTIONS[-1]] * len(cooling_steps_k)
    instants = [float(i + 1) for i in range(len(fractions))]
    upstream = [base_z + f * (loads["upstream_water_surface_z_m"] - base_z) for f in fractions]
    downstream = [base_z + f * max(loads["tailwater_elevation_m"] - base_z, 0.0) for f in fractions]
    levels = {"instants": instants, "fill_fraction": fractions, "upstream_level_m": upstream,
              "downstream_level_m": downstream, "base_z_m": base_z}
    if cooling_steps_k:
        if closure_temperature_c is None:
            raise JointCaseError("Cooling steps need the closure temperature of the wall")
        levels["temperature_change_k"] = [0.0] * len(FILL_FRACTIONS) + [-float(step) for step in cooling_steps_k]
        levels["closure_temperature_c"] = float(closure_temperature_c)
        levels["wall_temperature_c"] = [float(closure_temperature_c) + change
                                        for change in levels["temperature_change_k"]]
    return levels


_CONCRETE_ELASTICITY = re.compile(r"CONCRETE_MAT = DEFI_MATERIAU\(\s*ELAS=_F\((.*?)\),?\s*\)\n", re.S)


def cooling_sections(comm: str, cooling: dict, levels: dict) -> tuple[str, str, str]:
    """Case-file text for the wall's cooling: definitions, the wall's material line and the AFFE_VARC line."""
    temperatures = levels.get("wall_temperature_c")
    if not temperatures or len(temperatures) != len(levels["instants"]):
        raise JointCaseError("A cooling case needs a wall temperature for every instant")
    closure = float(cooling["closure_temperature_c"])
    elastic = _CONCRETE_ELASTICITY.search(comm)
    if elastic is None or "ALPHA" in elastic.group(1):
        raise JointCaseError("The baseline case no longer has its 'concrete material' section")
    properties = ", ".join(part.strip() for part in elastic.group(1).split(",") if part.strip())
    values = sorted(set(temperatures), reverse=True)
    name = {value: f"TEMP_{index}" for index, value in enumerate(values)}
    fields = "".join(
        f"{name[value]} = CREA_CHAMP(TYPE_CHAM='NOEU_TEMP_R', OPERATION='AFFE', MAILLAGE=MAIL,\n"
        f"    AFFE=_F(TOUT='OUI', NOM_CMP='TEMP', VALE={value!r}))\n" for value in values)
    history = "".join(f"    _F(NOM_CHAM='TEMP', CHAM_GD={name[value]}, INST={instant!r}),\n"
                      for instant, value in zip([0.0] + levels["instants"], [temperatures[0]] + temperatures))
    definitions = (
        "# Temperature load (not part of ssnp142): once the reservoir is full the wall is cooled uniformly\n"
        f"# below its closure temperature of {closure:g} C, at which it is free of thermal stress. TEMP is in\n"
        "# degrees Celsius. The expansion coefficient is PROVISIONAL (generic value for concrete).\n"
        f"WALL_MAT = DEFI_MATERIAU(ELAS=_F({properties}, ALPHA={cooling['expansion_per_k']:.12g}))\n"
        + fields +
        "TEMP_EVOL = CREA_RESU(OPERATION='AFFE', TYPE_RESU='EVOL_THER', AFFE=(\n" + history + "))\n\n")
    material = "        _F(GROUP_MA='WALL', MATER=WALL_MAT),\n"
    variable = ("\n    AFFE_VARC=_F(GROUP_MA='WALL', NOM_VARC='TEMP', EVOL=TEMP_EVOL, NOM_CHAM='TEMP', "
                f"VALE_REF={closure!r}),")
    return definitions, material, variable


def render_joint_comm(base_comm: str, joint: dict, loads: dict, levels: dict, steps_path: str,
                      status_path: str, internal_spring_lines: list[str] | tuple = ()) -> str:
    """Turn the linear baseline case into the staged joint case (see the module docstring).

    ``internal_spring_lines`` (see internal_joint_spring_lines) keep the springs between the parts
    of a stepped wall; without them no spring of the baseline's contact is modelled.
    """
    for name, anchor in _ANCHORS.items():
        if base_comm.count(anchor) != 1:
            raise JointCaseError(f"The baseline case no longer has its '{name}' section")
    comm = base_comm[:base_comm.index(_ANCHORS["solve"])]
    comm = comm.replace(_ANCHORS["debut"], (
        "import json\nimport time\n\nimport numpy as np\n\n"
        "from code_aster.Commands import *\nfrom code_aster import CA\n\n"
        "DEBUT(LANG='EN', ERREUR=_F(ERREUR_F='EXCEPTION'))"))
    comm = comm.replace(_ANCHORS["springs_model"],
                        (_ANCHORS["springs_model"] if internal_spring_lines else "")
                        + "        _F(GROUP_MA='JOINTS', PHENOMENE='MECANIQUE', MODELISATION='3D_JOINT'),\n")
    lines = comm.split("\n")
    first = next((index for index, line in enumerate(lines) if "CARA='K_T_D_L'" in line), None)
    if first is None:
        raise JointCaseError("The baseline case has no wall/foundation spring stiffness lines to remove")
    kept = [line for line in lines if "CARA='K_T_D_L'" not in line]
    kept[first:first] = list(internal_spring_lines)
    comm = "\n".join(kept)

    gradient = float(loads["water_pressure_gradient_pa_per_m"])
    pairs = lambda values: ", ".join(f"{t:.12g}, {v:.12g}" for t, v in zip(levels["instants"], values))  # noqa: E731
    law = joint["law"]
    material = [f"K_N={1.25e11:.12g}", f"K_T={1.25e+11:.12g}"]
    if law == "JOINT_MECA_RUPT":
        material += [f"SIGM_MAX={joint['sigm_max_pa']:.12g}", "ALPHA=1.0",
                     f"PENA_RUPTURE={joint['pena_rupture']:.12g}"]
    elif law == "JOINT_MECA_FROT":
        material += [f"MU={0.8:.12g}", f"ADHESION={1000:.12g}",
                     f"PENA_TANG={1.25e+10:.12g}"]
    else:
        raise JointCaseError(f"Unknown joint law {law!r}")
    uplift = ""
    if joint.get("uplift_position") is not None:
        fraction = position_expression(joint["uplift_position"])
        uplift = (
            "P_JOINT = FORMULE(\n"
            "    NOM_PARA=('X', 'Y', 'Z', 'INST'),\n"
            f"    VALE='(1.0 - ({fraction})) * max({gradient!r} * (NIV_AM(INST) - Z), 0.0) '\n"
            f"         '+ ({fraction}) * max({gradient!r} * (NIV_AV(INST) - Z), 0.0)',\n"
            "    NIV_AM=NIV_AM, NIV_AV=NIV_AV,\n"
            ")\n"
            "# As ssnp142b's PRES_FLUIDE: imposed water pressure in the joint, reservoir head at the\n"
            "# upstream edge falling linearly to tailwater head at the downstream edge.\n")
        material.append("PRES_FLUIDE=P_JOINT")
    cooling = joint.get("cooling")
    thermal, wall_material, thermal_variable = cooling_sections(comm, cooling, levels) if cooling else ("", "", "")
    comm = comm.replace(_ANCHORS["chmat"], (
        "# Reservoir and tailwater level against the instant, as niv_am / niv_av in ssnp142b.\n"
        f"NIV_AM = DEFI_FONCTION(NOM_PARA='INST', VALE=({pairs(levels['upstream_level_m'])}),\n"
        "                       PROL_GAUCHE='CONSTANT', PROL_DROITE='CONSTANT')\n"
        f"NIV_AV = DEFI_FONCTION(NOM_PARA='INST', VALE=({pairs(levels['downstream_level_m'])}),\n"
        "                       PROL_GAUCHE='CONSTANT', PROL_DROITE='CONSTANT')\n"
        + uplift +
        "JOINT_MAT = DEFI_MATERIAU(\n"
        f"    {law}=_F({', '.join(material)}),\n"
        ")\n"
        f"# Doc R7.01.25 {law}, the dam joint law of "
        f"{'ssnp142b' if law == 'JOINT_MECA_RUPT' else 'ssnp142d'}.\n\n"
        + thermal + _ANCHORS["chmat"] + thermal_variable))
    # A later assignment replaces an earlier one, so the wall's cells take the material with expansion.
    comm = comm.replace(_ANCHORS["concrete_mat"],
                        _ANCHORS["concrete_mat"] + wall_material + "        _F(GROUP_MA='JOINTS', MATER=JOINT_MAT),\n")
    # ssnp142b's dry solve uses the mixed line search; its solve with joint water and ssnp142d use the default one.
    line_search = ("RECH_LINEAIRE=_F(METHODE='MIXTE', ITER_LINE_MAXI=5)"
                   if law == "JOINT_MECA_RUPT" and joint.get("uplift_position") is None
                   else "RECH_LINEAIRE=_F(ITER_LINE_MAXI=5)")
    has_trace = "SUPPORT_TRACE = AFFE_CHAR_MECA(" in comm
    comm += f'''
P_AMONT = FORMULE(NOM_PARA=('Z', 'INST'), VALE='max({gradient!r} * (NIV_AM(INST) - Z), 0.0)', NIV_AM=NIV_AM)
P_AVAL = FORMULE(NOM_PARA=('Z', 'INST'), VALE='max({gradient!r} * (NIV_AV(INST) - Z), 0.0)', NIV_AV=NIV_AV)
RETENUE = AFFE_CHAR_MECA_F(
    MODELE=MODELE,
    PRES_REP=(
        _F(GROUP_MA=('UPSTREAM', 'CREST'), PRES=P_AMONT),
        _F(GROUP_MA='DOWNSTREAM', PRES=P_AVAL),
    ),
)
# Hydrostatic pressure of the current level, as p_am / p_av in ssnp142b. On the crest it is
# the overflow surcharge once the level is above the crest.

STEPS_PATH = {steps_path!r}
STATUS_PATH = {status_path!r}
INSTANTS = {levels["instants"]!r}
JOINT_CELLS = list(MAIL.getCells('JOINTS'))
VARIABLES = ('V1', 'V2', 'V3', 'V5', 'V7', 'V8', 'V9', 'V18')
STRESSES = ('SIGN', 'SITX', 'SITY')
STRESS_COMPONENTS = ('SIXX', 'SIYY', 'SIZZ', 'SIXY', 'SIXZ', 'SIYZ')
# Wall stress is recovered at the last instant; a cooling case needs it at every instant.
STRESS_EVERY_INSTANT = {bool(cooling)!r}


def gauss(field, component):
    values, description = field.toSimpleFieldOnCells().getValuesWithDescription([component], ['JOINTS'])
    return np.asarray(values, dtype=float), np.asarray(description[0], dtype=np.int64)


def nodal(field, components):
    result = np.full((MAIL.getNumberOfNodes(), len(components)), np.nan)
    for column, component in enumerate(components):
        values, description = field.getValuesWithDescription([component])
        result[np.asarray(description[0], dtype=np.int64), column] = np.asarray(values, dtype=float)
    return result


history = {{"instant": [], "displacement_m": []}}
history.update({{name: [] for name in VARIABLES + STRESSES}})
extra = {{}}
status = {{"schema_version": 1, "status": "running", "instants": INSTANTS, "converged_instants": [],
          "joint_cells": len(JOINT_CELLS), "started_at": time.time()}}


def save(final=None):
    if final is not None:
        status.update(final)
    np.savez(STEPS_PATH, **{{key: np.asarray(value, dtype=float) for key, value in history.items()}}, **extra)
    with open(STATUS_PATH, 'w', encoding='utf-8') as stream:
        json.dump(status, stream, indent=2)


save()
# The weight reaches its full value at the first instant, before any water, and stays there.
RAMPE_POIDS = DEFI_FONCTION(NOM_PARA='INST', VALE=(0.0, 0.0, {levels["instants"][0]!r}, 1.0),
                            PROL_GAUCHE='CONSTANT', PROL_DROITE='CONSTANT')
EXCIT = (
    _F(CHARGE=GRAVITE, FONC_MULT=RAMPE_POIDS),
    _F(CHARGE=RETENUE),
{"    _F(CHARGE=SUPPORT_TRACE)," if has_trace else ""}
)
RESU = None
reached = 0.0
indexes = []
for target in INSTANTS:
    print(f"DAM_JOINT_STEP start instant={{target:.6g}}", flush=True)
    started = time.time()
    # Step cutting as ssnp142b.
    times = DEFI_LIST_INST(
        DEFI_LIST=_F(LIST_INST=DEFI_LIST_REEL(DEBUT=reached, INTERVALLE=_F(JUSQU_A=target, NOMBRE=1))),
        ECHEC=_F(SUBD_NIVEAU=6, SUBD_PAS=10, SUBD_PAS_MINI=1.0e-10),
    )
    # Nonlinear settings of ssnp142b / ssnp142d.
    options = dict(
        MODELE=MODELE, CHAM_MATER=CHMAT, CARA_ELEM=CARA_ROCK, EXCIT=EXCIT,
        COMPORTEMENT=(_F(RELATION='ELAS', TOUT='OUI'), _F(RELATION={law!r}, GROUP_MA='JOINTS')),
        INCREMENT=_F(LIST_INST=times), NEWTON=_F(MATRICE='TANGENTE', REAC_ITER=1),
        {line_search},
        CONVERGENCE=_F(ITER_GLOB_MAXI=40, RESI_GLOB_RELA=1e-5),
        SOLVEUR=_F(METHODE='MUMPS'),
        ARCHIVAGE=_F(LIST_INST=DEFI_LIST_REEL(VALE=(target,))),
    )
    try:
        if RESU is None:
            RESU = STAT_NON_LINE(**options)
        else:
            RESU = STAT_NON_LINE(reuse=RESU, ETAT_INIT=_F(EVOL_NOLI=RESU), **options)
    except CA.AsterError as error:
        detail = str(error).strip() or type(error).__name__
        # MECANONLINE9_1: Code_Aster stops a step it cannot finish inside its time limit.
        out_of_time = "MECANONLINE9_1" in detail
        reason = "ran out of its time limit" if out_of_time else "did not converge"
        save({{"status": "stopped", "stopped_before_instant": target,
               "message": f"Code_Aster {{reason}} from instant {{reached:.6g}} to {{target:.6g}}: {{detail}}"}})
        print(f"DAM_JOINT_STEP {{'outoftime' if out_of_time else 'failed'}} instant={{target:.6g}}", flush=True)
        break
    reached = target
    last = RESU.getLastIndex()
    indexes.append(last)
    vari = RESU.getField('VARI_ELGA', last)
    sief = RESU.getField('SIEF_ELGA', last)
    for name in VARIABLES:
        values, cells = gauss(vari, name)
        history[name].append(values)
    for name in STRESSES:
        history[name].append(gauss(sief, name)[0])
    extra["gauss_cells"] = cells
    extra["joint_cell_ids"] = np.asarray(JOINT_CELLS, dtype=np.int64)
    history["instant"].append(target)
    history["displacement_m"].append(nodal(RESU.getField('DEPL', last), ('DX', 'DY', 'DZ')))
    status["converged_instants"].append(target)
    status.setdefault("seconds_per_instant", []).append(round(time.time() - started, 1))
    save()
    print(f"DAM_JOINT_STEP done instant={{target:.6g}} seconds={{time.time() - started:.1f}}", flush=True)

if history["instant"]:
    try:
        wanted = tuple(history["instant"]) if STRESS_EVERY_INSTANT else (reached,)
        RESU = CALC_CHAMP(reuse=RESU, RESULTAT=RESU, GROUP_MA='CONCRETE', CONTRAINTE=('SIGM_NOEU',), INST=wanted)
        IMPR_RESU(
            FORMAT='MED',
            UNITE=80,
            RESU=_F(RESULTAT=RESU, NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU')),
        )
        extra["stress_pa"] = nodal(RESU.getField('SIGM_NOEU', indexes[-1]), STRESS_COMPONENTS)
        extra["stress_instant"] = np.asarray(reached)
        if STRESS_EVERY_INSTANT:
            extra["stress_by_instant_pa"] = np.stack(
                [nodal(RESU.getField('SIGM_NOEU', index), STRESS_COMPONENTS) for index in indexes])
    except CA.AsterError as error:
        status["stress_error"] = str(error).strip() or type(error).__name__
    extra["coordinates_m"] = np.asarray(MAIL.getCoordinates().getValues(), dtype=float).reshape(-1, 3)
if status["status"] == "running":
    save({{"status": "completed"}})
elif not history["instant"]:
    save({{"status": "failed"}})
status["finished_at"] = time.time()
save()

FIN()
'''
    return comm


# ------------------------------------------------------------------ prepare and run

def _wsl(path: Path) -> str:
    from Aster.whole_model_crack import wsl_path
    return wsl_path(path)


def joint_parameters(arrays: dict, cells: np.ndarray, case: dict) -> dict:
    stiffness = configured_stiffness(arrays) if case["stiffness"] == "configured" else float(case["stiffness"])
    stiffness = stiffness * 100
    joint = {"law": case.get("law", "JOINT_MECA_FROT"), "k_n_pa_per_m": stiffness, "k_t_pa_per_m": stiffness,
             "uplift_position": None}
    if joint["law"] == "JOINT_MECA_FROT":
        joint.update(
                    friction_coefficient=0.8,
                    adhesion_pa=1000,
                    pena_tang_pa_per_m=(stiffness / 10))
    elif joint["law"] == "JOINT_MECA_RUPT":
        joint.update(sigm_max_pa=float(case["sigm_max_pa"]), pena_rupture=float(case["pena_rupture"]))
    else:
        raise JointCaseError(f"Unknown joint law {joint['law']!r}")
    if case.get("uplift"):
        joint["uplift_position"] = case.get("uplift_position") or arch_position(arrays, cells)
    if case.get("cooling"):
        closure = float(case["cooling"]["closure_temperature_c"])
        temperatures = [float(value) for value in case["cooling"]["wall_temperatures_c"]]
        expansion = float(case["cooling"]["expansion_per_k"])
        if (not temperatures or expansion <= 0
                or any(later >= earlier for earlier, later in zip([closure] + temperatures, temperatures))):
            raise JointCaseError("Cooling needs a positive expansion coefficient and wall temperatures that fall, "
                                 "step by step, below the closure temperature")
        joint["cooling"] = {"expansion_per_k": expansion, "closure_temperature_c": closure,
                            "wall_temperatures_c": temperatures,
                            "steps_k": [closure - value for value in temperatures],
                            "cooled_body": "wall", "provisional": True}
    return joint


def write_case(output_dir: Path, arrays: dict, manifest: dict, base_comm: str, loads: dict, case: dict,
               meta: dict | None = None) -> dict:
    """Write the mesh arrays, manifest and case file of one joint run into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = with_joints(arrays)
    cells = arrays["penta6_joints"]
    joint = joint_parameters(arrays, cells, case)
    nodes = np.asarray(arrays["nodes"], dtype=float)
    wet = np.unique(np.concatenate([np.asarray(arrays[key]).ravel() for key in ("tri3_upstream", "tri3_downstream")]))
    cooling = joint.get("cooling") or {}
    levels = water_levels(loads, float(nodes[wet][:, 2].min()), cooling.get("steps_k", ()),
                          cooling.get("closure_temperature_c"))
    crest_z = nodes[np.unique(arrays["tri3_crest"])][:, 2]
    surcharge = loads["water_pressure_gradient_pa_per_m"] * max(loads["upstream_water_surface_z_m"] - crest_z.max(), 0.0)
    if np.ptp(crest_z) > 1e-6 or abs(surcharge - loads["overflow_surcharge_pa"]) > 1e-6 * max(1.0, surcharge):
        raise JointCaseError("The crest surcharge of the baseline is not the hydrostatic head above a level crest")
    np.savez_compressed(output_dir / ARRAYS_NAME, **arrays)
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    comm = render_joint_comm(base_comm, joint, loads, levels, _wsl(output_dir / STEPS_NAME),
                             _wsl(output_dir / STATUS_NAME), internal_joint_spring_lines(arrays))
    (output_dir / CASE_NAME).write_text(comm, encoding="utf-8", newline="\n")
    record = {"schema_version": 1, "case": case, "joint": joint, "levels": levels, "loads": loads,
              "joint_cell_count": int(len(cells)), "departures_from_ssnp142": list(DEPARTURES), **(meta or {})}
    if joint.get("cooling"):
        record["provisional_inputs"] = [cooling_note(joint["cooling"])]
    ties = int(arrays.get("mortar_fill_tie_pairs", 0))
    if int(arrays["internal_wall_joint_pairs"]) > ties:
        between_wall_parts = ~arrays["joint_on_foundation"]
        if "joint_on_mortar_fill" in arrays:
            between_wall_parts &= ~arrays["joint_on_mortar_fill"]
        record["internal_wall_joints"] = {
            "contact_triangles": int(between_wall_parts.sum()),
            "spring_pairs": int(arrays["internal_wall_joint_pairs"]) - ties,
            "treatment": "linear springs of the elastic baseline (they hold tension)"}
    if "tetra4_mortar" in arrays:
        record["mortar_fill"] = {
            "cells": int(len(arrays["tetra4_mortar"])),
            "volume_m3": manifest.get("groups", {}).get("MORTAR", {}).get("volume_m3"),
            "material": (meta or {}).get("material", {}).get("mortar"),
            "tie_triangles": int(arrays["joint_on_mortar_fill"].sum()),
            "tie_spring_pairs": ties,
            "treatment": "its own elastic body with its own weight, tied to the wall face it covers by the "
                         "elastic baseline's linear springs; excluded from wall stress and displacement, "
                         "and not cooled in a cooling case"}
    (output_dir / META_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for name in (STEPS_NAME, STATUS_NAME, REPORT_NAME):
        (output_dir / name).unlink(missing_ok=True)
    return record


def prepare(baseline_dir: Path, output_dir: Path, case: dict) -> dict:
    """Prepare a joint run from a finished job's Code_Aster elastic baseline directory."""
    from Aster.generate_three_body_case import render_comm

    baseline_dir = baseline_dir.resolve()
    with np.load(baseline_dir / ARRAYS_NAME, allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    manifest = json.loads((baseline_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest.get("bedrock_analysis_mode") != "elastic_layer":
        raise JointCaseError("The joint baseline is implemented for the elastic-layer bedrock mode")
    output_dir.mkdir(parents=True, exist_ok=True)
    # render_comm reads the arrays beside the manifest, so both are written before the case is rendered.
    np.savez_compressed(output_dir / ARRAYS_NAME, **arrays)
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    base_comm, inputs = render_comm(mesh_manifest_path=output_dir / MANIFEST_NAME)
    loads = {key: float(inputs[key]) for key in (
        "water_pressure_gradient_pa_per_m", "upstream_water_surface_z_m", "tailwater_elevation_m",
        "overflow_surcharge_pa", "gravity_m_s2")}
    meta = {"baseline_dir": str(baseline_dir), "material": inputs["material"]}
    report_path = baseline_dir / "aster_baseline_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        meta["elastic_baseline"] = {key: report.get(key) for key in (
            "maximum_wall_displacement_m", "maximum_principal_tensile_stress_pa",
            "maximum_principal_compressive_stress_pa")}
    return write_case(output_dir, arrays, manifest, base_comm, loads, case, meta)


def solve(output_dir: Path, time_limit_s: int) -> dict:
    """Convert the mesh and run the prepared case with the Linux Code_Aster in WSL."""
    from Aster.run_case import MESH_UNIT, SOLVER_THREADS, run_wsl_solver
    from Aster.whole_model_crack import DEFAULT_WSL_DISTRIBUTION, DISTRIBUTION_ENVIRONMENT, find_linux_installation
    import subprocess

    if time_limit_s > MAXIMUM_TIME_LIMIT_S:
        raise JointCaseError(f"The time limit is {time_limit_s} s; runs are not allowed more than "
                             f"{MAXIMUM_TIME_LIMIT_S} s")
    distribution = os.environ.get(DISTRIBUTION_ENVIRONMENT, DEFAULT_WSL_DISTRIBUTION)
    root = find_linux_installation(distribution)
    run_dir = output_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    med_path = output_dir / "mesh.med"
    med_path.unlink(missing_ok=True)
    live_log = run_dir / "solver.live.log"
    live_log.unlink(missing_ok=True)
    levels = json.loads((output_dir / META_NAME).read_text(encoding="utf-8"))["levels"]
    started = time.monotonic()
    outcome = {"installation": root, "distribution": distribution, "time_limit_s": time_limit_s}
    finished = threading.Event()
    follower = threading.Thread(target=_follow, args=(live_log, finished, levels), daemon=True)
    try:
        progress(f"Converting the mesh for Code_Aster ({output_dir.name})")
        conversion = run_wsl_solver(distribution, root, output_dir, [
            f"{root}/bin/python3", _wsl(Path(__file__).with_name("convert_three_body_to_med.py")),
            _wsl(output_dir / ARRAYS_NAME), _wsl(med_path)], 300, run_dir / "conversion.log")
        if conversion.returncode != 0 or not med_path.is_file():
            raise RuntimeError("Mesh conversion failed; see run/conversion.log")
        cpu_time_limit_s = max(int(time_limit_s) * max(1, int(SOLVER_THREADS)), 3600) if time_limit_s is not None else 7200
        export = run_dir / "dam_joint.export"
        export.write_text("\n".join((
            f"P time_limit {cpu_time_limit_s}", f"P memory_limit {MEMORY_LIMIT_MB}", "P mpi_nbcpu 1",
            f"P ncpus {SOLVER_THREADS}", f"F comm {_wsl(output_dir / CASE_NAME)} D 1",
            f"F libr {_wsl(med_path)} D {MESH_UNIT}", "")), encoding="utf-8")
        progress(f"Starting Code_Aster on {SOLVER_THREADS} cores, limit {time_limit_s} s; it reads the model first "
                 "(about a minute for the dam)")
        follower.start()
        completed = run_wsl_solver(distribution, root, run_dir, [f"{root}/bin/run_aster", _wsl(export)],
                                   time_limit_s, live_log)
        outcome["exit_code"] = completed.returncode
        if completed.returncode in (124, 137):
            outcome["status"] = "timed_out"
        elif completed.returncode != 0:
            outcome["status"] = "failed"
        else:
            outcome["status"] = "completed"
    except subprocess.TimeoutExpired:
        outcome["status"] = "timed_out"
    except RuntimeError as error:
        outcome.update(status="failed", message=str(error))
    finally:
        finished.set()
        if follower.is_alive():
            follower.join(timeout=10)
    outcome["elapsed_s"] = round(time.monotonic() - started, 1)
    (run_dir / "run_manifest.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    progress(f"Code_Aster ended: {outcome['status']} after {outcome['elapsed_s']:.0f} s ({output_dir.name})")
    return outcome


# ------------------------------------------------------------------ report

def _per_cell(values: np.ndarray, gauss_cells: np.ndarray, cell_ids: np.ndarray, reduce) -> np.ndarray:
    rows = np.searchsorted(cell_ids, gauss_cells)
    if np.any(cell_ids[rows] != gauss_cells):
        raise JointCaseError("Joint results refer to cells outside the joint group")
    result = np.full(len(cell_ids), np.nan)
    order = np.argsort(rows, kind="stable")
    boundaries = np.flatnonzero(np.diff(rows[order])) + 1
    for group in np.split(order, boundaries):
        result[rows[group[0]]] = reduce(values[group])
    return result


def principal_stresses(stress: np.ndarray) -> np.ndarray:
    """Principal stresses per node in ascending order, from (xx, yy, zz, xy, xz, yz) rows."""
    tensor = np.empty((len(stress), 3, 3))
    tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = stress[:, :3].T
    tensor[:, 0, 1] = tensor[:, 1, 0] = stress[:, 3]
    tensor[:, 0, 2] = tensor[:, 2, 0] = stress[:, 4]
    tensor[:, 1, 2] = tensor[:, 2, 1] = stress[:, 5]
    return np.linalg.eigvalsh(tensor)


def principal_extremes(stress: np.ndarray) -> tuple[float, float]:
    """Largest and smallest principal stress over nodes, from (xx, yy, zz, xy, xz, yz) rows."""
    principal = principal_stresses(stress)
    return float(principal[:, 2].max()), float(principal[:, 0].min())


def summarise(output_dir: Path) -> dict:
    """Read a finished (or stopped) run and report what the contact did at each water level."""
    meta = json.loads((output_dir / META_NAME).read_text(encoding="utf-8"))
    status = json.loads((output_dir / STATUS_NAME).read_text(encoding="utf-8"))
    with np.load(output_dir / ARRAYS_NAME, allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    cells = arrays["penta6_joints"]
    geometry = joint_geometry(arrays, cells)
    area, centroid, normal = geometry["area_m2"], geometry["centroid_m"], geometry["normal"]
    report = {"schema_version": 1, "case": meta["case"], "joint": meta["joint"], "status": status["status"],
              "message": status.get("message"), "converged_instants": status["converged_instants"],
              "seconds_per_instant": status.get("seconds_per_instant"), "contact_area_m2": float(area.sum()),
              "elastic_baseline": meta.get("elastic_baseline"), "departures_from_ssnp142": meta["departures_from_ssnp142"],
              "engineering_validated": False, "levels": []}
    if meta.get("provisional_inputs"):
        report["provisional_inputs"] = meta["provisional_inputs"]
    if meta.get("internal_wall_joints"):
        report["internal_wall_joints"] = meta["internal_wall_joints"]
    if meta.get("mortar_fill"):
        report["mortar_fill"] = meta["mortar_fill"]
    with np.load(output_dir / STEPS_NAME, allow_pickle=False) as steps:
        data = {key: steps[key] for key in steps.files}
    if not len(data["instant"]):
        (output_dir / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    cell_ids, gauss_cells = data["joint_cell_ids"].astype(np.int64), data["gauss_cells"].astype(np.int64)
    if len(cell_ids) != len(cells) or np.any(np.diff(cell_ids) <= 0):
        raise JointCaseError("Code_Aster's joint cells do not match the prepared joint cells")
    report["gauss_points_per_joint_cell"] = float(len(gauss_cells) / len(cell_ids))
    wall_nodes = np.unique(arrays["tetra4_concrete"][arrays["concrete_body_ids"] == 1])
    support = arrays["support_nodes"].astype(np.int64)
    support_k = arrays["support_matrices_n_per_m"][:, 2, 2]
    levels = meta["levels"]
    for row, instant in enumerate(data["instant"].tolist()):
        index = levels["instants"].index(instant)
        mean = lambda name: _per_cell(data[name][row], gauss_cells, cell_ids, np.mean)  # noqa: E731
        peak = lambda name: _per_cell(data[name][row], gauss_cells, cell_ids, np.max)  # noqa: E731
        opening = mean("V7")
        frictional = meta["joint"]["law"] == "JOINT_MECA_FROT"
        # JOINT_MECA_RUPT: V3 is the damage state (0 sound, 1 damaged, 2 broken).
        # JOINT_MECA_FROT: V2 marks sliding points and V1 is their cumulative plastic slip.
        state = np.zeros(len(cells)) if frictional else peak("V3")
        sliding = peak("V2") > 0.5 if frictional and "V2" in data else np.zeros(len(cells), dtype=bool)
        plastic_slip = peak("V1") if frictional and "V1" in data else np.zeros(len(cells))
        traction = mean("SIGN")
        slip = np.hypot(mean("V8"), mean("V9"))
        shear = np.hypot(mean("SITX"), mean("SITY"))
        displacement = data["displacement_m"][row]
        jump = np.einsum("ckj,cj->ck", displacement[cells[:, 3:]] - displacement[cells[:, :3]], normal).mean(axis=1)
        opened = opening > OPEN_TOLERANCE_M
        widest = int(np.argmax(opening))
        lifting = displacement[support, 2] > 0
        level = {
            "instant": instant, "fill_fraction": levels["fill_fraction"][index],
            "upstream_level_m": levels["upstream_level_m"][index],
            "downstream_level_m": levels["downstream_level_m"][index],
            "maximum_wall_displacement_m": float(np.linalg.norm(displacement[wall_nodes], axis=1).max()),
            "opened_area_m2": float(area[opened].sum()), "opened_share": float(area[opened].sum() / area.sum()),
            "largest_opening_m": float(opening.max()), "largest_opening_xyz_m": centroid[widest].tolist(),
            "largest_closing_m": float(-opening.min()),
            "damaged_area_m2": float(area[state >= 1].sum()), "broken_area_m2": float(area[state >= 2].sum()),
            "sliding_area_m2": float(area[sliding].sum()), "largest_plastic_slip_m": float(plastic_slip.max()),
            "largest_sliding_m": float(slip.max()), "largest_sliding_xyz_m": centroid[int(np.argmax(slip))].tolist(),
            "largest_joint_tension_pa": float(traction.max()), "largest_joint_compression_pa": float(-traction.min()),
            "largest_joint_shear_pa": float(shear.max()),
            "joint_normal_force_n": float((traction * area).sum()),
            "joint_tension_force_n": float((np.clip(traction, 0, None) * area).sum()),
            "largest_joint_water_pressure_pa": float(mean("V18").max()),
            # Independent of the joint law: the same opening rebuilt from nodal displacements.
            "opening_check_largest_difference_m": float(np.abs(jump - opening).max()),
            "support_tension_force_n": float((support_k[lifting] * displacement[support[lifting], 2]).sum()),
            "support_compression_force_n": float(-(support_k[~lifting] * displacement[support[~lifting], 2]).sum()),
        }
        if "temperature_change_k" in levels:
            level["wall_temperature_change_k"] = levels["temperature_change_k"][index]
            level["wall_temperature_c"] = levels["wall_temperature_c"][index]
        if "stress_by_instant_pa" in data:
            principal = principal_stresses(data["stress_by_instant_pa"][row][wall_nodes])
            highest = int(np.argmax(principal[:, 2]))
            level.update(
                maximum_principal_tensile_stress_pa=float(principal[highest, 2]),
                maximum_principal_tensile_stress_xyz_m=arrays["nodes"][wall_nodes[highest]].tolist(),
                maximum_principal_compressive_stress_pa=float(principal[:, 0].min()))
        report["levels"].append(level)
    if "stress_pa" in data:
        tension, compression = principal_extremes(data["stress_pa"][wall_nodes])
        report["final_wall_stress"] = {"instant": float(data["stress_instant"]),
                                       "maximum_principal_tensile_stress_pa": tension,
                                       "maximum_principal_compressive_stress_pa": compression,
                                       "measure": "principal extremes of recovered nodal stress over wall nodes"}
    (output_dir / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def with_wall_temperatures(case: dict, closure_temperature_c: float | None = None,
                           wall_temperatures_c: list[float] | None = None) -> dict:
    """The cooling case with another closure temperature or other wall temperatures (None keeps each)."""
    if closure_temperature_c is None and not wall_temperatures_c:
        return case
    if "cooling" not in case:
        raise JointCaseError("Temperatures can only be given for a cooling case")
    cooling = dict(case["cooling"])
    if closure_temperature_c is not None:
        cooling["closure_temperature_c"] = float(closure_temperature_c)
    if wall_temperatures_c:
        cooling["wall_temperatures_c"] = [float(value) for value in wall_temperatures_c]
    return {**case, "cooling": cooling}


def run(name: str, baseline_dir: Path, output_root: Path = DEFAULT_OUTPUT_ROOT, time_limit_s: int = 7200,
        closure_temperature_c: float | None = None, wall_temperatures_c: list[float] | None = None) -> dict:
    output_dir = output_root / name
    case = with_wall_temperatures(CASES[name], closure_temperature_c, wall_temperatures_c)
    progress(f"=== Dam joint case '{name}': {case['purpose']}")
    if "cooling" in case:
        progress(f"Closure temperature of the wall {case['cooling']['closure_temperature_c']:g} C; wall temperatures "
                 f"solved at full reservoir: {', '.join(f'{value:g}' for value in case['cooling']['wall_temperatures_c'])} C")
    progress("Preparing the case from the job's elastic baseline (no solver yet)")
    prepare(baseline_dir, output_dir, case)
    outcome = solve(output_dir, time_limit_s)
    if not (output_dir / STATUS_NAME).is_file():
        return {"status": outcome["status"], "message": outcome.get("message", "The solver wrote no status; see run/solver.live.log")}
    report = summarise(output_dir)
    report["run"] = outcome
    (output_dir / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    cooled_levels = [level for level in report["levels"] if "wall_temperature_change_k" in level
                     and level["fill_fraction"] == FILL_FRACTIONS[-1]]
    for level in cooled_levels:
        progress(f"Full reservoir, wall at {level['wall_temperature_c']:g} C "
                 f"({abs(level['wall_temperature_change_k']):g} K below closure): largest "
                 f"opening {level['largest_opening_m'] * 1e3:.3f} mm, opened {level['opened_area_m2']:.0f} of "
                 f"{report['contact_area_m2']:.0f} m2, peak wall displacement "
                 f"{level['maximum_wall_displacement_m'] * 1e3:.2f} mm"
                 + (f", peak wall tension {level['maximum_principal_tensile_stress_pa'] / 1e6:.2f} MPa"
                    if "maximum_principal_tensile_stress_pa" in level else ""))
    if report["levels"] and not cooled_levels:
        level = report["levels"][-1]
        progress(f"Result at {level['fill_fraction']:.0%} of the head: largest opening "
                 f"{level['largest_opening_m'] * 1e3:.3f} mm, opened {level['opened_area_m2']:.0f} of "
                 f"{report['contact_area_m2']:.0f} m2, peak wall displacement "
                 f"{level['maximum_wall_displacement_m'] * 1e3:.2f} mm. Report: {output_dir / REPORT_NAME}")
    elif cooled_levels:
        progress(f"Report: {output_dir / REPORT_NAME}")
    progress(f"=== Finished '{name}': {report['status']}")
    return report


def run_stage(baseline_dir: Path, output_dir: Path, time_limit_s: int = 7200) -> dict:
    """The app's joint-opening stage: the dry joint, then water in the joint, each from the same baseline.

    A case that does not complete ends the stage; the cases that did complete stay in the report.
    """
    stage = {"schema_version": 1, "status": "completed", "message": None, "cases": {},
             "departures_from_ssnp142": list(DEPARTURES), "engineering_validated": False}
    for label, name in STAGE_CASES:
        try:
            report = run(name, baseline_dir, output_dir, time_limit_s)
        except (JointCaseError, OSError, ValueError, KeyError) as error:
            report = {"status": "failed", "message": f"The case could not be prepared: {error}"}
            progress(f"=== '{name}' could not be prepared: {error}")
        stage["cases"][label] = {"case": name, **report}
        stage.setdefault("elastic_baseline", report.get("elastic_baseline"))
        if report["status"] != "completed":
            reason = str(report.get("message") or "").strip().splitlines()
            stage.update(status="failed", message=(
                f"The {label.replace('_', ' ')} case ended as '{report['status']}'"
                + (f": {reason[0]}" if reason else "") + ". See its run/solver.live.log."))
            break
    (output_dir / STAGE_REPORT_NAME).write_text(json.dumps(stage, indent=2) + "\n", encoding="utf-8")
    return stage


def print_report(report: dict) -> None:
    print(f"status: {report['status']}" + (f" ({report['message']})" if report.get("message") else ""))
    for level in report.get("levels", []):
        print(f"  level {level['upstream_level_m']:8.2f} m ({level['fill_fraction']:.0%})"
              + (f", wall {level['wall_temperature_c']:g} C ({level['wall_temperature_change_k']:+g} K)"
                 if "wall_temperature_c" in level else "")
              + (f", wall tension {level['maximum_principal_tensile_stress_pa'] / 1e6:.3f} MPa"
                 if "maximum_principal_tensile_stress_pa" in level else "") + ": "
              f"opened {level['opened_area_m2']:7.1f} m2 ({level['opened_share']:.0%}), "
              f"largest opening {level['largest_opening_m'] * 1e3:8.4f} mm, "
              f"sliding {level['largest_sliding_m'] * 1e3:7.4f} mm, "
              f"wall displacement {level['maximum_wall_displacement_m'] * 1e3:7.3f} mm, "
              f"check {level['opening_check_largest_difference_m'] * 1e3:.2e} mm")
    if "final_wall_stress" in report:
        stress = report["final_wall_stress"]
        print(f"  wall peak tension {stress['maximum_principal_tensile_stress_pa'] / 1e6:.3f} MPa, "
              f"peak compression {stress['maximum_principal_compressive_stress_pa'] / 1e6:.3f} MPa")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="prepare, solve and report one joint case on the dam")
    runner.add_argument("case", choices=sorted(CASES))
    source = runner.add_mutually_exclusive_group(required=True)
    source.add_argument("--job", type=Path, help="finished job directory (uses its cracking/aster_elastic_baseline)")
    source.add_argument("--baseline-dir", type=Path)
    runner.add_argument("--closure-temperature-c", type=float, metavar="CELSIUS",
                        help="closure temperature of the wall for a cooling case, at which it is free of thermal "
                             f"stress (default {CLOSURE_TEMPERATURE_C:g})")
    runner.add_argument("--wall-temperatures-c", type=float, nargs="+", metavar="CELSIUS",
                        help="wall temperatures of a cooling case, each lower than the one before and all below "
                             "the closure temperature (each is about a minute of solving on the dam; default "
                             f"{' '.join(f'{value:g}' for value in WALL_TEMPERATURES_C)})")
    for sub in (runner,):
        sub.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
        sub.add_argument("--time-limit-s", type=int, default=7200,
                         help=f"solver time limit in seconds (at most {MAXIMUM_TIME_LIMIT_S})")
    fixture = commands.add_parser("fixture", help="two-block check against a hand calculation")
    fixture.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    fixture.add_argument("--time-limit-s", type=int, default=7200)
    fixture.add_argument("--cooling", action="store_true",
                         help="run only the check of the temperature load against free thermal contraction")
    stage = commands.add_parser("app", help="the app's stage: the dry joint, then water in the joint")
    stage.add_argument("--baseline-dir", type=Path, required=True)
    stage.add_argument("--output-dir", type=Path, required=True)
    stage.add_argument("--time-limit-s", type=int, default=7200, help="limit of each of the two solves")
    for sub in (runner, fixture, stage):
        sub.add_argument("--progress-log", type=Path, help="append a timestamped line per stage to this file")
    arguments = parser.parse_args()
    set_progress_log(arguments.progress_log, echo=arguments.command == "app")
    if arguments.time_limit_s > MAXIMUM_TIME_LIMIT_S:
        parser.error(f"--time-limit-s may not exceed {MAXIMUM_TIME_LIMIT_S} s")
    if arguments.command == "app":
        outcome = run_stage(arguments.baseline_dir, arguments.output_dir, arguments.time_limit_s)
        sys.exit(0 if outcome["status"] == "completed" else 2)
    if arguments.command == "fixture":
        from Aster.dam_joint_fixture import run_cooling_fixture, run_fixture
        check = run_cooling_fixture if arguments.cooling else run_fixture
        sys.exit(0 if check(arguments.output_root, arguments.time_limit_s)["passed"] else 2)
    if ((arguments.closure_temperature_c is not None or arguments.wall_temperatures_c)
            and "cooling" not in CASES[arguments.case]):
        parser.error(f"Temperatures need a cooling case; '{arguments.case}' is not one")
    baseline = arguments.baseline_dir or arguments.job / "cracking" / "aster_elastic_baseline"
    try:
        report = run(arguments.case, baseline, arguments.output_root, arguments.time_limit_s,
                     arguments.closure_temperature_c, arguments.wall_temperatures_c)
    except JointCaseError as error:
        parser.error(str(error))
    print_report(report)
    sys.exit(0 if report["status"] == "completed" else 2)


if __name__ == "__main__":
    main()
