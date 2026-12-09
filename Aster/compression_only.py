"""Full-volume compression/displacement assessment with no practical tensile capacity."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_ROOT_NAME = "aster_crack_submodel"
REPORT_NAME = "crack_report.json"
SCENARIO_NAME = "Aster_Compression_Only"
DEFAULT_CONSTITUTIVE_LAW = "ENDO_LOCA_TC"
SUPPORTED_CONSTITUTIVE_LAWS = {"ENDO_LOCA_TC", "ENDO_ORTH_BETON"}
PRACTICAL_TENSILE_LIMIT_PA = 100_000.0
NORMALIZED_TENSILE_ENERGY = 4.0
TENSILE_HARDENING = 1.0
VISCOUS_REGULARIZATION_S = 1.0e-3
COMPRESSION_ONSET_FRACTION = 0.4
DEFAULT_THREADS = 8
DEFAULT_MEMORY_MIB = 20480
GRAVITY_LOAD_STEPS = 1
DEFAULT_RELATIVE_RESIDUAL = 5.0e-6
DEFAULT_NEWTON_ITERATIONS = 100
DEFAULT_INTERNAL_NEWTON_ITERATIONS = 100
DEFAULT_INTERNAL_RELATIVE_RESIDUAL = 1.0e-7
WSL_WORK_ROOT = "/var/tmp/lamb_compression_only"
PILOT_STEPS = 10
CONTACT_LOAD_STEPS = 40
PILOT_COEFFICIENT = 0.5
BASE_JOINT_NORMAL_STIFFNESS_PA_PER_M = 1.25e11
BASE_JOINT_TANGENTIAL_STIFFNESS_PA_PER_M = 1.25e11
BASE_JOINT_FRICTION = 0.8
BASE_JOINT_ADHESION_PA = 1_000.0
BASE_JOINT_TANGENTIAL_HARDENING_PA_PER_M = 1.25e10
CONTROLLED_CRACK_RESIDUAL_STIFFNESS_FRACTION = 1.0e-3
FULL_HEEL_RESIDUAL_STIFFNESS_FRACTION = 1.0e-1
FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M = 12.5e-3
DEFAULT_WALL_REGION_CRACK_OPENING_M = 12.5e-3
SMALL_STRAIN_DISPLACEMENT_FRACTION = 1.0e-2


def enabled(config: dict) -> bool:
    selection = config.get("damage_selection") or {}
    return selection.get("use_compression_only") is True


def heel_joint_enabled(config: dict) -> bool:
    selection = config.get("damage_selection") or {}
    if selection.get("use_wall_foundation_joint") is not True:
        return False
    mode = controlled_crack_mode(config)
    if mode == "upstream_heel_depth":
        return float(selection.get("heel_crack_depth_m", 0.0)) > 0.0
    if mode == "vertical_downstream":
        return False
    return True


def vertical_joint_enabled(config: dict) -> bool:
    selection = config.get("damage_selection") or {}
    configured_joints = selection.get("damaged_downstream_joints_m")
    if isinstance(configured_joints, dict):
        if any(
            configured_joints.get(f"joint_{index}") is not None
            for index in range(1, 6)
        ):
            return (
                float(selection.get("damaged_downstream_depth_m", 0.0))
                > 0.0
            )
    selected_region_joints = (
        ()
        if isinstance(configured_joints, dict)
        else selection.get("wall_region_joints_to_crack", ())
    )
    if (
        isinstance(selected_region_joints, list)
        and any(value is True for value in selected_region_joints)
    ):
        return float(
            selection.get("downstream_crack_radial_depth_m", 0.0)
        ) > 0.0
    if "use_downstream_wall_cracking" in selection:
        return (
            selection.get("use_downstream_wall_cracking") is True
            and float(
                selection.get("downstream_crack_radial_depth_m", 0.0)
            ) > 0.0
        )
    if selection.get("use_all_downstream_element_edges") is True:
        return (
            float(
                selection.get("downstream_crack_radial_depth_m", 0.0)
            ) > 0.0
        )
    enabled = selection.get("use_vertical_wall_joint")
    if enabled is None:
        enabled = (
            controlled_crack_mode(config) == "vertical_downstream"
            and selection.get("use_wall_foundation_joint") is True
        )
    return (
        enabled is True
        and float(selection.get("vertical_crack_depth_m", 0.0)) > 0.0
    )


def controlled_joint_enabled(config: dict) -> bool:
    return heel_joint_enabled(config) or vertical_joint_enabled(config)


def controlled_crack_mode(config: dict) -> str:
    selection = config.get("damage_selection") or {}
    return selection.get(
        "wall_foundation_crack_mode",
        "upstream_heel_depth",
    )


def residual_stiffness_fraction(config: dict) -> float:
    return (
        FULL_HEEL_RESIDUAL_STIFFNESS_FRACTION
        if controlled_crack_mode(config) in (
            "upstream_heel_depth",
            "vertical_downstream",
        )
        else CONTROLLED_CRACK_RESIDUAL_STIFFNESS_FRACTION
    )


def wall_region_crack_opening_m(config: dict) -> float:
    selection = config.get("damage_selection") or {}
    return float(
        selection.get(
            "wall_region_crack_opening_m",
            DEFAULT_WALL_REGION_CRACK_OPENING_M,
        )
    )


def configured_wall_regions(arrays: dict, config: dict) -> dict:
    from Aster.wall_regions import add_bonded_wall_regions

    return add_bonded_wall_regions(arrays, config)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_float_or_none(value: object) -> float | None:
    result = float(value)
    return result if math.isfinite(result) else None


def finite_float_list_or_none(values: object) -> list[float | None]:
    return [
        finite_float_or_none(value)
        for value in np.asarray(values, dtype=float).reshape(-1)
    ]


def constitutive_law(config: dict) -> str:
    selection = config.get("damage_selection") or {}
    law = selection.get("compression_constitutive_law", DEFAULT_CONSTITUTIVE_LAW)
    if law not in SUPPORTED_CONSTITUTIVE_LAWS:
        raise ValueError(
            "damage_selection.compression_constitutive_law must be one of "
            + ", ".join(sorted(SUPPORTED_CONSTITUTIVE_LAWS))
        )
    return law


def material_parameters(config: dict) -> dict:
    concrete = config["material"]["concrete"]
    compressive = float(concrete["compressive_strength_pa"])
    if not math.isfinite(compressive) or compressive <= 0.0:
        raise ValueError("Compression-only analysis requires positive concrete compressive strength")
    parameters = {
        "youngs_modulus_pa": float(concrete["youngs_modulus"]),
        "poissons_ratio": float(concrete["poisson_ratio"]),
        "density": float(concrete["density"]),
        "tensile_strength_pa": float(concrete["tensile_strength_pa"]),
        "compressive_strength_pa": compressive,
    }
    if constitutive_law(config) == "ENDO_ORTH_BETON":
        from Aster.endo_orth_beton import (
            parameters_from_config,
            postpeak_tensile_strain,
        )

        orth = parameters_from_config(config)
        parameters["endo_orth_beton"] = {
            "alpha": orth.alpha,
            "k0_pa": orth.k0_pa,
            "k1_pa": orth.k1_pa,
            "k2": orth.k2,
            "ecrob_pa": orth.ecrob_pa,
            "ecrod_pa": orth.ecrod_pa,
        }
        parameters["postpeak_tensile_target_pa"] = float(
            config["residual_target_tensile_stress_pa"]
        )
        parameters["postpeak_tensile_strain"] = postpeak_tensile_strain(config)
        return parameters
    parameters.update({
        "tensile_limit_pa": PRACTICAL_TENSILE_LIMIT_PA,
        "normalized_tensile_energy": NORMALIZED_TENSILE_ENERGY,
        "tensile_hardening": TENSILE_HARDENING,
        "compression_onset_pa": COMPRESSION_ONSET_FRACTION * compressive,
        "viscous_regularization_s": VISCOUS_REGULARIZATION_S,
    })
    return parameters


def _replace_once(source: str, start: str, end: str, replacement: str, label: str) -> str:
    first = source.find(start)
    if first < 0:
        raise ValueError(f"Compression-only case is missing {label} start")
    last = source.find(end, first)
    if last < 0:
        raise ValueError(f"Compression-only case is missing {label} end")
    return source[:first] + replacement + source[last:]


def _linux_report_path(path: Path) -> str:
    text = str(path.resolve())
    windows = PureWindowsPath(text)
    if not windows.drive:
        return text.replace("\\", "/")
    rest = windows.as_posix()[2:]
    return f"/mnt/{windows.drive[0].lower()}{rest}"


def _add_wall_foundation_joint(
    case: str,
    gravity_spring_lines: list[str] | tuple[str, ...] = (),
    crack_spring_lines: list[str] | tuple[str, ...] = (),
    *,
    use_contact: bool = True,
) -> str:
    model_anchor = (
        "        _F(GROUP_MA='WALL_FOUNDATION_SPRINGS', PHENOMENE='MECANIQUE', "
        "MODELISATION='DIS_T'),"
    )
    if case.count(model_anchor) != 1:
        raise ValueError("Heel-joint case requires one WALL_FOUNDATION_SPRINGS model")
    if use_contact:
        orientation_anchor = (
            "ORIE_PEAU_3D=_F(GROUP_MA=('UPSTREAM', 'DOWNSTREAM', 'CREST'))"
        )
        if case.count(orientation_anchor) != 1:
            raise ValueError("Heel-contact case requires oriented pressure surfaces")
        case = case.replace(
            orientation_anchor,
            "ORIE_PEAU=(\n"
            "        _F(GROUP_MA_PEAU=('UPSTREAM', 'DOWNSTREAM', 'CREST')),\n"
            "        _F(\n"
            "            GROUP_MA_PEAU='HEEL_WALL',\n"
            "            GROUP_MA_INTERNE=('WALL', 'WALL_TETRA', 'CREST_BODY'),\n"
            "        ),\n"
            "        _F(\n"
            "            GROUP_MA_PEAU='HEEL_FOUNDATION',\n"
            "            GROUP_MA_INTERNE='FOUNDATION',\n"
            "        ),\n"
            "    )",
        )
    else:
        orientation_anchor = (
            "ORIE_PEAU_3D=_F(GROUP_MA=('UPSTREAM', 'DOWNSTREAM', 'CREST'))"
        )
        if case.count(orientation_anchor) != 1:
            raise ValueError("Crack case requires oriented pressure surfaces")
        case = case.replace(
            orientation_anchor,
            "ORIE_PEAU=_F(\n"
            "        GROUP_MA_PEAU=('UPSTREAM', 'DOWNSTREAM', 'CREST'),\n"
            "        GROUP_MA_INTERNE=('WALL', 'WALL_TETRA', 'CREST_BODY'),\n"
            "    )",
        )
    cara_start = case.find("CARA_ROCK = AFFE_CARA_ELEM(")
    cara_end = case.find("RESU = MECA_STATIQUE(", cara_start)
    if cara_start < 0 or cara_end < 0:
        raise ValueError(
            "Heel-contact case requires the baseline element-characteristic block"
        )
    original_cara = case[cara_start:cara_end]
    gravity_cara = "\n".join(
        line for line in original_cara.splitlines()
        if "CARA='K_T_D_L'" not in line
    ).replace(
        "CARA_ROCK = AFFE_CARA_ELEM(",
        "CARA_ROCK_GRAVITY = AFFE_CARA_ELEM(",
        1,
    )
    if gravity_spring_lines:
        gravity_cara = gravity_cara.replace(
            "    DISCRET=(\n",
            "    DISCRET=(\n" + "\n".join(gravity_spring_lines) + "\n",
        )
    filtered = [
        line for line in case.splitlines()
        if "CARA='K_T_D_L'" not in line
    ]
    case = "\n".join(filtered) + "\n"
    discret_anchor = "    DISCRET=(\n"
    if crack_spring_lines:
        if case.count(discret_anchor) != 1:
            raise ValueError("Heel-joint case requires one DISCRET characteristic block")
        case = case.replace(
            discret_anchor,
            discret_anchor + "\n".join(crack_spring_lines) + "\n",
        )
    cara_position = case.find("CARA_ROCK = AFFE_CARA_ELEM(")
    if cara_position < 0:
        raise ValueError("Heel-contact case lost its reduced characteristic block")
    case = case[:cara_position] + gravity_cara + "\n" + case[cara_position:]
    chmat_anchor = "CHMAT = AFFE_MATERIAU(\n"
    if case.count(chmat_anchor) != 1:
        raise ValueError("Heel-joint case requires one material assignment block")
    contact = (
        "HEEL_CONTACT = DEFI_CONTACT(\n"
        "    MODELE=MODELE,\n"
        "    FORMULATION='DISCRETE',\n"
        "    REAC_GEOM='SANS',\n"
        "    ZONE=_F(\n"
        "        GROUP_MA_MAIT='HEEL_WALL',\n"
        "        GROUP_MA_ESCL='HEEL_FOUNDATION',\n"
        "        APPARIEMENT='NODAL',\n"
        "        NORMALE='MAIT',\n"
        "        VECT_MAIT='FIXE',\n"
        "        MAIT_FIXE=(0.0, 0.0, -1.0),\n"
        "    ),\n"
        ")\n\n"
    )
    return (
        case.replace(chmat_anchor, contact + chmat_anchor)
        if use_contact
        else case
    )


def with_unilateral_downstream_joints(case: str) -> str:
    normal_stiffness = float(BASE_JOINT_NORMAL_STIFFNESS_PA_PER_M)
    tangential_stiffness = float(BASE_JOINT_TANGENTIAL_STIFFNESS_PA_PER_M)
    friction = float(BASE_JOINT_FRICTION)
    adhesion = float(BASE_JOINT_ADHESION_PA)
    tangential_penalty = float(BASE_JOINT_TANGENTIAL_HARDENING_PA_PER_M)
    if (
        normal_stiffness <= 0.0
        or tangential_stiffness <= 0.0
        or tangential_penalty <= 0.0
        or not 0.0 <= friction
    ):
        raise ValueError("Unilateral joint parameters must be positive")

    model_anchor = (
        "        _F(GROUP_MA='WALL_FOUNDATION_SPRINGS', "
        "PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),\n"
    )
    if case.count(model_anchor) != 1:
        raise ValueError(
            "Unilateral joint model requires one wall/foundation spring assignment"
        )
    case = case.replace(
        model_anchor,
        model_anchor
        + "        _F(GROUP_MA='JOINTS', PHENOMENE='MECANIQUE', "
        "MODELISATION='3D_JOINT'),\n",
    )
    material_assignment = (
        "        _F(GROUP_MA='BEDROCK', MATER=BEDROCK_MAT),\n"
    )
    if case.count(material_assignment) != 1:
        raise ValueError(
            "Unilateral joint model requires one bedrock material assignment"
        )
    case = case.replace(
        material_assignment,
        material_assignment
        + "        _F(GROUP_MA='JOINTS', MATER=DOWNSTREAM_JOINT_MAT),\n",
    )

    material = (
        "DOWNSTREAM_JOINT_MAT = DEFI_MATERIAU(\n"
        "    JOINT_MECA_FROT=_F(\n"
        f"        K_N={normal_stiffness:.12g},\n"
        f"        K_T={tangential_stiffness:.12g},\n"
        f"        MU={friction:.12g},\n"
        f"        ADHESION={adhesion:.12g},\n"
        f"        PENA_TANG={tangential_penalty:.12g},\n"
        "    ),\n"
        ")\n\n"
    )
    chmat_anchor = "CHMAT = AFFE_MATERIAU(\n"
    if case.count(chmat_anchor) != 1:
        raise ValueError(
            "Unilateral joint model requires one material assignment block"
        )
    return case.replace(chmat_anchor, material + chmat_anchor)


def wall_foundation_spring_lines(
    arrays: dict,
    reduced_rows: set[int] | frozenset[int] = frozenset(),
    residual_fraction: float = 1.0,
) -> list[str]:
    stiffness = np.asarray(arrays["interface_stiffness_n_per_m"], dtype=float)
    if "interface_compact_group_ids" in arrays:
        group_ids = np.asarray(
            arrays["interface_compact_group_ids"], dtype=np.int64
        )
        field = (
            "interface_compact_gravity_stiffness_n_per_m"
            if residual_fraction == 1.0
            else "interface_compact_crack_stiffness_n_per_m"
        )
        group_stiffness = np.asarray(arrays[field], dtype=float)
        return [
            f"        _F(GROUP_MA='K_IF_{int(group_id):05d}', "
            f"REPERE='GLOBAL', CARA='K_T_D_L', "
            f"VALE=({values[0]:.12g}, {values[1]:.12g}, "
            f"{values[2]:.12g})),"
            for group_id, values in enumerate(group_stiffness)
        ]
    lines = []
    for row, values in enumerate(stiffness):
        factor = residual_fraction if row in reduced_rows else 1.0
        value = factor * values
        lines.append(
            f"        _F(GROUP_MA='SPR_WF_{row:05d}', REPERE='GLOBAL', "
            f"CARA='K_T_D_L', VALE=({value[0]:.12g}, {value[1]:.12g}, "
            f"{value[2]:.12g})),"
        )
    return lines


def persist_joint_mesh_arrays(
    path: Path,
    arrays: dict,
    *,
    compact_all_edge_groups: bool,
    selected_spring_rows: set[int] | frozenset[int],
    residual_fraction: float,
) -> None:
    if compact_all_edge_groups:
        gravity_stiffness = np.asarray(
            arrays["interface_stiffness_n_per_m"],
            dtype=float,
        )
        crack_stiffness = gravity_stiffness.copy()
        crack_stiffness[
            np.asarray(sorted(selected_spring_rows), dtype=np.int64)
        ] *= residual_fraction
        group_ids = np.empty(len(gravity_stiffness), dtype=np.int64)
        keys: dict[tuple[tuple[float, ...], tuple[float, ...]], int] = {}
        gravity_group_values = []
        crack_group_values = []
        for row, (gravity, crack) in enumerate(zip(
            gravity_stiffness, crack_stiffness
        )):
            key = (
                tuple(float(value) for value in gravity),
                tuple(float(value) for value in crack),
            )
            group_id = keys.get(key)
            if group_id is None:
                group_id = len(keys)
                keys[key] = group_id
                gravity_group_values.append(gravity)
                crack_group_values.append(crack)
            group_ids[row] = group_id
        arrays["interface_compact_group_ids"] = group_ids
        arrays["interface_compact_gravity_stiffness_n_per_m"] = np.asarray(
            gravity_group_values, dtype=float
        )
        arrays["interface_compact_crack_stiffness_n_per_m"] = np.asarray(
            crack_group_values, dtype=float
        )
        arrays["compact_interface_spring_groups"] = np.asarray(True)
    np.savez_compressed(path, **arrays)


def render_case(
    baseline_case: str,
    config: dict,
    report_path: Path,
    gravity_spring_lines: list[str] | tuple[str, ...] = (),
    crack_spring_lines: list[str] | tuple[str, ...] = (),
    heel_contact_pairs: list[list[int]] | None = None,
    heel_contact_normals: list[list[float]] | None = None,
    crest_node_ids: list[int] | None = None,
    controlled_crack_initial_state: dict | None = None,
) -> str:
    parameters = material_parameters(config)
    elastic_groups = (
        "('BEDROCK', 'OUTER_SPRINGS')"
        if (config.get("bedrock_analysis") or {}).get("mode")
        == "full_volume"
        else "'OUTER_SPRINGS'"
    )
    controls = (config.get("fracture_debug") or {}).get("aster") or {}
    law = constitutive_law(config)
    heel_joint = controlled_joint_enabled(config)
    use_contact = (
        heel_joint
        and controlled_crack_mode(config)
        not in ("upstream_heel_depth", "vertical_downstream")
    )
    case = (
        _add_wall_foundation_joint(
            baseline_case,
            gravity_spring_lines,
            crack_spring_lines,
            use_contact=use_contact,
        )
        if heel_joint
        else baseline_case
    )
    relative_residual = float(
        controls.get("relative_residual_tolerance", DEFAULT_RELATIVE_RESIDUAL)
    )
    iterations = max(
        1, int(controls.get("maximum_iterations", DEFAULT_NEWTON_ITERATIONS))
    )
    internal_iterations = max(
        1, int(
            controls.get(
                "internal_maximum_iterations",
                DEFAULT_INTERNAL_NEWTON_ITERATIONS,
            )
        ),
    )
    internal_relative_residual = float(
        controls.get(
            "internal_relative_residual_tolerance",
            DEFAULT_INTERNAL_RELATIVE_RESIDUAL,
        )
    )
    subdivision_levels = max(
        1, int(
            controls.get(
                "subdivision_levels",
                8,
            )
        ),
    )

    material_prefix = (
        "CONCRETE_MAT = DEFI_MATERIAU(\n"
        "    ELAS=_F(\n"
        f"        E={parameters['youngs_modulus_pa']:.12g},\n"
        f"        NU={parameters['poissons_ratio']:.12g},\n"
        f"        RHO={parameters['density']:.12g},\n"
        "    ),\n"
    )
    if law == "ENDO_ORTH_BETON":
        orth = parameters["endo_orth_beton"]
        material = material_prefix + (
            "    ENDO_ORTH_BETON=_F(\n"
            f"        ALPHA={orth['alpha']:.12g},\n"
            f"        K0={orth['k0_pa']:.12g},\n"
            f"        K1={orth['k1_pa']:.12g},\n"
            f"        K2={orth['k2']:.12g},\n"
            f"        ECROB={orth['ecrob_pa']:.12g},\n"
            f"        ECROD={orth['ecrod_pa']:.12g},\n"
            "    ),\n"
            ")\n\n"
        )
    else:
        material = material_prefix + (
            "    ENDO_LOCA_TC=_F(\n"
            f"        ENER_TRAC_RUPT_N={parameters['normalized_tensile_energy']:.12g},\n"
            f"        COEF_ECRO_TRAC={parameters['tensile_hardening']:.12g},\n"
            f"        FT={parameters['tensile_limit_pa']:.12g},\n"
            f"        SIGM_COMP_SEUIL={parameters['compression_onset_pa']:.12g},\n"
            f"        FC={parameters['compressive_strength_pa']:.12g},\n"
            f"        TAU_REGU_VISC={parameters['viscous_regularization_s']:.12g},\n"
            "    ),\n"
            ")\n\n"
        )
    case = _replace_once(
        case,
        "CONCRETE_MAT = DEFI_MATERIAU(",
        "BEDROCK_MAT = DEFI_MATERIAU(",
        material,
        "concrete material",
    )
    unilateral_joints = int(
        (controlled_crack_initial_state or {}).get(
            "unilateral_joint_cell_count", 0
        )
    ) > 0
    formation_interfaces = (
        (controlled_crack_initial_state or {}).get(
            "formation_interfaces", ()
        )
        if unilateral_joints
        else ()
    )
    if unilateral_joints:
        case = with_unilateral_downstream_joints(case)
        if formation_interfaces:
            group_names = ", ".join(
                f"'CRK_SLAVE_"
                f"{int(interface['interface_id']):05d}'"
                for interface in formation_interfaces
            )
            joint_anchor = (
                "        _F(GROUP_MA='JOINTS', PHENOMENE='MECANIQUE', "
                "MODELISATION='3D_JOINT'),"
            )
            if case.count(joint_anchor) != 1:
                raise ValueError(
                    "Controlled-contact model requires one joint assignment"
                )
            case = case.replace(
                joint_anchor,
                joint_anchor
                + "\n        _F(GROUP_MA=("
                + group_names
                + "), PHENOMENE='MECANIQUE', MODELISATION='3D'),",
                1,
            )

    if law == "ENDO_ORTH_BETON" and heel_joint:
        full_load_steps = CONTACT_LOAD_STEPS if unilateral_joints else 1
        reservoir_type = "FIXE_CSTE"
        pilot = ""
        line_search = "    RECH_LINEAIRE=_F(METHODE='CORDE', ITER_LINE_MAXI=12),\n"
    elif law == "ENDO_ORTH_BETON":
        full_load_steps = PILOT_STEPS
        reservoir_type = "FIXE_PILO"
        pilot = f"""
    PILOTAGE=_F(
        TYPE='PRED_ELAS',
        GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'),
        COEF_MULT={PILOT_COEFFICIENT:.12g},
        ETA_PILO_MIN=0.0,
        ETA_PILO_MAX=1.000001,
        ETA_PILO_R_MIN=0.0,
        ETA_PILO_R_MAX=10.0,
        SELECTION='RESIDU',
    ),
"""
        line_search = ""
    else:
        full_load_steps = 1
        reservoir_type = "FIXE_CSTE"
        pilot = ""
        line_search = "    RECH_LINEAIRE=_F(METHODE='CORDE', ITER_LINE_MAXI=12),\n"

    contact_argument = "    CONTACT=HEEL_CONTACT,\n" if use_contact else ""
    continuum_relation = "ELAS" if heel_joint else law
    gravity_line_search = (
        "    RECH_LINEAIRE=_F(METHODE='CORDE', ITER_LINE_MAXI=12),\n"
        if unilateral_joints or not heel_joint
        else ""
    )
    gravity_contact = contact_argument
    gravity_cara = "CARA_ROCK"
    gravity_load_steps = (
        PILOT_STEPS if unilateral_joints else GRAVITY_LOAD_STEPS
    )
    joint_behavior = (
        "        _F(RELATION='JOINT_MECA_FROT', GROUP_MA='JOINTS'),\n"
        if unilateral_joints
        else ""
    )
    hydraulic_ramp = (
        """HYDRAULIC_RAMP = DEFI_FONCTION(
    NOM_PARA='INST',
    VALE=(1.0, 0.0, 1.2, 0.0, 2.0, 1.0),
    PROL_GAUCHE='CONSTANT',
    PROL_DROITE='CONSTANT',
)
"""
        if unilateral_joints
        else ""
    )
    formation = ""
    formation_excitation = ""
    if formation_interfaces:
        lines = []
        for interface in formation_interfaces:
            opening = float(interface["opening_m"])
            normal = np.asarray(interface["normal"], dtype=float)
            displacement = opening * normal
            interface_id = int(interface["interface_id"])
            lines.append(
                "        _F("
                f"GROUP_MA='CRK_SLAVE_{interface_id:05d}', "
                f"DX={displacement[0]:.12g}, "
                f"DY={displacement[1]:.12g}, "
                f"DZ={displacement[2]:.12g}),"
            )
        formation = (
            "CRACK_FORMATION = AFFE_CHAR_MECA(\n"
            "    MODELE=MODELE,\n"
            "    FACE_IMPO=(\n"
            + "\n".join(lines)
            + "\n    ),\n"
            ")\n"
            "CRACK_FORMATION_RAMP = DEFI_FONCTION(\n"
            "    NOM_PARA='INST',\n"
            "    VALE=(1.0, 0.0, 1.1, 1.0, 1.2, 0.0, 2.0, 0.0),\n"
            "    PROL_GAUCHE='CONSTANT',\n"
            "    PROL_DROITE='CONSTANT',\n"
            ")\n"
        )
        formation_excitation = (
            "_F(CHARGE=CRACK_FORMATION, FONC_MULT="
            "CRACK_FORMATION_RAMP),"
        )
    pressure_excitation = (
        "_F(CHARGE=PRESSIONS, FONC_MULT=HYDRAULIC_RAMP),"
        if unilateral_joints
        else f"_F(CHARGE=PRESSIONS, TYPE_CHARGE='{reservoir_type}'),"
    )

    gravity_continuum_relation = (
        "ELAS" if unilateral_joints else continuum_relation
    )
    solve = f"""
COMPRESSION_RAMP = DEFI_FONCTION(
    NOM_PARA='INST',
    VALE=(0.0, 0.0, 1.0, 1.0),
    PROL_DROITE='CONSTANT',
)
{hydraulic_ramp}\
{formation}\
COMPRESSION_TIMES = DEFI_LIST_REEL(
    DEBUT=0.0,
    INTERVALLE=_F(JUSQU_A=1.0, NOMBRE={gravity_load_steps}),
)
COMPRESSION_STEPS = DEFI_LIST_INST(
    DEFI_LIST=_F(LIST_INST=COMPRESSION_TIMES),
    ECHEC=_F(
        ACTION='DECOUPE',
        SUBD_PAS=4,
        SUBD_NIVEAU={subdivision_levels},
    ),
)
RESU = STAT_NON_LINE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM={gravity_cara},
{gravity_contact}    EXCIT=(
        _F(CHARGE=GRAVITE, FONC_MULT=COMPRESSION_RAMP),
        _F(CHARGE=CREST_SURCHARGE, FONC_MULT=COMPRESSION_RAMP),
    ),
    COMPORTEMENT=(
        _F(RELATION='ELAS', GROUP_MA={elastic_groups}),
        _F(
            RELATION='{gravity_continuum_relation}',
            GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'),
            DEFORMATION='PETIT',
            ITER_INTE_MAXI={internal_iterations},
            RESI_INTE={internal_relative_residual:.12g},
        ),
{joint_behavior}\
    ),
    INCREMENT=_F(LIST_INST=COMPRESSION_STEPS),
    NEWTON=_F(MATRICE='TANGENTE', REAC_ITER=1),
{gravity_line_search}    CONVERGENCE=_F(
        RESI_GLOB_RELA={relative_residual:.12g},
        ITER_GLOB_MAXI={iterations},
    ),
    SOLVEUR=_F(METHODE='MUMPS', NPREC=12),
)
FULL_LOAD_TIMES = DEFI_LIST_REEL(
    DEBUT=1.0,
    INTERVALLE=_F(JUSQU_A=2.0, NOMBRE={full_load_steps}),
)
FULL_LOAD_STEPS = DEFI_LIST_INST(
    DEFI_LIST=_F(LIST_INST=FULL_LOAD_TIMES),
    ECHEC=_F(
        ACTION='DECOUPE',
        SUBD_PAS=4,
        SUBD_NIVEAU={subdivision_levels},
    ),
)
RESU = STAT_NON_LINE(
    reuse=RESU,
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
{contact_argument}    ETAT_INIT=_F(EVOL_NOLI=RESU, INST=1.0),
    EXCIT=(
        _F(CHARGE=GRAVITE, TYPE_CHARGE='FIXE_CSTE'),
        _F(CHARGE=CREST_SURCHARGE, TYPE_CHARGE='FIXE_CSTE'),
        {pressure_excitation}
        {formation_excitation}
    ),
    COMPORTEMENT=(
        _F(RELATION='ELAS', GROUP_MA={elastic_groups}),
        _F(
            RELATION='{continuum_relation}',
            GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'),
            DEFORMATION='PETIT',
            ITER_INTE_MAXI={internal_iterations},
            RESI_INTE={internal_relative_residual:.12g},
        ),
{joint_behavior}\
    ),
    INCREMENT=_F(LIST_INST=FULL_LOAD_STEPS),
    NEWTON=_F(MATRICE='TANGENTE', PAS_MINI_ELAS=1.0e-8, REAC_ITER=1),
{line_search}{pilot.rstrip()}
    CONVERGENCE=_F(
        RESI_GLOB_RELA={relative_residual:.12g},
        ITER_GLOB_MAXI={iterations},
    ),
    SOLVEUR=_F(METHODE='MUMPS', NPREC=12),
)

"""
    case = _replace_once(
        case,
        "RESU = MECA_STATIQUE(",
        "RESU = CALC_CHAMP(",
        solve,
        "nonlinear solve",
    )
    case = case.replace(
        "CONTRAINTE=('SIEF_ELGA', 'SIGM_NOEU'),",
        "CONTRAINTE=('SIGM_NOEU',),",
    )
    criteria = (
        "RESU = CALC_CHAMP(\n"
        "    reuse=RESU,\n"
        "    RESULTAT=RESU,\n"
        "    GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'),\n"
        "    CRITERES=('SIEQ_NOEU',),\n"
        ")\n"
    )
    case = case.replace(
        "NOM_CHAM=('DEPL', 'SIGM_NOEU')",
        "NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU')",
    )

    if law == "ENDO_ORTH_BETON":
        if heel_joint:
            load_factor_code = """
_compression_indexes = np.asarray(RESU.getIndexes(), dtype=np.int64)
_compression_instants = np.asarray(
    RESU.getAccessParameters()['INST'], dtype=float)
_compression_position = int(np.nanargmax(_compression_instants))
_compression_reached = float(max(
    0.0, _compression_instants[_compression_position] - 1.0))
_compression_last_reached = _compression_reached
_compression_order = int(_compression_indexes[_compression_position])
_compression_pilot_descending = False
"""
        else:
            load_factor_code = """
_compression_eta_function = RECU_FONCTION(
    RESULTAT=RESU,
    NOM_PARA_RESU='ETA_PILOTAGE',
    TOUT_ORDRE='OUI',
)
_compression_eta_times, _compression_eta = (
    np.asarray(values, dtype=float)
    for values in _compression_eta_function.Valeurs()
)
_compression_access = RESU.getAccessParameters()
if 'INST' not in _compression_access:
    raise RuntimeError('ENDO_ORTH_BETON result does not expose INST history')
_compression_instants = np.asarray(_compression_access['INST'], dtype=float)
_compression_indexes = np.asarray(RESU.getIndexes(), dtype=np.int64)
if len(_compression_instants) != len(_compression_indexes):
    raise RuntimeError('ENDO_ORTH_BETON result history is incomplete')
_compression_eta_position = int(np.nanargmax(_compression_eta))
_compression_instant = float(_compression_eta_times[_compression_eta_position])
_compression_position = int(
    np.argmin(np.abs(_compression_instants - _compression_instant)))
if not np.isclose(
    _compression_instants[_compression_position],
    _compression_instant,
    rtol=0.0,
    atol=1.0e-10,
):
    raise RuntimeError('ENDO_ORTH_BETON ETA_PILOTAGE instant cannot be matched')
_compression_reached = float(_compression_eta[_compression_eta_position])
_compression_order = int(_compression_indexes[_compression_position])
_compression_last_reached = float(_compression_eta[-1])
_compression_pilot_descending = (
    _compression_last_reached < _compression_reached - 1.0e-6)
"""
        damage_code = (
            "_compression_damage_maxima = {}"
            if heel_joint
            else """
def _compression_damage(field, group):
    values = []
    for component in ('V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7'):
        component_values, unused = field.getValuesWithDescription(
            [component], [group])
        current = np.asarray(component_values, dtype=float)
        if len(current):
            values.append(float(current.max()))
    return values

_compression_damage_field = RESU.getField('VARI_ELGA', _compression_order)
_compression_damage_maxima = {}
for _compression_group in ('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'):
    if len(MAIL.getCells(_compression_group)):
        _compression_damage_maxima[_compression_group] = _compression_damage(
            _compression_damage_field, _compression_group)
"""
        )
        law_limitations = """[
        'Local distributed damage is not a discrete crack prediction.',
        'Tensile and compression strengths depend on calibrated ENDO_ORTH_BETON parameters.',
        'Anisotropic tensile damage and isotropic compression damage are local and mesh-dependent.',
        'Full 33 m acceptance requires the piloted physical load factor to reach at least 1.',
    ]"""
        if heel_joint and not unilateral_joints:
            law_limitations = """[
        'The controlled-crack route uses an elastic concrete continuum.',
        'Selected wall and foundation interfaces use reduced-stiffness residual springs after the gravity preload.',
        'Every selected node pair receives the configured controlled opening in the crack report.',
        'Tension is relieved only at the explicitly selected interfaces, whose residual springs regularize the activated state.',
        'The concrete continuum does not soften outside the controlled contact band.',
        'The client-proposed controlled crack is not a propagated or engineering-validated fracture model.',
    ]"""
        if unilateral_joints:
            law_limitations = """[
        'Downstream wall and crest interfaces use JOINT_MECA_FROT unilateral normal contact with compression and friction.',
        'The concrete continuum is elastic while explicit joints carry the release of normal tension.',
        'Using continuum damage at the same time as dense explicit joints can drive the material tangent singular as contact states change.',
        'The client-proposed controlled crack is not a propagated or engineering-validated fracture model.',
    ]"""
        calibration_code = f"""
        'calibrated_tensile_strength_pa': {parameters['tensile_strength_pa']:.12g},
        'calibrated_compressive_strength_pa': {parameters['compressive_strength_pa']:.12g},
        'postpeak_tensile_target_pa': {parameters['postpeak_tensile_target_pa']:.12g},
        'postpeak_calibration_strain': {parameters['postpeak_tensile_strain']:.12g},
        'endo_orth_beton_parameters': {parameters['endo_orth_beton']!r},
        'maximum_damage_components': _compression_damage_maxima,"""
        load_acceptance_code = "_compression_reached >= 1.0 - 1.0e-6"
        tension_acceptance_code = (
            "_compression_maximum_principal <= "
            f"{1.05 * parameters['postpeak_tensile_target_pa']:.12g}"
        )
        small_strain_limit_m = (
            float(config["geometry"]["wall"]["height_m"])
            * SMALL_STRAIN_DISPLACEMENT_FRACTION
        )
        displacement_acceptance_code = (
            f"_compression_maximum_displacement <= {small_strain_limit_m:.12g}"
            if heel_joint
            else "True"
        )
        accepted_code = (
            f"({load_acceptance_code} and {tension_acceptance_code} and "
            f"{displacement_acceptance_code})"
        )
    else:
        load_factor_code = (
            "_compression_reached = 1.0\n"
            "_compression_last_reached = 1.0\n"
            "_compression_pilot_descending = False"
        )
        damage_code = ""
        law_limitations = """[
        'Local distributed damage is not a discrete crack prediction.',
        'Code_Aster requires a positive FT; 100 kPa is a practical cutoff.',
        'Tensile localization remains mesh-dependent and is not reported as cracking.',
        'Compression is bounded by the configured material strength.',
    ]"""
        calibration_code = f"""
        'practical_tensile_limit_pa': {parameters['tensile_limit_pa']:.12g},
        'normalized_tensile_energy': {parameters['normalized_tensile_energy']:.12g},
        'viscous_regularization_s': {parameters['viscous_regularization_s']:.12g},"""
        load_acceptance_code = "True"
        tension_acceptance_code = "True"
        small_strain_limit_m = (
            float(config["geometry"]["wall"]["height_m"])
            * SMALL_STRAIN_DISPLACEMENT_FRACTION
        )
        displacement_acceptance_code = "True"
        accepted_code = "True"

    joint_code = "_compression_crack_initial_state = None"
    joint_report = ""
    joint_traction_code = ""
    joint_traction_report = ""
    if heel_joint:
        if heel_contact_pairs is None or heel_contact_normals is None:
            raise ValueError("Heel contact requires paired node and normal metadata")
        joint_code = f"""
_heel_contact_pairs = np.asarray({heel_contact_pairs!r}, dtype=np.int64)
_heel_contact_normals = np.asarray({heel_contact_normals!r}, dtype=float)
_compression_instants = np.asarray(
    RESU.getAccessParameters()['INST'], dtype=float)
_compression_orders = np.asarray(RESU.getIndexes(), dtype=np.int64)
_activation_position = int(np.argmin(
    np.abs(_compression_instants - 0.0)))
_activation_order = int(_compression_orders[_activation_position])
_activation_displacements = _compression_displacement(
    RESU.getField('DEPL', _activation_order))
_activation_contact_jump = (
    _activation_displacements[_heel_contact_pairs[:, 0]]
    - _activation_displacements[_heel_contact_pairs[:, 1]])
_activation_normal_jump = np.einsum(
    'ij,ij->i', _activation_contact_jump, _heel_contact_normals)
_heel_contact_jump = (
    _compression_displacements[_heel_contact_pairs[:, 0]]
    - _compression_displacements[_heel_contact_pairs[:, 1]])
_heel_contact_opening = np.einsum(
    'ij,ij->i', _heel_contact_jump, _heel_contact_normals)
_relative_heel_contact_opening = (
    _heel_contact_opening - _activation_normal_jump)
_relative_heel_contact_vector = (
    _heel_contact_jump - _activation_contact_jump)
_compression_joint_opening_m = max(
    0.0, float(_relative_heel_contact_opening.max()))
_compression_crack_initial_state = {controlled_crack_initial_state!r}
if _compression_crack_initial_state is not None:
    _prescribed_opening_rows = _compression_crack_initial_state.get(
        'pair_prescribed_openings_m')
    if _prescribed_opening_rows is None:
        _prescribed_opening_rows = np.full(
            len(_heel_contact_pairs),
            float(_compression_crack_initial_state.get(
                'initial_opening_m', 0.0)),
        )
    else:
        _prescribed_opening_rows = np.asarray(
            _prescribed_opening_rows, dtype=float)
    if len(_prescribed_opening_rows) != len(_heel_contact_pairs):
        raise RuntimeError(
            'Controlled-crack prescribed opening count is inconsistent')
    _prescribed_initial_opening = float(
        max(0.0, _prescribed_opening_rows.max(initial=0.0)))
    if {int(not unilateral_joints)}:
        _relative_heel_contact_vector += (
            _prescribed_opening_rows[:, None] * _heel_contact_normals)
    _relative_heel_contact_opening = np.einsum(
        'ij,ij->i',
        _relative_heel_contact_vector,
        _heel_contact_normals,
    )
    _compression_joint_opening_m = max(
        0.0, float(_relative_heel_contact_opening.max()))
    _compression_joint_minimum_opening_m = max(
        0.0, float(_relative_heel_contact_opening.min()))
    _compression_crack_initial_state['activation_normal_jump_m'] = (
        float(_activation_normal_jump.max()))
    _compression_crack_initial_state['initial_relative_opening_m'] = (
        _prescribed_initial_opening)
    _compression_crack_initial_state['final_minimum_opening_m'] = (
        _compression_joint_minimum_opening_m)
    _compression_interface_report = {{}}
    for _interface_name in np.unique(np.asarray(
        _compression_crack_initial_state.get('pair_interfaces', ()),
        dtype=object,
    )):
        _interface_mask = (
            np.asarray(
                _compression_crack_initial_state.get('pair_interfaces', ()),
                dtype=object,
            ) == _interface_name
        )
        _interface_values = _relative_heel_contact_opening[
            _interface_mask
        ]
        _compression_interface_report[str(_interface_name)] = {{
            'node_pair_count': int(_interface_mask.sum()),
            'minimum_opening_m': max(0.0, float(_interface_values.min())),
            'maximum_opening_m': max(0.0, float(_interface_values.max())),
            'open_node_pairs': int(np.count_nonzero(_interface_values > 0.0)),
        }}
"""
        joint_report = """
    'maximum_wall_foundation_opening_m': _compression_joint_opening_m,
    'minimum_wall_foundation_opening_m':
        _compression_joint_minimum_opening_m,
    'minimum_raw_wall_foundation_opening_m':
        float(_relative_heel_contact_opening.min()),
    'prescribed_initial_wall_foundation_opening_m':
        _prescribed_initial_opening,
    'controlled_crack_interfaces': _compression_interface_report,"""
        if unilateral_joints:
            joint_traction_code = """
_compression_joint_sief = RESU.getField(
    'SIEF_ELGA', _compression_order)
_compression_joint_sign_values, _compression_joint_sign_description = (
    _compression_joint_sief.toSimpleFieldOnCells().getValuesWithDescription(
        ['SIGN'], ['JOINTS']))
_compression_joint_sign_values = np.asarray(
    _compression_joint_sign_values, dtype=float)
if not len(_compression_joint_sign_values):
    raise RuntimeError('Compression-only joint traction field is empty')
_compression_joint_maximum_normal_traction_pa = float(
    np.max(_compression_joint_sign_values))
_compression_joint_minimum_normal_traction_pa = float(
    np.min(_compression_joint_sign_values))
for _formation_interface in (
    _compression_crack_initial_state.get('formation_interfaces', ())
):
    _interface_id = int(_formation_interface['interface_id'])
    _interface_name = str(_formation_interface['interface_name'])
    _interface_group = f'CRK_JNT_{_interface_id:05d}'
    _interface_opening, _interface_cells = (
        RESU.getField('VARI_ELGA', _compression_order)
        .toSimpleFieldOnCells()
        .getValuesWithDescription(['V7'], [_interface_group])
    )
    _interface_traction, _interface_traction_cells = (
        _compression_joint_sief
        .toSimpleFieldOnCells()
        .getValuesWithDescription(['SIGN'], [_interface_group])
    )
    _interface_opening = np.asarray(_interface_opening, dtype=float)
    _interface_traction = np.asarray(_interface_traction, dtype=float)
    if not len(_interface_opening) or len(_interface_opening) != len(
        _interface_traction
    ):
        raise RuntimeError(
            'Compression-only joint interface fields are inconsistent')
    _interface_report = _compression_interface_report.setdefault(
        _interface_name, {}
    )
    _interface_report.update({
        'open_gauss_points': int(np.count_nonzero(
            _interface_opening > 1.0e-9)),
        'closed_gauss_points': int(np.count_nonzero(
            _interface_opening <= 1.0e-9)),
        'maximum_normal_opening_m': float(
            max(0.0, _interface_opening.max())),
        'largest_joint_compression_pa': float(
            max(0.0, -_interface_traction.min())),
        'largest_joint_tension_pa': float(
            max(0.0, _interface_traction.max())),
    })
"""
            joint_traction_report = """
    'maximum_downstream_joint_normal_traction_pa':
        _compression_joint_maximum_normal_traction_pa,
    'minimum_downstream_joint_normal_traction_pa':
        _compression_joint_minimum_normal_traction_pa,"""

    report_code = f"""
import json as _compression_json
import base64 as _compression_base64
import struct as _compression_struct
import numpy as np

def _compression_displacement(field):
    values = np.full((MAIL.getNumberOfNodes(), 3), np.nan)
    for column, component in enumerate(('DX', 'DY', 'DZ')):
        component_values, description = field.getValuesWithDescription([component])
        values[np.asarray(description[0], dtype=np.int64), column] = np.asarray(
            component_values, dtype=float)
    return values

def _compression_group_tensors(field, group):
    cells = np.asarray(MAIL.getCells(group), dtype=np.int64)
    if not len(cells):
        return np.empty((0, 3, 3)), np.empty((0, 3))
    positions = {{int(cell): row for row, cell in enumerate(cells)}}
    components = ('SIXX', 'SIYY', 'SIZZ', 'SIXY', 'SIXZ', 'SIYZ')
    rows = np.zeros((len(cells), 6))
    counts = np.zeros((len(cells), 6), dtype=np.int64)
    simple = field.toSimpleFieldOnCells()
    for column, component in enumerate(components):
        component_values, description = simple.getValuesWithDescription(
            [component], [group])
        for value, cell in zip(
            np.asarray(component_values, dtype=float),
            np.asarray(description[0], dtype=np.int64),
        ):
            position = positions.get(int(cell))
            if position is not None:
                rows[position, column] += value
                counts[position, column] += 1
    if np.any(counts == 0):
        raise RuntimeError('Compression-only stress is incomplete for group ' + group)
    rows /= counts
    tensors = np.empty((len(cells), 3, 3))
    tensors[:, 0, 0], tensors[:, 1, 1], tensors[:, 2, 2] = rows[:, :3].T
    tensors[:, 0, 1] = tensors[:, 1, 0] = rows[:, 3]
    tensors[:, 0, 2] = tensors[:, 2, 0] = rows[:, 4]
    tensors[:, 1, 2] = tensors[:, 2, 1] = rows[:, 5]
    coordinates = np.asarray(
        MAIL.getCoordinates().getValues(), dtype=float).reshape(-1, 3)
    connectivity = MAIL.getConnectivity()
    centroids = np.asarray([
        coordinates[np.asarray(connectivity[int(cell)], dtype=np.int64)].mean(
            axis=0)
        for cell in cells
    ], dtype=float)
    return tensors, centroids

def _compression_nodal_tensors(field):
    values = np.zeros((MAIL.getNumberOfNodes(), 6), dtype=float)
    present = np.zeros((MAIL.getNumberOfNodes(), 6), dtype=bool)
    for column, component in enumerate(
        ('SIXX', 'SIYY', 'SIZZ', 'SIXY', 'SIXZ', 'SIYZ')
    ):
        component_values, description = field.getValuesWithDescription([component])
        rows = np.asarray(description[0], dtype=np.int64)
        if len(rows):
            values[rows, column] = np.asarray(component_values, dtype=float)
            present[rows, column] = True
    return values, present

{load_factor_code if law == "ENDO_ORTH_BETON" else "_compression_order = RESU.getLastIndex()\n" + load_factor_code}
_compression_displacements = _compression_displacement(
    RESU.getField('DEPL', _compression_order))
_compression_nodal_stress, _compression_nodal_stress_present = (
    _compression_nodal_tensors(
        RESU.getField('SIGM_NOEU', _compression_order)
    )
)
_compression_stress_parts_with_xyz = [
    (group, *_compression_group_tensors(
        RESU.getField('SIEF_ELGA', _compression_order), group))
    for group in ('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION')
]
_compression_stress = np.concatenate([
    part for unused, part, xyz in _compression_stress_parts_with_xyz if len(part)
])
_compression_centroids = np.concatenate([
    xyz for unused, part, xyz in _compression_stress_parts_with_xyz if len(xyz)
])
_compression_groups = np.asarray([
    group
    for group, part, xyz in _compression_stress_parts_with_xyz
    for unused in range(len(part))
], dtype=object)
_compression_principal = np.linalg.eigvalsh(_compression_stress)
_compression_maximum_displacement = float(np.linalg.norm(
    _compression_displacements, axis=1).max())
_compression_minimum_principal = float(_compression_principal[:, 0].min())
_compression_maximum_principal = float(_compression_principal[:, 2].max())
_compression_tension_position = int(
    np.argmax(_compression_principal[:, 2]))
_compression_compression_position = int(
    np.argmin(_compression_principal[:, 0]))
_crest_node_ids = np.asarray({crest_node_ids or []!r}, dtype=np.int64)
if not len(_crest_node_ids):
    raise RuntimeError('Crest displacement nodes are missing')
_crest_displacement = _compression_displacements[_crest_node_ids]
_crest_magnitudes = np.linalg.norm(_crest_displacement, axis=1)
_crest_peak_position = int(np.argmax(_crest_magnitudes))
_maximum_crest_displacement = float(_crest_magnitudes[_crest_peak_position])
_maximum_crest_components = {{
    key: float(_crest_displacement[_crest_peak_position, column])
    for column, key in enumerate(('dx', 'dy', 'dz'))
}}
{damage_code}
{joint_code}
{joint_traction_code}
_compression_report = {{
    'schema_version': 1,
    'solver': 'Code_Aster STAT_NON_LINE',
    'analysis_mode': 'compression_only',
    'constitutive_law': '{law}',
    'continuum_behavior': '{continuum_relation}',
    'engineering_validated': False,
    'status': (
        'completed' if {accepted_code}
        else 'mechanism_limit'
        if ({load_acceptance_code} and not ({displacement_acceptance_code}))
        else 'tension_residual_limit' if {load_acceptance_code}
        else 'capacity_limit' if _compression_pilot_descending
        else 'incomplete'
    ),
    'stop_reason': (
        'full_load_reached' if {accepted_code}
        else 'full_load_reached_but_small_strain_displacement_exceeded'
        if ({load_acceptance_code} and not ({displacement_acceptance_code}))
        else 'full_load_reached_but_tension_target_not_met'
        if {load_acceptance_code}
        else 'piloted_load_peak_below_full_load'
        if _compression_pilot_descending
        else 'pilot_history_ended_below_full_load'
    ),
    'accepted': bool({accepted_code}),
    'reached_load_factor': _compression_reached,
    'last_piloted_load_factor': _compression_last_reached,
    'water_depth_m': {float(config['loads']['water_height']) + float(config['loads'].get('overflow_head', 0.0)):.12g},
    'maximum_wall_displacement_m': _compression_maximum_displacement,
    'small_strain_displacement_limit_m': {small_strain_limit_m:.12g},
    'small_strain_displacement_valid': bool(
        {displacement_acceptance_code}
    ),
    'crest_peak_displacement_m': _maximum_crest_displacement,
    'crest_peak_displacement_components_m': _maximum_crest_components,
    'crest_peak_node_id': int(_crest_node_ids[_crest_peak_position]),
    'minimum_principal_stress_pa': _compression_minimum_principal,
    'maximum_principal_tensile_stress_pa': _compression_maximum_principal,
    'maximum_principal_tensile_stress_location_m':
        _compression_centroids[_compression_tension_position].tolist(),
    'maximum_principal_tensile_stress_group':
        str(_compression_groups[_compression_tension_position]),
    'maximum_principal_compressive_stress_pa':
        max(0.0, -_compression_minimum_principal),
    'maximum_principal_compressive_stress_location_m':
        _compression_centroids[_compression_compression_position].tolist(),
    'maximum_principal_compressive_stress_group':
        str(_compression_groups[_compression_compression_position]),
    'compressive_strength_pa': {parameters['compressive_strength_pa']:.12g},
    'compression_utilization':
        max(0.0, -_compression_minimum_principal)
        / {parameters['compressive_strength_pa']:.12g},
{calibration_code}
{joint_report}
{joint_traction_report}
    'controlled_crack_initial_state':
        _compression_crack_initial_state,
    'controlled_crack_vtk':
        'controlled_crack.vtk' if {heel_joint!r} else None,
    'combined_result_vtu':
        'result.vtu' if {heel_joint!r} else None,
    'limitations': {law_limitations},
}}
with open({_linux_report_path(report_path)!r}, 'w', encoding='utf-8') as _compression_stream:
    _compression_json.dump(_compression_report, _compression_stream, indent=2)

if {heel_joint!r}:
    _crack_state = _compression_crack_initial_state
    _crack_faces = np.asarray(
        _crack_state['wall_faces'], dtype=np.int64)
    _crack_coordinates = np.asarray(
        MAIL.getCoordinates().getValues(), dtype=float).reshape(-1, 3)
    _display_crack_coordinates = _crack_coordinates.copy()
    _pair_interface_ids = np.asarray(
        _crack_state.get('pair_interface_ids', ()), dtype=np.int64)
    if len(_pair_interface_ids) != len(_heel_contact_pairs):
        _pair_interface_ids = np.ones(
            len(_heel_contact_pairs), dtype=np.int64)
    _node_opening = {{int(row[0]): float(value)
                    for row, value in zip(
                        _heel_contact_pairs, _relative_heel_contact_opening)}}
    _face_opening = np.asarray([
        np.max([_node_opening.get(int(node), 0.0) for node in face])
        for face in _crack_faces
    ], dtype=float)
    _face_interface_ids = np.asarray(
        _crack_state.get('face_interface_ids', ()), dtype=np.int32
    )
    _point_opening = np.asarray([
        max(0.0, _node_opening.get(int(node), 0.0))
        for face in _crack_faces
        for node in face
    ], dtype=float)
    _pair_relative_vector = {{
        tuple(map(int, pair)): np.asarray(vector, dtype=float)
        for pair, vector in zip(
            _heel_contact_pairs,
            _relative_heel_contact_vector,
        )
    }}
    _display_vector_sums = np.zeros_like(_display_crack_coordinates)
    _display_vector_counts = np.zeros(
        len(_display_crack_coordinates), dtype=np.int32)
    for _pair, _interface_id, _opening in zip(
        _heel_contact_pairs,
        _pair_interface_ids,
        _relative_heel_contact_opening,
    ):
        if int(_interface_id) <= 1 or float(_opening) <= 0.0:
            continue
        _display_vector = _pair_relative_vector[
            tuple(map(int, _pair))
        ]
        _display_vector_sums[int(_pair[0])] += _display_vector
        _display_vector_sums[int(_pair[1])] -= _display_vector
        _display_vector_counts[int(_pair[0])] += 1
        _display_vector_counts[int(_pair[1])] += 1
    _display_crack_coordinates += 0.5 * np.divide(
        _display_vector_sums,
        _display_vector_counts[:, None],
        out=np.zeros_like(_display_vector_sums),
        where=_display_vector_counts[:, None] > 0,
    )
    _crack_foundation_faces = np.asarray(
        _crack_state['foundation_faces'], dtype=np.int64)
    _point_opening_vector = np.asarray([
        _pair_relative_vector.get(
            (int(wall_node), int(foundation_node)),
            np.zeros(3, dtype=float),
        )
        for wall_face, foundation_face in zip(
            _crack_faces, _crack_foundation_faces
        )
        for wall_node, foundation_node in zip(
            wall_face, foundation_face
        )
    ], dtype=float)
    _point_opening_direction = np.divide(
        _point_opening_vector,
        np.linalg.norm(_point_opening_vector, axis=1)[:, None],
        out=np.zeros_like(_point_opening_vector),
        where=np.linalg.norm(
            _point_opening_vector, axis=1
        )[:, None] > 0.0,
    )
    _volume_connectivity = []
    _volume_region = []
    _mesh_connectivity = MAIL.getConnectivity()
    for _region_name, _region_id in (
        ('WALL', 1), ('WALL_TETRA', 1), ('CREST_BODY', 5),
        ('FOUNDATION', 3), ('BEDROCK', 2),
    ):
        for _cell in MAIL.getCells(_region_name):
            _connectivity_row = np.asarray(
                _mesh_connectivity[int(_cell)], dtype=np.int64
            )
            if len(_connectivity_row) not in (4, 8):
                raise RuntimeError(
                    f'Unsupported volume cell size {{len(_connectivity_row)}} '
                    f'for {{_region_name}}'
                )
            _volume_connectivity.append(_connectivity_row)
            _volume_region.append(_region_id)
    _result_cells = list(_volume_connectivity) + list(_crack_faces)
    _result_offsets = np.cumsum([len(row) for row in _result_cells])
    _result_types = [
        10 if len(row) == 4 else 12 if len(row) == 8 else 5
        for row in _result_cells
    ]
    _result_connectivity = np.concatenate(_result_cells)
    _result_opening = np.concatenate([
        np.zeros(len(_volume_connectivity), dtype=float),
        _face_opening,
    ])
    _result_is_crack = np.concatenate([
        np.zeros(len(_volume_connectivity), dtype=np.int32),
        np.ones(len(_crack_faces), dtype=np.int32),
    ])
    _result_interface_id = np.concatenate([
        np.zeros(len(_volume_connectivity), dtype=np.int32),
        _face_interface_ids,
    ])
    _result_region = np.concatenate([
        np.asarray(_volume_region, dtype=np.int32),
        np.zeros(len(_crack_faces), dtype=np.int32),
    ])
    _dormant_region_faces = np.asarray(
        _crack_state.get('dormant_region_faces', ()),
        dtype=np.int64).reshape(-1, 3)
    _dormant_region_boundary_ids = np.asarray(
        _crack_state.get('dormant_region_boundary_ids', ()),
        dtype=np.int32)
    if len(_dormant_region_faces) != len(_dormant_region_boundary_ids):
        raise RuntimeError('Dormant wall-region boundary metadata is inconsistent')
    _wall_region_by_cell = {{}}
    for _region_id in range(
        1, int(_crack_state.get('wall_region_count', 0)) + 1
    ):
        for _cell in MAIL.getCells(f'WALL_REGION_{{_region_id}}'):
            _wall_region_by_cell[int(_cell)] = _region_id
    _result_wall_region_id = np.asarray([
        _wall_region_by_cell.get(int(_cell), 0)
        for _region_name, _region_id in (
            ('WALL', 1), ('WALL_TETRA', 1), ('CREST_BODY', 5),
            ('FOUNDATION', 3), ('BEDROCK', 2),
        )
        for _cell in MAIL.getCells(_region_name)
    ], dtype=np.int32)
    _result_cells += list(_dormant_region_faces)
    _result_offsets = np.cumsum([len(row) for row in _result_cells])
    _result_types += [5] * len(_dormant_region_faces)
    _result_connectivity = np.concatenate(_result_cells)
    _result_opening = np.concatenate([
        _result_opening,
        np.zeros(len(_dormant_region_faces), dtype=float),
    ])
    _result_is_crack = np.concatenate([
        _result_is_crack,
        np.zeros(len(_dormant_region_faces), dtype=np.int32),
    ])
    _result_interface_id = np.concatenate([
        _result_interface_id,
        np.zeros(len(_dormant_region_faces), dtype=np.int32),
    ])
    _result_region = np.concatenate([
        _result_region,
        np.zeros(len(_dormant_region_faces), dtype=np.int32),
    ])
    _result_wall_region_id = np.concatenate([
        _result_wall_region_id,
        np.zeros(
            len(_crack_faces) + len(_dormant_region_faces),
            dtype=np.int32,
        ),
    ])
    _result_dormant_boundary_id = np.concatenate([
        np.zeros(
            len(_volume_connectivity) + len(_crack_faces),
            dtype=np.int32,
        ),
        _dormant_region_boundary_ids,
    ])
    _result_nodal_tensors = np.zeros(
        (MAIL.getNumberOfNodes(), 3, 3), dtype=float
    )
    _result_nodal_tensors[:, 0, 0] = _compression_nodal_stress[:, 0]
    _result_nodal_tensors[:, 1, 1] = _compression_nodal_stress[:, 1]
    _result_nodal_tensors[:, 2, 2] = _compression_nodal_stress[:, 2]
    _result_nodal_tensors[:, 0, 1] = _compression_nodal_stress[:, 3]
    _result_nodal_tensors[:, 1, 0] = _compression_nodal_stress[:, 3]
    _result_nodal_tensors[:, 0, 2] = _compression_nodal_stress[:, 4]
    _result_nodal_tensors[:, 2, 0] = _compression_nodal_stress[:, 4]
    _result_nodal_tensors[:, 1, 2] = _compression_nodal_stress[:, 5]
    _result_nodal_tensors[:, 2, 1] = _compression_nodal_stress[:, 5]
    _result_principal = np.linalg.eigvalsh(_result_nodal_tensors)
    _result_crack_vector = np.zeros(
        (MAIL.getNumberOfNodes(), 3), dtype=float
    )
    _result_crack_vector_sums = np.zeros(
        (MAIL.getNumberOfNodes(), 3), dtype=float
    )
    _result_crack_vector_counts = np.zeros(
        MAIL.getNumberOfNodes(), dtype=np.int32
    )
    for _pair, _opening_vector in zip(
        _heel_contact_pairs,
        _relative_heel_contact_vector,
    ):
        _result_crack_vector_sums[int(_pair[0])] += _opening_vector
        _result_crack_vector_counts[int(_pair[0])] += 1
    _result_crack_vector = np.divide(
        _result_crack_vector_sums,
        _result_crack_vector_counts[:, None],
        out=np.zeros_like(_result_crack_vector_sums),
        where=_result_crack_vector_counts[:, None] > 0,
    )
    _result_crack_direction = np.divide(
        _result_crack_vector,
        np.linalg.norm(_result_crack_vector, axis=1)[:, None],
        out=np.zeros_like(_result_crack_vector),
        where=np.linalg.norm(
            _result_crack_vector, axis=1
        )[:, None] > 0.0,
    )
    _result_vtu_path = {(_linux_report_path(report_path.parent / "result.vtu"))!r}
    def _write_vtu_data(stream, values, dtype):
        _array = np.asarray(values, dtype=dtype).ravel(order='C')
        _payload = (
            _compression_struct.pack('<I', _array.nbytes)
            + _array.tobytes(order='C')
        )
        stream.write(_compression_base64.b64encode(_payload).decode('ascii'))
        stream.write('\\n')
    with open(_result_vtu_path, 'w', encoding='utf-8') as _vtu:
        _vtu.write('<?xml version=\"1.0\"?>\\n')
        _vtu.write(
            '<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" '
            'byte_order=\"LittleEndian\">\\n'
        )
        _vtu.write('<UnstructuredGrid>\\n')
        _vtu.write(
            f'<Piece NumberOfPoints=\"{{MAIL.getNumberOfNodes()}}\" '
            f'NumberOfCells=\"{{len(_result_cells)}}\">\\n'
        )
        _vtu.write(
            '<PointData Vectors=\"Displacement_M\" '
            'Scalars=\"Maximum_Principal_Tension_Pa\">\\n'
        )
        for _name, _values, _components in (
            ('Displacement_M', _compression_displacements, 3),
            ('Crack_Opening_Vector_M', _result_crack_vector, 3),
            ('Crack_Opening_Direction', _result_crack_direction, 3),
            ('Maximum_Principal_Tension_Pa', _result_principal[:, 2], 1),
            ('Maximum_Principal_Compression_Pa', -_result_principal[:, 0], 1),
        ):
            _vtu.write(
                f'<DataArray type=\"Float64\" Name=\"{{_name}}\" '
                f'NumberOfComponents=\"{{_components}}\" format=\"binary\">\\n'
            )
            _write_vtu_data(_vtu, _values, '<f8')
            _vtu.write('</DataArray>\\n')
        for _component, _column in (
            ('SIXX_Pa', 0), ('SIYY_Pa', 1), ('SIZZ_Pa', 2),
            ('SIXY_Pa', 3), ('SIXZ_Pa', 4), ('SIYZ_Pa', 5),
        ):
            _vtu.write(
                f'<DataArray type=\"Float64\" Name=\"{{_component}}\" '
                'NumberOfComponents=\"1\" format=\"binary\">\\n'
            )
            _write_vtu_data(
                _vtu, _compression_nodal_stress[:, _column], '<f8'
            )
            _vtu.write('</DataArray>\\n')
        _vtu.write('</PointData>\\n')
        _vtu.write(
            '<CellData Scalars=\"Crack_Opening_M\">\\n'
        )
        for _name, _values, _type in (
            ('Crack_Opening_M', _result_opening, 'Float64'),
            ('Controlled_Crack_Interface', _result_is_crack, 'Int32'),
            ('Crack_Interface_Id', _result_interface_id, 'Int32'),
            ('Region_Id', _result_region, 'Int32'),
            ('Wall_Region_Id', _result_wall_region_id, 'Int32'),
            ('Dormant_Region_Boundary_Id',
             _result_dormant_boundary_id, 'Int32'),
        ):
            _vtu.write(
                f'<DataArray type=\"{{_type}}\" Name=\"{{_name}}\" '
                'NumberOfComponents=\"1\" format=\"binary\">\\n'
            )
            _write_vtu_data(
                _vtu, _values, '<f8' if _type == 'Float64' else '<i4'
            )
            _vtu.write('</DataArray>\\n')
        _vtu.write('</CellData>\\n')
        _vtu.write('<Points><DataArray type=\"Float64\" Name=\"Points\" '
                   'NumberOfComponents=\"3\" format=\"binary\">\\n')
        _write_vtu_data(_vtu, _display_crack_coordinates, '<f8')
        _vtu.write('</DataArray></Points>\\n')
        _vtu.write('<Cells>\\n')
        _vtu.write('<DataArray type=\"Int64\" Name=\"connectivity\" '
                   'format=\"binary\">\\n')
        _write_vtu_data(_vtu, _result_connectivity, '<i8')
        _vtu.write('</DataArray>\\n')
        _vtu.write('<DataArray type=\"Int64\" Name=\"offsets\" '
                   'format=\"binary\">\\n')
        _write_vtu_data(_vtu, _result_offsets, '<i8')
        _vtu.write('</DataArray>\\n')
        _vtu.write('<DataArray type=\"UInt8\" Name=\"types\" '
                   'format=\"binary\">\\n')
        _write_vtu_data(_vtu, _result_types, 'u1')
        _vtu.write('</DataArray>\\n')
        _vtu.write('</Cells>\\n')
        _vtu.write('</Piece></UnstructuredGrid></VTKFile>\\n')
    _vtk_path = {(_linux_report_path(report_path.parent / "controlled_crack.vtk"))!r}
    with open(_vtk_path, 'w', encoding='utf-8') as _vtk:
        _vtk.write('# vtk DataFile Version 3.0\\n')
        _vtk.write('Controlled crack opening\\nASCII\\n')
        _vtk.write('DATASET POLYDATA\\n')
        _vtk.write(f'POINTS {{len(_crack_faces) * 3}} double\\n')
        for face in _crack_faces:
            for node in face:
                _vtk.write('{{:.12g}} {{:.12g}} {{:.12g}}\\n'.format(
                    *_display_crack_coordinates[int(node)]))
        _vtk.write(
            f'POLYGONS {{len(_crack_faces)}} {{len(_crack_faces) * 4}}\\n')
        for row in range(len(_crack_faces)):
            _vtk.write(f'3 {{3 * row}} {{3 * row + 1}} {{3 * row + 2}}\\n')
        _vtk.write(f'CELL_DATA {{len(_crack_faces)}}\\n')
        _vtk.write('SCALARS Crack_Opening_M double 1\\n')
        _vtk.write('LOOKUP_TABLE default\\n')
        for value in _face_opening:
            _vtk.write(f'{{max(0.0, float(value)):.12g}}\\n')
        _vtk.write('SCALARS Crack_Interface_Id int 1\\n')
        _vtk.write('LOOKUP_TABLE default\\n')
        for value in _face_interface_ids:
            _vtk.write(f'{{int(value)}}\\n')
        _vtk.write(f'POINT_DATA {{len(_point_opening)}}\\n')
        _vtk.write('SCALARS Crack_Opening_M double 1\\n')
        _vtk.write('LOOKUP_TABLE default\\n')
        for value in _point_opening:
            _vtk.write(f'{{max(0.0, float(value)):.12g}}\\n')
        _vtk.write('VECTORS Crack_Opening_Vector_M double\\n')
        for vector in _point_opening_vector:
            _vtk.write(
                '{{:.12g}} {{:.12g}} {{:.12g}}\\n'.format(*vector)
            )
        _vtk.write('VECTORS Crack_Opening_Direction double\\n')
        for vector in _point_opening_direction:
            _vtk.write(
                '{{:.12g}} {{:.12g}} {{:.12g}}\\n'.format(*vector)
            )

"""
    marker = "IMPR_RESU("
    position = case.find(marker, case.find("RESU = CALC_CHAMP("))
    if position < 0:
        raise ValueError("Compression-only case is missing result export")
    export = case[position:]
    complete_fields = (
        "RESU=_F(RESULTAT=RESU, "
        "NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU'))"
    )
    if complete_fields in export:
        export = export.replace(
            complete_fields,
            "RESU=_F(RESULTAT=RESU, INST=2.0, "
            "NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU'))",
            1,
        )
    else:
        bare_result = "RESU=_F(RESULTAT=RESU)"
        if bare_result not in export:
            raise ValueError(
                "Compression-only case is missing final result export"
            )
        export = export.replace(
            bare_result,
            "RESU=_F(RESULTAT=RESU, INST=2.0, "
            "NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU'))",
            1,
        )
    case = case[:position] + criteria + report_code + export
    return case


def run(
    config_path: Path,
    model_dir: Path,
    baseline_dir: Path,
    output_root: Path,
    *,
    threads: int = DEFAULT_THREADS,
    memory_mib: int = DEFAULT_MEMORY_MIB,
    solver_timeout_s: float | None = None,
) -> dict:
    from Aster.run_case import MED_CONVERT_TIMEOUT_S, run_solver
    from Aster.whole_model_crack import (
        DEFAULT_WSL_DISTRIBUTION,
        DISTRIBUTION_ENVIRONMENT,
        find_linux_installation,
        linux_command,
        wsl_path,
    )
    from Elmer.model_config import load_config

    config_bytes = config_path.read_bytes()
    config = load_config(config_path)
    if not enabled(config):
        raise ValueError("Compression-only analysis requires damage_selection.use_compression_only=true")
    source_mesh = model_dir / "three_body.msh"
    for required in (source_mesh, baseline_dir / "case.comm", baseline_dir / "mesh.med"):
        if not required.is_file():
            raise ValueError(f"Compression-only analysis requires {required}")
    horizontal_joint = heel_joint_enabled(config)
    vertical_joint = vertical_joint_enabled(config)
    heel_joint = horizontal_joint or vertical_joint
    all_edges_enabled = (
        vertical_joint
        and config["damage_selection"].get(
            "use_all_downstream_element_edges"
        )
        is True
    )
    bonded_regions_enabled = (
        config["damage_selection"].get(
            "use_bonded_wall_regions"
        )
        is True
    )
    z_contour_enabled = (
        vertical_joint
        and config["damage_selection"].get(
            "use_downstream_z_crack"
        )
        is True
    )
    configured_region_joints = config["damage_selection"].get(
        "damaged_downstream_joints_m"
    )
    region_joint_ids = (
        tuple(
            index
            for index in range(1, 6)
            if configured_region_joints.get(f"joint_{index}") is not None
        )
        if isinstance(configured_region_joints, dict)
        else tuple(
            index
            for index, selected in enumerate(
                config["damage_selection"].get(
                    "wall_region_joints_to_crack", ()
                ),
                start=1,
            )
            if selected is True
        )
    )
    if region_joint_ids:
        all_edges_enabled = False
        z_contour_enabled = False
    arrays_path = baseline_dir / "three_body_mesh_arrays.npz"
    if not arrays_path.is_file():
        raise ValueError("Compression-only analysis requires three_body_mesh_arrays.npz")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_root.resolve() / OUTPUT_ROOT_NAME / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_bytes(config_bytes)
    report_path = run_dir / REPORT_NAME
    joint_arrays_path = run_dir / "joint_mesh_arrays.npz"
    gravity_spring_lines: list[str] = []
    crack_spring_lines: list[str] = []
    heel_contact_pairs: list[list[int]] | None = None
    heel_contact_normals: list[list[float]] | None = None
    controlled_crack_initial_state: dict | None = None
    if heel_joint:
        mode = controlled_crack_mode(config)
        from Aster.dam_joint_baseline import (
            with_controlled_tensile_band_contact,
            with_heel_contact,
            with_upstream_heel_depth_contact,
            with_vertical_downstream_crack,
        )

        with np.load(arrays_path, allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
            if bonded_regions_enabled:
                arrays = configured_wall_regions(arrays, config)
            joint_arrays = arrays
            if horizontal_joint and mode == "upstream_heel_depth":
                joint_arrays = with_upstream_heel_depth_contact(
                    arrays,
                    float(
                        config["damage_selection"].get(
                            "heel_crack_depth_m",
                            0.0,
                        )
                    ),
                )
                if not bool(
                    joint_arrays.get(
                        "controlled_crack_unilateral_joints",
                        np.asarray(False),
                    )
                ):
                    crack_nodes = np.asarray(
                        joint_arrays["nodes"], dtype=float
                    ).copy()
                    for pair, normal in zip(
                        joint_arrays["heel_contact_pairs"],
                        joint_arrays["heel_contact_normals"],
                    ):
                        crack_nodes[int(pair[0])] += (
                            FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M
                            * np.asarray(normal, dtype=float)
                        )
                    joint_arrays["nodes"] = crack_nodes
            elif horizontal_joint and mode == "tensile_band":
                baseline_report_path = baseline_dir / "aster_baseline_report.json"
                if not baseline_report_path.is_file():
                    raise ValueError(
                        "Legacy tensile-band crack requires "
                        "aster_baseline_report.json"
                    )
                peak_xyz = json.loads(
                    baseline_report_path.read_text(encoding="utf-8")
                )["bodies"]["wall"]["peak_tension_xyz_m"]
                fields_path = baseline_dir / "run" / "aster_result_fields.npz"
                if not fields_path.is_file():
                    raise ValueError(
                        "Controlled tensile-band crack requires "
                        "run/aster_result_fields.npz"
                    )
                with np.load(fields_path, allow_pickle=False) as fields:
                    joint_arrays = with_controlled_tensile_band_contact(
                        arrays,
                        fields["wall_cell_stress_pa"],
                        fields["wall_tetra_cell_stress_pa"],
                        float(
                            config["damage_selection"].get(
                                "controlled_crack_tensile_threshold_pa",
                                config["cohesive_selected_target_lower_pa"],
                            )
                        ),
                        peak_xyz,
                    )
            elif horizontal_joint:
                baseline_report_path = baseline_dir / "aster_baseline_report.json"
                if not baseline_report_path.is_file():
                    raise ValueError(
                        "Legacy single-peak crack requires "
                        "aster_baseline_report.json"
                    )
                peak_xyz = json.loads(
                    baseline_report_path.read_text(encoding="utf-8")
                )["bodies"]["wall"]["peak_tension_xyz_m"]
                joint_arrays = with_heel_contact(
                    arrays,
                    peak_xyz,
                    float(
                        config["damage_selection"].get(
                            "heel_joint_length_m",
                            2.0,
                        )
                    ),
                )
            if vertical_joint:
                downstream_enabled = (
                    config["damage_selection"].get(
                        "use_downstream_wall_cracking"
                    )
                    is True
                    or bool(region_joint_ids)
                )
                lattice_enabled = (
                    downstream_enabled
                    and not all_edges_enabled
                    and not z_contour_enabled
                    and not region_joint_ids
                )
                joint_arrays = with_vertical_downstream_crack(
                    joint_arrays,
                    float(
                        config["damage_selection"].get(
                            "vertical_crack_chainage_m",
                            97.0,
                        )
                    ),
                    float(
                        config["damage_selection"].get(
                            (
                                "damaged_downstream_depth_m"
                                if region_joint_ids
                                else "downstream_crack_radial_depth_m"
                                if downstream_enabled
                                else "vertical_crack_depth_m"
                            ),
                            2.0,
                        )
                    ),
                    youngs_modulus_pa=float(
                        config["material"]["concrete"]["youngs_modulus"]
                    ),
                    poisson_ratio=float(
                        config["material"]["concrete"]["poisson_ratio"]
                    ),
                    element_size_m=float(
                        config["geometry"]["global_element_size_m"]
                    ),
                    prescribed_opening_m=(
                        wall_region_crack_opening_m(config)
                        if region_joint_ids
                        else FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M
                    ),
                    additional_count=(
                        0
                        if downstream_enabled
                        else int(
                            config["damage_selection"].get(
                                "vertical_crack_count",
                                0,
                            )
                        )
                    ),
                    spacing_m=float(
                        config["damage_selection"].get(
                            "downstream_crack_spacing_m", 0.0
                        )
                        if lattice_enabled
                        else config["damage_selection"].get(
                            "vertical_crack_spacing_m", 0.0
                        )
                        if not downstream_enabled
                        else 0.0
                    ),
                    lattice_enabled=lattice_enabled,
                    all_edges_enabled=all_edges_enabled,
                    z_contour_enabled=z_contour_enabled,
                    wall_region_joint_ids=region_joint_ids,
                    elevation_m=float(
                        config["damage_selection"].get(
                            "downstream_crack_z_m", -20.0
                        )
                    ),
                    elevation_anchor_m=float(
                        config["damage_selection"].get(
                            "downstream_lattice_elevation_anchor_m",
                            -20.0,
                        )
                    ),
                )
        selected_spring_rows = set(
            np.asarray(
                joint_arrays["controlled_crack_spring_rows"], dtype=np.int64
            ).tolist()
        )
        uses_unilateral_contact = bool(
            joint_arrays.get(
                "controlled_crack_unilateral_joints", np.asarray(False)
            )
        )
        crack_residual_fraction = (
            0.0
            if uses_unilateral_contact
            else residual_stiffness_fraction(config)
        )
        persist_joint_mesh_arrays(
            joint_arrays_path,
            joint_arrays,
            compact_all_edge_groups=all_edges_enabled,
            selected_spring_rows=selected_spring_rows,
            residual_fraction=crack_residual_fraction,
        )
        gravity_spring_lines = wall_foundation_spring_lines(
            joint_arrays,
            selected_spring_rows,
            crack_residual_fraction if uses_unilateral_contact else 1.0,
        )
        crack_spring_lines = wall_foundation_spring_lines(
            joint_arrays,
            selected_spring_rows,
            crack_residual_fraction,
        )
        heel_contact_pairs = joint_arrays["heel_contact_pairs"].tolist()
        heel_contact_normals = joint_arrays["heel_contact_normals"].tolist()
        nodes = np.asarray(joint_arrays["nodes"], dtype=float)
        wall_faces = np.asarray(
            joint_arrays.get(
                "tri3_controlled_crack_display_wall",
                joint_arrays["tri3_heel_wall"],
            ),
            dtype=np.int64,
        )
        foundation_faces = np.asarray(
            joint_arrays.get(
                "tri3_controlled_crack_display_foundation",
                joint_arrays["tri3_heel_foundation"],
            ),
            dtype=np.int64,
        )
        controlled_crack_initial_state = {
            "schema_version": 1,
            "mode": (
                "combined_heel_and_all_downstream_edges"
                if horizontal_joint
                and vertical_joint
                and bool(
                    joint_arrays.get(
                        "controlled_crack_all_edges_enabled",
                        np.asarray(False),
                    )
                )
                else
                "combined_heel_and_wall_region_joints"
                if (
                    horizontal_joint
                    and vertical_joint
                    and len(
                        np.asarray(
                            joint_arrays.get(
                                "controlled_crack_wall_region_joint_ids",
                                (),
                            ),
                            dtype=np.int64,
                        )
                    )
                )
                else
                "combined_heel_and_downstream_z_contour"
                if (
                    horizontal_joint
                    and vertical_joint
                    and bool(
                        joint_arrays.get(
                            "controlled_crack_z_contour_enabled",
                            np.asarray(False),
                        )
                    )
                )
                else
                "combined_heel_and_downstream_lattice"
                if horizontal_joint
                and vertical_joint
                and bool(
                    joint_arrays.get(
                        "controlled_crack_lattice_enabled",
                        np.asarray(False),
                    )
                )
                else "combined_heel_and_vertical"
                if horizontal_joint and vertical_joint
                else controlled_crack_mode(config)
                if horizontal_joint
                else "vertical_downstream"
            ),
            "description": (
                (
                    "Upstream heel plus every downstream interior element "
                    "interface with prescribed initial openings"
                )
                if horizontal_joint
                and vertical_joint
                and bool(
                    joint_arrays.get(
                        "controlled_crack_all_edges_enabled",
                        np.asarray(False),
                    )
                )
                else
                (
                    "Upstream heel plus selected native radial wall-region "
                    "joint shells"
                )
                if horizontal_joint
                and vertical_joint
                and len(
                    np.asarray(
                        joint_arrays.get(
                            "controlled_crack_wall_region_joint_ids",
                            (),
                        ),
                        dtype=np.int64,
                    )
                )
                else
                (
                    "Upstream heel plus one snapped downstream Z contour "
                    "following native wall interfaces"
                )
                if horizontal_joint
                and vertical_joint
                and bool(
                    joint_arrays.get(
                        "controlled_crack_z_contour_enabled",
                        np.asarray(False),
                    )
                )
                else
                (
                    "Upstream heel plus full downstream wall lattice with "
                    "prescribed initial openings"
                )
                if horizontal_joint
                and vertical_joint
                and bool(
                    joint_arrays.get(
                        "controlled_crack_lattice_enabled",
                        np.asarray(False),
                    )
                )
                else
                (
                    "Full upstream-heel and vertical downstream-starting "
                    "interfaces with prescribed initial openings"
                )
                if horizontal_joint and vertical_joint
                else
                (
                    "Full-axis heel interface with a prescribed initial "
                    "gap formed and released under unilateral contact"
                )
                if mode == "upstream_heel_depth"
                else (
                    "Vertical downstream-starting wall interface at a snapped "
                    "chainage, with a prescribed initial opening"
                )
                if mode == "vertical_downstream"
                else (
                    "Closed, zero-opening unilateral crack present in the "
                    "unloaded state and retained through gravity/crest preload"
                )
            ),
            "selected_face_count": int(len(wall_faces)),
            "selected_node_pair_count": int(len(heel_contact_pairs)),
            "contact_rows": np.asarray(
                joint_arrays["controlled_crack_contact_rows"]
                if "controlled_crack_contact_rows" in joint_arrays
                else joint_arrays["heel_joint_contact_rows"],
                dtype=np.int64,
            ).tolist(),
            "wall_faces": wall_faces.tolist(),
            "foundation_faces": foundation_faces.tolist(),
            "centroids_m": (
                nodes[wall_faces].mean(axis=1).tolist() if len(wall_faces) else []
            ),
            "normals": joint_arrays["heel_contact_normals"].tolist(),
            "pair_interfaces": np.asarray(
                joint_arrays.get(
                    "controlled_crack_pair_interfaces",
                    np.full(
                        len(heel_contact_pairs),
                        "controlled",
                        dtype=object,
                    ),
                ),
                dtype=object,
            ).tolist(),
            "face_interfaces": np.asarray(
                joint_arrays.get(
                    "controlled_crack_face_interfaces",
                    np.full(len(wall_faces), "controlled", dtype=object),
                ),
                dtype=object,
            ).tolist(),
            "pair_interface_ids": np.asarray(
                joint_arrays.get(
                    "controlled_crack_pair_interface_ids",
                    np.ones(len(heel_contact_pairs), dtype=np.int64),
                ),
                dtype=np.int64,
            ).tolist(),
            "joint_cell_interface_ids": np.asarray(
                joint_arrays.get(
                    "controlled_crack_joint_cell_interface_ids",
                    np.ones(
                        int(
                            joint_arrays.get(
                                "controlled_crack_joint_cell_count",
                                np.asarray(0),
                            )
                        ),
                        dtype=np.int64,
                    ),
                ),
                dtype=np.int64,
            ).tolist(),
            "face_interface_ids": np.asarray(
                joint_arrays.get(
                    "controlled_crack_face_interface_ids",
                    np.ones(len(wall_faces), dtype=np.int64),
                ),
                dtype=np.int64,
            ).tolist(),
            "baseline_face_principal_tension_pa": (
                np.asarray(
                    joint_arrays.get("controlled_crack_face_stress_pa", ()),
                    dtype=float,
                ).tolist()
            ),
            "activation_residual_spring_fraction":
                crack_residual_fraction,
            "interface_model": (
                "JOINT_MECA_FROT"
                if uses_unilateral_contact
                else "controlled_reduced_springs"
                if region_joint_ids
                else "controlled_reduced_springs"
                if horizontal_joint
                else "controlled_joint"
            ),
            "wall_region_crack_opening_m": (
                wall_region_crack_opening_m(config)
                if region_joint_ids
                else 0.0
            ),
            "selection_scope": (
                "wall_region_joints_from_downstream_face_inward"
                if region_joint_ids
                else "controlled_crack"
            ),
            "initial_opening_m": (
                max(
                    FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M
                    if horizontal_joint
                    else 0.0,
                    wall_region_crack_opening_m(config)
                    if region_joint_ids
                    else FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M
                    if vertical_joint
                    and mode == "vertical_downstream"
                    else 0.0,
                )
            ),
            "initial_state": (
                "uniform_prescribed_opening"
                if horizontal_joint
                or (vertical_joint and (
                    bool(region_joint_ids)
                    or mode == "vertical_downstream"
                ))
                else "closed"
            ),
            "interfaces": [
                name
                for name, active in (
                    ("upstream_heel", horizontal_joint),
                    ("vertical_downstream", vertical_joint),
                )
                if active
            ],
            "wall_region_count": int(
                joint_arrays.get("wall_region_count", np.asarray(0))
            ),
            "dormant_region_faces": (
                np.vstack([
                    *[
                        np.asarray(face)[list(indices)]
                        for face in np.asarray(
                            joint_arrays.get(
                                "dormant_wall_region_quad_faces",
                                np.empty((0, 4), dtype=np.int64),
                            ),
                            dtype=np.int64,
                        ).reshape(-1, 4)
                        for indices in ((0, 1, 2), (0, 2, 3))
                    ],
                    *np.asarray(
                        joint_arrays.get(
                            "dormant_wall_region_tri_faces",
                            np.empty((0, 3), dtype=np.int64),
                        ),
                        dtype=np.int64,
                    ).reshape(-1, 3),
                ]).tolist()
                if (
                    len(joint_arrays.get("dormant_wall_region_quad_faces", ()))
                    or len(
                        joint_arrays.get(
                            "dormant_wall_region_tri_faces", ()
                        )
                    )
                )
                else []
            ),
            "dormant_region_boundary_ids": (
                [
                    int(boundary_id)
                    for boundary_id in np.asarray(
                        joint_arrays.get(
                            "dormant_wall_region_quad_boundary_ids",
                            np.empty(0, dtype=np.int64),
                        ),
                        dtype=np.int64,
                    )
                    for unused in range(2)
                ]
                + np.asarray(
                    joint_arrays.get(
                        "dormant_wall_region_tri_boundary_ids",
                        np.empty(0, dtype=np.int64),
                    ),
                    dtype=np.int64,
                ).tolist()
            ),
            "source_baseline_sha256": hashlib.sha256(
                (baseline_dir / "case.comm").read_bytes()
            ).hexdigest(),
        }
        if mode == "upstream_heel_depth":
            controlled_crack_initial_state.update({
                "horizontal_crack_depth_m": float(
                    config["damage_selection"].get(
                        "heel_crack_depth_m",
                        float(joint_arrays["controlled_crack_depth_m"]),
                    )
                ),
                "crack_depth_m": float(
                    joint_arrays["controlled_crack_depth_m"]
                ),
                "maximum_contact_depth_m": float(
                    joint_arrays["controlled_crack_max_depth_m"]
                ),
            })
            controlled_crack_initial_state["selection_scope"] = (
                "entire_upstream_heel_along_dam_axis"
            )
        if vertical_joint:
            controlled_crack_initial_state.update({
                "vertical_crack_depth_m": float(
                    joint_arrays["controlled_crack_depth_m"]
                ),
                "maximum_contact_depth_m": float(
                    joint_arrays["controlled_crack_max_depth_m"]
                ),
                "requested_chainage_m": float(
                    joint_arrays["controlled_crack_requested_chainage_m"]
                ),
                "actual_chainage_m": float(
                    joint_arrays["controlled_crack_chainage_m"]
                ),
                "chainage_snap_m": float(
                    joint_arrays["controlled_crack_chainage_snap_m"]
                ),
                "requested_chainages_m": np.asarray(
                    joint_arrays["controlled_crack_requested_chainages_m"],
                    dtype=float,
                ).tolist() if "controlled_crack_requested_chainages_m" in joint_arrays
                and np.isfinite(np.asarray(
                    joint_arrays["controlled_crack_requested_chainages_m"],
                    dtype=float,
                )).all() else [
                    finite_float_or_none(value)
                    for value in np.asarray(
                        joint_arrays["controlled_crack_requested_chainages_m"],
                        dtype=float,
                    )
                ],
                "actual_chainages_m": np.asarray(
                    joint_arrays["controlled_crack_actual_chainages_m"],
                    dtype=float,
                ).tolist() if np.isfinite(np.asarray(
                    joint_arrays["controlled_crack_actual_chainages_m"],
                    dtype=float,
                )).all() else [
                    finite_float_or_none(value)
                    for value in np.asarray(
                        joint_arrays["controlled_crack_actual_chainages_m"],
                        dtype=float,
                    )
                ],
                "chainage_snaps_m": np.asarray(
                    joint_arrays["controlled_crack_chainage_snaps_m"],
                    dtype=float,
                ).tolist() if np.isfinite(np.asarray(
                    joint_arrays["controlled_crack_chainage_snaps_m"],
                    dtype=float,
                )).all() else [
                    finite_float_or_none(value)
                    for value in np.asarray(
                        joint_arrays["controlled_crack_chainage_snaps_m"],
                        dtype=float,
                    )
                ],
                "vertical_crack_additional_count": int(
                    joint_arrays["controlled_crack_additional_count"]
                ),
                "vertical_crack_spacing_m": float(
                    joint_arrays["controlled_crack_spacing_m"]
                ) if math.isfinite(float(
                    joint_arrays["controlled_crack_spacing_m"]
                )) else 0.0,
                "vertical_crack_native_face_counts": np.asarray(
                    joint_arrays["controlled_crack_native_face_counts"],
                    dtype=np.int64,
                ).tolist(),
                "downstream_interface_locations": [
                    {
                        "interface_id": 2 + line_id,
                        "orientation": str(orientation),
                        "orientation_index": int(index),
                        "native_face_count": int(face_count),
                        "requested_chainage_m": (
                            float(
                                joint_arrays[
                                    "controlled_crack_requested_chainages_m"
                                ][index]
                            )
                            if orientation == "vertical"
                            else None
                        ),
                        "actual_chainage_m": (
                            float(
                                joint_arrays[
                                    "controlled_crack_actual_chainages_m"
                                ][index]
                            )
                            if orientation == "vertical"
                            else None
                        ),
                        "requested_elevation_m": (
                            float(
                                joint_arrays[
                                    "controlled_crack_requested_elevations_m"
                                ][index]
                            )
                            if orientation == "horizontal"
                            else None
                        ),
                        "minimum_actual_elevation_m": (
                            float(
                                joint_arrays[
                                    "controlled_crack_actual_minimum_elevations_m"
                                ][index]
                            )
                            if orientation == "horizontal"
                            else None
                        ),
                        "maximum_actual_elevation_m": (
                            float(
                                joint_arrays[
                                    "controlled_crack_actual_maximum_elevations_m"
                                ][index]
                            )
                            if orientation == "horizontal"
                            else None
                        ),
                    }
                    for line_id, (
                        orientation,
                        index,
                        face_count,
                    ) in enumerate(zip(
                        np.asarray(
                            joint_arrays.get(
                                "controlled_crack_line_orientations",
                                np.empty(0, dtype=object),
                            ),
                            dtype=object,
                        ),
                        np.asarray(
                            joint_arrays.get(
                                "controlled_crack_line_indices",
                                np.empty(0, dtype=np.int64),
                            ),
                            dtype=np.int64,
                        ),
                        np.asarray(
                            joint_arrays.get(
                                "controlled_crack_native_face_counts",
                                np.empty(0, dtype=np.int64),
                            ),
                            dtype=np.int64,
                        ),
                    ))
                ],
                "downstream_lattice_enabled": bool(
                    joint_arrays.get(
                        "controlled_crack_lattice_enabled",
                        np.asarray(False),
                    )
                ),
                "downstream_z_contour_enabled": bool(
                    joint_arrays.get(
                        "controlled_crack_z_contour_enabled",
                        np.asarray(False),
                    )
                ),
                "wall_region_joints_to_crack": np.asarray(
                    joint_arrays.get(
                        "controlled_crack_wall_region_joint_ids",
                        np.empty(0, dtype=np.int64),
                    ),
                    dtype=np.int64,
                ).tolist(),
                "wall_region_joint_metadata": [
                    {
                        "joint_id": int(index),
                        "reference_chainage_m": finite_float_or_none(
                            np.asarray(
                                joint_arrays[
                                    "wall_region_requested_chainage_m"
                                ],
                                dtype=float,
                            )[index - 1]
                        ),
                        "actual_chainage_m": finite_float_or_none(
                            np.asarray(
                                joint_arrays[
                                    "wall_region_actual_chainage_m"
                                ],
                                dtype=float,
                            )[index - 1]
                        ),
                        "chainage_snap_error_m": finite_float_or_none(
                            np.asarray(
                                joint_arrays[
                                    "wall_region_chainage_snap_error_m"
                                ],
                                dtype=float,
                            )[index - 1]
                        ),
                        "selected": bool(
                            index in np.asarray(
                                joint_arrays.get(
                                    "controlled_crack_wall_region_joint_ids",
                                    (),
                                ),
                                dtype=np.int64,
                            )
                        ),
                    }
                    for index in range(
                        1,
                        int(
                            joint_arrays.get(
                                "wall_region_count", np.asarray(0)
                            )
                        ),
                    )
                ],
                "downstream_z_reference_height_fraction": (
                    float(
                        joint_arrays[
                            "controlled_crack_reference_height_fraction"
                        ]
                    )
                    if "controlled_crack_reference_height_fraction"
                    in joint_arrays
                    else None
                ),
                "all_downstream_element_edges_enabled": bool(
                    joint_arrays.get(
                        "controlled_crack_all_edges_enabled",
                        np.asarray(False),
                    )
                ),
                "downstream_line_orientations": np.asarray(
                    joint_arrays.get(
                        "controlled_crack_line_orientations",
                        np.empty(0, dtype=object),
                    ),
                    dtype=object,
                ).tolist(),
                "downstream_line_indices": np.asarray(
                    joint_arrays.get(
                        "controlled_crack_line_indices",
                        np.empty(0, dtype=np.int64),
                    ),
                    dtype=np.int64,
                ).tolist(),
                "requested_elevations_m": np.asarray(
                    joint_arrays.get(
                        "controlled_crack_requested_elevations_m",
                        np.empty(0, dtype=float),
                    ),
                    dtype=float,
                ).tolist() if np.isfinite(np.asarray(
                    joint_arrays.get(
                        "controlled_crack_requested_elevations_m",
                        np.empty(0, dtype=float),
                    ),
                    dtype=float,
                )).all() else finite_float_list_or_none(
                    joint_arrays.get(
                        "controlled_crack_requested_elevations_m",
                        np.empty(0, dtype=float),
                    )
                ),
                "minimum_actual_elevations_m": finite_float_list_or_none(
                    joint_arrays.get(
                        "controlled_crack_actual_minimum_elevations_m",
                        np.empty(0, dtype=float),
                    )
                ),
                "maximum_actual_elevations_m": finite_float_list_or_none(
                    joint_arrays.get(
                        "controlled_crack_actual_maximum_elevations_m",
                        np.empty(0, dtype=float),
                    )
                ),
                "mean_actual_elevations_m": finite_float_list_or_none(
                    joint_arrays.get(
                        "controlled_crack_actual_mean_elevations_m",
                        np.empty(0, dtype=float),
                    )
                ),
                "vertical_crack_interface_locations": [
                    {
                        "interface_id": 2 + index,
                        "requested_chainage_m": float(requested),
                        "actual_chainage_m": float(actual),
                        "chainage_snap_m": float(snap),
                        "native_face_count": int(face_count),
                    }
                    for index, (
                        requested,
                        actual,
                        snap,
                        face_count,
                    ) in enumerate(zip(
                        np.asarray(
                            joint_arrays[
                                "controlled_crack_requested_chainages_m"
                            ],
                            dtype=float,
                        ),
                        np.asarray(
                            joint_arrays[
                                "controlled_crack_actual_chainages_m"
                            ],
                            dtype=float,
                        ),
                        np.asarray(
                            joint_arrays[
                                "controlled_crack_chainage_snaps_m"
                            ],
                            dtype=float,
                        ),
                        np.asarray(
                            joint_arrays[
                                "controlled_crack_native_face_counts"
                            ],
                            dtype=np.int64,
                        ),
                    ))
                    if (
                        math.isfinite(float(requested))
                        and math.isfinite(float(actual))
                        and math.isfinite(float(snap))
                    )
                ],
                "minimum_z_m": float(
                    joint_arrays["controlled_crack_minimum_z_m"]
                ),
                "maximum_z_m": float(
                    joint_arrays["controlled_crack_maximum_z_m"]
                ),
                "native_interface_face_count": int(
                    joint_arrays["controlled_crack_face_count"]
                ),
                "selection_scope": (
                    "vertical_wall_plane_from_downstream_face_inward"
                ),
            })
        elif mode == "tensile_band":
            controlled_crack_initial_state["tensile_threshold_pa"] = float(
                config["damage_selection"].get(
                    "controlled_crack_tensile_threshold_pa",
                    config["cohesive_selected_target_lower_pa"],
                )
            )
        if controlled_crack_initial_state is not None:
            pair_interface_ids = np.asarray(
                controlled_crack_initial_state["pair_interface_ids"],
                dtype=np.int64,
            )
            prescribed_openings = np.full(
                len(pair_interface_ids),
                wall_region_crack_opening_m(config)
                if region_joint_ids
                else 0.0,
                dtype=float,
            )
            prescribed_openings[pair_interface_ids == 1] = (
                FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M
                if horizontal_joint
                else 0.0
            )
            if vertical_joint and not region_joint_ids and (
                mode == "vertical_downstream"
            ):
                prescribed_openings[pair_interface_ids != 1] = (
                    FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M
                )
            controlled_crack_initial_state["pair_prescribed_openings_m"] = (
                prescribed_openings.tolist()
            )
            pair_normals = np.asarray(
                controlled_crack_initial_state["normals"], dtype=float
            )
            pair_interfaces = np.asarray(
                controlled_crack_initial_state["pair_interfaces"],
                dtype=object,
            )
            formation_interfaces = []
            for interface_id in np.unique(pair_interface_ids):
                mask = pair_interface_ids == interface_id
                opening = float(np.mean(prescribed_openings[mask]))
                normal = np.mean(pair_normals[mask], axis=0)
                normal /= np.linalg.norm(normal)
                formation_interfaces.append({
                    "interface_id": int(interface_id),
                    "interface_name": str(pair_interfaces[mask][0]),
                    "opening_m": opening,
                    "normal": normal.tolist(),
                })
            controlled_crack_initial_state["formation_interfaces"] = (
                formation_interfaces
            )
        if bool(
            joint_arrays.get(
                "controlled_crack_unilateral_joints", np.asarray(False)
            )
        ):
            controlled_crack_initial_state.update({
                "interface_model": "JOINT_MECA_FROT",
                "unilateral_joint_cell_count": int(
                    joint_arrays["controlled_crack_joint_cell_count"]
                ),
                "neighbourhood_relief_copies": int(
                    joint_arrays[
                        "controlled_crack_neighbourhood_relief_copies"
                    ]
                ),
                "unilateral_normal_stiffness_pa_per_m": (
                    BASE_JOINT_NORMAL_STIFFNESS_PA_PER_M
                ),
                "unilateral_tangential_stiffness_pa_per_m": (
                    BASE_JOINT_TANGENTIAL_STIFFNESS_PA_PER_M
                ),
                "unilateral_friction_coefficient": BASE_JOINT_FRICTION,
            })
        (run_dir / "controlled_crack_initial_state.json").write_text(
            json.dumps(controlled_crack_initial_state, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    with np.load(arrays_path, allow_pickle=False) as stored:
        crest_surface_keys = [
            key
            for key in ("tri3_crest", "quad4_crest")
            if key in stored.files
        ]
        if not crest_surface_keys:
            raise ValueError("Compression-only analysis requires crest surface nodes")
        crest_node_ids = np.unique(
            np.concatenate([
                np.asarray(stored[key], dtype=np.int64).ravel()
                for key in crest_surface_keys
            ])
        ).tolist()
    case_path = run_dir / "case.comm"
    case_path.write_text(
        render_case(
            (baseline_dir / "case.comm").read_text(encoding="utf-8"),
            config,
            report_path,
            gravity_spring_lines,
            crack_spring_lines,
            heel_contact_pairs,
            heel_contact_normals,
            crest_node_ids,
            controlled_crack_initial_state,
        ),
        encoding="utf-8",
    )
    mesh_path = run_dir / "mesh.med"
    manifest = {
        "schema_version": 1,
        "status": "running",
        "scenario_name": SCENARIO_NAME,
        "analysis_scope": "whole_model",
        "analysis_mode": "compression_only",
        "engineering_validated": False,
        "configuration_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "source_mesh_sha256": file_hash(source_mesh),
        "started_at_utc": timestamp,
        "constitutive_law": constitutive_law(config),
        "wall_foundation_joint": horizontal_joint,
        "vertical_wall_joint": vertical_joint,
        "controlled_crack_mode": (
            "combined_heel_and_all_downstream_edges"
            if (
                horizontal_joint
                and vertical_joint
                and bool(
                    joint_arrays.get(
                        "controlled_crack_all_edges_enabled",
                        np.asarray(False),
                    )
                )
            )
            else
            "combined_heel_and_wall_region_joints"
            if (
                horizontal_joint
                and vertical_joint
                and bool(
                    controlled_crack_initial_state.get(
                        "wall_region_joints_to_crack", ()
                    )
                )
            )
            else
            "combined_heel_and_downstream_z_contour"
            if (
                horizontal_joint
                and vertical_joint
                and bool(
                    np.asarray(
                        controlled_crack_initial_state.get(
                            "downstream_z_contour_enabled",
                            False,
                        )
                    )
                )
            )
            else
            "combined_heel_and_downstream_lattice"
            if (
                horizontal_joint
                and vertical_joint
                and bool(
                    np.asarray(
                        controlled_crack_initial_state.get(
                            "downstream_lattice_enabled",
                            False,
                        )
                    )
                )
            )
            else "combined_heel_and_vertical"
            if horizontal_joint and vertical_joint
            else controlled_crack_mode(config)
            if horizontal_joint
            else "vertical_downstream"
            if vertical_joint
            else None
        ),
        "controlled_crack_initial_state": (
            "controlled_crack_initial_state.json"
            if controlled_crack_initial_state is not None
            else None
        ),
        "controlled_crack_downstream_interface_model": (
            controlled_crack_initial_state.get("interface_model")
            if controlled_crack_initial_state is not None
            else None
        ),
        "controlled_crack_residual_stiffness_fraction": (
            controlled_crack_initial_state.get(
                "activation_residual_spring_fraction",
                residual_stiffness_fraction(config),
            )
            if controlled_crack_initial_state is not None
            else None
        ),
        "controlled_crack_prescribed_minimum_opening_m": (
            FULL_HEEL_PRESCRIBED_MINIMUM_OPENING_M
            if horizontal_joint
            else None
        ),
        "result_med_export_instant": 2.0,
        "result_med_export_fields": [
            "DEPL",
            "SIGM_NOEU",
            "SIEQ_NOEU",
        ],
        "result_med_export_state_count": 1,
    }
    if constitutive_law(config) == "ENDO_LOCA_TC":
        manifest["practical_tensile_limit_pa"] = PRACTICAL_TENSILE_LIMIT_PA
    distribution = os.environ.get(DISTRIBUTION_ENVIRONMENT, DEFAULT_WSL_DISTRIBUTION)
    root = find_linux_installation(distribution)
    if heel_joint:
        local_conversion_mesh = (
            f"/var/tmp/lamb_all_edges_convert/{timestamp}/mesh.med"
            if all_edges_enabled
            else None
        )
        conversion_output = (
            local_conversion_mesh
            if local_conversion_mesh is not None
            else wsl_path(mesh_path)
        )
        conversion = run_solver(
            linux_command(
                distribution,
                root,
                run_dir,
                [
                    f"{root}/bin/python3",
                    wsl_path(Path(__file__).with_name("convert_three_body_to_med.py")),
                    wsl_path(joint_arrays_path),
                    conversion_output,
                ],
                1,
            ),
            run_dir,
            MED_CONVERT_TIMEOUT_S,
            live_log=run_dir / "conversion.live.log",
        )
        (run_dir / "conversion.log").write_text(
            conversion.stdout + conversion.stderr, encoding="utf-8"
        )
        if (
            conversion.returncode == 0
            and local_conversion_mesh is not None
        ):
            copied = subprocess.run(
                [
                    "wsl.exe",
                    "-d",
                    distribution,
                    "--exec",
                    "cp",
                    local_conversion_mesh,
                    wsl_path(mesh_path),
                ],
                capture_output=True,
                check=False,
            )
            if copied.returncode != 0:
                raise RuntimeError(
                    "All-edge MED conversion completed but could not be "
                    "copied to the Windows job directory: "
                    f"{copied.stderr.decode('utf-8', errors='replace')}"
                )
        if conversion.returncode != 0 or not mesh_path.is_file():
            raise RuntimeError("Wall/foundation joint MED conversion failed")
    else:
        mesh_path.write_bytes((baseline_dir / "mesh.med").read_bytes())
    export_path = run_dir / "compression_only.export"
    export_path.write_text(
        "\n".join((
            f"P memory_limit {memory_mib}",
            "P mpi_nbcpu 1",
            f"P ncpus {threads}",
            f"F comm {wsl_path(case_path)} D 1",
            f"F libr {wsl_path(mesh_path)} D 20",
            f"F rmed {wsl_path(run_dir / 'result.med')} R 80",
            "",
        )),
        encoding="utf-8",
    )
    work = f"{WSL_WORK_ROOT}/{timestamp}"
    started = datetime.now(timezone.utc)
    try:
        completed = run_solver(
            linux_command(
                distribution,
                root,
                run_dir,
                [f"{root}/bin/run_aster", "--wrkdir", work, wsl_path(export_path)],
                threads,
            ),
            run_dir,
            solver_timeout_s,
            live_log=run_dir / "solver.live.log",
        )
        (run_dir / "solver.log").write_text(
            completed.stdout + completed.stderr, encoding="utf-8"
        )
        if (
            completed.returncode != 0
            or "<EXCEPTION>" in completed.stdout + completed.stderr
            or not report_path.is_file()
        ):
            raise RuntimeError(
                f"Code_Aster compression-only solve failed with exit {completed.returncode}; "
                "see solver.live.log"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        manifest["result_med"] = str((run_dir / "result.med").resolve())
        if heel_joint:
            manifest["controlled_crack_vtk"] = str(
                (run_dir / "controlled_crack.vtk").resolve()
            )
            manifest["combined_result_vtu"] = str(
                (run_dir / "result.vtu").resolve()
            )
        if report.get("accepted") is not True or report.get("status") != "completed":
            peak = report.get("reached_load_factor")
            last = report.get("last_piloted_load_factor")
            raise RuntimeError(
                "Compression-only acceptance criteria were not met: "
                f"{report.get('stop_reason', 'pilot did not reach full load')}; "
                f"peak load factor={peak!r}, last load factor={last!r}, "
                f"maximum tensile stress={report.get('maximum_principal_tensile_stress_pa')!r}, "
                f"target={report.get('postpeak_tensile_target_pa')!r}"
            )
        manifest.update(
            status="completed_not_engineering_validated",
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            report=REPORT_NAME,
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        manifest.update(
            status="failed",
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            error=str(error),
        )
    finally:
        if report_path.is_file():
            manifest["report"] = REPORT_NAME
            manifest["result_med"] = str((run_dir / "result.med").resolve())
            if heel_joint:
                manifest["controlled_crack_vtk"] = str(
                    (run_dir / "controlled_crack.vtk").resolve()
                )
                manifest["combined_result_vtu"] = str(
                    (run_dir / "result.vtu").resolve()
                )
        subprocess.run(
            [
                "wsl.exe",
                "-d",
                distribution,
                "--exec",
                "rm",
                "-rf",
                work,
            ],
            capture_output=True,
            timeout=600,
            check=False,
        )
        if all_edges_enabled:
            subprocess.run(
                [
                    "wsl.exe",
                    "-d",
                    distribution,
                    "--exec",
                    "rm",
                    "-rf",
                    f"/var/tmp/lamb_all_edges_convert/{timestamp}",
                ],
                capture_output=True,
                timeout=600,
                check=False,
            )
    manifest["runtime_s"] = (
        datetime.now(timezone.utc) - started
    ).total_seconds()
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--solver-timeout-s",
        type=float,
        help="Optional bounded verification timeout; production API jobs omit it",
    )
    args = parser.parse_args()
    if args.solver_timeout_s is not None and args.solver_timeout_s <= 0.0:
        parser.error("--solver-timeout-s must be positive")
    manifest = run(
        args.config,
        args.model,
        args.baseline,
        args.output,
        solver_timeout_s=args.solver_timeout_s,
    )
    print(
        json.dumps(
            {key: manifest.get(key) for key in ("status", "error", "runtime_s")},
            indent=2,
        )
    )
    if manifest["status"] != "completed_not_engineering_validated":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
