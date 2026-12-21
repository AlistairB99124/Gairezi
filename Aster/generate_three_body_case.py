"""Generate a source-pinned elastic case with all joints and directional supports.

Material/body-force assignments are checked against the saved SIF. Pressure
datums and spring coefficients come from that SIF, not reconstructed geometry.
Elastic-layer supports use exact triangular P1 surface integration.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Elmer.regions.combined_structure import load_environment, load_material

DEFAULT_CASE_PATH = ROOT / "Aster" / "cases" / "01_three_body_baseline.comm"
DEFAULT_INPUTS_PATH = ROOT / "Aster" / "cases" / "01_three_body_baseline_inputs.json"
DEFAULT_MESH_MANIFEST_PATH = ROOT / "Aster" / "results" / "01_three_body_baseline" / "mesh_manifest.json"
CONFIG_PATH = ROOT / "config.json"


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _runtime_path(path: Path) -> str:
    if os.name != "nt":
        return str(path.resolve())
    from Aster.whole_model_crack import wsl_path
    return wsl_path(path.resolve())


def grouped_spring_entries(entries: list[dict], prefix: str | None = None) -> list[dict]:
    groups = {}
    for entry in entries:
        value = tuple(entry["vale"])
        groups.setdefault(value, []).append(entry["group"])
    return [{"group": (f"{prefix}{index:05d}" if prefix is not None else
                       names[0] if len(names) == 1 else tuple(names)), "vale": value, "members": names}
            for index, (value, names) in enumerate(groups.items())]


def load_bedrock_material(path: Path) -> dict:
    values = json.loads(path.read_text(encoding="utf-8"))["material"]["bedrock"]
    return {
        "density_kg_m3": float(values["density"]),
        "youngs_modulus_pa": float(values["youngs_modulus"]),
        "poissons_ratio": float(values["poisson_ratio"]),
    }


def load_rock_outer_spring(path: Path) -> dict:
    # material.bedrock.support.spring_n_per_m3 (not geometry.bedrock.support,
    # which is the foundation/bedrock interface stiffness consumed only by
    # the three-body Elmer model's "bonded" check) -- this is the rock-box
    # OUTER boundary roller stiffness (Elmer.three_body_diagnostic.rock_outer_support).
    values = json.loads(path.read_text(encoding="utf-8"))["material"]["bedrock"]["support"]["spring_n_per_m3"]
    return {axis: float(values[axis]) for axis in ("x", "y", "z")}


def render_comm(root: Path = ROOT, mesh_manifest_path: Path = DEFAULT_MESH_MANIFEST_PATH,
                free_compressed: bool = False) -> tuple[str, dict]:
    mesh_manifest = json.loads(mesh_manifest_path.read_text(encoding="utf-8"))
    free_tied_seat = (
        free_compressed and (mesh_manifest.get("free_compressed") or {}).get("seat") == "tied"
    )
    no_bedrock = mesh_manifest.get("rigid_seat_sensitivity") is True
    layer_mode = mesh_manifest.get("bedrock_analysis_mode") == "elastic_layer"
    has_bedrock_volume = not no_bedrock and not layer_mode
    config_path = Path(mesh_manifest["source_config"])
    if file_hash(config_path) != mesh_manifest["source_hashes"]["config.json"]:
        raise ValueError("Saved source configuration changed since mesh export")
    config_values = json.loads(config_path.read_text(encoding="utf-8"))
    free_settings = config_values.get("free_compressed") or {}
    from Aster.source_contract import audit_source_materials
    audit_source_materials(Path(mesh_manifest["source_mesh"]))
    concrete = load_material(config_path)
    bedrock = load_bedrock_material(config_path)
    rock_outer_spring = load_rock_outer_spring(config_path)
    loads = load_environment(config_path)
    # Optional mortar fill on the wall's thickness steps: its own soft material and weight.
    mortar = None
    if free_compressed and mesh_manifest.get("mortar_cells"):
        raise ValueError("The free-compressed stage does not support attached mortar fill")
    if mesh_manifest.get("mortar_cells"):
        values = json.loads(config_path.read_text(encoding="utf-8"))["material"].get("mortar")
        if values is None or not layer_mode:
            raise ValueError("Mortar fill cells need material.mortar and the elastic-layer bedrock")
        mortar = {"density_kg_m3": float(values["density"]), "youngs_modulus_pa": float(values["youngs_modulus"]),
                  "poissons_ratio": float(values["poisson_ratio"])}

    gravity_magnitude = abs(loads.gravity_z_m_s2)
    source_pressures = mesh_manifest["source_pressures"]
    upstream_surface_z = source_pressures["UpstreamHydrostaticPressure"]["surface_z_m"]
    water_gradient = source_pressures["UpstreamHydrostaticPressure"]["gradient_pa_per_m"]
    if water_gradient != source_pressures["DownstreamTailwater"]["gradient_pa_per_m"]:
        raise ValueError("Different upstream/downstream pressure gradients are not supported")
    foundation_elevation_m = mesh_manifest["groups"]["CONCRETE"]["min_xyz_m"][2]
    tailwater_elevation_m = source_pressures["DownstreamTailwater"]["surface_z_m"]
    overflow_surcharge_pa = mesh_manifest["source_crest_pressure_pa"]

    rock_bottom_area_m2 = mesh_manifest["groups"]["ROCK_BOTTOM"]["area_m2"]
    rock_bottom_global_stiffness_n_per_m = rock_outer_spring["z"] * rock_bottom_area_m2

    wall_foundation_springs = mesh_manifest["wall_foundation_springs"]
    wall_foundation_spring_group_all = mesh_manifest["wall_foundation_spring_group_all"]
    wall_foundation_spring_entries = [] if (free_compressed and not free_tied_seat) else [
        {
            "group": spring["group"],
            "vale": tuple(spring["stiffness_n_per_m"]),
        }
        for spring in wall_foundation_springs
    ]

    inputs = {
        "schema_version": 1,
        "source_config_sha256": file_hash(config_path),
        "source_hashes": mesh_manifest["source_hashes"],
        "source_mesh_manifest_sha256": file_hash(mesh_manifest_path),
        "material": {
            "concrete": {
                "density_kg_m3": concrete.density_kg_m3,
                "youngs_modulus_pa": concrete.youngs_modulus_pa,
                "poissons_ratio": concrete.poissons_ratio,
            },
            "bedrock": bedrock,
        },
        "gravity_m_s2": gravity_magnitude,
        "upstream_water_surface_z_m": upstream_surface_z,
        "water_pressure_gradient_pa_per_m": water_gradient,
        "tailwater_elevation_m": tailwater_elevation_m,
        "overflow_surcharge_pa": overflow_surcharge_pa,
        "foundation_elevation_m": foundation_elevation_m,
        "rock_outer_spring_n_per_m3": rock_outer_spring,
        "rock_bottom_area_m2": rock_bottom_area_m2,
        "rock_bottom_global_stiffness_n_per_m": rock_bottom_global_stiffness_n_per_m,
        "source_interface_coefficients_n_per_m3": {
            spring["interface"]: [
                value / spring["tributary_area_m2"] for value in spring["stiffness_n_per_m"]
            ] for spring in wall_foundation_springs
        },
        "wall_foundation_spring_pairs": len(wall_foundation_spring_entries),
        "wall_foundation_spring_total_area_m2": mesh_manifest["wall_foundation_spring_total_area_m2"],
        "simplifications_vs_elmer": mesh_manifest["simplifications_vs_elmer"],
    }

    arrays_path = mesh_manifest_path.parent / "three_body_mesh_arrays.npz"
    compact_groups = False
    contact_zone_count = 0
    if arrays_path.is_file():
        with np.load(arrays_path, allow_pickle=False) as stored:
            compact_groups = bool(stored.get("compact_spring_groups", False))
            if free_compressed and "block_contact_zone_count" in stored:
                contact_zone_count = int(stored["block_contact_zone_count"])
    contact_zone_names = [
        name
        for zone in range(contact_zone_count)
        for name in (f"BLOCK_CONTACT_MAIT_{zone:02d}", f"BLOCK_CONTACT_ESCL_{zone:02d}")
    ]
    wall_foundation_discret_entries = ",\n        ".join(
        f"_F(GROUP_MA={entry['group']!r}, REPERE='GLOBAL', CARA='K_T_D_L', "
        f"VALE=({entry['vale'][0]:.12g}, {entry['vale'][1]:.12g}, {entry['vale'][2]:.12g}))"
        for entry in grouped_spring_entries(wall_foundation_spring_entries, "K_IF_" if compact_groups else None)
    )
    outer_entries = grouped_spring_entries([
        {"group": spring["group"],
         "vale": tuple(spring["matrix_n_per_m"][i][j] for j in range(3) for i in range(3))}
        for spring in mesh_manifest["support_springs"]], "K_OUT_" if compact_groups else None)
    if free_compressed:
        diagonal_outer_entries = []
        for entry in outer_entries:
            matrix = np.asarray(entry["vale"], dtype=float).reshape(3, 3)
            if not np.allclose(matrix, np.diag(np.diag(matrix)), rtol=0.0, atol=1.0e-6):
                raise ValueError(
                    "Free-compressed nonlinear support requires diagonal outer springs")
            diagonal_outer_entries.append(
                "_F(GROUP_MA=%r, REPERE='GLOBAL', CARA='K_T_N', "
                "VALE=(%.12g, 0.0, %.12g, 0.0, 0.0, %.12g))" % (
                    entry["group"], matrix[0, 0], matrix[1, 1], matrix[2, 2])
            )
        outer_discret_entries = ",\n        ".join(diagonal_outer_entries)
    else:
        outer_discret_entries = ",\n        ".join(
            f"_F(GROUP_MA={entry['group']!r}, REPERE='GLOBAL', CARA='K_T_N', SYME='NON', "
            f"VALE={entry['vale']!r})"
            for entry in outer_entries
        )
    volume_groups = (
        "('WALL_BLOCKS', 'FOUNDATION')" if free_compressed
        else "('CONCRETE',)" if not has_bedrock_volume
        else "('CONCRETE', 'BEDROCK')"
    )
    model_groups = ("'CONCRETE', 'UPSTREAM', 'DOWNSTREAM', 'CREST'," if not has_bedrock_volume else
                    "'CONCRETE', 'BEDROCK', 'UPSTREAM', 'DOWNSTREAM', 'CREST', 'ROCK_BOTTOM', 'ROCK_SIDES',")
    outer_model = "" if no_bedrock else "_F(GROUP_MA='OUTER_SPRINGS', PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),"
    interface_model = "" if (free_compressed and not free_tied_seat) else (
        f"_F(GROUP_MA='{wall_foundation_spring_group_all}', "
        "PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),"
    )
    rock_assignment = "" if not has_bedrock_volume else "_F(GROUP_MA='BEDROCK', MATER=BEDROCK_MAT),"
    mortar_material = ""
    if mortar is not None:
        inputs["material"]["mortar"] = mortar
        inputs["mortar_fill"] = {
            "cells": mesh_manifest["mortar_cells"], "volume_m3": mesh_manifest["groups"]["MORTAR"]["volume_m3"],
            "role": "Soft fill on the wall steps, joined to the wall by the saved bond springs; "
                    "it has its own material and weight and is not part of any concrete result.",
        }
        volume_groups = "('CONCRETE', 'MORTAR')"
        model_groups = model_groups.replace("'CONCRETE',", "'CONCRETE', 'MORTAR',", 1)
        rock_assignment += "_F(GROUP_MA='MORTAR', MATER=MORTAR_MAT),"
        mortar_material = f'''MORTAR_MAT = DEFI_MATERIAU(
    ELAS=_F(
        E={mortar["youngs_modulus_pa"]:.12g},
        NU={mortar["poissons_ratio"]:.12g},
        RHO={mortar["density_kg_m3"]:.12g},
    ),
)
# config.json material.mortar: the fill on the wall's thickness steps (group MORTAR).
'''
    fixed_seat = ("FIXED_SEAT = AFFE_CHAR_MECA(MODELE=MODELE, DDL_IMPO="
                  "_F(GROUP_NO='FIXED_SEAT', DX=0.0, DY=0.0, DZ=0.0))\n" if no_bedrock else "")
    fixed_excitation = "_F(CHARGE=FIXED_SEAT)," if no_bedrock else ""
    inputs["rigid_seat_sensitivity"] = no_bedrock
    inputs["bedrock_analysis_mode"] = mesh_manifest.get("bedrock_analysis_mode", "full_volume")
    from Aster.support_trace import render_constraints
    arrays_path = mesh_manifest_path.parent / "three_body_mesh_arrays.npz"
    trace = ""
    if arrays_path.is_file():
        with np.load(arrays_path, allow_pickle=False) as stored:
            trace = render_constraints({key: stored[key] for key in stored.files})
    elif mesh_manifest.get("support_integration") == "consistent_P1_face":
        raise ValueError("Consistent support trace arrays are missing")
    support_excitation = "_F(CHARGE=SUPPORT_TRACE)," if trace else ""
    uplift_code, uplift_excitation = "", ""
    if "hydraulic_loads" in mesh_manifest:
        from Aster.hydraulic_loads import validate_settings, render_uplift
        settings = validate_settings(mesh_manifest["hydraulic_loads"])
        uplift_report = {"mode": "none", "resultant_n": [0., 0., 0.]}
        if settings["base_uplift"] != "none":
            with np.load(arrays_path, allow_pickle=False) as stored:
                uplift_code, uplift_report = render_uplift(
                    {key: stored[key] for key in stored.files}, upstream_surface_z, tailwater_elevation_m, water_gradient)
        inputs["hydraulic_loads"] = dict(settings=settings, uplift=uplift_report,
                                        crack_water="inactive in intact elastic baseline")
        uplift_excitation = "_F(CHARGE=UPLIFT)," if uplift_code else ""
    if free_compressed:
        uplift_code = ""
        uplift_excitation = ""
    pressure_faces = "_F(GROUP_MA='UPSTREAM', PRES=UPSTREAM_PRES)," if free_compressed else (
        "_F(GROUP_MA='UPSTREAM', PRES=UPSTREAM_PRES),\n"
        "        _F(GROUP_MA='DOWNSTREAM', PRES=DOWNSTREAM_PRES),"
    )
    gravity_values = tuple(float(value) for value in np.linspace(0.0, 1.0,
                                                                 int(free_settings.get("gravity_steps", 5)) + 1))
    water_values = tuple(float(value) for value in 1.0 + np.arange(
        int(free_settings.get("water_steps", 8)) + 1) / int(free_settings.get("water_steps", 8)))
    relative_tolerance = float(free_settings.get("relative_tolerance", 1.0e-5))
    execution_mode = free_settings.get("execution_mode", "full")
    if execution_mode not in ("full", "gravity_only"):
        raise ValueError(
            "free_compressed.execution_mode must be 'full' or 'gravity_only'")
    contact_settings = free_settings.get("contact") or {}
    contact_friction = contact_settings.get("friction", "coulomb")
    contact_coefficient = float(contact_settings.get("coefficient", 0.7))
    friction_solver = "\n    ALGO_RESO_FROT='NEWTON'," if contact_friction == "coulomb" else ""
    zone_contact = (
        f"""
            COULOMB={contact_coefficient!r},
            ALGO_FROT='PENALISATION',
            ALGO_CONT='PENALISATION',
            COEF_PENA_CONT=1.0e12,
            COEF_PENA_FROT=1.0e12,
            SEUIL_INIT=1.0e-6,
            CONTACT_INIT='INTERPENETRE',"""
        if contact_friction == "coulomb" else """
            ALGO_CONT='PENALISATION',
            COEF_PENA_CONT=1.0e12,"""
    )
    if free_compressed:
        topology = mesh_manifest.get("free_compressed") or {}
        inputs["free_compressed"] = {
            "profile": topology.get("profile", "legacy_macroblocks"),
            "contact": ("coulomb_unilateral" if contact_friction == "coulomb"
                        else "frictionless_unilateral"),
            "friction_coefficient": contact_coefficient if contact_friction == "coulomb" else None,
            "seat": topology.get("seat", "tied" if free_tied_seat else "unilateral"),
            "water": "external_upstream_only",
            "gravity_steps": len(gravity_values) - 1,
            "water_steps": len(water_values) - 1,
            "relative_tolerance": relative_tolerance,
            "execution_mode": execution_mode,
            "expected_gravity_final_instant": float(gravity_values[-1]),
            "pre_mumps_capture": free_settings.get("pre_mumps_capture"),
            "region_count": int(topology.get("region_count", topology.get("wall_blocks", 0))),
            "contact_faces": int(topology.get("internal_contact_faces", 0)),
            "contact_points": int(topology.get("contact_point_count", 0)),
            "duplicated_interface_nodes": int(
                topology.get("duplicated_interface_nodes", 0)),
            "continuous_internal_boundary_faces": int(
                topology.get("continuous_internal_boundary_faces", 0)),
            "physical_interfaces": topology.get("physical_interfaces", []),
            "partition": topology.get("partition"),
        }

    comm = f'''# 01_three_body_baseline.comm - Code_Aster linear-elastic cross-check of the
# CANONICAL Elmer wall+foundation+bedrock model (Elmer.three_body_solver;
# Gairezi/README.md "Integrated wall/foundation/bedrock solver"), as opposed
# to 00_elastic_baseline which only ever ported the legacy wall-only model.
# GENERATED by Aster/generate_three_body_case.py - do not hand-edit the
# numeric values below. Inputs are pinned to the saved source run.
# All source volume cells and split joint nodes are retained. Surface
# elastic-layer supports use exact P1 traces at degree-two quadrature points.

DEBUT(LANG='EN')

MAIL = LIRE_MAILLAGE(FORMAT='MED', UNITE=20, NOM_MED='THREE_BODY', VERI_MAIL=_F(VERIF='NON'))
# Doc u4.21.01 LIRE_MAILLAGE / FORMAT='MED'. GROUP_MA names CONCRETE,
# BEDROCK (volumes); UPSTREAM, DOWNSTREAM, CREST, ROCK_BOTTOM, ROCK_SIDES
# (faces); OUTER_SPRINGS (points). VERI_MAIL disabled for the same reason
# as 00_elastic_baseline (avoids a slow geometric re-check on a mesh this
# size; Aster/validate_mesh.py already independently re-validates it).

MAIL = MODI_MAILLAGE(
    reuse=MAIL,
    MAILLAGE=MAIL,
    ORIE_PEAU_3D=_F(GROUP_MA=(
        'UPSTREAM', 'DOWNSTREAM', 'CREST',
        {", ".join(repr(x) for x in (*contact_zone_names, 'SEAT_WALL', 'SEAT_FOUNDATION')) if free_compressed else ""}
    )),
)
# Doc u4.23.04 MODI_MAILLAGE / ORIE_PEAU_3D: same outward-normal fix-up as
# 00_elastic_baseline, required before PRES_REP's sign convention is valid.

MODELE = AFFE_MODELE(
    MAILLAGE=MAIL,
    AFFE=(
        _F(
            GROUP_MA=(
                {model_groups}
            ),
            PHENOMENE='MECANIQUE',
            MODELISATION='3D',
        ),
        {outer_model}
        {interface_model}
    ),
)
# DIS_T covers both wall joints, the wall/foundation interface and all
# exterior normal-spring matrices.

CONCRETE_MAT = DEFI_MATERIAU(
    ELAS=_F(
        E={concrete.youngs_modulus_pa:.12g},
        NU={concrete.poissons_ratio:.12g},
        RHO={concrete.density_kg_m3:.12g},
    ),
)

BEDROCK_MAT = DEFI_MATERIAU(
    ELAS=_F(
        E={bedrock["youngs_modulus_pa"]:.12g},
        NU={bedrock["poissons_ratio"]:.12g},
        RHO={bedrock["density_kg_m3"]:.12g},
    ),
)
{mortar_material}# Doc u4.43.01 DEFI_MATERIAU / ELAS: config.json material.concrete (wall +
# foundation, both concrete) and material.bedrock (rock), matching the same
# values Elmer.regions.combined_structure / Elmer.graded_bedrock read.

CHMAT = AFFE_MATERIAU(
    MAILLAGE=MAIL,
    AFFE=(
        _F(GROUP_MA='CONCRETE', MATER=CONCRETE_MAT),
        {rock_assignment}
    ),
)
# Doc u4.43.03 AFFE_MATERIAU.

GRAVITE = AFFE_CHAR_MECA(
    MODELE=MODELE,
    PESANTEUR=_F(GRAVITE={gravity_magnitude:.12g}, DIRECTION=(0.0, 0.0, -1.0)),
)
# Doc u4.44.01 AFFE_CHAR_MECA / PESANTEUR: applies to the whole model (both
# materials/densities), matching Elmer's "rock self-weight and dam loads
# applied together" (diagnostic.json assumptions).

UPSTREAM_PRES = FORMULE(
    NOM_PARA='Z',
    VALE='{water_gradient:.12g} * max({upstream_surface_z:.12g} - Z, 0.0)',
)
DOWNSTREAM_PRES = FORMULE(
    NOM_PARA='Z',
    VALE='{water_gradient:.12g} * max({tailwater_elevation_m:.12g} - Z, 0.0)',
)

PRESSIONS = AFFE_CHAR_MECA_F(
    MODELE=MODELE,
    PRES_REP=(
        {pressure_faces}
    ),
)
# Doc u4.44.01 AFFE_CHAR_MECA_F / PRES_REP with a FORMULE argument, identical
# in form to 00_elastic_baseline's hydrostatic loads.

CREST_SURCHARGE = AFFE_CHAR_MECA(
    MODELE=MODELE,
    PRES_REP=_F(GROUP_MA='CREST', PRES={overflow_surcharge_pa:.12g}),
)

CARA_ROCK = AFFE_CARA_ELEM(
    MODELE=MODELE,
    DISCRET=(
        {", ".join(value for value in (wall_foundation_discret_entries, outer_discret_entries) if value)}
    ),
)
# K_T_D_L: saved per-axis interface coefficient times tributary area.
# K_T_N: global k*n*n.T matrices, preserving free tangential directions.
# Nine-entry SYME='NON' encoding is column-major (installed zzzz274f test).

{fixed_seat}
{trace}
{uplift_code}
RESU = MECA_STATIQUE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
    EXCIT=(
        _F(CHARGE=GRAVITE),
        _F(CHARGE=PRESSIONS),
        _F(CHARGE=CREST_SURCHARGE),
        {fixed_excitation}
        {support_excitation}
        {uplift_excitation}
    ),
    SOLVEUR=_F(METHODE='MULT_FRONT'),
)
# Doc u4.51.01 MECA_STATIQUE: single linear static load case, same structure
# as 00_elastic_baseline. SOLVEUR/METHODE='MULT_FRONT' (Code_Aster's own
# built-in multifrontal solver) instead of the MUMPS default: on this mesh
# MUMPS 5.6.2 (this Code_Aster 17.4 Windows distribution's bundled version)
# reports a clean factorization (INFOG(1)=0, no null pivots detected) but
# the solve/iterative-refinement step silently returns an all-NaN solution
# vector (RINFOG(5) "NORM OF Computed SOLUT" = NaN) with no error or alarm
# anywhere in the log -- confirmed via a systematic isolation (see
# Aster_Porting.md Amendment 3): ruled out mesh validity, element Jacobian
# conditioning, duplicate/degenerate elements, node connectivity, and the
# two-material (CONCRETE/BEDROCK) assembly as root causes (a CONCRETE-only
# sub-case, fixed at its real interface nodes with BEDROCK, still produced
# 100% NaN under MUMPS); switching only the solver to MULT_FRONT on that
# exact same sub-case produced a clean, physically sane result (max
# displacement ~0.5mm). This isolates the bug to MUMPS's solve phase on
# this specific problem, not the model.

RESU = CALC_CHAMP(
    reuse=RESU,
    RESULTAT=RESU,
    GROUP_MA={volume_groups},
    CONTRAINTE=('SIEF_ELGA', 'SIGM_NOEU'),
)
# GROUP_MA restricts CALC_CHAMP to the two 3-D volume groups, excluding the
# TRIA3 surface-load groups (UPSTREAM/DOWNSTREAM/CREST/ROCK_BOTTOM/
# ROCK_SIDES) and the ROCK_BOTTOM_POI1 discrete springs, which have no real
# stress tensor. CRITERES=('SIEQ_NOEU',) (equivalent/principal stresses) is
# intentionally OMITTED here: the real solved three-body mesh contains a
# small number of severely sliver bedrock tetrahedra (max edge / min edge
# ratio up to ~190, vs <3 in the concrete) inherited from Elmer's own
# graded_bedrock.py mesh generation, and Code_Aster's SIEQ_NOEU eigenvalue
# maths (fgequi_/te0335_) raises a Windows floating-point-exception crash on
# at least one of them. SIGM_NOEU (plain nodal stress-tensor components, no
# eigen-decomposition) is numerically robust to this and is what the
# Elmer-vs-Aster comparison already uses; see Aster_Porting.md Amendment 3.

IMPR_RESU(
    FORMAT='MED',
    UNITE=80,
    RESU=_F(RESULTAT=RESU, NOM_CHAM=('DEPL', 'SIGM_NOEU')),
)

FIN()
'''
    if free_compressed:
        topology = mesh_manifest.get("free_compressed") or {}
        profile = topology.get("profile", "legacy_macroblocks")
        mechanical_model_note = (
            f"# Profile {profile}: {int(topology.get('region_count', topology.get('wall_blocks', 0)))} "
            f"wall regions; {int(topology.get('internal_contact_faces', 0))} selected "
            f"contact faces and {int(topology.get('continuous_internal_boundary_faces', 0))} "
            "former fine-division faces kept continuous.\n"
            f"# Predictor ties are not active; seat is {topology.get('seat', 'unknown')}."
        )
        contact_zone_definitions = ",\n        ".join(
            f"""_F(
            GROUP_MA_MAIT='BLOCK_CONTACT_MAIT_{zone:02d}',
            GROUP_MA_ESCL='BLOCK_CONTACT_ESCL_{zone:02d}',{zone_contact}
        )""" for zone in range(contact_zone_count)
        )
        solve_start = comm.index("RESU = MECA_STATIQUE(")
        contact_definition = f'''{mechanical_model_note}
CONTACT = DEFI_CONTACT(
    MODELE=MODELE,
    FORMULATION='CONTINUE',
    FROTTEMENT={("COULOMB" if contact_friction == "coulomb" else "SANS")!r},{friction_solver}
    CONT_STAT_ELAS={3 if contact_friction == "coulomb" else 0},
    ZONE=(
        {contact_zone_definitions},
        {"" if free_tied_seat else f"""_F(
        GROUP_MA_MAIT='SEAT_WALL',
        GROUP_MA_ESCL='SEAT_FOUNDATION',{zone_contact}
        ),"""}
    ),
)

'''
        capture_settings = free_settings.get("pre_mumps_capture") or {}
        capture_prelude = ""
        capture_cleanup = ""
        if (capture_settings.get("enabled") is True
                and capture_settings.get("implementation", "python") == "python"):
            if execution_mode != "gravity_only":
                raise ValueError(
                    "pre_mumps_capture requires execution_mode='gravity_only'")
            capture_output = (
                mesh_manifest_path.parent / "run"
                / "pre_mumps_tangent_capture.npz")
            capture_prelude = f'''
import atexit as _capture_atexit
import sys as _capture_sys
_CAPTURE_SOURCE_ROOT = {_runtime_path(root)!r}
if _CAPTURE_SOURCE_ROOT not in _capture_sys.path:
    _capture_sys.path.insert(0, _CAPTURE_SOURCE_ROOT)
from Aster.pre_mumps_capture import (
    install_pre_mumps_capture,
    uninstall_pre_mumps_capture,
)
install_pre_mumps_capture(
    output_path={_runtime_path(capture_output)!r},
    target_node={capture_settings["target_node"]!r},
    target_component={capture_settings["target_component"]!r},
)
_capture_atexit.register(uninstall_pre_mumps_capture)
'''
            capture_cleanup = "\nuninstall_pre_mumps_capture()\n"
        if execution_mode == "gravity_only":
            comm = comm[:solve_start] + contact_definition + f'''# Gravity-only diagnostic: no reservoir operator is generated below.
GRAVITY_LIST = DEFI_LIST_REEL(VALE={gravity_values!r})
GRAVITY_RAMP = DEFI_FONCTION(
    NOM_PARA='INST', VALE=(0.0, 0.0, 1.0, 1.0), PROL_DROITE='CONSTANT'){capture_prelude}
RESU = STAT_NON_LINE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
    EXCIT=(
        _F(CHARGE=GRAVITE, FONC_MULT=GRAVITY_RAMP),
        {fixed_excitation}
        {support_excitation}
    ),
    CONTACT=CONTACT,
    INCREMENT=_F(LIST_INST=GRAVITY_LIST, INST_FIN=1.0),
    NEWTON=_F(REAC_ITER=1, MATRICE='TANGENTE'),
    CONVERGENCE=_F(ITER_GLOB_MAXI=40, RESI_GLOB_RELA={relative_tolerance!r}),
    SOLVEUR=_F(METHODE='MUMPS'),
){capture_cleanup}
RESU = CALC_CHAMP(
    reuse=RESU,
    RESULTAT=RESU,
    GROUP_MA={volume_groups},
    CONTRAINTE=('SIGM_ELGA', 'SIGM_NOEU'),
    CRITERES=('SIEQ_NOEU',),
)
IMPR_RESU(
    FORMAT='MED',
    UNITE=80,
    RESU=_F(
        RESULTAT=RESU,
        INST=1.0,
        NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU', 'CONT_NOEU'),
    ),
)
FIN()
'''
            return comm, inputs
        comm = comm[:solve_start] + contact_definition + f'''
GRAVITY_LIST = DEFI_LIST_REEL(VALE={gravity_values!r})
GRAVITY_RAMP = DEFI_FONCTION(
    NOM_PARA='INST', VALE=(0.0, 0.0, 1.0, 1.0), PROL_DROITE='CONSTANT')
GRAVITY = STAT_NON_LINE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
    EXCIT=(
        _F(CHARGE=GRAVITE, FONC_MULT=GRAVITY_RAMP),
        {fixed_excitation}
        {support_excitation}
    ),
    CONTACT=CONTACT,
    INCREMENT=_F(LIST_INST=GRAVITY_LIST, INST_FIN=1.0),
    NEWTON=_F(REAC_ITER=1, MATRICE='TANGENTE'),
    CONVERGENCE=_F(ITER_GLOB_MAXI=40, RESI_GLOB_RELA={relative_tolerance!r}),
    SOLVEUR=_F(METHODE='MUMPS'),
)

WATER_LIST = DEFI_LIST_REEL(VALE={water_values!r})
WATER_RAMP = DEFI_FONCTION(
    NOM_PARA='INST', VALE=(1.0, 0.0, 2.0, 1.0), PROL_DROITE='CONSTANT')
RESU = STAT_NON_LINE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
    ETAT_INIT=_F(EVOL_NOLI=GRAVITY),
    EXCIT=(
        _F(CHARGE=GRAVITE),
        _F(CHARGE=PRESSIONS, FONC_MULT=WATER_RAMP),
        _F(CHARGE=CREST_SURCHARGE, FONC_MULT=WATER_RAMP),
        {fixed_excitation}
        {support_excitation}
    ),
    CONTACT=CONTACT,
    INCREMENT=_F(LIST_INST=WATER_LIST, INST_FIN=2.0),
    NEWTON=_F(REAC_ITER=1, MATRICE='TANGENTE'),
    CONVERGENCE=_F(ITER_GLOB_MAXI=40, RESI_GLOB_RELA={relative_tolerance!r}),
    SOLVEUR=_F(METHODE='MUMPS'),
)
GRAVITY = CALC_CHAMP(
    reuse=GRAVITY,
    RESULTAT=GRAVITY,
    GROUP_MA={volume_groups},
    CONTRAINTE=('SIGM_ELGA', 'SIGM_NOEU'),
    CRITERES=('SIEQ_NOEU',),
)
RESU = CALC_CHAMP(
    reuse=RESU,
    RESULTAT=RESU,
    GROUP_MA={volume_groups},
    CONTRAINTE=('SIGM_ELGA', 'SIGM_NOEU'),
    CRITERES=('SIEQ_NOEU',),
)
IMPR_RESU(
    FORMAT='MED',
    UNITE=80,
    RESU=(
        _F(RESULTAT=GRAVITY, INST=1.0, NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU', 'CONT_NOEU')),
        _F(RESULTAT=RESU, INST=2.0, NOM_CHAM=('DEPL', 'SIGM_NOEU', 'SIEQ_NOEU', 'CONT_NOEU')),
    ),
)
FIN()
'''
    return comm, inputs


def generate(root: Path = ROOT, case_path: Path = DEFAULT_CASE_PATH, inputs_path: Path = DEFAULT_INPUTS_PATH,
             mesh_manifest_path: Path = DEFAULT_MESH_MANIFEST_PATH, *, linear_solver: str = "MULT_FRONT",
             free_compressed: bool = False) -> dict:
    comm, inputs = render_comm(root, mesh_manifest_path, free_compressed)
    if linear_solver not in ("MULT_FRONT", "MUMPS"):
        raise ValueError("Unsupported native Aster linear solver")
    comm = comm.replace("SOLVEUR=_F(METHODE='MULT_FRONT'),", f"SOLVEUR=_F(METHODE='{linear_solver}'),")
    inputs["linear_solver"] = linear_solver
    case_path.parent.mkdir(parents=True, exist_ok=True)
    case_path.write_text(comm, encoding="utf-8", newline="\n")
    inputs["case_sha256"] = hashlib.sha256(comm.encode("utf-8")).hexdigest()
    inputs_path.write_text(json.dumps(inputs, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return inputs


def main() -> None:
    inputs = generate()
    print(json.dumps(inputs, indent=2))


if __name__ == "__main__":
    main()
