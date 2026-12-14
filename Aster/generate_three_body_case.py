"""Generate a source-pinned elastic case with all joints and directional supports.

Material/body-force assignments are checked against the saved SIF. Pressure
datums and spring coefficients come from that SIF, not reconstructed geometry.
Elastic-layer supports use exact triangular P1 surface integration.
"""
from __future__ import annotations

import hashlib
import json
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


def render_comm(root: Path = ROOT, mesh_manifest_path: Path = DEFAULT_MESH_MANIFEST_PATH) -> tuple[str, dict]:
    mesh_manifest = json.loads(mesh_manifest_path.read_text(encoding="utf-8"))
    no_bedrock = mesh_manifest.get("rigid_seat_sensitivity") is True
    layer_mode = mesh_manifest.get("bedrock_analysis_mode") == "elastic_layer"
    condensed = mesh_manifest.get("condensed_foundation") is not None
    has_bedrock_volume = (not no_bedrock and not layer_mode
                          and mesh_manifest.get("groups", {}).get("BEDROCK", {}).get("cells", 1) > 0)
    config_path = Path(mesh_manifest["source_config"])
    if file_hash(config_path) != mesh_manifest["source_hashes"]["config.json"]:
        raise ValueError("Saved source configuration changed since mesh export")
    from Aster.source_contract import audit_source_materials
    audit_source_materials(Path(mesh_manifest["source_mesh"]))
    concrete = load_material(config_path)
    bedrock = load_bedrock_material(config_path)
    rock_outer_spring = load_rock_outer_spring(config_path)
    loads = load_environment(config_path)
    # Optional mortar fill on the wall's thickness steps: its own soft material and weight.
    mortar = None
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
    foundation_elevation_m = mesh_manifest["groups"].get(
        "CONCRETE", mesh_manifest["groups"].get("FOUNDATION", {})).get("min_xyz_m", [0., 0., 0.])[2]
    tailwater_elevation_m = source_pressures["DownstreamTailwater"]["surface_z_m"]
    overflow_surcharge_pa = mesh_manifest["source_crest_pressure_pa"]

    rock_bottom_area_m2 = mesh_manifest["groups"].get("ROCK_BOTTOM", {}).get("area_m2", 0.0)
    rock_bottom_global_stiffness_n_per_m = rock_outer_spring["z"] * rock_bottom_area_m2

    wall_foundation_springs = mesh_manifest["wall_foundation_springs"]
    wall_foundation_spring_group_all = mesh_manifest["wall_foundation_spring_group_all"]
    wall_foundation_spring_entries = [
        {
            "group": spring["group"],
            "vale": tuple(spring["stiffness_n_per_m"]),
        }
        for spring in wall_foundation_springs
    ]
    source_interface_coefficients = {
        spring["interface"]: [
            value / spring["tributary_area_m2"]
            for value in spring["stiffness_n_per_m"]
        ]
        for spring in wall_foundation_springs
    }
    element_body_report = mesh_manifest.get("wall_element_bodies")
    if element_body_report is not None:
        source_interface_coefficients["wall_element_joint"] = [
            element_body_report["spring_n_per_m3"][axis]
            for axis in ("x", "y", "z")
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
        "source_interface_coefficients_n_per_m3": source_interface_coefficients,
        "wall_foundation_spring_pairs": len(wall_foundation_spring_entries),
        "wall_foundation_spring_total_area_m2": mesh_manifest["wall_foundation_spring_total_area_m2"],
        "simplifications_vs_elmer": mesh_manifest["simplifications_vs_elmer"],
    }

    arrays_path = mesh_manifest_path.parent / "three_body_mesh_arrays.npz"
    compact_groups = False
    native_wall = False
    has_wall_tetra = False
    has_crest = False
    rock_surface_groups = {"ROCK_BOTTOM", "ROCK_SIDES"}
    if arrays_path.is_file():
        with np.load(arrays_path, allow_pickle=False) as stored:
            compact_groups = bool(stored.get("compact_spring_groups", False))
            native_wall = (
                "hexa20_wall" in stored or "hexa8_wall" in stored
            )
            has_wall_tetra = len(stored.get("tetra4_wall", ())) > 0
            has_crest = any(
                len(stored.get(key, ())) > 0
                for key in (
                    "hexa20_crest", "hexa8_crest", "tetra4_crest",
                )
            )
            rock_surface_groups = {
                key for key in ("ROCK_BOTTOM", "ROCK_SIDES")
                if len(stored.get("tri3_" + key.lower(), ()))
                or len(stored.get("quad4_" + key.lower(), ()))
            }
    wall_foundation_discret_entries = ",\n        ".join(
        f"_F(GROUP_MA={entry['group']!r}, REPERE='GLOBAL', CARA='K_T_D_L', "
        f"VALE=({entry['vale'][0]:.12g}, {entry['vale'][1]:.12g}, {entry['vale'][2]:.12g}))"
        for entry in grouped_spring_entries(wall_foundation_spring_entries, "K_IF_" if compact_groups else None)
    )
    outer_entries = grouped_spring_entries([
        {"group": spring["group"],
         "vale": tuple(spring["matrix_n_per_m"][i][j] for j in range(3) for i in range(3))}
        for spring in mesh_manifest["support_springs"]], "K_OUT_" if compact_groups else None)
    outer_discret_entries = ",\n        ".join(
        f"_F(GROUP_MA={entry['group']!r}, REPERE='GLOBAL', CARA='K_T_N', SYME='NON', "
        f"VALE={entry['vale']!r})"
        for entry in outer_entries
    )
    all_discret_entries = ",\n        ".join(
        value for value in (wall_foundation_discret_entries, outer_discret_entries) if value
    )
    wall_foundation_model = (
        f"_F(GROUP_MA='{wall_foundation_spring_group_all}', PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),"
        if wall_foundation_discret_entries else ""
    )
    native_concrete_groups = ["WALL"]
    if has_wall_tetra:
        native_concrete_groups.append("WALL_TETRA")
    if has_crest:
        native_concrete_groups.append("CREST_BODY")
    native_concrete_groups.append("FOUNDATION")
    native_concrete_tuple = repr(tuple(native_concrete_groups))
    concrete_groups = native_concrete_tuple if native_wall else "('CONCRETE',)"
    volume_groups = (
        repr((*native_concrete_groups, "BEDROCK"))
        if has_bedrock_volume and native_wall
        else "('CONCRETE', 'BEDROCK')" if has_bedrock_volume else concrete_groups
    )
    rock_groups = "".join(f" '{name}'," for name in sorted(rock_surface_groups))
    model_groups = (
        "'CONCRETE', 'UPSTREAM', 'DOWNSTREAM', 'CREST',"
        if not has_bedrock_volume
        else "'CONCRETE', 'BEDROCK', 'UPSTREAM', 'DOWNSTREAM', 'CREST'," + rock_groups
    )
    if native_wall:
        model_groups = (
            (", ".join(repr(name) for name in native_concrete_groups)
             + ", 'UPSTREAM', 'DOWNSTREAM', 'CREST',")
            if not has_bedrock_volume else
            (", ".join(repr(name) for name in native_concrete_groups)
             + ", 'BEDROCK', 'UPSTREAM', 'DOWNSTREAM', 'CREST',")
            + rock_groups)
    outer_model = "" if no_bedrock else "_F(GROUP_MA='OUTER_SPRINGS', PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),"
    mesh_read = "MAIL = LIRE_MAILLAGE(FORMAT='MED', UNITE=20, NOM_MED='THREE_BODY', VERI_MAIL=_F(VERIF='NON'))"
    discrete_assignment = f"""CARA_ROCK = AFFE_CARA_ELEM(
    MODELE=MODELE,
    DISCRET=(
        {all_discret_entries}
    ),
)"""
    condensed_gravity = ""
    condensed_excitation = ""
    if condensed:
        if not layer_mode or no_bedrock:
            raise ValueError("Condensed foundation requires the elastic-layer source model")
        mesh_read = f"""import sys
import numpy as np
sys.path.insert(0, {str(ROOT.resolve())!r})
from Aster.native_discrete import read_mesh, characteristics
MAIL = read_mesh('fort.20', 'fort.92')"""
        outer_model = "_F(GROUP_MA=('QS_POINTS', 'QS_LINKS'), PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),"
        wall_foundation_model = ""
        discrete_assignment = "CARA_ROCK = characteristics(MAIL, MODELE, 'fort.92')"
        condensed_gravity = """with np.load('fort.92', allow_pickle=False) as support:
    support_nodes = np.asarray(support['point_node_ids'], dtype=int)
    support_forces = np.asarray(support['condensed_gravity_load_n'], dtype=float)
if support_forces.shape != (len(support_nodes), 3) or not np.isfinite(support_forces).all():
    raise ValueError('Invalid condensed foundation gravity load')
CONDENSED_GRAVITY = AFFE_CHAR_MECA(
    MODELE=MODELE, FORCE_NODALE=tuple(
        _F(NOEUD=f'N{node + 1}', FX=float(force[0]), FY=float(force[1]), FZ=float(force[2]))
        for node, force in zip(support_nodes, support_forces)))
"""
        condensed_excitation = "_F(CHARGE=CONDENSED_GRAVITY),"
        inputs["condensed_foundation"] = mesh_manifest["condensed_foundation"]
    rock_assignment = "" if not has_bedrock_volume else "_F(GROUP_MA='BEDROCK', MATER=BEDROCK_MAT),"
    concrete_assignment = (
        f"_F(GROUP_MA={native_concrete_tuple}, MATER=CONCRETE_MAT),"
        if native_wall else "_F(GROUP_MA='CONCRETE', MATER=CONCRETE_MAT),"
    )
    mortar_material = ""
    if mortar is not None:
        inputs["material"]["mortar"] = mortar
        inputs["mortar_fill"] = {
            "cells": mesh_manifest["mortar_cells"], "volume_m3": mesh_manifest["groups"]["MORTAR"]["volume_m3"],
            "role": "Soft fill on the wall steps, joined to the wall by the saved bond springs; "
                    "it has its own material and weight and is not part of any concrete result.",
        }
        volume_groups = (
            repr((*native_concrete_groups, "MORTAR"))
            if native_wall else "('CONCRETE', 'MORTAR')"
        )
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

    comm = f'''# 01_three_body_baseline.comm - Code_Aster linear-elastic cross-check of the
# CANONICAL Elmer wall+foundation+bedrock model (Elmer.three_body_solver;
# Gairezi/README.md "Integrated wall/foundation/bedrock solver"), as opposed
# to 00_elastic_baseline which only ever ported the legacy wall-only model.
# GENERATED by Aster/generate_three_body_case.py - do not hand-edit the
# numeric values below. Inputs are pinned to the saved source run.
# All source volume cells and split joint nodes are retained. Surface
# elastic-layer supports use exact P1 traces at degree-two quadrature points.

DEBUT(LANG='EN')

{mesh_read}
# Doc u4.21.01 LIRE_MAILLAGE / FORMAT='MED'. GROUP_MA names CONCRETE,
# BEDROCK (volumes); UPSTREAM, DOWNSTREAM, CREST, ROCK_BOTTOM, ROCK_SIDES
# (faces); OUTER_SPRINGS (points). VERI_MAIL disabled for the same reason
# as 00_elastic_baseline (avoids a slow geometric re-check on a mesh this
# size; Aster/validate_mesh.py already independently re-validates it).

MAIL = MODI_MAILLAGE(
    reuse=MAIL,
    MAILLAGE=MAIL,
    ORIE_PEAU_3D=_F(GROUP_MA=('UPSTREAM', 'DOWNSTREAM', 'CREST')),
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
        {wall_foundation_model}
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
        {concrete_assignment}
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
        _F(GROUP_MA='UPSTREAM', PRES=UPSTREAM_PRES),
        _F(GROUP_MA='DOWNSTREAM', PRES=DOWNSTREAM_PRES),
    ),
)
# Doc u4.44.01 AFFE_CHAR_MECA_F / PRES_REP with a FORMULE argument, identical
# in form to 00_elastic_baseline's hydrostatic loads.

CREST_SURCHARGE = AFFE_CHAR_MECA(
    MODELE=MODELE,
    PRES_REP=_F(GROUP_MA='CREST', PRES={overflow_surcharge_pa:.12g}),
)

{discrete_assignment}
# K_T_D_L: saved per-axis interface coefficient times tributary area.
# K_T_N: global k*n*n.T matrices, preserving free tangential directions.
# Nine-entry SYME='NON' encoding is column-major (installed zzzz274f test).

{condensed_gravity}
{fixed_seat}
{trace}
{uplift_code}
RESU = MECA_STATIQUE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
    EXCIT=(
        _F(CHARGE=GRAVITE),
        {condensed_excitation}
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
    CONTRAINTE=('SIGM_NOEU',),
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
    return comm, inputs


def generate(root: Path = ROOT, case_path: Path = DEFAULT_CASE_PATH, inputs_path: Path = DEFAULT_INPUTS_PATH,
             mesh_manifest_path: Path = DEFAULT_MESH_MANIFEST_PATH, *,
             linear_solver: str = "MULT_FRONT",
             linear_solver_residual: float | None = None) -> dict:
    comm, inputs = render_comm(root, mesh_manifest_path)
    if linear_solver not in ("MULT_FRONT", "MUMPS"):
        raise ValueError("Unsupported native Aster linear solver")
    solver = (
        f"SOLVEUR=_F(METHODE='{linear_solver}'"
        + (
            f", NPREC=12, RESI_RELA={float(linear_solver_residual):.12g}"
            if linear_solver == "MUMPS"
            and linear_solver_residual is not None else ""
        )
        + "),"
    )
    comm = comm.replace(
        "SOLVEUR=_F(METHODE='MULT_FRONT'),",
        solver,
    )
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
