"""Fixed-mesh cohesive activation and native history-preserving round continuation."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from Aster.automatic_cohesive import wall_cell_stress


def native_wall_tensors(field, cells, group="WALL"):
    """Reduce Code_Aster Gauss stresses to one tensor per native volume cell."""
    components = ('SIXX', 'SIYY', 'SIZZ', 'SIXY', 'SIXZ', 'SIYZ')
    positions = {int(cell): index for index, cell in enumerate(cells)}
    rows = np.zeros((len(positions), len(components)), dtype=float)
    counts = np.zeros((len(positions), len(components)), dtype=np.int64)
    simple = field.toSimpleFieldOnCells()
    for column, component in enumerate(components):
        values, description = simple.getValuesWithDescription([component], [group])
        values = np.asarray(values, dtype=float)
        ids = np.asarray(description[0], dtype=np.int64)
        if values.ndim != 1 or ids.ndim != 1 or len(values) != len(ids):
            raise RuntimeError(
                f"Native {group} {component} values do not match Gauss-cell description")
        for value, cell in zip(values.tolist(), ids.tolist()):
            if cell not in positions:
                continue
            position = positions[cell]
            rows[position, column] += value
            counts[position, column] += 1
    if np.any(counts == 0):
        raise RuntimeError(
            f"Native {group} stress is missing Gauss values for one or more cells")
    stress = rows / counts
    result = np.empty((len(positions), 3, 3), dtype=float)
    result[:, 0, 0], result[:, 1, 1], result[:, 2, 2] = stress[:, :3].T
    result[:, 0, 1] = result[:, 1, 0] = stress[:, 3]
    result[:, 0, 2] = result[:, 2, 0] = stress[:, 4]
    result[:, 1, 2] = result[:, 2, 1] = stress[:, 5]
    return result


def native_crackable_tensors(
    field, wall_cells, wall_tetra_cells, crest_cells=()
):
    groups = [
        native_wall_tensors(field, np.asarray(cells, dtype=np.int64), group)
        for group, cells in (
            ("WALL", wall_cells),
            ("WALL_TETRA", wall_tetra_cells),
            ("CREST_BODY", crest_cells),
        )
        if len(cells)
    ]
    return np.concatenate(groups, axis=0) if groups else np.empty((0, 3, 3))


def dormant_ties(joints: ArrayLike, active: ArrayLike, fixed_pairs: ArrayLike) -> np.ndarray:
    """Independent constraints closing inactive facets, without redundant node-star cycles."""
    joints = np.asarray(joints, dtype=np.int64)
    if joints.ndim != 2 or joints.shape[1] not in (6, 8):
        raise ValueError("Cohesive facets must be TRI6 or QUAD8 joints")
    width = joints.shape[1] // 2
    active = np.asarray(active, dtype=bool)
    if active.shape != (len(joints),):
        raise ValueError("The active mask must match the cohesive facet bank")
    parent = {}

    def root(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def join(a, b):
        ra, rb = root(int(a)), root(int(b))
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for a, b in np.asarray(fixed_pairs, dtype=np.int64).reshape(-1, 2):
        join(a, b)
    pairs = []
    for face in joints[~active]:
        for a, b in zip(face[:width], face[width:]):
            if join(a, b):
                pairs.append((int(a), int(b)))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def mixed_dormant_ties(
    quad_joints: ArrayLike, penta_joints: ArrayLike, active: ArrayLike,
    fixed_pairs: ArrayLike,
) -> np.ndarray:
    quad = np.asarray(quad_joints, dtype=np.int64).reshape(-1, 8)
    penta = np.asarray(penta_joints, dtype=np.int64).reshape(-1, 6)
    active = np.asarray(active, dtype=bool)
    if active.shape != (len(quad) + len(penta),):
        raise ValueError("Mixed cohesive active mask does not match QUAD/PENTA bank")
    parent = {}

    def root(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def join(a, b):
        ra, rb = root(int(a)), root(int(b))
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for a, b in np.asarray(fixed_pairs, dtype=np.int64).reshape(-1, 2):
        join(a, b)
    pairs = []
    for joints, mask in (
        (quad, active[:len(quad)]),
        (penta, active[len(quad):]),
    ):
        width = joints.shape[1] // 2
        for face in joints[~mask]:
            for a, b in zip(face[:width], face[width:]):
                if join(a, b):
                    pairs.append((int(a), int(b)))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def assess_round(points: ArrayLike, cells: ArrayLike, wall_mask: ArrayLike,
                 displacement: ArrayLike, owners: ArrayLike, active: ArrayLike,
                 target: float, young: float, poisson: float,
                 native_stress: ArrayLike | None = None) -> tuple[dict, np.ndarray]:
    """Screen updated P1 wall stresses; only two-wall-owner facets can become active."""
    points = np.asarray(points, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    wall_mask = np.asarray(wall_mask, dtype=bool)
    displacement = np.asarray(displacement, dtype=float)
    owners = np.asarray(owners, dtype=np.int64)
    if (owners.shape != (len(active), 2) or np.any(owners < 0)
            or np.any(owners >= len(cells)) or not wall_mask[owners].all()):
        raise ValueError("Continuation facets must have two wall-cell owners")
    wall = cells[wall_mask]
    x = points[wall]
    if wall.shape[1] == 8:
        if native_stress is None:
            raise ValueError("Native HEXA8 wall screening requires Code_Aster cell stress")
        stress = np.asarray(native_stress, dtype=float)
        if stress.shape != (len(wall), 3, 3):
            raise ValueError("Native wall stress must have one tensor per HEXA8 cell")
    else:
        stress = wall_cell_stress(points, wall, displacement, young, poisson)
    principal = np.linalg.eigvalsh(stress)[:, -1]
    over = np.zeros(len(cells), dtype=bool)
    over[wall_mask] = principal > target
    eligible = over[owners].all(axis=1) & ~np.asarray(active, dtype=bool)
    peak = int(np.argmax(principal))
    return {
        "threshold_pa": float(target),
        "maximum_principal_tensile_stress_pa": float(principal[peak]),
        "peak_centroid_xyz_m": x[peak].mean(axis=0).tolist(),
        "wall_cells_above_threshold": int(np.count_nonzero(principal > target)),
        "maximum_wall_displacement_m": float(np.linalg.norm(displacement[np.unique(wall)], axis=1).max()),
    }, eligible


def assess_mixed_round(arrays: dict, displacement: ArrayLike,
                       owners: ArrayLike, active: ArrayLike, target: float,
                       stress: ArrayLike) -> tuple[dict, np.ndarray]:
    points = np.asarray(arrays["nodes"], dtype=float)
    displacement = np.asarray(displacement, dtype=float)
    blocks = [
        np.asarray(arrays.get(key, ()), dtype=np.int64)
        for key in (
            "hexa8_wall",
            "tetra4_wall",
            "hexa8_crest",
            "tetra4_crest",
        )
        if len(arrays.get(key, ()))
    ]
    count = sum(len(block) for block in blocks)
    tensors = np.asarray(stress, dtype=float)
    owners = np.asarray(owners, dtype=np.int64)
    if tensors.shape != (count, 3, 3):
        raise ValueError("Mixed native stress must cover all wall cells")
    principal = np.linalg.eigvalsh(
        0.5 * (tensors + tensors.transpose(0, 2, 1))
    )[:, -1]
    valid_owners = (
        (owners >= 0) & (owners < len(principal))
    )
    normals = np.asarray(
        arrays.get("all_joint_face_normals", ()), dtype=float
    )
    if normals.shape != (len(owners), 3):
        raise ValueError(
            "Mixed continuation requires one normal per joint face"
        )
    valid_indices = np.flatnonzero(valid_owners.any(axis=1))
    traction = np.full(
        (len(owners), 2), -np.inf, dtype=float
    )
    for side in (0, 1):
        side_ids = np.flatnonzero(valid_owners[:, side])
        traction[side_ids, side] = np.einsum(
            "fi,fi->f",
            np.einsum(
                "fij,fj->fi",
                tensors[owners[side_ids, side]],
                normals[side_ids],
            ),
            normals[side_ids],
        )
    eligible = np.zeros(len(owners), dtype=bool)
    eligible[valid_indices] = np.max(
        traction[valid_indices], axis=1
    ) > float(target)
    eligible &= ~np.asarray(active, dtype=bool)
    candidate = arrays.get("continuation_candidate_faces")
    if candidate is not None:
        eligible &= np.asarray(candidate, dtype=bool)
    peak = int(np.argmax(principal))
    peak_cell = None
    remaining = peak
    for block in blocks:
        if remaining < len(block):
            peak_cell = block[remaining]
            break
        remaining -= len(block)
    if peak_cell is None:
        raise ValueError("Mixed peak-cell index is outside concrete blocks")
    all_nodes = np.unique(np.concatenate([block.ravel() for block in blocks]))
    incident = np.flatnonzero((owners == peak).any(axis=1))
    incident_traction = np.full(len(owners), -np.inf, dtype=float)
    incident_traction[valid_indices] = np.max(
        traction[valid_indices], axis=1
    )
    return {
        "threshold_pa": float(target),
        "maximum_principal_tensile_stress_pa": float(principal[peak]),
        "peak_centroid_xyz_m": points[peak_cell].mean(axis=0).tolist(),
        "wall_cells_above_threshold": int(np.count_nonzero(principal > target)),
        "maximum_wall_displacement_m": float(
            np.linalg.norm(displacement[all_nodes], axis=1).max()
        ),
        "peak_wall_cell_owner_index": int(peak),
        "peak_incident_face_ids": incident.astype(int).tolist(),
        "peak_incident_candidate_faces": int(
            np.asarray(candidate, dtype=bool)[incident].sum()
            if candidate is not None else len(incident)
        ),
        "peak_incident_active_faces": int(
            np.asarray(active, dtype=bool)[incident].sum()
        ),
        "peak_incident_eligible_faces": int(eligible[incident].sum()),
        "peak_incident_normal_traction_pa": float(
            incident_traction[incident].max(initial=0.0)
        ),
    }, eligible


def activation_batch(eligible: ArrayLike, owners: ArrayLike, stress: ArrayLike,
                     maximum_rounds: int, maximum_faces: int | None = None,
                     normals: ArrayLike | None = None) -> np.ndarray:
    eligible = np.asarray(eligible, dtype=bool)
    selected = np.zeros_like(eligible)
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return selected
    owners = np.asarray(owners, dtype=np.int64)
    principal = np.linalg.eigvalsh(np.asarray(stress, dtype=float))[:, -1]
    if owners.shape != (len(eligible), 2):
        raise ValueError("Continuation facet owners must match the eligible face bank")
    if normals is None:
        score = principal[owners[ids]].max(axis=1)
    else:
        normal = np.asarray(normals, dtype=float)
        if normal.shape != (len(eligible), 3):
            raise ValueError(
                "Continuation normals must match the eligible face bank"
            )
        tensors = np.asarray(stress, dtype=float)
        valid_left = (owners[ids, 0] >= 0) & (
            owners[ids, 0] < len(tensors)
        )
        valid_right = (owners[ids, 1] >= 0) & (
            owners[ids, 1] < len(tensors)
        )
        score = np.full(len(ids), -np.inf, dtype=float)
        left_score = np.einsum(
                "fi,fi->f",
                np.einsum(
                    "fij,fj->fi",
                    tensors[owners[ids[valid_left], 0]],
                    normal[ids[valid_left]],
                ),
                normal[ids[valid_left]],
            )
        right_score = np.einsum(
                "fi,fi->f",
                np.einsum(
                    "fij,fj->fi",
                    tensors[owners[ids[valid_right], 1]],
                    normal[ids[valid_right]],
                ),
                normal[ids[valid_right]],
            )
        score[valid_left] = left_score
        score[valid_right] = np.maximum(
            score[valid_right], right_score
        )
        if np.isneginf(score).all():
            raise ValueError(
                "Eligible continuation facet has no valid cell owner"
            )
    if maximum_faces is None:
        size = max(
            1,
            int(np.ceil(len(ids) / max(1, int(maximum_rounds)))),
        )
    else:
        size = min(len(ids), max(1, int(maximum_faces)))
    selected[ids[np.argsort(-score, kind="stable")[:size]]] = True
    return selected


def render(comm: str, settings: dict) -> str:
    """Add activation rounds after the design-load solve, on the same native mesh/result."""
    from inspect import getsource
    for anchor in ("history = {", "RESU = None\nreached = 0.0", "    target_index += 1\n",
                   "VALE=(0.0, 0.0, 100.0, 100.0), PROL_DROITE='LINEAIRE'"):
        if comm.count(anchor) != 1:
            raise ValueError(f"Cannot safely render fixed-mesh continuation: ambiguous/missing {anchor!r}")
    helpers = ("import numpy as np\nfrom numpy.typing import ArrayLike\n\n"
               + getsource(wall_cell_stress) + "\n" + getsource(native_wall_tensors)
               + "\n" + getsource(native_crackable_tensors)
               + "\n" + getsource(dormant_ties) + "\n" + getsource(mixed_dormant_ties)
               + "\n" + getsource(assess_round)
               + "\n" + getsource(assess_mixed_round)
               + "\n" + getsource(activation_batch))
    comm = comm.replace("history = {", (
        helpers + "\n"
        f"continuation_settings = {settings!r}\n"
        f"with np.load({settings['arrays_path']!r}, allow_pickle=False) as stored:\n"
        "    continuation_arrays = {key: stored[key] for key in ("
        "'nodes', 'hexa8_wall', 'tetra4_wall', 'hexa8_crest', "
        "'tetra4_crest', 'tetra4_concrete', "
        "'concrete_body_ids', 'penta6_joints', "
        "'hexa8_joints', 'quad8_joints', 'joint_parent_faces', 'tie_node_pairs', "
        "'continuation_fixed_pairs', "
        "'continuation_active_faces', "
        "'continuation_face_owners', 'continuation_candidate_faces', "
        "'all_joint_face_normals') "
        "if key in stored.files}\n"
        "if len(continuation_arrays.get('tetra4_wall', ())):\n"
        "    continuation_arrays['mixed_joints'] = True\n"
        "elif 'hexa8_wall' in continuation_arrays:\n"
        "    continuation_arrays['tetra4_concrete'] = continuation_arrays['hexa8_wall']\n"
        "    continuation_arrays['concrete_body_ids'] = np.ones(len(continuation_arrays['hexa8_wall']), int)\n"
        "    continuation_arrays['penta6_joints'] = continuation_arrays['quad8_joints']\n"
        "continuation_active = continuation_arrays['continuation_active_faces'].astype(bool)\n"
        "continuation_round = 1\n"
        "continuation_round_started = time.perf_counter()\n"
        "continuation_loads = []\n"
        "history = {"), 1)
    comm = comm.replace(
        "VALE=(0.0, 0.0, 100.0, 100.0), PROL_DROITE='LINEAIRE'",
        "VALE=(0.0, 0.0, 1.0, 1.0), PROL_DROITE='CONSTANT'")
    comm = comm.replace("RESU = STAT_NON_LINE(reuse=RESU, ETAT_INIT=_F(EVOL_NOLI=RESU), **options)",
                        "previous = RESU\n"
                        "            trial = STAT_NON_LINE(ETAT_INIT=_F(EVOL_NOLI=previous, INST=reached), **options)\n"
                        "            RESU = trial\n"
                        "            DETRUIRE(CONCEPT=_F(NOM=previous))")
    anchor = "RESU = None\nreached = 0.0"
    comm = comm.replace(anchor, '''
BASE_EXCIT = EXCIT

def activation_load():
    fixed_pairs = continuation_arrays['tie_node_pairs']
    if 'continuation_fixed_pairs' in continuation_arrays:
        fixed_pairs = np.concatenate((
            fixed_pairs,
            continuation_arrays['continuation_fixed_pairs'],
        ))
    if continuation_arrays.get('mixed_joints'):
        pairs = mixed_dormant_ties(
            continuation_arrays['quad8_joints'],
            continuation_arrays['penta6_joints'],
            continuation_active, fixed_pairs)
    else:
        pairs = dormant_ties(
            continuation_arrays['penta6_joints'], continuation_active,
            fixed_pairs)
    if not len(pairs):
        return BASE_EXCIT
    load = AFFE_CHAR_MECA(MODELE=MODELE, LIAISON_DDL=tuple(
        _F(NOEUD=(f'N{a + 1}', f'N{b + 1}'), DDL=(dof, dof),
           COEF_MULT=(1., -1.), COEF_IMPO=0.)
        for a, b in pairs for dof in ('DX', 'DY', 'DZ')))
    continuation_loads.append(load)
    return BASE_EXCIT + (_F(CHARGE=load),)

EXCIT = activation_load()
RESU = None
reached = 0.0''')
    comm = comm.replace('history["load_factor"].append(target)',
                        'history["load_factor"].append(min(target, 1.0))\n'
                        '    history["solver_instant"].append(target)')
    comm = comm.replace('history = {"load_factor": []',
                        'history = {"solver_instant": [], "load_factor": []')
    comm = comm.replace('status["converged_load_factors"].append(target)',
                        'status["converged_load_factors"].append(min(target, 1.0))')
    comm = comm.replace('"load_factor": target, "mechanical_s":',
                        '"load_factor": min(target, 1.0), "solver_instant": target, "mechanical_s":')
    comm = comm.replace('load_factor={target:.6g}', 'load_factor={min(target, 1.0):.6g}')
    comm = comm.replace('\n        save({"status": "stopped", "stopped_at_load_factor": target,', (
        '\n        if target > 1.0:\n'
        '            status["continuation_stop_reason"] = "solver_failure_or_incomplete_load"\n'
        '            status["failed_continuation_instant"] = target\n'
        '        save({"status": "stopped", "stopped_at_load_factor": min(target, 1.0),'))
    # Hydraulic resultants must use physical load, not continuation pseudo-time.
    comm = comm.replace("'load_factor': target, 'iterations':", "'load_factor': min(target, 1.0), 'iterations':")
    comm = comm.replace("(target * water_forces", "(min(target, 1.0) * water_forces")
    comm = comm.replace("(target * np.cross", "(min(target, 1.0) * np.cross")
    comm = comm.replace("float(target * np.linalg.norm", "float(min(target, 1.0) * np.linalg.norm")
    comm = comm.replace("(target * hydraulic_uplift_resultant)", "(min(target, 1.0) * hydraulic_uplift_resultant)")
    # Bisecting pseudo-time does not reduce the constraint release or the physical load.
    comm = comm.replace(
        "\n        retry = bisect_load_interval(reached, target, target_level, hydraulic_subdivision_levels)\n",
        "\n        retry = (bisect_load_interval(reached, target, target_level, hydraulic_subdivision_levels)\n"
        "                 if target <= 1.0 else None)\n")
    comm = comm.replace("    target_index += 1\n", RUNTIME_ROUND + "\n    target_index += 1\n")
    return comm


def render_preload(comm: str, start: float, strength_pa: float) -> str:
    """Create an intact equilibrium on the fixed mesh before the first facet release."""
    def replace_once(old, new):
        nonlocal comm
        if comm.count(old) != 1:
            raise ValueError(f"Cannot safely render intact preload: missing/ambiguous {old!r}")
        comm = comm.replace(old, new, 1)

    metadata = {"status": "pending" if start > 0 else "skipped", "load_factor": start}
    replace_once("save()\nEXCIT = (", f"status['preload'] = {metadata!r}\nsave()\nEXCIT = (")
    plateau = (0., 0., 1., 1.)
    replace_once("VALE=(0.0, 0.0, 1.0, 1.0), PROL_DROITE='CONSTANT'",
                 f"VALE={plateau!r}, PROL_DROITE='CONSTANT'")
    anchor = ("\n    try:\n        water_load = None" if "\n    try:\n        water_load = None" in comm
              else "\n    try:\n        mechanical_started = time.perf_counter()")
    block = PRELOAD_RUNTIME.replace("PRELOAD_FACTOR", repr(start)).replace("PRELOAD_STRENGTH", repr(strength_pa))
    if start == 0:
        preload_anchor = "        status['phase'] = 'preload'"
        if block.count(preload_anchor) != 1:
            raise ValueError("Cannot safely render skipped preload")
        block = block.split(preload_anchor, 1)[0] + '''
        status['preload'].update(
            status='skipped', parent='cracked_baseline',
            solver_instant=0., finished_at=time.time(),
            warnings=['No load was requested before incremental cracking.'])
        status['phase'] = 'cracking'
        save()
        reached = 0.
'''
    replace_once(anchor, block + anchor)
    if "retry = (bisect_load_interval" in comm:
        replace_once("if target <= 1.0 else None)", "if target <= 1.0 and target_index > 0 else None)")
    return comm


PRELOAD_RUNTIME = '''
    if target_index == 0:
        from pathlib import Path
        status['phase'] = 'cracked_baseline'
        cracked_baseline_target_pa = float(
            continuation_settings.get('cracked_baseline_target_pa',
                                      continuation_settings['target_pa']))
        status['cracked_baseline'] = {
            'status': 'running', 'load_scope': 'gravity_only',
            'target_tensile_stress_pa': cracked_baseline_target_pa,
            'started_at': time.time()}
        save()
        phase_round_limit = max(1, int(continuation_settings['maximum_rounds']))
        gravity_ramp = DEFI_FONCTION(
            NOM_PARA='INST',
            VALE=(-phase_round_limit - 1., 0., -phase_round_limit, 1.),
            PROL_DROITE='CONSTANT')
        gravity_charges = [
            globals()[name] for name in ('GRAVITE', 'CONDENSED_GRAVITY')
            if name in globals()]
        closed = activation_load()
        gravity_excit = tuple(
            _F(**dict(entry, FONC_MULT=gravity_ramp))
            if entry['CHARGE'] in gravity_charges else entry
            for entry in closed
            if entry['CHARGE'] in gravity_charges
            or entry['CHARGE'] not in (
                globals().get('PRESSIONS'), globals().get('CREST_SURCHARGE')))
        cracked_options = dict(options)
        cracked_options['EXCIT'] = gravity_excit
        cracked_options['INCREMENT'] = _F(LIST_INST=DEFI_LIST_REEL(
            DEBUT=-phase_round_limit - 1., INTERVALLE=_F(
                JUSQU_A=-phase_round_limit, NOMBRE=1)))
        RESU = STAT_NON_LINE(**cracked_options)
        cracked_instant = float(-phase_round_limit)
        cracked_round = 0
        accepted_damage_gauss = None
        accepted_dissipation_gauss = None
        while True:
            cracked_vari = RESU.getField('VARI_ELGA', RESU.getLastIndex())
            cracked_damage = joint_gauss(cracked_vari, 'V3')[0]
            cracked_dissipation = joint_gauss(cracked_vari, 'V5')[0]
            cracked_jump = joint_gauss(cracked_vari, 'V7')[0]
            cracked_displacement = nodal_displacement(
                RESU.getField('DEPL', RESU.getLastIndex()))
            if continuation_arrays.get('mixed_joints'):
                cracked_stress = native_crackable_tensors(
                    RESU.getField('SIEF_ELGA', RESU.getLastIndex()),
                    list(MAIL.getCells('WALL')),
                    list(MAIL.getCells('WALL_TETRA')),
                    list(MAIL.getCells('CREST_BODY')))
                cracked_assessment, eligible = assess_mixed_round(
                    continuation_arrays, cracked_displacement,
                    continuation_arrays['continuation_face_owners'],
                    continuation_active, cracked_baseline_target_pa,
                    cracked_stress)
            else:
                cracked_stress = native_wall_tensors(
                    RESU.getField('SIEF_ELGA', RESU.getLastIndex()),
                    list(MAIL.getCells('WALL')))
                cracked_assessment, eligible = assess_round(
                    continuation_arrays['nodes'],
                    continuation_arrays['tetra4_concrete'],
                    continuation_arrays['concrete_body_ids'] == 1,
                    cracked_displacement,
                    continuation_arrays['continuation_face_owners'],
                    continuation_active, cracked_baseline_target_pa,
                    continuation_settings['youngs_modulus_pa'],
                    continuation_settings['poissons_ratio'], cracked_stress)
            if (accepted_damage_gauss is not None and (
                    np.any(cracked_damage < accepted_damage_gauss - 1.e-9)
                    or np.any(cracked_dissipation < accepted_dissipation_gauss - 1.e-9))):
                raise RuntimeError(
                    'Gravity cracked-baseline history decreased at a retained point')
            accepted_damage_gauss = cracked_damage.copy()
            accepted_dissipation_gauss = cracked_dissipation.copy()
            if (cracked_assessment['maximum_principal_tensile_stress_pa']
                    <= cracked_baseline_target_pa):
                break
            if cracked_round >= phase_round_limit or not eligible.any():
                raise RuntimeError(
                    'Gravity cracked baseline cannot reach its configured '
                    f'{cracked_baseline_target_pa:g} Pa target from its fixed bank')
            continuation_active |= activation_batch(
                eligible,
                continuation_arrays['continuation_face_owners'],
                (
                    cracked_stress if cracked_stress is not None else
                    wall_cell_stress(
                        continuation_arrays['nodes'],
                        continuation_arrays['tetra4_concrete'],
                        cracked_displacement,
                        continuation_settings['youngs_modulus_pa'],
                        continuation_settings['poissons_ratio'])
                ),
                max(1, phase_round_limit - cracked_round),
                normals=continuation_arrays['all_joint_face_normals'],
            )
            previous = RESU
            next_instant = cracked_instant + 1.
            constant_gravity = tuple(
                entry if 'FONC_MULT' not in entry
                else {key: value for key, value in entry.items()
                      if key != 'FONC_MULT'}
                for entry in gravity_excit)
            trial_options = dict(options)
            trial_options['EXCIT'] = tuple(
                _F(**entry) if isinstance(entry, dict) else entry
                for entry in constant_gravity)
            trial_options['INCREMENT'] = _F(LIST_INST=DEFI_LIST_REEL(
                DEBUT=cracked_instant,
                INTERVALLE=_F(JUSQU_A=next_instant, NOMBRE=1)))
            trial_options['ETAT_INIT'] = _F(
                EVOL_NOLI=previous, INST=cracked_instant)
            RESU = STAT_NON_LINE(**trial_options)
            DETRUIRE(CONCEPT=_F(NOM=previous))
            cracked_instant = next_instant
            cracked_round += 1
        if cracked_instant < 0.:
            previous = RESU
            final_options = dict(options)
            final_options['EXCIT'] = gravity_excit
            final_options['INCREMENT'] = _F(LIST_INST=DEFI_LIST_REEL(
                DEBUT=cracked_instant, INTERVALLE=_F(JUSQU_A=0., NOMBRE=1)))
            final_options['ETAT_INIT'] = _F(
                EVOL_NOLI=previous, INST=cracked_instant)
            RESU = STAT_NON_LINE(**final_options)
            DETRUIRE(CONCEPT=_F(NOM=previous))
            cracked_instant = 0.
        cracked_folder = Path(STEPS_PATH).parent / 'cracked_baseline'
        cracked_folder.mkdir(exist_ok=False)
        np.savez(
            cracked_folder / 'accepted_state.npz',
            displacement_m=cracked_displacement,
            active_faces=continuation_active,
            damage_state_gauss=cracked_damage,
            dissipated_energy_gauss=cracked_dissipation,
            normal_jump_gauss=cracked_jump,
            wall_cell_stress_pa=cracked_stress)
        DEFI_FICHIER(ACTION='ASSOCIER', UNITE=92,
                     FICHIER=str(cracked_folder / 'accepted_result.med'))
        IMPR_RESU(FORMAT='MED', UNITE=92, RESU=_F(
            RESULTAT=RESU, INST=0.,
            NOM_CHAM=('DEPL', 'SIEF_ELGA', 'VARI_ELGA')))
        DEFI_FICHIER(ACTION='LIBERER', UNITE=92)
        status['cracked_baseline'].update(
            status='completed', finished_at=time.time(),
            maximum_principal_tensile_stress_pa=
                cracked_assessment['maximum_principal_tensile_stress_pa'],
            active_faces=int(continuation_active.sum()),
            solver_instant=0., result_directory=str(cracked_folder))
        save()
        DETRUIRE(CONCEPT=_F(NOM=gravity_ramp))
        status['phase'] = 'preload'
        status['preload'].update(status='running', started_at=time.time())
        save()
        try:
            preload_excit = activation_load()
            preload_ramp = DEFI_FONCTION(
                NOM_PARA='INST',
                VALE=(0., 0., PRELOAD_FACTOR, PRELOAD_FACTOR),
                PROL_DROITE='CONSTANT')
            preload_options = dict(options)
            preload_options['EXCIT'] = tuple(
                _F(**dict(entry, FONC_MULT=preload_ramp)) if 'FONC_MULT' in entry else entry
                for entry in preload_excit)
            preload_options['INCREMENT'] = _F(LIST_INST=DEFI_LIST_REEL(
                DEBUT=0., INTERVALLE=_F(JUSQU_A=PRELOAD_FACTOR, NOMBRE=1)))
            previous = RESU
            preload_options['ETAT_INIT'] = _F(EVOL_NOLI=previous, INST=0.)
            RESU = STAT_NON_LINE(**preload_options)
            DETRUIRE(CONCEPT=_F(NOM=previous))
            preload_last = RESU.getLastIndex()
            preload_vari = RESU.getField('VARI_ELGA', preload_last)
            preload_damage = joint_gauss(preload_vari, 'V3')[0]
            preload_dissipation = joint_gauss(preload_vari, 'V5')[0]
            preload_jump = joint_gauss(preload_vari, 'V7')[0]
            parent_faces = np.asarray(
                continuation_arrays.get(
                    'joint_parent_faces',
                    np.repeat(np.arange(len(continuation_active)),
                              len(preload_damage) // len(continuation_active))),
                dtype=np.int64)
            if len(preload_damage) == len(parent_faces):
                dormant_gauss = ~continuation_active[parent_faces]
            else:
                dormant_gauss = np.repeat(
                    ~continuation_active[parent_faces],
                    len(preload_damage) // len(parent_faces))
            if (np.any(preload_damage[dormant_gauss] > 1.e-9)
                    or np.any(np.abs(preload_jump[dormant_gauss]) > 1.e-12)):
                raise RuntimeError(
                    'Preload unexpectedly activated or opened a dormant facet')
            if (np.any(preload_damage < cracked_damage - 1.e-9)
                    or np.any(preload_dissipation < cracked_dissipation - 1.e-9)):
                raise RuntimeError(
                    'Cracked-state preload decreased accepted cohesive history')
            preload_displacement = nodal_displacement(RESU.getField('DEPL', preload_last))
            if continuation_arrays.get('mixed_joints'):
                preload_stress = native_crackable_tensors(
                    RESU.getField('SIEF_ELGA', preload_last),
                    list(MAIL.getCells('WALL')),
                    list(MAIL.getCells('WALL_TETRA')),
                    list(MAIL.getCells('CREST_BODY')))
                preload_assessment, _ = assess_mixed_round(
                    continuation_arrays, preload_displacement,
                    continuation_arrays['continuation_face_owners'],
                    continuation_active,
                    PRELOAD_STRENGTH, preload_stress)
            else:
                preload_stress = (
                    native_wall_tensors(
                        RESU.getField('SIEF_ELGA', preload_last),
                        list(MAIL.getCells('WALL')))
                    if 'hexa8_wall' in continuation_arrays else None
                )
                preload_assessment, _ = assess_round(
                    continuation_arrays['nodes'], continuation_arrays['tetra4_concrete'],
                    continuation_arrays['concrete_body_ids'] == 1, preload_displacement,
                    continuation_arrays['continuation_face_owners'],
                    continuation_active,
                    PRELOAD_STRENGTH, continuation_settings['youngs_modulus_pa'],
                    continuation_settings['poissons_ratio'], preload_stress)
            warnings = []
            if preload_assessment['maximum_principal_tensile_stress_pa'] >= PRELOAD_STRENGTH:
                warnings.append('Preload wall tension reaches material strength; earlier cracking may have occurred.')
            folder = Path(STEPS_PATH).parent / 'preload'
            with root_archive_write() as writer:
                if writer:
                    folder.mkdir(exist_ok=False)
                    np.savez(folder / 'accepted_state.npz', displacement_m=preload_displacement,
                             active_faces=continuation_active,
                             damage_state_gauss=preload_damage, dissipated_energy_gauss=preload_dissipation,
                             normal_jump_gauss=preload_jump,
                             wall_cell_stress_pa=(
                                 preload_stress if 'hexa8_wall' in continuation_arrays
                                 else np.empty((0, 3, 3))))
            DEFI_FICHIER(ACTION='ASSOCIER', UNITE=91, FICHIER=str(folder / 'accepted_result.med'))
            IMPR_RESU(FORMAT='MED', UNITE=91, RESU=_F(RESULTAT=RESU, INST=0.,
                      NOM_CHAM=('DEPL', 'SIEF_ELGA', 'VARI_ELGA')))
            DEFI_FICHIER(ACTION='LIBERER', UNITE=91)
            status['preload'].update(status='completed', parent='cracked_baseline',
                                     solver_instant=PRELOAD_FACTOR, finished_at=time.time(),
                                     residual_tension_assessment=preload_assessment, warnings=warnings,
                                     maximum_damage=float(preload_damage.max()), result_directory=str(folder))
            with root_archive_write() as writer:
                if writer:
                    with open(folder / 'manifest.json', 'w', encoding='utf-8') as stream:
                        json.dump(status['preload'], stream, indent=2)
            status['phase'] = 'cracking'
            save()
            reached = PRELOAD_FACTOR
            options['INCREMENT'] = _F(LIST_INST=DEFI_LIST_REEL(
                DEBUT=PRELOAD_FACTOR, INTERVALLE=_F(JUSQU_A=target, NOMBRE=1)))
        except (CA.AsterError, RuntimeError, OSError, MemoryError) as error:
            detail = str(error).strip() or type(error).__name__
            status['preload'].update(status='failed', message=detail, finished_at=time.time())
            if not stop_for_resource_failure(error):
                save({'status': 'failed', 'message': 'Cracked-state preload failed: ' + detail})
            break
'''


RUNTIME_ROUND = '''
    if target >= 1.0 and target == TARGETS[-1]:
        from pathlib import Path
        displacement = nodal_displacement(RESU.getField('DEPL', last))
        damage_gauss = joint_gauss(RESU.getField('VARI_ELGA', last), 'V3')[0]
        dissipation_gauss = joint_gauss(RESU.getField('VARI_ELGA', last), 'V5')[0]
        if continuation_round > 1:
            if (np.any(damage_gauss < accepted_damage_gauss - 1.e-9)
                    or np.any(dissipation_gauss < accepted_dissipation_gauss - 1.e-9)):
                raise RuntimeError('Cohesive history decreased at a retained integration point')
        accepted_damage_gauss = damage_gauss.copy()
        accepted_dissipation_gauss = dissipation_gauss.copy()
        if continuation_arrays.get('mixed_joints'):
            round_stress = native_crackable_tensors(
                RESU.getField('SIEF_ELGA', last),
                list(MAIL.getCells('WALL')),
                list(MAIL.getCells('WALL_TETRA')),
                list(MAIL.getCells('CREST_BODY')))
            assessment, eligible = assess_mixed_round(
                continuation_arrays, displacement,
                continuation_arrays['continuation_face_owners'], continuation_active,
                continuation_settings['target_pa'], round_stress)
        else:
            round_stress = (
                native_wall_tensors(
                    RESU.getField('SIEF_ELGA', last), list(MAIL.getCells('WALL')))
                if 'hexa8_wall' in continuation_arrays else None
            )
            assessment, eligible = assess_round(
                continuation_arrays['nodes'], continuation_arrays['tetra4_concrete'],
                continuation_arrays['concrete_body_ids'] == 1, displacement,
                continuation_arrays['continuation_face_owners'], continuation_active,
                continuation_settings['target_pa'],
                continuation_settings['youngs_modulus_pa'],
                continuation_settings['poissons_ratio'], round_stress)
        round_crest_stress = (
            native_wall_tensors(
                RESU.getField('SIEF_ELGA', last),
                list(MAIL.getCells('CREST_BODY')),
                group='CREST_BODY',
            )
            if (
                'hexa8_crest' in continuation_arrays
                or 'tetra4_crest' in continuation_arrays
            )
            else np.empty((0, 3, 3))
        )
        folder = Path(STEPS_PATH).parent / f'round_{continuation_round:04d}'
        with root_archive_write() as writer:
            if writer:
                folder.mkdir(exist_ok=False)
                np.savez(folder / 'accepted_state.npz', displacement_m=displacement,
                         active_faces=continuation_active, damage_state=history['damage_state'][-1],
                         normal_jump_m=history['normal_jump_m'][-1], damage_state_gauss=damage_gauss,
                         dissipated_energy_gauss=dissipation_gauss,
                         wall_cell_stress_pa=(
                             round_stress if 'hexa8_wall' in continuation_arrays
                             else np.empty((0, 3, 3))),
                         crest_cell_stress_pa=round_crest_stress)
        final_round = (
            assessment['maximum_principal_tensile_stress_pa']
                <= continuation_settings['target_pa']
            or not eligible.any()
            or continuation_round >= continuation_settings['maximum_rounds']
            or continuation_active.sum() >= continuation_settings.get(
                'maximum_active_joints',
                continuation_settings['maximum_rounds'])
        )
        archive_med = (
            final_round
            or continuation_round % int(
                continuation_settings.get('med_archive_interval', 1)
            ) == 0
        )
        if archive_med:
            DEFI_FICHIER(
                ACTION='ASSOCIER', UNITE=91,
                FICHIER=str(folder / 'accepted_result.med'))
            IMPR_RESU(
                FORMAT='MED', UNITE=91,
                RESU=_F(
                    RESULTAT=RESU, INST=target,
                    NOM_CHAM=('DEPL', 'SIEF_ELGA', 'VARI_ELGA')))
            DEFI_FICHIER(ACTION='LIBERER', UNITE=91)
        row = {
            'iteration': continuation_round, 'solver_status': 'completed', 'accepted': True,
            'reached_load_factor': 1.0, 'solver_instant': target,
            'active_faces': int(continuation_active.sum()), 'new_eligible_faces': int(eligible.sum()),
            'candidate_faces': int(continuation_active.sum()),
            'residual_tension_assessment': assessment,
            'maximum_principal_tensile_stress_pa': assessment['maximum_principal_tensile_stress_pa'],
            'maximum_displacement_m': assessment['maximum_wall_displacement_m'],
            'result_directory': str(folder),
            'duration_s': time.perf_counter() - continuation_round_started,
            'opening_assessment': {
                'peak_opening_m': float(max(
                    history['normal_jump_m'][-1].max(initial=0.), 0.)),
                'initiated_joint_cells': int((history['damage_state'][-1] >= 1.).sum()),
                'separated_joint_cells': int((history['damage_state'][-1] >= 2. - 1.e-9).sum()),
            },
            'med_archived': bool(archive_med),
            'state_preservation': 'native EVOL_NOLI on unchanged mesh and integration points',
        }
        parents = continuation_arrays.get('joint_parent_faces')
        if parents is None:
            parents = np.repeat(np.arange(len(continuation_active)), len(history['damage_state'][-1]) // len(continuation_active))
        facet_damage = np.zeros(len(continuation_active))
        facet_jump = np.full(len(continuation_active), -np.inf)
        np.maximum.at(facet_damage, parents, history['damage_state'][-1])
        np.maximum.at(facet_jump, parents, history['normal_jump_m'][-1])
        initiated = facet_damage >= 1. - 1.e-9
        opened = initiated & (facet_jump > continuation_settings['opening_limit_m'] * (1. + 1.e-6))
        areas_by_kind = []
        joint_keys = (
            ('hexa8_joints', 'penta6_joints')
            if continuation_arrays.get('mixed_joints')
            else (
                ('hexa8_joints',)
                if len(continuation_arrays.get('hexa8_joints', ()))
                else ('penta6_joints',)
            )
        )
        for key in joint_keys:
            joint_faces = continuation_arrays.get(
                key, np.empty((0, 0), dtype=np.int64))
            if not len(joint_faces):
                continue
            corners = continuation_arrays['nodes'][
                joint_faces[:, :joint_faces.shape[1] // 2]]
            if corners.shape[1] == 3:
                areas_by_kind.append(.5 * np.linalg.norm(np.cross(
                    corners[:, 1] - corners[:, 0],
                    corners[:, 2] - corners[:, 0]), axis=1))
            else:
                areas_by_kind.append(.5 * (
                    np.linalg.norm(np.cross(
                        corners[:, 1] - corners[:, 0],
                        corners[:, 2] - corners[:, 0]), axis=1)
                    + np.linalg.norm(np.cross(
                        corners[:, 2] - corners[:, 0],
                        corners[:, 3] - corners[:, 0]), axis=1)))
        areas = (
            np.concatenate(areas_by_kind)
            if areas_by_kind else np.empty(0, dtype=float)
        )
        if len(areas) != len(continuation_active):
            parent_areas = np.zeros(len(continuation_active), dtype=float)
            np.add.at(parent_areas, continuation_arrays['joint_parent_faces'], areas)
            areas = parent_areas
        row['opening_assessment'].update(
            initiated_faces=int(initiated.sum()), opened_faces=int(opened.sum()),
            separated_faces=int((facet_damage >= 2. - 1.e-9).sum()))
        row['crack_surface_measure_m2'] = float(areas[opened].sum())
        print(f"ASTER_COHESIVE_ROUND accepted round={continuation_round} load_factor=1 "
              f"active_faces={row['active_faces']} new_eligible_faces={row['new_eligible_faces']} "
              f"maximum_principal_tensile_stress_pa={row['maximum_principal_tensile_stress_pa']:.6g}",
              flush=True)
        status.setdefault('continuation_rounds', []).append(row)
        with root_archive_write() as writer:
            if writer:
                with open(folder / 'manifest.json', 'w', encoding='utf-8') as stream:
                    json.dump(row, stream, indent=2)
        if assessment['maximum_principal_tensile_stress_pa'] <= continuation_settings['target_pa']:
            status['continuation_stop_reason'] = 'residual_target_reached'
        elif not eligible.any():
            status['continuation_stop_reason'] = 'no_additional_eligible_facets'
        elif continuation_round >= continuation_settings['maximum_rounds']:
            status['continuation_stop_reason'] = 'iteration_limit'
        elif continuation_active.sum() >= continuation_settings.get(
                'maximum_active_joints',
                continuation_settings['maximum_rounds']):
            status['continuation_stop_reason'] = 'active_joint_limit'
        else:
            selected = activation_batch(
                eligible,
                continuation_arrays['continuation_face_owners'],
                (
                    round_stress if round_stress is not None else
                    wall_cell_stress(
                        continuation_arrays['nodes'],
                        continuation_arrays['tetra4_concrete'],
                        displacement,
                        continuation_settings['youngs_modulus_pa'],
                        continuation_settings['poissons_ratio'])
                ),
                continuation_settings['maximum_rounds'],
                int(continuation_settings.get('activation_batch_size', 1)),
                normals=continuation_arrays['all_joint_face_normals'],
            )
            remaining = max(
                0,
                int(continuation_settings.get(
                    'maximum_active_joints',
                    continuation_settings['maximum_rounds'],
                )) - int(continuation_active.sum()))
            if selected.sum() > remaining:
                ids = np.flatnonzero(selected)[:remaining]
                selected[:] = False
                selected[ids] = True
            continuation_active |= selected
            continuation_round += 1
            continuation_round_started = time.perf_counter()
            EXCIT = activation_load()
            TARGETS.append(target + 0.01)
            TARGET_LEVELS.append(0)
            status['targets'] = TARGETS
        save()
'''
