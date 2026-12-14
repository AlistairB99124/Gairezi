"""Build the WPF Jointing selection map from the accepted Aster baseline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from Aster.automatic_cohesive import MESH_MANIFEST_NAME
from FEniCSx.crack_selection import selection_map


class BaselineSelectionMapError(ValueError):
    """The accepted Aster baseline cannot produce a Jointing selection map."""


def build(baseline_dir: Path) -> dict:
    baseline_dir = Path(baseline_dir)
    fields_path = baseline_dir / "run" / "aster_result_fields.npz"
    manifest_path = baseline_dir / MESH_MANIFEST_NAME
    if not fields_path.is_file():
        raise BaselineSelectionMapError(
            "The accepted Aster baseline has no extracted stress fields"
        )
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    config = json.loads(
        Path(manifest["source_config"]).read_text(encoding="utf-8")
    )
    with np.load(fields_path, allow_pickle=False) as fields:
        required = ("points_m", "stress_pa", "body_1_mask")
        missing = [name for name in required if name not in fields.files]
        if missing:
            raise BaselineSelectionMapError(
                f"The Aster baseline fields lack {missing}"
            )
        points = np.asarray(fields["points_m"], dtype=float)
        stress = np.asarray(fields["stress_pa"], dtype=float)
        regions = np.zeros(len(points), dtype=np.int64)
        regions[np.asarray(fields["body_1_mask"], dtype=bool)] = 1
    result = selection_map(points, stress, regions, config)
    result["purpose"] = (
        "user selection of the post-baseline damaged concrete region"
    )
    result["field"] = (
        "Code_Aster recovered nodal maximum principal wall stress "
        "(tension positive)"
    )
    result["source"] = "accepted_code_aster_elastic_baseline"
    return result

