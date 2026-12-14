"""Load and validate the root dam configuration shared by mesh and solver builders."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import re
from pathlib import Path

from .mesh_sizing import MINIMUM_WALL_TETRAHEDRAL_TARGET


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"

# Below this, the rock/foundation mesh (sized by global_element_size_m) becomes
# so large that meshing takes hours and the solve exhausts memory; warn and
# point at target_wall_tetrahedral_elements, the intended wall-refinement knob.
GLOBAL_ELEMENT_SIZE_WARNING_M = 0.3

CONFIG_KEYS = {
    "geometry": {"global_element_size_m", "local_element_size_m", "wall", "bedrock"},
    "material": {"concrete", "bedrock"},
    "loads": {
        "gravity",
        "water_height",
        "tailwater_head",
        "overflow_head",
        "overflow_water_level",
        "water_density",
    },
    "outputs": {"max_displacement", "max_tensile_stress", "cracking_risk"},
}
OPTIONAL_CONFIG_KEYS = {
    "crack_simulations", "cracking", "fracture_debug", "damage_selection", "bedrock_analysis",
    "custom", "residual_target_tensile_stress_pa",
    "cracked_baseline_target_tensile_stress_pa",
    "cohesive_selected_target_lower_pa",
    "cohesive_selected_target_upper_pa",
}
# The free-form "custom" section is written by the app's backend-defined Custom tab
# (Lamb.API custom_fields.json). Solvers ignore it; it is carried for provenance.
# Strings are length-capped and angle brackets are rejected so a configuration can
# never smuggle markup/script into logs, reports or web views that render it.
CUSTOM_STRING_MAX_LENGTH = 4000
BEDROCK_ANALYSIS_MODES = {"full_volume", "elastic_layer"}
# Automatic element selection (see FEniCSx/automatic_screening.select_damage_cells).
DAMAGE_SELECTION_KEYS = {"use_compression_only", "use_wall_foundation_joint",
                          "use_vertical_wall_joint",
                          "use_downstream_wall_cracking",
                          "use_bonded_wall_regions",
                          "wall_region_joints_to_crack",
                          "wall_region_crack_opening_m",
                          "damaged_downstream_joints_m",
                          "damaged_downstream_depth_m",
                          "use_all_downstream_element_edges",
                          "use_downstream_z_crack",
                          "downstream_crack_radial_depth_m",
                          "downstream_crack_spacing_m",
                          "downstream_crack_z_m",
                          "downstream_lattice_elevation_anchor_m",
                         "controlled_crack_tensile_threshold_pa",
                         "wall_foundation_crack_mode", "heel_joint_length_m",
                         "heel_crack_depth_m",
                         "vertical_crack_chainage_m", "vertical_crack_count",
                         "vertical_crack_spacing_m", "vertical_crack_depth_m",
                         "compression_constitutive_law", "endo_orth_beton",
                         "max_damage_count", "maximum_overload_factor", "damaged_element_properties",
                         "damaged_joint_friction", "crack_base", "enabled", "support_degradation",
                         "crack_thickness", "crack_water_pressure", "lift_joints", "vertical_joint"}
COMPRESSION_CONSTITUTIVE_LAWS = {"ENDO_LOCA_TC", "ENDO_ORTH_BETON"}
ENDO_ORTH_BETON_KEYS = {"alpha", "k0_pa", "k1_pa", "k2", "ecrob_pa", "ecrod_pa"}
# Vertical crack path on the radial plane through the tensile peak (Aster/automatic_cohesive
# vertical_crack_facets). fracture_energy_j_m2 and critical_opening_m set the CZM_LIN_REG law;
# its tensile strength f_t = 2 G_F / w_c is then a calibration, not a material measurement.
VERTICAL_JOINT_KEYS = {"fracture_energy_j_m2", "critical_opening_m"}
VERTICAL_JOINT_OPTIONAL_KEYS = {"enabled", "max_normal_deviation_deg", "band_m"}
# Weak construction (lift) joints: the near-horizontal facets between selected cells get a
# weakened joint law (FEniCSx/lift_joints.py, Aster/automatic_cohesive.lift_joint_parameters).
# May be combined with damaged_element_properties (degraded elements plus a weak lift plane).
# Laws: JOINT_MECA_RUPT (tensile rupture, no slip limit) or JOINT_MECA_FROT (Mohr-Coulomb
# friction; adhesion = friction_coefficient * tensile_strength_pa so the configured tensile
# strength is the cone's apex). plane_elevation_m places the weak plane at a pour elevation
# instead of the peak-stress band; uplift applies pore pressure inside the plane.
LIFT_JOINT_KEYS = {"tensile_strength_pa", "cohesive_fracture_energy_j_m2"}
LIFT_JOINT_OPTIONAL_KEYS = {"max_normal_deviation_deg", "include_base_contact", "law", "alpha", "pena_contact",
                            "friction_coefficient", "plane_elevation_m", "uplift"}
LIFT_JOINT_LAWS = {"JOINT_MECA_RUPT", "JOINT_MECA_FROT"}
LIFT_JOINT_UPLIFT_MODES = {"none", "linear_upstream_to_downstream"}
LIFT_JOINT_DEFAULTS = {"max_normal_deviation_deg": 15.0, "include_base_contact": False,
                       "law": "JOINT_MECA_RUPT", "alpha": 1.0, "pena_contact": 1.0, "uplift": "none"}
# Proportional overload search beyond the design load (FEniCSx/automatic_cracking.maximum_overload_factor).
MAXIMUM_OVERLOAD_FACTOR = 10.0
# One cohesive facet needs both owner cells, so fewer than two cells can never crack.
MINIMUM_DAMAGE_COUNT = 2
# Optional UI crack-seed settings (see FEniCSx/automatic_crack.cracking_settings).
CRACKING_KEYS = {"face", "depth_m", "opening_m", "full_width", "buffer_m", "length_m"}
# Optional fracture debug overrides (see FEniCSx/crack_contract.apply_fracture_debug).
FRACTURE_DEBUG_KEYS = {
    "model", "critical_energy_release_rate_j_m2", "length_scale_m", "residual_stiffness",
    "crack_water_pressure_factor", "load_steps", "solver", "aster", "compare_with_no_bedrock",
}
FRACTURE_DEBUG_SOLVER_INTEGERS = {
    "maximum_staggered_iterations": 1, "mechanics_maximum_iterations": 1,
    "damage_maximum_iterations": 1, "field_output_interval": 1,
    "maximum_refinement_levels": 0, "maximum_refined_cells": 1,
}
FRACTURE_DEBUG_SOLVER_NUMBERS = {
    "staggered_tolerance", "mechanics_relative_tolerance", "damage_gradient_tolerance",
    "minimum_elements_per_length_scale",
}
FRACTURE_DEBUG_ASTER_KEYS = {
    "loading_mode", "water_depth_start_m", "water_depth_increment_m",
    "band_width_m", "softening_p", "load_factor_start", "load_increment", "maximum_iterations",
    "relative_residual_tolerance", "line_search_iterations", "subdivision_levels",
    "adaptive_rounds", "whole_wall_tension_tolerance_pa", "maximum_candidate_facets",
    "maximum_condensation_memory_mb", "jointing_activation_batch_size",
    "jointing_maximum_active_joints", "jointing_maximum_candidate_joints",
    "jointing_maximum_rounds", "jointing_med_archive_interval"}
CRACK_SEED_FACES = {"upstream", "downstream"}
CRACK_OPENING_RANGE_M = (0.001, 0.01)
CRACK_BUFFER_MAX_M = 2.0
MATERIAL_KEYS = {"density", "youngs_modulus", "poisson_ratio", "tensile_strength_pa"}
# Optional mortar fill on the wall's thickness steps (Elmer/regions/mortar_fill.py): a sloped,
# soft body that sits on each step's ledge against the wall face above it. It is its own body,
# joined to the wall by bond_spring_n_per_m3 (global x/y/z, N/m^3). slope_run_per_rise is the
# horizontal run of the sloped face per unit of height: 0.1 is 1 in 10.
MORTAR_KEYS = {"density", "youngs_modulus", "poisson_ratio", "bond_spring_n_per_m3"}
MORTAR_OPTIONAL_KEYS = {"slope_run_per_rise"}
DEFAULT_MORTAR_SLOPE_RUN_PER_RISE = 0.1
RADIUS_KEYS = {"radial_width_m", "upstream_radius_m", "centerline_radius_m", "downstream_radius_m"}
SUPPORT_KEYS = {"model", "material", "spring_n_per_m3"}
CRACK_KEYS = {
    "name",
    "type",
    "shape",
    "central_crack_pos_m",
    "size_m",
    "orientation",
    "phase_field_parameters",
    "loading",
    "solver",
}
VECTOR_KEYS = {"x", "y", "z"}
ORIENTATION_KEYS = {"normal_x", "normal_y", "normal_z"}
PHASE_FIELD_KEYS = {
    "model",
    "energy_split",
    "length_scale_m",
    "critical_energy_release_rate_J_m2",
    "residual_stiffness",
}
CRACK_LOADING_KEYS = {"internal_pressure_pa", "load_steps"}
PHASE_FIELD_SOLVER_KEYS = {
    "maximum_staggered_iterations",
    "staggered_tolerance",
    "mechanics_relative_tolerance",
    "mechanics_maximum_iterations",
    "damage_gradient_tolerance",
    "damage_maximum_iterations",
    "field_output_interval",
    "minimum_elements_per_length_scale",
    "maximum_refinement_levels",
}
CRACK_TYPES = {"phase_field"}
CRACK_SHAPES = {"rectangular"}
PHASE_FIELD_MODELS = {"AT1", "AT2"}
ENERGY_SPLITS = {"volumetric_deviatoric"}
# Outer rock-box supports. "fixed_bottom" (default when material.bedrock.support
# is absent) fixes every bottom DOF and leaves the sides free; "rollers" applies
# stiff normal-only penalty springs to the bottom and the four vertical sides.
ROCK_OUTER_SUPPORT_MODELS = {"fixed_bottom", "rollers"}
# Horizontal joints between the wall's thickness bands. "bonded" (default when
# geometry.wall.joint_support is absent) keeps one monolithic wall; "spring" makes
# each band a separate concrete block joined by linear x/y/z springs (N/m^3).
WALL_JOINT_MODELS = {"bonded", "spring"}
SUPPORT_MODELS = {
    "bedrock": ("distributed_elastic_granite", "bedrock"),
}


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    message: str


class ConfigurationValidationError(ValueError):
    """A configuration error with paths suitable for mapping back to UI controls."""

    def __init__(self, issues: list[ValidationIssue]):
        self.issues = tuple(issues)
        super().__init__("; ".join(f"{issue.path}: {issue.message}" for issue in issues))


class _ConfigValidator:
    def __init__(self) -> None:
        self.issues: list[ValidationIssue] = []
        self.warnings: list[ValidationIssue] = []

    def issue(self, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(path, message))

    def warn(self, path: str, message: str) -> None:
        self.warnings.append(ValidationIssue(path, message))

    def object(
        self,
        value: object,
        path: str,
        keys: set[str],
        optional: set[str] | None = None,
    ) -> Mapping[str, object] | None:
        if not isinstance(value, dict):
            self.issue(path, "must be an object")
            return None
        for key in sorted(keys - value.keys()):
            self.issue(f"{path}.{key}" if path else key, "is required")
        for key in sorted(value.keys() - keys - (optional or set())):
            self.issue(f"{path}.{key}" if path else str(key), "is not a supported field")
        return value

    def number(
        self,
        value: object,
        path: str,
        *,
        positive: bool = False,
        nonnegative: bool = False,
    ) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.issue(path, "must be a number")
            return None
        if not math.isfinite(value):
            self.issue(path, "must be finite")
            return None
        result = float(value)
        if positive and result <= 0:
            self.issue(path, "must be positive")
        if nonnegative and result < 0:
            self.issue(path, "must be nonnegative")
        return result

    def field_number(
        self,
        values: Mapping[str, object] | None,
        key: str,
        path: str,
        **constraints: bool,
    ) -> float | None:
        if values is None or key not in values:
            return None
        return self.number(values[key], f"{path}.{key}", **constraints)

    def validate_radii(
        self,
        values: Mapping[str, object] | None,
        path: str,
    ) -> tuple[float | None, float | None]:
        if values is None:
            return None, None
        upstream = self.field_number(values, "upstream_radius_m", path, positive=True)
        downstream = self.field_number(values, "downstream_radius_m", path, positive=True)
        width = self.field_number(values, "radial_width_m", path, positive=True)
        centerline = self.field_number(values, "centerline_radius_m", path, positive=True)
        if upstream is not None and downstream is not None and width is not None:
            if not math.isclose(upstream - downstream, width, abs_tol=1e-8):
                self.issue(
                    f"{path}.radial_width_m",
                    "must equal upstream_radius_m - downstream_radius_m",
                )
        if upstream is not None and downstream is not None and centerline is not None:
            if not math.isclose(centerline, 0.5 * (upstream + downstream), abs_tol=1e-8):
                self.issue(
                    f"{path}.centerline_radius_m",
                    "must be midway between upstream_radius_m and downstream_radius_m",
                )
        return upstream, downstream

    def validate_thickness_steps(
        self,
        value: object,
        upstream: float | None,
        crest_downstream: float | None,
    ) -> None:
        """Optional downstream thickening below given elevations.

        Each step sets the radial width (m) of the wall below ``top_z_m``; the
        upstream face stays at upstream_radius_m, so the extra thickness is on
        the downstream face. Steps must deepen and must not thin the wall.
        """
        path = "geometry.wall.thickness_steps"
        if not isinstance(value, list):
            self.issue(path, "must be an array")
            return
        previous_z = 0.0
        previous_width = (
            upstream - crest_downstream
            if upstream is not None and crest_downstream is not None else None
        )
        for index, row in enumerate(value):
            row_path = f"{path}[{index}]"
            values = self.object(row, row_path, {"top_z_m", "radial_width_m"})
            top_z = self.field_number(values, "top_z_m", row_path)
            width = self.field_number(values, "radial_width_m", row_path, positive=True)
            if top_z is not None:
                if top_z >= previous_z:
                    self.issue(
                        f"{row_path}.top_z_m",
                        "must be below the crest (z = 0) and below the previous step",
                    )
                previous_z = top_z
            if width is not None:
                if previous_width is not None and width < previous_width - 1e-9:
                    self.issue(
                        f"{row_path}.radial_width_m",
                        "must not be less than the wall width above it",
                    )
                if upstream is not None and width >= upstream:
                    self.issue(f"{row_path}.radial_width_m", "must be less than upstream_radius_m")
                previous_width = width

    def validate_wall_joint_support(
        self, value: object, path: str = "geometry.wall.joint_support"
    ) -> None:
        """Joints between thickness bands: bonded, or linear springs in global x/y/z (N/m^3)."""
        selection_keys = (
            {
                "radial_section_chainage_min_m",
                "radial_section_chainage_max_m",
                "horizontal_courses_above_seat",
            }
            if path == "geometry.wall.element_joints"
            else set()
        )
        values = self.object(
            value, path, {"model"},
            {"spring_n_per_m3", *selection_keys},
        )
        if values is None:
            return
        model = values.get("model")
        if model not in WALL_JOINT_MODELS:
            self.issue(f"{path}.model", f"must be one of {sorted(WALL_JOINT_MODELS)}")
        if model == "spring" and "spring_n_per_m3" not in values:
            self.issue(f"{path}.spring_n_per_m3", "is required for spring joints")
        if "spring_n_per_m3" in values:
            springs = self.object(values["spring_n_per_m3"], f"{path}.spring_n_per_m3", VECTOR_KEYS)
            if springs is not None:
                for axis in ("x", "y", "z"):
                    # A zero spring would leave a block free to drift.
                    self.field_number(springs, axis, f"{path}.spring_n_per_m3", positive=True)
        if selection_keys:
            minimum = self.field_number(
                values,
                "radial_section_chainage_min_m",
                path,
            )
            maximum = self.field_number(
                values,
                "radial_section_chainage_max_m",
                path,
            )
            courses = (
                values.get("horizontal_courses_above_seat", 2)
            )
            self.debug_integer(
                courses, f"{path}.horizontal_courses_above_seat", 1
            )
            if minimum is not None and maximum is not None and maximum <= minimum:
                self.issue(
                    f"{path}.radial_section_chainage_max_m",
                    "must be greater than radial_section_chainage_min_m",
                )
            if isinstance(courses, (int, float)) and not isinstance(courses, bool) and courses > 2:
                self.warn(
                    f"{path}.horizontal_courses_above_seat",
                    "selects more than the intended first two native courses above the seat",
                )

    def validate_material(self, material: Mapping[str, object] | None) -> None:
        for name in ("concrete", "bedrock"):
            path = f"material.{name}"
            values = self.object(
                material.get(name) if material is not None else None, path, MATERIAL_KEYS,
                optional={"support"} if name == "bedrock" else {
                    "compressive_strength_pa", "cohesive_fracture_energy_j_m2",
                },
            )
            if values is None:
                continue
            if name == "bedrock" and "support" in values:
                self.validate_rock_outer_support(values["support"], f"{path}.support")
            # Zero rock density is allowed so rock self-weight can be omitted.
            if name == "bedrock":
                self.field_number(values, "density", path, nonnegative=True)
            else:
                self.field_number(values, "density", path, positive=True)
            for key in ("youngs_modulus", "tensile_strength_pa"):
                self.field_number(values, key, path, positive=True)
            if name == "concrete" and "compressive_strength_pa" in values:
                self.field_number(values, "compressive_strength_pa", path, positive=True)
            # Mode-I fracture energy for the experimental cohesive interface law;
            # deliberately separate from the legacy phase-field Gc.
            if name == "concrete" and "cohesive_fracture_energy_j_m2" in values:
                self.field_number(values, "cohesive_fracture_energy_j_m2", path, positive=True)
            poisson = self.field_number(values, "poisson_ratio", path)
            if poisson is not None and not -1 < poisson < 0.5:
                self.issue(f"{path}.poisson_ratio", "must lie between -1 and 0.5")
            if name == "bedrock":
                self.warn(
                    path,
                    "is retained in configuration; the bedrock volume is generated only for "
                    "the unsolved geometry preview and is not part of the solver mesh, so "
                    "these properties do not affect the analysis.",
                )

    def validate_mortar(self, value: object, root: Mapping[str, object]) -> None:
        """Optional mortar fill on the wall's thickness steps; see MORTAR_KEYS."""
        path = "material.mortar"
        values = self.object(value, path, MORTAR_KEYS, MORTAR_OPTIONAL_KEYS)
        if values is None:
            return
        self.field_number(values, "density", path, positive=True)
        self.field_number(values, "youngs_modulus", path, positive=True)
        poisson = self.field_number(values, "poisson_ratio", path)
        if poisson is not None and not -1 < poisson < 0.5:
            self.issue(f"{path}.poisson_ratio", "must lie between -1 and 0.5")
        slope = self.field_number(values, "slope_run_per_rise", path, positive=True)
        if "slope_run_per_rise" not in values:
            slope = DEFAULT_MORTAR_SLOPE_RUN_PER_RISE
        if "bond_spring_n_per_m3" in values:
            springs = self.object(values["bond_spring_n_per_m3"], f"{path}.bond_spring_n_per_m3", VECTOR_KEYS)
            if springs is not None:
                for axis in ("x", "y", "z"):
                    # A zero spring would leave the fill free to drift.
                    self.field_number(springs, axis, f"{path}.bond_spring_n_per_m3", positive=True)

        geometry = root.get("geometry")
        wall = geometry.get("wall") if isinstance(geometry, Mapping) else None
        if not isinstance(wall, Mapping):
            return
        if not wall.get("thickness_steps"):
            # As step_end_taper_ratio: inert without steps, so one config can serve stepped and plain walls.
            self.warn(path, "has no effect without geometry.wall.thickness_steps")
            return
        joints = wall.get("joint_support")
        if isinstance(joints, Mapping) and joints.get("model") == "spring":
            self.issue(path, "requires a wall cast in one piece: geometry.wall.joint_support.model must be 'bonded'")
        if "step_end_taper_ratio" in wall:
            self.issue(path, "is not supported together with geometry.wall.step_end_taper_ratio")
        if "foundation" not in geometry:
            self.issue(path, "requires geometry.foundation")
        analysis = root.get("bedrock_analysis")
        if not isinstance(analysis, Mapping) or analysis.get("mode") != "elastic_layer":
            self.issue(path, "requires bedrock_analysis.mode 'elastic_layer'")
        if slope is None or slope <= 0:
            return
        try:
            bands = wall_thickness_steps(wall)
        except (KeyError, TypeError, ValueError):
            return  # the wall itself is reported elsewhere
        for (limit_z, above_width), (top_z, width) in zip(bands, bands[1:]):
            run = width - above_width
            if not (math.isfinite(run) and math.isfinite(top_z) and math.isfinite(limit_z)) or run <= 1e-9:
                continue
            # The fill stands against the wall face above its step, which ends at the next step up or the crest.
            if top_z + run / slope > limit_z + 1e-9 and limit_z > top_z:
                above = "the crest" if limit_z == 0 else f"the step at z = {limit_z:g} m"
                self.issue(
                    f"{path}.slope_run_per_rise",
                    f"the fill on the step at z = {top_z:g} m would rise to z = {top_z + run / slope:g} m, "
                    f"above {above}; use at least {run / (limit_z - top_z):.4g}",
                )

    def validate_rock_outer_support(self, value: object, path: str) -> None:
        """Outer rock-box supports; spring axes are the rock box's local frame.

        x: the two bank faces, y: the upstream/downstream faces, z: the bottom.
        """
        values = self.object(value, path, SUPPORT_KEYS)
        if values is None:
            return
        model = values.get("model")
        if "model" in values and model not in ROCK_OUTER_SUPPORT_MODELS:
            self.issue(f"{path}.model", f"must be one of {sorted(ROCK_OUTER_SUPPORT_MODELS)}")
        if "material" in values and values.get("material") != "bedrock":
            self.issue(f"{path}.material", "must be 'bedrock' for outer rock supports")
        springs = self.object(values.get("spring_n_per_m3"), f"{path}.spring_n_per_m3", VECTOR_KEYS)
        if springs is not None:
            for axis in ("x", "y", "z"):
                self.field_number(
                    springs, axis, f"{path}.spring_n_per_m3",
                    positive=model == "rollers", nonnegative=model != "rollers",
                )

    def validate_contours(
        self,
        geometry: Mapping[str, object] | None,
        region: str,
        key: str = "contours",
        minimum_stations: int = 2,
    ) -> list[tuple[float, float]] | None:
        path = f"geometry.{region}.{key}"
        region_values = geometry.get(region) if geometry is not None else None
        if not isinstance(region_values, dict):
            return None
        rows = region_values.get(key)
        if not isinstance(rows, list):
            self.issue(path, "must be an array")
            return None
        if len(rows) < minimum_stations:
            self.issue(path, f"must contain at least {minimum_stations} stations")
        stations: list[tuple[float, float]] = []
        for index, row in enumerate(rows):
            row_path = f"{path}[{index}]"
            values = self.object(row, row_path, {"chainage", "height"})
            if values is None:
                continue
            chainage = self.field_number(values, "chainage", row_path)
            height = self.field_number(values, "height", row_path)
            if chainage is not None and height is not None:
                stations.append((chainage, height))
        if len(stations) != len(rows):
            return None
        chainages = [station[0] for station in stations]
        if any(left >= right for left, right in zip(chainages, chainages[1:])):
            self.issue(path, "chainages must be strictly increasing and unique")
        return stations

    def validate_support(
        self,
        geometry: Mapping[str, object] | None,
        region: str,
    ) -> None:
        path = f"geometry.{region}.support"
        region_values = geometry.get(region) if geometry is not None else None
        support_value = region_values.get("support") if isinstance(region_values, dict) else None
        values = self.object(support_value, path, SUPPORT_KEYS)
        if values is None:
            return
        expected_model, expected_material = SUPPORT_MODELS[region]
        for key, expected in (("model", expected_model), ("material", expected_material)):
            value = values.get(key)
            if key == "model" and region == "bedrock" and value in ("bonded", "spring"):
                continue
            if key in values and value != expected:
                self.issue(f"{path}.{key}", f"must be {expected!r} for {region} support")
        springs = self.object(values.get("spring_n_per_m3"), f"{path}.spring_n_per_m3", {"x", "y", "z"})
        if springs is not None:
            for direction in ("x", "y", "z"):
                self.field_number(springs, direction, f"{path}.spring_n_per_m3", nonnegative=True)

    def validate_cracks(self, value: object) -> None:
        """Validate declared crack simulations without reinterpreting their physical inputs."""
        if not isinstance(value, list) or not value:
            self.issue("crack_simulations", "must be a nonempty array")
            return
        for index, entry in enumerate(value):
            path = f"crack_simulations[{index}]"
            crack = self.object(entry, path, CRACK_KEYS)
            if crack is None:
                continue
            name = crack.get("name")
            if not isinstance(name, str) or not name.strip():
                self.issue(f"{path}.name", "must be a nonempty string")
            if "type" in crack and crack["type"] not in CRACK_TYPES:
                self.issue(f"{path}.type", f"must be one of {sorted(CRACK_TYPES)}")
            if "shape" in crack and crack["shape"] not in CRACK_SHAPES:
                self.issue(f"{path}.shape", f"must be one of {sorted(CRACK_SHAPES)}")

            centre = self.object(crack.get("central_crack_pos_m"), f"{path}.central_crack_pos_m", VECTOR_KEYS)
            for axis in sorted(VECTOR_KEYS):
                self.field_number(centre, axis, f"{path}.central_crack_pos_m")

            # size_m.x and size_m.y span the crack plane; size_m.z is the opening measured along the normal.
            size = self.object(crack.get("size_m"), f"{path}.size_m", VECTOR_KEYS)
            for axis in sorted(VECTOR_KEYS):
                self.field_number(size, axis, f"{path}.size_m", positive=True)

            orientation = self.object(crack.get("orientation"), f"{path}.orientation", ORIENTATION_KEYS)
            components = [
                self.field_number(orientation, key, f"{path}.orientation")
                for key in sorted(ORIENTATION_KEYS)
            ]
            if all(component is not None for component in components):
                if math.hypot(*components) <= 0.0:
                    self.issue(f"{path}.orientation", "must define a nonzero crack normal")

            parameters = self.object(
                crack.get("phase_field_parameters"), f"{path}.phase_field_parameters", PHASE_FIELD_KEYS
            )
            for key in ("length_scale_m", "critical_energy_release_rate_J_m2"):
                self.field_number(parameters, key, f"{path}.phase_field_parameters", positive=True)
            residual = self.field_number(
                parameters, "residual_stiffness", f"{path}.phase_field_parameters", positive=True
            )
            if residual is not None and residual >= 1:
                self.issue(f"{path}.phase_field_parameters.residual_stiffness", "must be less than 1")
            if parameters is not None:
                if parameters.get("model") not in PHASE_FIELD_MODELS:
                    self.issue(
                        f"{path}.phase_field_parameters.model",
                        f"must be one of {sorted(PHASE_FIELD_MODELS)}",
                    )
                if parameters.get("energy_split") not in ENERGY_SPLITS:
                    self.issue(
                        f"{path}.phase_field_parameters.energy_split",
                        f"must be one of {sorted(ENERGY_SPLITS)}",
                    )

            loading = self.object(crack.get("loading"), f"{path}.loading", CRACK_LOADING_KEYS)
            self.field_number(loading, "internal_pressure_pa", f"{path}.loading", nonnegative=True)
            if loading is not None:
                steps = loading.get("load_steps")
                if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                    self.issue(f"{path}.loading.load_steps", "must be a positive integer")

            solver = self.object(
                crack.get("solver"), f"{path}.solver", PHASE_FIELD_SOLVER_KEYS,
                optional={"maximum_refined_cells"},
            )
            if solver is not None:
                for key in (
                    "maximum_staggered_iterations",
                    "mechanics_maximum_iterations",
                    "damage_maximum_iterations",
                    "field_output_interval",
                    "maximum_refinement_levels",
                    "maximum_refined_cells",
                ):
                    if key == "maximum_refined_cells" and key not in solver:
                        continue
                    value = solver.get(key)
                    minimum = 0 if key == "maximum_refinement_levels" else 1
                    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                        qualifier = "a non-negative" if minimum == 0 else "a positive"
                        self.issue(f"{path}.solver.{key}", f"must be {qualifier} integer")
                for key in (
                    "staggered_tolerance",
                    "mechanics_relative_tolerance",
                    "damage_gradient_tolerance",
                    "minimum_elements_per_length_scale",
                ):
                    value = self.field_number(solver, key, f"{path}.solver", positive=True)
                    if value is not None and key != "minimum_elements_per_length_scale" and value >= 1:
                        self.issue(f"{path}.solver.{key}", "must be less than 1")

    def validate_custom(self, value: object) -> None:
        """The free-form "custom" section: backend-defined field values keyed by
        field name. Scalars and flat scalar arrays only; strings are length-capped
        and must not contain markup or control characters (script-injection guard
        for anything that later renders them)."""
        custom = value if isinstance(value, dict) else None
        if custom is None:
            self.issue("custom", "must be an object")
            return
        for key, entry in custom.items():
            path = f"custom.{key}"
            if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", key):
                self.issue(path, "keys must be 1-64 lowercase letters, digits or underscores")
                continue
            values = entry if isinstance(entry, list) else [entry]
            if isinstance(entry, list) and any(isinstance(item, list) for item in entry):
                self.issue(path, "arrays must be flat (scalars only)")
                continue
            for item in values:
                if item is None or isinstance(item, (bool, int, float)):
                    continue
                if not isinstance(item, str):
                    self.issue(path, "values must be booleans, numbers, strings or flat arrays of them")
                    break
                if len(item) > CUSTOM_STRING_MAX_LENGTH:
                    self.issue(path, f"text must not exceed {CUSTOM_STRING_MAX_LENGTH} characters")
                    break
                if "<" in item or ">" in item:
                    self.issue(path, "text must not contain '<' or '>'")
                    break
                if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in item):
                    self.issue(path, "text must not contain control characters")
                    break

    def validate(self, payload: object) -> list[ValidationIssue]:
        root = self.object(payload, "", set(CONFIG_KEYS), optional=OPTIONAL_CONFIG_KEYS)
        if root is None:
            return self.issues
        if "residual_target_tensile_stress_pa" in root:
            self.number(root["residual_target_tensile_stress_pa"],
                        "residual_target_tensile_stress_pa", nonnegative=True)
        if "cracked_baseline_target_tensile_stress_pa" in root:
            self.number(root["cracked_baseline_target_tensile_stress_pa"],
                        "cracked_baseline_target_tensile_stress_pa",
                        nonnegative=True)
        selected_bounds = (
            "cohesive_selected_target_lower_pa" in root
            or "cohesive_selected_target_upper_pa" in root
        )
        if selected_bounds:
            for key in (
                "cohesive_selected_target_lower_pa",
                "cohesive_selected_target_upper_pa",
            ):
                if key not in root:
                    self.issue(key, "requires both cohesive selected stress bounds")
                    continue
                self.number(root[key], key, nonnegative=True)
            lower = root.get("cohesive_selected_target_lower_pa")
            upper = root.get("cohesive_selected_target_upper_pa")
            if (
                isinstance(lower, (int, float))
                and not isinstance(lower, bool)
                and isinstance(upper, (int, float))
                and not isinstance(upper, bool)
                and lower > upper
            ):
                self.issue(
                    "cohesive_selected_target_lower_pa",
                    "must not exceed cohesive_selected_target_upper_pa",
                )

        if "custom" in root:
            self.validate_custom(root["custom"])

        geometry = self.object(
            root.get("geometry"),
            "geometry",
            CONFIG_KEYS["geometry"],
            {
                "foundation",
                "target_wall_elements",
                "target_wall_tetrahedral_elements",
                "concrete_hexahedral_order",
            },
        )
        if geometry is not None:
            if "concrete_hexahedral_order" in geometry:
                self.debug_integer(
                    geometry["concrete_hexahedral_order"],
                    "geometry.concrete_hexahedral_order",
                    8,
                )
                if geometry["concrete_hexahedral_order"] not in (8, 20):
                    self.issue(
                        "geometry.concrete_hexahedral_order",
                        "must be 8 or 20",
                    )
            if "target_wall_elements" in geometry and "target_wall_tetrahedral_elements" in geometry:
                if geometry["target_wall_elements"] != geometry["target_wall_tetrahedral_elements"]:
                    self.issue("geometry.target_wall_elements",
                               "must agree with legacy target_wall_tetrahedral_elements when both are present")
            if "target_wall_elements" in geometry:
                self.debug_integer(geometry["target_wall_elements"],
                                   "geometry.target_wall_elements", MINIMUM_WALL_TETRAHEDRAL_TARGET)
            if "target_wall_tetrahedral_elements" in geometry:
                self.debug_integer(geometry["target_wall_tetrahedral_elements"],
                                   "geometry.target_wall_tetrahedral_elements", MINIMUM_WALL_TETRAHEDRAL_TARGET)
            if "foundation" in geometry:
                path = "geometry.foundation"
                foundation = self.object(
                    geometry["foundation"], path,
                    {"support"},
                    {
                        "depth_m", "side_margin_m",
                        "depth_elements", "side_margin_elements",
                    },
                )
                if foundation is not None and "support" in foundation:
                    support_path = f"{path}.support"
                    interface = self.object(foundation["support"], support_path, {"model"}, {"spring_n_per_m3"})
                    if interface is not None:
                        model = interface.get("model")
                        if model not in ("bonded", "spring"):
                            self.issue(f"{support_path}.model", "must be 'bonded' or 'spring'; bonded means zero relative displacement")
                        if model == "spring":
                            springs = self.object(interface.get("spring_n_per_m3"), f"{support_path}.spring_n_per_m3", VECTOR_KEYS)
                            if springs is not None:
                                for axis in ("x", "y", "z"):
                                    self.field_number(springs, axis, f"{support_path}.spring_n_per_m3", positive=True)
                        elif "spring_n_per_m3" in interface:
                            self.issue(f"{support_path}.spring_n_per_m3", "is only valid for spring support")
                for key in ("depth_m", "side_margin_m"):
                    if key not in foundation:
                        continue
                    value = self.field_number(
                        foundation,
                        key,
                        path,
                        positive=key == "depth_m",
                        nonnegative=key == "side_margin_m",
                    )
                    if value is not None and value > 5.:
                        self.issue(f"{path}.{key}", "must not exceed 5 m")
                for key in ("depth_elements", "side_margin_elements"):
                    if key not in foundation:
                        continue
                    self.debug_integer(foundation[key], f"{path}.{key}", 1 if key == "depth_elements" else 0)
                    if (
                        not isinstance(foundation[key], bool)
                        and isinstance(foundation[key], (int, float))
                        and math.isfinite(foundation[key])
                        and foundation[key] > 20
                    ):
                        self.issue(f"{path}.{key}", "must not exceed 20 elements")
                if (
                    "depth_elements" not in foundation
                    and "depth_m" not in foundation
                ):
                    self.issue(path, "requires depth_elements or legacy depth_m")
                if (
                    "side_margin_elements" not in foundation
                    and "side_margin_m" not in foundation
                ):
                    self.issue(path, "requires side_margin_elements or legacy side_margin_m")
                bedrock_value = geometry.get("bedrock")
                support = bedrock_value.get("support") if isinstance(bedrock_value, Mapping) else None
                if not isinstance(support, Mapping):
                    support = {}
                if isinstance(bedrock_value, Mapping) and "mesh" not in bedrock_value:
                    self.issue(path, "requires geometry.bedrock.mesh (graded rock mesh)")
            global_size = self.field_number(geometry, "global_element_size_m", "geometry", positive=True)
            local_size = self.field_number(geometry, "local_element_size_m", "geometry", positive=True)
            if global_size is not None and local_size is not None and local_size > global_size:
                self.issue("geometry.local_element_size_m", "must not exceed global_element_size_m")
            if global_size is not None and 0 < global_size < GLOBAL_ELEMENT_SIZE_WARNING_M:
                # The global size meshes the rock and foundation volumes; element
                # count grows with 1/size^3 (0.1 m is ~125x the 0.5 m default).
                self.warn(
                    "geometry.global_element_size_m",
                    f"below {GLOBAL_ELEMENT_SIZE_WARNING_M} m meshes the rock/foundation volumes extremely "
                    "finely; meshing and the solvers may take hours and exhaust memory. To refine the "
                    "wall, raise geometry.target_wall_elements instead.",
                )

            wall = self.object(
                geometry.get("wall"),
                "geometry.wall",
                RADIUS_KEYS | {"height_m"},
                {
                    "thickness_steps", "joint_support", "element_joints",
                    "step_end_taper_ratio",
                    "end_tetrahedral_band_m",
                },
            )
            bedrock = self.object(
                geometry.get("bedrock"),
                "geometry.bedrock",
                {"contours", "support"},
                {"bedrock_top_cross_section", "domain", "mesh"},
            )
            if bedrock is not None and "mesh" in bedrock:
                path = "geometry.bedrock.mesh"
                settings = self.object(
                    bedrock["mesh"], path,
                    {"near_size_m", "far_size_m", "near_distance_m", "far_distance_m"},
                )
                values = {
                    key: self.field_number(settings, key, path, positive=True)
                    for key in ("near_size_m", "far_size_m", "far_distance_m")
                }
                near_distance = self.field_number(settings, "near_distance_m", path, nonnegative=True)
                if all(values.get(key) is not None for key in ("near_size_m", "far_size_m")):
                    if values["far_size_m"] < values["near_size_m"]:
                        self.issue(f"{path}.far_size_m", "must not be smaller than near_size_m")
                if near_distance is not None and values["far_distance_m"] is not None:
                    if values["far_distance_m"] <= near_distance:
                        self.issue(f"{path}.far_distance_m", "must exceed near_distance_m")
            domain_bottom = None
            if bedrock is not None and "domain" in bedrock:
                domain = self.object(
                    bedrock["domain"], "geometry.bedrock.domain",
                    {"stream_margin_m", "bank_margin_m", "bottom_z_m"},
                )
                for key in ("stream_margin_m", "bank_margin_m"):
                    self.field_number(domain, key, "geometry.bedrock.domain", nonnegative=True)
                domain_bottom = self.field_number(domain, "bottom_z_m", "geometry.bedrock.domain")
            if bedrock is not None and "bedrock_top_cross_section" in bedrock:
                self.validate_contours(
                    geometry, "bedrock", "bedrock_top_cross_section", minimum_stations=1,
                )
                self.warn(
                    "geometry.bedrock.bedrock_top_cross_section",
                    "is a draft profile, not an active solver input. The geometry preview "
                    "derives its section from geometry.bedrock.contours.",
                )
            wall_upstream, wall_downstream = self.validate_radii(wall, "geometry.wall")
            if wall is not None and "thickness_steps" in wall:
                self.validate_thickness_steps(
                    wall["thickness_steps"], wall_upstream, wall_downstream,
                )
            if wall is not None and "joint_support" in wall:
                self.validate_wall_joint_support(wall["joint_support"])
            if wall is not None and "element_joints" in wall:
                self.validate_wall_joint_support(
                    wall["element_joints"], "geometry.wall.element_joints"
                )
            if wall is not None and "step_end_taper_ratio" in wall:
                self.field_number(wall, "step_end_taper_ratio", "geometry.wall", positive=True)
                if not wall.get("thickness_steps"):
                    # The taper only shapes thickness-step ends; without steps it is
                    # inert, and rejecting it forces edits to two keys in lockstep.
                    self.warn(
                        "geometry.wall.step_end_taper_ratio",
                        "has no effect without geometry.wall.thickness_steps",
                    )
                elif "foundation" not in geometry:
                    self.issue(
                        "geometry.wall.step_end_taper_ratio",
                        "requires geometry.foundation",
                    )
            if wall is not None and "end_tetrahedral_band_m" in wall:
                self.field_number(
                    wall,
                    "end_tetrahedral_band_m",
                    "geometry.wall",
                    nonnegative=True,
                )
            if wall is not None:
                self.field_number(wall, "height_m", "geometry.wall")
                if "height_m" in wall:
                    self.warn(
                        "geometry.wall.height_m",
                        "is nominal metadata; it does not change the meshed geometry. "
                        "The wall runs from the crest (z = 0) down to geometry.bedrock.contours; "
                        "edit those heights instead.",
                    )

            self.validate_support(geometry, "bedrock")
            bedrock_stations = self.validate_contours(geometry, "bedrock")
            if domain_bottom is not None and bedrock_stations:
                if domain_bottom >= min(height for _, height in bedrock_stations):
                    self.issue(
                        "geometry.bedrock.domain.bottom_z_m",
                        "must be below every bedrock contour elevation",
                    )
            foundation_value = geometry.get("foundation")
            depth = foundation_value.get("depth_m") if isinstance(foundation_value, Mapping) else None
            if (domain_bottom is not None and bedrock_stations
                    and isinstance(depth, (int, float)) and not isinstance(depth, bool)
                    and math.isfinite(depth)
                    and domain_bottom >= min(height for _, height in bedrock_stations) - depth):
                self.issue("geometry.foundation.depth_m", "trench floor must remain above the rock-domain bottom")
            if bedrock_stations and min(height for _, height in bedrock_stations) >= 0:
                # The wall spans the chainages where rock lies below the crest (z = 0).
                self.issue("geometry.bedrock.contours", "must dip below the crest elevation (z = 0)")

        material = self.object(root.get("material"), "material", CONFIG_KEYS["material"], {"mortar"})
        self.validate_material(material)
        if material is not None and "mortar" in material:
            self.validate_mortar(material["mortar"], root)

        loads = self.object(
            root.get("loads"), "loads", CONFIG_KEYS["loads"], {"apply_hydraulic"}
        )
        load_numbers: dict[str, float | None] = {}
        if loads is not None:
            if (
                "apply_hydraulic" in loads
                and type(loads["apply_hydraulic"]) is not bool
            ):
                self.issue("loads.apply_hydraulic", "must be a boolean")
            for key in sorted(CONFIG_KEYS["loads"]):
                load_numbers[key] = self.field_number(
                    loads,
                    key,
                    "loads",
                    positive=(key == "water_density"),
                    nonnegative=(key in {"water_height", "tailwater_head", "overflow_head", "overflow_water_level"}),
                )
            water_height = load_numbers.get("water_height")
            overflow_head = load_numbers.get("overflow_head")
            overflow_level = load_numbers.get("overflow_water_level")
            if water_height is not None and overflow_head is not None and overflow_level is not None:
                if not math.isclose(overflow_level, water_height + overflow_head, abs_tol=1e-8):
                    self.issue("loads.overflow_water_level", "must equal water_height + overflow_head")

        outputs = self.object(root.get("outputs"), "outputs", CONFIG_KEYS["outputs"])
        if outputs is not None:
            for key in sorted(CONFIG_KEYS["outputs"]):
                value = outputs.get(key)
                if key in outputs and not isinstance(value, bool):
                    self.issue(f"outputs.{key}", "must be a boolean")
            # Displacement and tensile stress are always reported; cracking_risk follows
            # whether a crack is defined in ``cracking`` (an empty array means no crack).
            cracks = root.get("cracking")
            if isinstance(cracks, list) and isinstance(outputs.get("cracking_risk"), bool):
                if cracks and not outputs["cracking_risk"]:
                    self.issue("outputs.cracking_risk", "must be true when a crack is defined in cracking")
                elif not cracks and outputs["cracking_risk"] and not (
                        isinstance(root.get("damage_selection"), dict)
                        and (root["damage_selection"].get("damaged_element_properties") is not None
                             or root["damage_selection"].get("lift_joints") is not None)):
                    self.issue("outputs.cracking_risk", "must be false when cracking defines no crack")
        if "crack_simulations" in root:
            self.validate_cracks(root["crack_simulations"])
        if "cracking" in root:
            geometry_value = root.get("geometry")
            wall = geometry_value.get("wall") if isinstance(geometry_value, dict) else None
            width = wall.get("radial_width_m") if isinstance(wall, dict) else None
            self.validate_cracking(root["cracking"], width)
        if root.get("fracture_debug") is not None:
            self.validate_fracture_debug(root["fracture_debug"])
            debug = root["fracture_debug"]
            if isinstance(debug, dict) and debug.get("compare_with_no_bedrock") is True:
                geometry = root.get("geometry", {})
                if not isinstance(geometry, dict) or geometry.get("foundation") is None:
                    self.issue("fracture_debug.compare_with_no_bedrock", "requires a concrete foundation")
                else:
                    rock = geometry.get("bedrock")
                    support = rock.get("support") if isinstance(rock, dict) else None
                    if not isinstance(support, dict) or support.get("model") != "bonded":
                        self.issue("fracture_debug.compare_with_no_bedrock", "requires a bonded foundation/bedrock interface")
        if "damage_selection" in root:
            self.validate_damage_selection(root["damage_selection"])
            selection = root["damage_selection"]
            wall = (
                root.get("geometry", {}).get("wall", {})
                if isinstance(root.get("geometry"), dict)
                else {}
            )
            width = (
                wall.get("radial_width_m")
                if isinstance(wall, dict)
                else None
            )
            if (
                isinstance(selection, dict)
                and isinstance(width, (int, float))
                and not isinstance(width, bool)
                and math.isfinite(width)
            ):
                for key in (
                    "heel_crack_depth_m",
                    "downstream_crack_radial_depth_m",
                    "damaged_downstream_depth_m",
                    "vertical_crack_depth_m",
                ):
                    depth = selection.get(key)
                    if (
                        isinstance(depth, (int, float))
                        and not isinstance(depth, bool)
                        and math.isfinite(depth)
                        and depth > width + 1.0e-9
                    ):
                        self.issue(
                            f"damage_selection.{key}",
                            f"must not exceed geometry.wall.radial_width_m "
                            f"({float(width):g} m)",
                        )
            self.warn_damage_selection(root)
        if "bedrock_analysis" in root:
            self.validate_bedrock_analysis(root["bedrock_analysis"], root)
        return self.issues

    def validate_bedrock_analysis(self, value: object, root: Mapping[str, object]) -> None:
        path = "bedrock_analysis"
        analysis = self.object(
            value, path, {"mode"},
            optional={"spring_n_per_m3", "wall_only_body", "condense_foundation",
                      "cracking_bedrock_radius_m"})
        if analysis is None or "mode" not in analysis:
            return
        wall_only = analysis.get("wall_only_body", False)
        condense = analysis.get("condense_foundation", False)
        if not isinstance(condense, bool):
            self.issue(f"{path}.condense_foundation", "must be a boolean")
            condense = False
        if not isinstance(wall_only, bool):
            self.issue(f"{path}.wall_only_body", "must be a boolean")
            wall_only = False
        mode = analysis["mode"]
        if "spring_n_per_m3" in analysis:
            springs = self.object(analysis["spring_n_per_m3"], f"{path}.spring_n_per_m3", VECTOR_KEYS)
            if springs is not None:
                for axis in VECTOR_KEYS:
                    if axis in springs:
                        self.number(springs[axis], f"{path}.spring_n_per_m3.{axis}", positive=True)
        if "cracking_bedrock_radius_m" in analysis:
            self.number(analysis["cracking_bedrock_radius_m"],
                            f"{path}.cracking_bedrock_radius_m", nonnegative=True)
        if not isinstance(mode, str) or mode not in BEDROCK_ANALYSIS_MODES:
            self.issue(f"{path}.mode", f"must be one of {sorted(BEDROCK_ANALYSIS_MODES)}")
            return
        if wall_only and mode != "elastic_layer":
            self.issue(f"{path}.wall_only_body", "requires bedrock_analysis.mode 'elastic_layer'")
            return
        if condense and (wall_only or mode != "elastic_layer"):
            self.issue(f"{path}.condense_foundation",
                       "requires an elastic-layer model with the concrete foundation retained in the baseline")
        if condense:
            geometry = root.get("geometry")
            foundation = geometry.get("foundation") if isinstance(geometry, Mapping) else None
            seat = foundation.get("support") if isinstance(foundation, Mapping) else None
            if not isinstance(seat, Mapping) or seat.get("model") != "spring":
                self.issue(f"{path}.condense_foundation", "requires spring-connected wall/foundation support")
        if mode == "elastic_layer":
            geometry = root.get("geometry")
            foundation = geometry.get("foundation") if isinstance(geometry, Mapping) else None
            bedrock = geometry.get("bedrock") if isinstance(geometry, Mapping) else None
            support = bedrock.get("support") if isinstance(bedrock, Mapping) else None
            if not wall_only and not isinstance(foundation, Mapping):
                self.issue(f"{path}.mode", "elastic_layer requires a concrete foundation")
            if not wall_only and (not isinstance(support, Mapping) or support.get("model") != "bonded"):
                self.issue(f"{path}.mode", "elastic_layer requires the configured foundation/bedrock seat to be bonded")
            domain = bedrock.get("domain") if isinstance(bedrock, Mapping) else None
            bottom = domain.get("bottom_z_m") if isinstance(domain, Mapping) else None
            if (isinstance(bottom, bool) or not isinstance(bottom, (int, float))
                    or not math.isfinite(bottom)):
                self.issue(f"{path}.mode", "elastic_layer requires a finite configured bedrock domain bottom")

    def validate_damage_selection(self, value: object) -> None:
        """Automatic element selection: ``max_damage_count`` null (all qualifying cells) or an integer >= 2;
        ``maximum_overload_factor`` null (design load only) or a number in [1, 10]."""
        selection = self.object(value, "damage_selection", set(), optional=DAMAGE_SELECTION_KEYS)
        if selection is not None and selection.get("max_damage_count") is not None:
            self.debug_integer(selection["max_damage_count"], "damage_selection.max_damage_count",
                               MINIMUM_DAMAGE_COUNT)
        if selection is not None and "enabled" in selection:
            # False = control run: nothing is selected and automatic cracking has no candidates.
            if type(selection["enabled"]) is not bool:
                self.issue("damage_selection.enabled", "must be a boolean")
        if selection is not None and "use_compression_only" in selection:
            if type(selection["use_compression_only"]) is not bool:
                self.issue("damage_selection.use_compression_only", "must be a boolean")
        if selection is not None and "use_wall_foundation_joint" in selection:
            if type(selection["use_wall_foundation_joint"]) is not bool:
                self.issue("damage_selection.use_wall_foundation_joint", "must be a boolean")
        if selection is not None and "use_vertical_wall_joint" in selection:
            if type(selection["use_vertical_wall_joint"]) is not bool:
                self.issue("damage_selection.use_vertical_wall_joint", "must be a boolean")
        if selection is not None and "use_downstream_wall_cracking" in selection:
            if type(selection["use_downstream_wall_cracking"]) is not bool:
                self.issue(
                    "damage_selection.use_downstream_wall_cracking",
                    "must be a boolean",
                )
        if selection is not None and "use_all_downstream_element_edges" in selection:
            if type(selection["use_all_downstream_element_edges"]) is not bool:
                self.issue(
                    "damage_selection.use_all_downstream_element_edges",
                    "must be a boolean",
                )
        if selection is not None and "use_downstream_z_crack" in selection:
            if type(selection["use_downstream_z_crack"]) is not bool:
                self.issue(
                    "damage_selection.use_downstream_z_crack",
                    "must be a boolean",
                )
        if selection is not None and "use_bonded_wall_regions" in selection:
            if type(selection["use_bonded_wall_regions"]) is not bool:
                self.issue(
                    "damage_selection.use_bonded_wall_regions",
                    "must be a boolean",
                )
        if (
            selection is not None
            and "wall_region_joints_to_crack" in selection
        ):
            selected_joints = selection["wall_region_joints_to_crack"]
            if (
                not isinstance(selected_joints, list)
                or len(selected_joints) != 5
                or any(type(value) is not bool for value in selected_joints)
            ):
                self.issue(
                    "damage_selection.wall_region_joints_to_crack",
                    "must be an array of exactly five booleans",
                )
            elif any(selected_joints) and selection.get(
                "use_bonded_wall_regions"
            ) is not True:
                self.issue(
                    "damage_selection.wall_region_joints_to_crack",
                    "requires use_bonded_wall_regions to be true",
                )
            elif any(selected_joints) and (
                selection.get("use_downstream_z_crack") is True
                or selection.get("use_all_downstream_element_edges") is True
            ):
                self.issue(
                    "damage_selection.wall_region_joints_to_crack",
                    "cannot be combined with Z-contour or all-edge mode",
                )
        if selection is not None and "damaged_downstream_joints_m" in selection:
            joints = selection["damaged_downstream_joints_m"]
            path = "damage_selection.damaged_downstream_joints_m"
            expected = {f"joint_{index}" for index in range(1, 6)}
            if not isinstance(joints, Mapping):
                self.issue(path, "must be an object")
            else:
                for unexpected in sorted(set(joints) - expected):
                    self.issue(f"{path}.{unexpected}", "is not supported")
                for index in range(1, 6):
                    name = f"joint_{index}"
                    value = joints.get(name)
                    if value is None:
                        continue
                    if type(value) is not int:
                        self.issue(
                            f"{path}.{name}",
                            "must be an integer or null",
                        )
                if selection.get("use_bonded_wall_regions") is not True:
                    self.issue(
                        path,
                        "requires use_bonded_wall_regions to be true",
                    )
        if selection is not None and "wall_region_crack_opening_m" in selection:
            self.field_number(
                selection,
                "wall_region_crack_opening_m",
                "damage_selection",
                positive=True,
            )
        if selection is not None and "damaged_downstream_depth_m" in selection:
            self.field_number(
                selection,
                "damaged_downstream_depth_m",
                "damage_selection",
                nonnegative=True,
            )
        if (
            selection is not None
            and selection.get("use_downstream_z_crack") is True
            and selection.get("use_all_downstream_element_edges") is True
        ):
            self.issue(
                "damage_selection.use_downstream_z_crack",
                "cannot be combined with use_all_downstream_element_edges",
            )
        if (
            selection is not None
            and "downstream_crack_radial_depth_m" in selection
        ):
            self.field_number(
                selection,
                "downstream_crack_radial_depth_m",
                "damage_selection",
                nonnegative=True,
            )
        if (
            selection is not None
            and "downstream_crack_spacing_m" in selection
        ):
            self.field_number(
                selection,
                "downstream_crack_spacing_m",
                "damage_selection",
                positive=True,
            )
        if selection is not None and "downstream_crack_z_m" in selection:
            self.field_number(
                selection,
                "downstream_crack_z_m",
                "damage_selection",
            )
        if (
            selection is not None
            and "downstream_lattice_elevation_anchor_m" in selection
        ):
            self.field_number(
                selection,
                "downstream_lattice_elevation_anchor_m",
                "damage_selection",
            )
        if selection is not None and "heel_joint_length_m" in selection:
            self.field_number(
                selection,
                "heel_joint_length_m",
                "damage_selection",
                positive=True,
            )
        if selection is not None and "wall_foundation_crack_mode" in selection:
            if selection["wall_foundation_crack_mode"] not in (
                "upstream_heel_depth", "vertical_downstream",
                "tensile_band", "single_peak_face"
            ):
                self.issue(
                    "damage_selection.wall_foundation_crack_mode",
                    "must be 'upstream_heel_depth', 'vertical_downstream', "
                    "'tensile_band' or 'single_peak_face'",
                )
        if selection is not None and "heel_crack_depth_m" in selection:
            self.field_number(
                selection,
                "heel_crack_depth_m",
                "damage_selection",
                nonnegative=True,
            )
        if selection is not None and "vertical_crack_chainage_m" in selection:
            self.field_number(
                selection,
                "vertical_crack_chainage_m",
                "damage_selection",
            )
        if selection is not None and "vertical_crack_count" in selection:
            count = selection["vertical_crack_count"]
            self.debug_integer(
                count,
                "damage_selection.vertical_crack_count",
                minimum=0,
            )
            if (
                not isinstance(count, bool)
                and isinstance(count, (int, float))
                and math.isfinite(count)
                and float(count).is_integer()
                and int(count) >= 0
                and int(count) % 2
            ):
                self.issue(
                    "damage_selection.vertical_crack_count",
                    "must be even because cracks are added as symmetric pairs",
                )
        if selection is not None and "vertical_crack_spacing_m" in selection:
            self.field_number(
                selection,
                "vertical_crack_spacing_m",
                "damage_selection",
                nonnegative=True,
            )
        if selection is not None and "vertical_crack_depth_m" in selection:
            self.field_number(
                selection,
                "vertical_crack_depth_m",
                "damage_selection",
                nonnegative=True,
            )
        if (
            selection is not None
            and isinstance(selection.get("vertical_crack_count"), int)
            and not isinstance(selection.get("vertical_crack_count"), bool)
            and selection["vertical_crack_count"] > 0
            and isinstance(selection.get("vertical_crack_spacing_m"), (int, float))
            and not isinstance(selection.get("vertical_crack_spacing_m"), bool)
            and selection["vertical_crack_spacing_m"] <= 0
        ):
            self.issue(
                "damage_selection.vertical_crack_spacing_m",
                "must be positive when additional vertical cracks are configured",
            )
        if selection is not None and "controlled_crack_tensile_threshold_pa" in selection:
            self.field_number(
                selection,
                "controlled_crack_tensile_threshold_pa",
                "damage_selection",
                positive=True,
            )
        if selection is not None and "compression_constitutive_law" in selection:
            law = selection["compression_constitutive_law"]
            if law not in COMPRESSION_CONSTITUTIVE_LAWS:
                self.issue(
                    "damage_selection.compression_constitutive_law",
                    f"must be one of {sorted(COMPRESSION_CONSTITUTIVE_LAWS)}",
                )
        if selection is not None and "endo_orth_beton" in selection:
            path = "damage_selection.endo_orth_beton"
            orth = self.object(selection["endo_orth_beton"], path, ENDO_ORTH_BETON_KEYS)
            for key in ENDO_ORTH_BETON_KEYS:
                self.field_number(orth, key, path, positive=True)
            alpha = orth.get("alpha") if orth is not None else None
            if isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and alpha >= 1:
                self.issue(f"{path}.alpha", "must be less than one")
        if (
            selection is not None
            and selection.get("compression_constitutive_law") == "ENDO_ORTH_BETON"
            and "endo_orth_beton" not in selection
        ):
            self.issue(
                "damage_selection.endo_orth_beton",
                "is required when compression_constitutive_law is ENDO_ORTH_BETON",
            )
        if selection is not None and "crack_water_pressure" in selection:
            if type(selection["crack_water_pressure"]) is not bool:
                self.issue("damage_selection.crack_water_pressure", "must be a boolean")
        if selection is not None and "crack_base" in selection:
            path = "damage_selection.crack_base"
            if type(selection["crack_base"]) is not bool:
                self.issue(path, "must be a boolean")
            elif selection["crack_base"] and selection.get("max_damage_count") is not None:
                self.issue(path, "requires max_damage_count to be null (the base band is uncapped)")
        if selection is not None and selection.get("crack_thickness") is not None:
            # Partial-thickness crack band: element count from the chosen wall face
            # (FEniCSx/automatic_screening._layer_band_selection).
            path = "damage_selection.crack_thickness"
            thickness = self.object(selection["crack_thickness"], path, {"elements", "from"})
            if thickness is not None:
                self.debug_integer(thickness.get("elements"), f"{path}.elements", 1)
                if thickness.get("from") not in ("upstream", "downstream"):
                    self.issue(f"{path}.from", "must be 'upstream' or 'downstream'")
                if selection.get("max_damage_count") is not None:
                    self.issue(path, "requires max_damage_count to be null (band selection)")
        if selection is not None and selection.get("maximum_overload_factor") is not None:
            path = "damage_selection.maximum_overload_factor"
            factor = self.number(selection["maximum_overload_factor"], path)
            if factor is not None and not 1 <= factor <= MAXIMUM_OVERLOAD_FACTOR:
                self.issue(path, f"must be between 1 and {MAXIMUM_OVERLOAD_FACTOR:g}")
        if selection is not None and "damaged_element_properties" in selection:
            path = "damage_selection.damaged_element_properties"
            properties = self.object(selection["damaged_element_properties"], path,
                                     MATERIAL_KEYS | {"compressive_strength_pa", "cohesive_fracture_energy_j_m2"})
            if properties is not None:
                for key in ("density", "youngs_modulus", "tensile_strength_pa",
                            "compressive_strength_pa", "cohesive_fracture_energy_j_m2"):
                    self.field_number(properties, key, path, positive=True)
                poisson = self.field_number(properties, "poisson_ratio", path)
                if poisson is not None and not -1 < poisson < .5:
                    self.issue(f"{path}.poisson_ratio", "must be greater than -1 and less than 0.5")
        if selection is not None and selection.get("damaged_joint_friction") is not None:
            path = "damage_selection.damaged_joint_friction"
            if selection.get("damaged_element_properties") is None:
                self.issue(path, "requires damaged_element_properties (friction replaces the damaged joints' law)")
            friction = self.object(selection["damaged_joint_friction"], path,
                                   {"friction_coefficient"}, optional={"adhesion_pa"})
            if friction is not None:
                coefficient = self.field_number(friction, "friction_coefficient", path, positive=True)
                if coefficient is not None and not 1e-3 <= coefficient <= 10:
                    self.issue(f"{path}.friction_coefficient", "must be between 0.001 and 10")
                if friction.get("adhesion_pa") is not None:
                    adhesion = self.field_number(friction, "adhesion_pa", path)
                    if adhesion is not None and adhesion < 0:
                        self.issue(f"{path}.adhesion_pa", "must be at least 0")
        if selection is not None and selection.get("lift_joints") is not None:
            self.validate_lift_joints(selection)
        if selection is not None and selection.get("vertical_joint") is not None:
            self.validate_vertical_joint(selection)
        if selection is not None and selection.get("support_degradation") is not None:
            # Scenario boundary-condition degradation applied only in the cracked solve
            # (Aster/automatic_cohesive.apply_support_degradation).
            path = "damage_selection.support_degradation"
            degradation = self.object(selection["support_degradation"], path, set(),
                                      optional={"interface_scale", "abutment"})
            if degradation is not None:
                if "interface_scale" in degradation:
                    scale = self.field_number(degradation, "interface_scale", path, positive=True)
                    if scale is not None and scale > 1:
                        self.issue(f"{path}.interface_scale", "must be at most 1")
                if degradation.get("abutment") is not None:
                    abutment_path = f"{path}.abutment"
                    abutment = self.object(degradation["abutment"], abutment_path,
                                           {"scale", "fraction", "end"})
                    if abutment is not None:
                        scale = self.field_number(abutment, "scale", abutment_path, positive=True)
                        if scale is not None and scale > 1:
                            self.issue(f"{abutment_path}.scale", "must be at most 1")
                        fraction = self.field_number(abutment, "fraction", abutment_path, positive=True)
                        if fraction is not None and fraction > .5:
                            self.issue(f"{abutment_path}.fraction", "must be at most 0.5")
                        if abutment.get("end") not in ("positive", "negative"):
                            self.issue(f"{abutment_path}.end", "must be 'positive' or 'negative'")

    def validate_vertical_joint(self, selection: Mapping[str, object]) -> None:
        """Vertical crack path through the tensile peak (radial plane, CZM_LIN_REG joints)."""
        path = "damage_selection.vertical_joint"
        joints = self.object(selection["vertical_joint"], path, VERTICAL_JOINT_KEYS,
                             optional=VERTICAL_JOINT_OPTIONAL_KEYS)
        if joints is None:
            return
        self.field_number(joints, "fracture_energy_j_m2", path, positive=True)
        self.field_number(joints, "critical_opening_m", path, positive=True)
        if "band_m" in joints and joints["band_m"] is not None:
            self.field_number(joints, "band_m", path, positive=True)
        if "max_normal_deviation_deg" in joints:
            deviation = self.field_number(joints, "max_normal_deviation_deg", path, positive=True)
            if deviation is not None and deviation >= 90:
                self.issue(f"{path}.max_normal_deviation_deg", "must be below 90")

    def validate_lift_joints(self, selection: Mapping[str, object]) -> None:
        """Weak construction (lift) joints on the near-horizontal facets of the selected band.

        Combines with ``damaged_element_properties``: the band's elements then carry the
        degraded material and the other facets between them its cohesive law (or friction),
        while the lift planes take the weak joint law."""
        path = "damage_selection.lift_joints"
        if selection.get("max_damage_count") is not None:
            self.issue(path, "requires max_damage_count to be null (lift planes come from the band selection)")
        joints = self.object(selection["lift_joints"], path, LIFT_JOINT_KEYS, optional=LIFT_JOINT_OPTIONAL_KEYS)
        if joints is None:
            return
        self.field_number(joints, "tensile_strength_pa", path, positive=True)
        self.field_number(joints, "cohesive_fracture_energy_j_m2", path, positive=True)
        deviation = self.field_number(joints, "max_normal_deviation_deg", path, positive=True)
        if deviation is not None and deviation >= 90:
            self.issue(f"{path}.max_normal_deviation_deg", "must be less than 90")
        if "include_base_contact" in joints and type(joints["include_base_contact"]) is not bool:
            # Informational only: the wall/foundation seat is a spring layer, so no joint is
            # inserted there. It no longer requires support_degradation: softening the seat
            # lets the heel lift at the seat instead of opening the lift plane.
            self.issue(f"{path}.include_base_contact", "must be a boolean")
        law = joints.get("law", LIFT_JOINT_DEFAULTS["law"])
        if "law" in joints and law not in LIFT_JOINT_LAWS:
            self.issue(f"{path}.law", f"must be one of {sorted(LIFT_JOINT_LAWS)}")
        # R7.01.25 / ssnp162: ALPHA 0 = tangential rupture at opening, 1 = with normal rupture, 2 = none.
        alpha = self.field_number(joints, "alpha", path, nonnegative=True)
        if alpha is not None and alpha > 2:
            self.issue(f"{path}.alpha", "must be between 0 and 2")
        self.field_number(joints, "pena_contact", path, positive=True)
        # JOINT_MECA_FROT (R7.01.25 1.2.2): Mohr-Coulomb cone with apex R_t = c / mu, so the
        # adhesion is mu * tensile_strength_pa. The catalogue requires MU >= 1e-3.
        coefficient = self.field_number(joints, "friction_coefficient", path, positive=True)
        if coefficient is not None and not 1e-3 <= coefficient <= 10:
            self.issue(f"{path}.friction_coefficient", "must be between 0.001 and 10")
        if law == "JOINT_MECA_FROT" and "friction_coefficient" not in joints:
            self.issue(f"{path}.friction_coefficient", "is required for the JOINT_MECA_FROT law")
        if law != "JOINT_MECA_FROT" and "friction_coefficient" in joints:
            self.issue(f"{path}.friction_coefficient", "applies only to the JOINT_MECA_FROT law")
        if "plane_elevation_m" in joints:
            # A pour plane is at one elevation, bank to bank; it replaces the peak/base band.
            self.field_number(joints, "plane_elevation_m", path)
            if selection.get("crack_base") is True:
                self.issue(f"{path}.plane_elevation_m", "cannot be combined with crack_base (both set the band elevation)")
        if "uplift" in joints:
            if joints["uplift"] not in LIFT_JOINT_UPLIFT_MODES:
                self.issue(f"{path}.uplift", f"must be one of {sorted(LIFT_JOINT_UPLIFT_MODES)}")
            elif joints["uplift"] != "none" and selection.get("crack_water_pressure") is not True:
                # The uplift rides the coupled crack-water solve (Aster/hydraulic_loads.CrackWater).
                self.issue(f"{path}.uplift", "requires damage_selection.crack_water_pressure to be true")

    def warn_damage_selection(self, root: Mapping[str, object]) -> None:
        """Non-fatal modelling warnings for a valid damage selection (see Gairezi/taking_a_breath.md)."""
        selection = root.get("damage_selection")
        if not isinstance(selection, dict):
            return
        material = root.get("material")
        concrete = material.get("concrete") if isinstance(material, dict) else None
        joints = selection.get("lift_joints")
        degradation = selection.get("support_degradation")
        scale = degradation.get("interface_scale") if isinstance(degradation, dict) else None

        def number(source, key):
            value = source.get(key) if isinstance(source, dict) else None
            return float(value) if (isinstance(value, (int, float)) and not isinstance(value, bool)
                                    and math.isfinite(value) and value > 0) else None

        if isinstance(joints, dict) and isinstance(scale, (int, float)) and not isinstance(scale, bool) and scale < 1:
            self.warn("damage_selection.support_degradation.interface_scale",
                      "softens the wall/foundation seat springs, which carry tension: the heel can lift at the "
                      "seat instead of opening the lift joints, and the softer seat alone increases displacement. "
                      "Leave the seat unscaled when testing a lift joint.")

        def opening(source):
            strength, energy = number(source, "tensile_strength_pa"), number(source, "cohesive_fracture_energy_j_m2")
            return None if strength is None or energy is None else 2.0 * energy / strength

        intact = opening(concrete)
        for path, block in (("damage_selection.damaged_element_properties", selection.get("damaged_element_properties")),
                            ("damage_selection.lift_joints", joints)):
            if path.endswith("lift_joints") and isinstance(block, dict) and block.get("law") == "JOINT_MECA_FROT":
                continue  # the friction law does not use the fracture energy
            weakened = opening(block)
            if intact is not None and weakened is not None and weakened > intact * (1 + 1e-9):
                self.warn(f"{path}.cohesive_fracture_energy_j_m2",
                          f"gives a full-separation opening 2 Gf / ft of {weakened * 1e3:.3g} mm, larger than the "
                          f"intact concrete's {intact * 1e3:.3g} mm: the weakened bond starts yielding earlier but "
                          "holds on for longer. A poorly bonded surface has low strength and low fracture energy.")

    def validate_fracture_debug(self, value: object) -> None:
        """Optional per-job overrides of FEniCSx/fracture_defaults.json (and Aster softening).

        Null (or an absent block) means the solvers use their shipped defaults.
        """
        path = "fracture_debug"
        debug = self.object(value, path, set(), optional=FRACTURE_DEBUG_KEYS)
        if debug is None:
            return
        if "compare_with_no_bedrock" in debug and type(debug["compare_with_no_bedrock"]) is not bool:
            self.issue(f"{path}.compare_with_no_bedrock", "must be a boolean")
        if "model" in debug and debug["model"] not in ("AT1", "AT2"):
            self.issue(f"{path}.model", "must be 'AT1' or 'AT2'")
        self.field_number(debug, "critical_energy_release_rate_j_m2", path, positive=True)
        if debug.get("length_scale_m") is not None:
            self.field_number(debug, "length_scale_m", path, positive=True)
        stiffness = self.field_number(debug, "residual_stiffness", path, positive=True)
        if stiffness is not None and stiffness >= 1:
            self.issue(f"{path}.residual_stiffness", "must be less than 1")
        factor = self.field_number(debug, "crack_water_pressure_factor", path, nonnegative=True)
        if factor is not None and factor > 1:
            self.issue(f"{path}.crack_water_pressure_factor", "must lie between 0 and 1")
        if "load_steps" in debug:
            self.debug_integer(debug["load_steps"], f"{path}.load_steps", 1)
        if "solver" in debug:
            solver = self.object(debug["solver"], f"{path}.solver", set(),
                                 optional=set(FRACTURE_DEBUG_SOLVER_INTEGERS) | FRACTURE_DEBUG_SOLVER_NUMBERS)
            for key, minimum in FRACTURE_DEBUG_SOLVER_INTEGERS.items():
                if solver is not None and key in solver:
                    self.debug_integer(solver[key], f"{path}.solver.{key}", minimum)
            for key in FRACTURE_DEBUG_SOLVER_NUMBERS:
                self.field_number(solver, key, f"{path}.solver", positive=True)
        if "aster" in debug:
            aster = self.object(debug["aster"], f"{path}.aster", set(), optional=FRACTURE_DEBUG_ASTER_KEYS)
            self.field_number(aster, "band_width_m", f"{path}.aster", positive=True)
            softening = self.field_number(aster, "softening_p", f"{path}.aster", positive=True)
            if softening is not None and softening < 1:
                self.issue(f"{path}.aster.softening_p", "must be at least 1")
            increment = self.field_number(
                aster, "load_increment", f"{path}.aster", positive=True)
            if increment is not None and increment > 1:
                self.issue(f"{path}.aster.load_increment", "must not exceed 1")
            start = self.field_number(aster, "load_factor_start", f"{path}.aster", nonnegative=True)
            if start is not None and start > 1:
                self.issue(f"{path}.aster.load_factor_start", "must not exceed 1")
            residual = self.field_number(
                aster, "relative_residual_tolerance", f"{path}.aster", positive=True)
            if residual is not None and residual > 1e-3:
                self.issue(f"{path}.aster.relative_residual_tolerance",
                           "must not exceed 0.001")
            self.field_number(
                aster, "whole_wall_tension_tolerance_pa", f"{path}.aster",
                nonnegative=True)
            for key in ("maximum_iterations", "line_search_iterations",
                        "subdivision_levels", "adaptive_rounds", "maximum_candidate_facets",
                    "maximum_condensation_memory_mb",
                    "jointing_activation_batch_size",
                    "jointing_maximum_active_joints",
                    "jointing_maximum_candidate_joints",
                    "jointing_maximum_rounds",
                    "jointing_med_archive_interval"):
                if key in (aster or {}):
                    self.debug_integer(aster[key], f"{path}.aster.{key}", 1)
            if aster is not None:
                active = aster.get("jointing_maximum_active_joints", 100000)
                candidates = aster.get(
                    "jointing_maximum_candidate_joints", 100000
                )
                batch = aster.get("jointing_activation_batch_size", 1)
                if active > candidates:
                    self.issue(
                        f"{path}.aster.jointing_maximum_active_joints",
                        "must not exceed jointing_maximum_candidate_joints",
                    )
                if batch > active:
                    self.issue(
                        f"{path}.aster.jointing_activation_batch_size",
                        "must not exceed jointing_maximum_active_joints",
                    )

    def debug_integer(self, value: object, path: str, minimum: int) -> None:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not float(value).is_integer()):
            self.issue(path, "must be an integer")
        elif value < minimum:
            self.issue(path, f"must be at least {minimum}")

    def validate_cracking(self, value: object, wall_width: object) -> None:
        """Array of UI crack-seed definitions: empty (no crack; baselines only) or one crack."""
        if not isinstance(value, list):
            self.issue("cracking", "must be an array of crack objects")
            return
        if len(value) > 1:
            self.issue("cracking", "must contain at most one crack; multiple cracks are not supported yet")
        for index, crack in enumerate(value):
            self.validate_crack_seed(crack, f"cracking[{index}]", wall_width)

    def validate_crack_seed(self, value: object, path: str, wall_width: object) -> None:
        """One crack seed: face, radial depth, Z opening, along-wall extent, buffer."""
        cracking = self.object(value, path, CRACKING_KEYS)
        if cracking is None:
            return
        if "face" in cracking and cracking["face"] not in CRACK_SEED_FACES:
            self.issue(f"{path}.face", "must be 'upstream' or 'downstream'")
        depth = self.field_number(cracking, "depth_m", path, positive=True)
        if (depth is not None and isinstance(wall_width, (int, float)) and not isinstance(wall_width, bool)
                and math.isfinite(wall_width) and depth >= wall_width):
            self.issue(f"{path}.depth_m", f"must be less than the {wall_width:g} m wall radial width")
        opening = self.field_number(cracking, "opening_m", path, positive=True)
        if opening is not None and not CRACK_OPENING_RANGE_M[0] <= opening <= CRACK_OPENING_RANGE_M[1]:
            self.issue(f"{path}.opening_m", "must be between 0.001 and 0.01 m")
        buffer = self.field_number(cracking, "buffer_m", path, nonnegative=True)
        if buffer is not None and buffer > CRACK_BUFFER_MAX_M:
            self.issue(f"{path}.buffer_m", "must not exceed 2 m")
        full_width = cracking.get("full_width")
        if "full_width" in cracking and not isinstance(full_width, bool):
            self.issue(f"{path}.full_width", "must be a boolean")
        if "length_m" in cracking and cracking["length_m"] is not None:
            length = self.number(cracking["length_m"], f"{path}.length_m", positive=True)
            if length is not None and full_width is True:
                self.warn(f"{path}.length_m", "is ignored while full_width is true")
        elif full_width is False:
            self.issue(f"{path}.length_m", "is required when full_width is false")


def residual_target_tensile_stress_pa(config: Mapping[str, object]) -> float:
    """Resolve the final whole-wall residual tensile-stress completion target."""
    if "residual_target_tensile_stress_pa" in config:
        value = config["residual_target_tensile_stress_pa"]
    else:
        debug = config.get("fracture_debug") or {}
        if not isinstance(debug, Mapping):
            raise ValueError("fracture_debug must be an object or null")
        aster = debug.get("aster") or {}
        if not isinstance(aster, Mapping):
            raise ValueError("fracture_debug.aster must be an object or null")
        value = aster.get("whole_wall_tension_tolerance_pa", 1.0)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError("residual_target_tensile_stress_pa must be finite and nonnegative")
    return float(value)


def concrete_hexahedral_order(geometry: Mapping[str, object]) -> int:
    value = geometry.get("concrete_hexahedral_order", 8)
    if type(value) is not int or value not in (8, 20):
        raise ValueError(
            "geometry.concrete_hexahedral_order must be 8 or 20"
        )
    return value


def cracked_baseline_target_tensile_stress_pa(config: Mapping[str, object]) -> float:
    """Resolve the intermediate cracked gravity/preload baseline target."""
    value = config.get("cracked_baseline_target_tensile_stress_pa", 500000.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "cracked_baseline_target_tensile_stress_pa must be finite and nonnegative"
        )
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(
            "cracked_baseline_target_tensile_stress_pa must be finite and nonnegative"
        )
    return result


def cohesive_selected_target_range_pa(
    config: Mapping[str, object],
) -> tuple[float, float] | None:
    """Return inclusive wall-cell stress bounds for fixed cohesive-bank eligibility."""
    lower_key = "cohesive_selected_target_lower_pa"
    upper_key = "cohesive_selected_target_upper_pa"
    present = (lower_key in config, upper_key in config)
    if not any(present):
        return None
    if not all(present):
        raise ValueError(
            "cohesive_selected_target_lower_pa and "
            "cohesive_selected_target_upper_pa must be supplied together"
        )
    values = (config[lower_key], config[upper_key])
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
        for value in values
    ):
        raise ValueError(
            "cohesive selected stress bounds must be finite nonnegative numbers"
        )
    lower, upper = (float(value) for value in values)
    if lower > upper:
        raise ValueError(
            "cohesive_selected_target_lower_pa must not exceed "
            "cohesive_selected_target_upper_pa"
        )
    return lower, upper


def wall_end_tetrahedral_band_m(wall: Mapping[str, object]) -> float:
    value = wall.get("end_tetrahedral_band_m", 10.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "geometry.wall.end_tetrahedral_band_m must be a finite nonnegative number"
        )
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(
            "geometry.wall.end_tetrahedral_band_m must be a finite nonnegative number"
        )
    return result


def wall_thickness_steps(wall: Mapping[str, object]) -> list[tuple[float, float]]:
    """Return (top_z_m, radial_width_m) bands from the crest downwards.

    The first band is the crest section (top z = 0, radial_width_m); later
    bands come from the optional geometry.wall.thickness_steps.
    """
    bands = [(0.0, float(wall["upstream_radius_m"]) - float(wall["downstream_radius_m"]))]
    for step in wall.get("thickness_steps") or ():
        bands.append((float(step["top_z_m"]), float(step["radial_width_m"])))
    return bands


def wall_width_at(wall: Mapping[str, object], z: float) -> float:
    """Radial wall width (m) at elevation z; a step applies strictly below its top_z_m."""
    width = wall_thickness_steps(wall)[0][1]
    for top_z, step_width in wall_thickness_steps(wall)[1:]:
        if z < top_z:
            width = step_width
    return width


def wall_downstream_radius_at(wall: Mapping[str, object], z: float) -> float:
    """Downstream face radius (m) at elevation z; the upstream face is fixed."""
    return float(wall["upstream_radius_m"]) - wall_width_at(wall, z)


def tapered_wall_downstream_radius_at(wall: Mapping[str, object], z: float, seat_z: float) -> float:
    """Downstream radius (m) at elevation z above a seat at seat_z.

    With optional geometry.wall.step_end_taper_ratio, each step widens the band
    above it by at most ratio * (step top_z_m - seat_z): where a step ends against
    the abutment, its extra width grows with the seat depth below the step
    instead of starting at full width on a one-course shelf. Without it, this
    equals wall_downstream_radius_at.
    """
    ratio = wall.get("step_end_taper_ratio")
    if ratio is None:
        return wall_downstream_radius_at(wall, z)
    bands = wall_thickness_steps(wall)
    width = bands[0][1]
    for top_z, step_width in bands[1:]:
        if z < top_z:
            width = max(width, min(step_width, width + float(ratio) * max(0.0, top_z - seat_z)))
    return float(wall["upstream_radius_m"]) - width


def mortar_fill(config: Mapping[str, object]) -> dict[str, object] | None:
    """The configured mortar fill on the wall's thickness steps, or None.

    None when material.mortar is absent or the wall has no step that leaves a ledge. Each
    step gives the ledge it sits on (top_z_m, between ledge_edge_radius_m and
    wall_face_radius_m) and the height it rises against the wall face above (rise_m, before
    the mesh snaps it to a wall course); limit_z_m is where that wall face ends.
    """
    mortar = config["material"].get("mortar")  # type: ignore[union-attr]
    if mortar is None:
        return None
    wall = config["geometry"]["wall"]  # type: ignore[index]
    bands = wall_thickness_steps(wall)
    if len(bands) < 2:
        return None
    slope = float(mortar.get("slope_run_per_rise", DEFAULT_MORTAR_SLOPE_RUN_PER_RISE))
    upstream = float(wall["upstream_radius_m"])
    steps = [
        {"top_z_m": top_z, "run_m": width - above_width, "rise_m": (width - above_width) / slope,
         "wall_face_radius_m": upstream - above_width, "ledge_edge_radius_m": upstream - width,
         "limit_z_m": limit_z}
        for (limit_z, above_width), (top_z, width) in zip(bands, bands[1:]) if width - above_width > 1e-9
    ]
    if not steps:
        return None
    return {
        "density": float(mortar["density"]), "youngs_modulus": float(mortar["youngs_modulus"]),
        "poisson_ratio": float(mortar["poisson_ratio"]), "slope_run_per_rise": slope,
        "bond_spring_n_per_m3": {axis: float(mortar["bond_spring_n_per_m3"][axis]) for axis in ("x", "y", "z")},
        "steps": steps,
    }


def foundation_support(config: dict) -> dict:
    """Explicit wall/foundation connection, independent of internal wall joints."""
    return config["geometry"]["foundation"]["support"]


def wall_joint_support(wall: Mapping[str, object]) -> dict[str, object] | None:
    """Spring joints between thickness bands, or None for one bonded (monolithic) wall.

    Returns {"levels_m": step elevations (top to bottom), "spring_n_per_m3": {x, y, z}}.
    """
    support = wall.get("joint_support")
    levels = [top_z for top_z, _ in wall_thickness_steps(wall)[1:]]
    if not isinstance(support, Mapping) or support.get("model") != "spring" or not levels:
        return None
    springs = support["spring_n_per_m3"]
    return {
        "levels_m": levels,
        "spring_n_per_m3": {axis: float(springs[axis]) for axis in ("x", "y", "z")},  # type: ignore[index]
    }


def wall_element_joint_support(
    wall: Mapping[str, object],
) -> dict[str, object] | None:
    """Return the spring density for joints between individual wall elements."""
    support = wall.get("element_joints")
    if not isinstance(support, Mapping) or support.get("model") != "spring":
        return None
    springs = support["spring_n_per_m3"]
    return {
        "spring_n_per_m3": {
            axis: float(springs[axis]) for axis in ("x", "y", "z")
        },
        "radial_section_chainage_min_m": float(
            support.get("radial_section_chainage_min_m", 80.0)
        ),
        "radial_section_chainage_max_m": float(
            support.get("radial_section_chainage_max_m", 120.0)
        ),
        "horizontal_courses_above_seat": int(
            support.get("horizontal_courses_above_seat", 2)
        ),
    }


def wall_block_index(wall: Mapping[str, object], z: float) -> int:
    """Thickness band (0 = crest block) containing elevation z; steps start strictly below top_z_m."""
    return sum(1 for top_z, _ in wall_thickness_steps(wall)[1:] if z < top_z)


def validate_config(payload: object) -> dict[str, object]:
    """Validate an in-memory JSON object and return it without changing its values."""
    validator = _ConfigValidator()
    issues = validator.validate(payload)
    if issues:
        raise ConfigurationValidationError(issues)
    if not isinstance(payload, dict):
        raise TypeError("validated configuration must be a JSON object")
    from Elmer.reservoir_loading import ReservoirLoadingError, reservoir_loading
    try:
        reservoir_loading(payload)
    except ReservoirLoadingError as error:
        raise ConfigurationValidationError([ValidationIssue(error.path, str(error))]) from error
    return payload


def collect_warnings(payload: object, *, three_body: bool = False) -> list[ValidationIssue]:
    """Return non-fatal warnings for nominal or currently inactive configuration
    properties (e.g. wall height_m, bedrock material, an ignored crack length_m)
    without reinterpreting or rejecting the submitted values. Intended to be called
    only once the configuration has already passed validate_config.
    """
    validator = _ConfigValidator()
    validator.validate(payload)
    return [
        warning for warning in validator.warnings
        if not (three_body and warning.path == "material.bedrock")
    ]


def rock_outer_support(config: Mapping[str, object]) -> dict[str, object]:
    """Outer rock-box support; absent configuration keeps the historical fixed bottom."""
    support = config["material"]["bedrock"].get("support")  # type: ignore[index, union-attr]
    if support is None:
        return {"model": "fixed_bottom", "spring_n_per_m3": None}
    springs = support["spring_n_per_m3"]
    return {
        "model": support["model"],
        "spring_n_per_m3": {axis: float(springs[axis]) for axis in ("x", "y", "z")},
    }


def load_config(source: Path | dict[str, object] = CONFIG_PATH) -> dict[str, object]:
    """Load a configuration file or validate an already parsed JSON object."""
    if isinstance(source, Mapping):
        payload = source
    else:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    return validate_config(payload)


def bedrock_analysis_mode(config: Mapping[str, object]) -> str:
    """Missing mode retains historical full-volume behavior for CLI/jobs."""
    analysis = config.get("bedrock_analysis")
    return str(analysis["mode"]) if isinstance(analysis, Mapping) else "full_volume"
