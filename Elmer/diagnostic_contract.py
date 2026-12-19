"""Strict profile identifiers for the optional native diagnostic continuation."""
from __future__ import annotations

DIAGNOSTIC_KEYS = {
    "enabled",
    "dry_run",
    "runtime_profile",
    "continuation_profile",
    "target_profile",
}

RUNTIME_PROFILE = "code_aster_16_9_jacobian_observer"
CONTINUATION_PROFILE = "full_dam_23750_to_25000_us"
STANDARD_CONTINUATION_PROFILE = "full_dam_standard_friction_23750_to_25000_us"
CONTINUATION_PROFILES = (
    CONTINUATION_PROFILE,
    STANDARD_CONTINUATION_PROFILE,
)
TARGET_PROFILE = "n35981_interface_21_20"

DIAGNOSTIC_PROFILE_VALUES = {
    "runtime_profile": RUNTIME_PROFILE,
    "target_profile": TARGET_PROFILE,
}

