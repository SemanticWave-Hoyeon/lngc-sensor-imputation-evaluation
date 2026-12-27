"""Data schema (v5 - pilot_foc_tday removed).

Only NUMERIC_55 is fed to the encoder. Vessel / mode / boolean context columns
are kept as labels for context supervision and evaluation stratification, and
are NEVER added as model input (there is no vessel embedding).

`pilot_foc_tday` was found to be a measurement artifact (the main diesel
flowmeter cannot measure pilot fuel) and is removed from input / scaler /
window cache / reconstruction targets / shortcut score / target list /
target-family proxies / tier masks / plotting.
"""
from __future__ import annotations

from typing import Dict, List, Set


SCHEMA_VERSION: str = "v5"

# ---------------------------------------------------------------------------
# §1 — variable vocabulary (v5: pilot removed → 55 numerics)
# ---------------------------------------------------------------------------

TS = "ts"

# Columns that must be removed everywhere (input, scaler, recon, target,
# proxy, plot). v5 invariant: any code path that touches sensor names must
# filter through DROP_ALWAYS, and `test_v5_no_pilot_anywhere` enforces it.
DROP_ALWAYS: List[str] = ["pilot_foc_tday"]

NUMERIC_55: List[str] = [
    # propulsion (5)
    "stw", "draft_avg", "trim", "me1_rpm", "load_sum",
    # power_gen (9)
    "dg1_power", "dg2_power", "dg3_power", "dg4_power",
    "power_large", "power_small",
    "n_large_running", "n_small_running", "capacity_online",
    # environment (7)
    "w_head", "w_beam", "wave_head", "wave_beam",
    "curr_head", "curr_beam", "lcv",
    # fuel (6 — pilot_foc_tday removed in v5)
    "diesel_foc_tday", "gas_foc_tday",
    "ge12_foc_kgh", "ge34_foc_kgh",
    "ge12_fgc_kgh", "ge34_fgc_kgh",
    # cargo_tank (17)
    "tank1_pressure", "tank2_pressure", "tank3_pressure", "tank4_pressure",
    "tank1_level", "tank2_level", "tank3_level", "tank4_level",
    "tank1_volume", "tank2_volume", "tank3_volume", "tank4_volume",
    "tank1_insulation_temp", "tank2_insulation_temp",
    "tank3_insulation_temp", "tank4_insulation_temp",
    "liquid_temp",
    # gcu (1)
    "gcu_flow",
    # boiler (5)
    "boiler1_burner_load", "boiler2_burner_load",
    "boiler1_steam_pressure", "boiler2_steam_pressure",
    "boiler_foc_kgh",
    # fgs_compressor (5)
    "fgs_compr_current", "fgs_discharge_pressure", "fgs_suction_pressure",
    "fgs_suction_temp", "fgs_discharge_temp",
]
assert len(NUMERIC_55) == 55, f"NUMERIC_55 has {len(NUMERIC_55)} entries"
assert "pilot_foc_tday" not in NUMERIC_55
N_SENSORS_TOTAL: int = 55

# Backwards alias: the old name still appears in some downstream files (loader,
# dataset, models). They will be migrated, but until then this alias keeps the
# import surface stable. The aliased value IS the v5 list — there is no v4
# fallback path.
NUMERIC_56 = NUMERIC_55  # noqa: deprecated alias — use NUMERIC_55

SENSOR_NAME_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(NUMERIC_55)}
SENSOR_ID_TO_NAME: Dict[int, str] = {i: name for name, i in SENSOR_NAME_TO_ID.items()}


# ---------------------------------------------------------------------------
# Channel metadata for metadata-aware sensor tokenization.
# ---------------------------------------------------------------------------
#
# This is descriptive metadata, not hard subsystem routing. The model still
# learns sensor interactions with attention, but each sensor token can receive
# weak semantic hints about the channel type.

SENSOR_METADATA: Dict[str, Dict[str, str]] = {
    "stw": {"system": "propulsion", "measurement_type": "speed", "unit": "kn", "timescale": "fast", "role": "navigation_state"},
    "draft_avg": {"system": "propulsion", "measurement_type": "draft", "unit": "m", "timescale": "slow", "role": "vessel_loading"},
    "trim": {"system": "propulsion", "measurement_type": "trim", "unit": "m", "timescale": "slow", "role": "vessel_loading"},
    "me1_rpm": {"system": "propulsion", "measurement_type": "rpm", "unit": "rpm", "timescale": "fast", "role": "propulsion_state"},
    "load_sum": {"system": "propulsion", "measurement_type": "load", "unit": "pct", "timescale": "fast", "role": "propulsion_state"},
    "dg1_power": {"system": "power_gen", "measurement_type": "power", "unit": "kw", "timescale": "fast", "role": "power_load"},
    "dg2_power": {"system": "power_gen", "measurement_type": "power", "unit": "kw", "timescale": "fast", "role": "power_load"},
    "dg3_power": {"system": "power_gen", "measurement_type": "power", "unit": "kw", "timescale": "fast", "role": "power_load"},
    "dg4_power": {"system": "power_gen", "measurement_type": "power", "unit": "kw", "timescale": "fast", "role": "power_load"},
    "power_large": {"system": "power_gen", "measurement_type": "power", "unit": "kw", "timescale": "fast", "role": "power_load"},
    "power_small": {"system": "power_gen", "measurement_type": "power", "unit": "kw", "timescale": "fast", "role": "power_load"},
    "n_large_running": {"system": "power_gen", "measurement_type": "count", "unit": "count", "timescale": "medium", "role": "machinery_state"},
    "n_small_running": {"system": "power_gen", "measurement_type": "count", "unit": "count", "timescale": "medium", "role": "machinery_state"},
    "capacity_online": {"system": "power_gen", "measurement_type": "capacity", "unit": "kw", "timescale": "medium", "role": "power_load"},
    "w_head": {"system": "environment", "measurement_type": "wind", "unit": "mps", "timescale": "medium", "role": "environment"},
    "w_beam": {"system": "environment", "measurement_type": "wind", "unit": "mps", "timescale": "medium", "role": "environment"},
    "wave_head": {"system": "environment", "measurement_type": "wave", "unit": "m", "timescale": "medium", "role": "environment"},
    "wave_beam": {"system": "environment", "measurement_type": "wave", "unit": "m", "timescale": "medium", "role": "environment"},
    "curr_head": {"system": "environment", "measurement_type": "current", "unit": "kn", "timescale": "medium", "role": "environment"},
    "curr_beam": {"system": "environment", "measurement_type": "current", "unit": "kn", "timescale": "medium", "role": "environment"},
    "lcv": {"system": "environment", "measurement_type": "composition", "unit": "mj_kg", "timescale": "slow", "role": "fuel_quality"},
    "diesel_foc_tday": {"system": "fuel", "measurement_type": "fuel_flow", "unit": "tday", "timescale": "fast", "role": "fuel_consumption"},
    "gas_foc_tday": {"system": "fuel", "measurement_type": "fuel_flow", "unit": "tday", "timescale": "fast", "role": "fuel_consumption"},
    "ge12_foc_kgh": {"system": "fuel", "measurement_type": "fuel_flow", "unit": "kgh", "timescale": "fast", "role": "fuel_consumption"},
    "ge34_foc_kgh": {"system": "fuel", "measurement_type": "fuel_flow", "unit": "kgh", "timescale": "fast", "role": "fuel_consumption"},
    "ge12_fgc_kgh": {"system": "fuel", "measurement_type": "gas_flow", "unit": "kgh", "timescale": "fast", "role": "fuel_consumption"},
    "ge34_fgc_kgh": {"system": "fuel", "measurement_type": "gas_flow", "unit": "kgh", "timescale": "fast", "role": "fuel_consumption"},
    "tank1_pressure": {"system": "cargo_tank", "measurement_type": "pressure", "unit": "bar", "timescale": "slow", "role": "cargo_state"},
    "tank2_pressure": {"system": "cargo_tank", "measurement_type": "pressure", "unit": "bar", "timescale": "slow", "role": "cargo_state"},
    "tank3_pressure": {"system": "cargo_tank", "measurement_type": "pressure", "unit": "bar", "timescale": "slow", "role": "cargo_state"},
    "tank4_pressure": {"system": "cargo_tank", "measurement_type": "pressure", "unit": "bar", "timescale": "slow", "role": "cargo_state"},
    "tank1_level": {"system": "cargo_tank", "measurement_type": "level", "unit": "pct", "timescale": "slow", "role": "cargo_state"},
    "tank2_level": {"system": "cargo_tank", "measurement_type": "level", "unit": "pct", "timescale": "slow", "role": "cargo_state"},
    "tank3_level": {"system": "cargo_tank", "measurement_type": "level", "unit": "pct", "timescale": "slow", "role": "cargo_state"},
    "tank4_level": {"system": "cargo_tank", "measurement_type": "level", "unit": "pct", "timescale": "slow", "role": "cargo_state"},
    "tank1_volume": {"system": "cargo_tank", "measurement_type": "volume", "unit": "m3", "timescale": "slow", "role": "cargo_state"},
    "tank2_volume": {"system": "cargo_tank", "measurement_type": "volume", "unit": "m3", "timescale": "slow", "role": "cargo_state"},
    "tank3_volume": {"system": "cargo_tank", "measurement_type": "volume", "unit": "m3", "timescale": "slow", "role": "cargo_state"},
    "tank4_volume": {"system": "cargo_tank", "measurement_type": "volume", "unit": "m3", "timescale": "slow", "role": "cargo_state"},
    "tank1_insulation_temp": {"system": "cargo_tank", "measurement_type": "temperature", "unit": "c", "timescale": "slow", "role": "cargo_state"},
    "tank2_insulation_temp": {"system": "cargo_tank", "measurement_type": "temperature", "unit": "c", "timescale": "slow", "role": "cargo_state"},
    "tank3_insulation_temp": {"system": "cargo_tank", "measurement_type": "temperature", "unit": "c", "timescale": "slow", "role": "cargo_state"},
    "tank4_insulation_temp": {"system": "cargo_tank", "measurement_type": "temperature", "unit": "c", "timescale": "slow", "role": "cargo_state"},
    "liquid_temp": {"system": "cargo_tank", "measurement_type": "temperature", "unit": "c", "timescale": "slow", "role": "cargo_state"},
    "gcu_flow": {"system": "gcu", "measurement_type": "gas_flow", "unit": "kgh", "timescale": "medium", "role": "safety_relief"},
    "boiler1_burner_load": {"system": "boiler", "measurement_type": "load", "unit": "pct", "timescale": "medium", "role": "auxiliary_boiler"},
    "boiler2_burner_load": {"system": "boiler", "measurement_type": "load", "unit": "pct", "timescale": "medium", "role": "auxiliary_boiler"},
    "boiler1_steam_pressure": {"system": "boiler", "measurement_type": "pressure", "unit": "bar", "timescale": "slow", "role": "auxiliary_boiler"},
    "boiler2_steam_pressure": {"system": "boiler", "measurement_type": "pressure", "unit": "bar", "timescale": "slow", "role": "auxiliary_boiler"},
    "boiler_foc_kgh": {"system": "boiler", "measurement_type": "fuel_flow", "unit": "kgh", "timescale": "medium", "role": "auxiliary_boiler"},
    "fgs_compr_current": {"system": "fgs_compressor", "measurement_type": "electrical_current", "unit": "amp", "timescale": "fast", "role": "gas_supply"},
    "fgs_discharge_pressure": {"system": "fgs_compressor", "measurement_type": "pressure", "unit": "bar", "timescale": "fast", "role": "gas_supply"},
    "fgs_suction_pressure": {"system": "fgs_compressor", "measurement_type": "pressure", "unit": "bar", "timescale": "fast", "role": "gas_supply"},
    "fgs_suction_temp": {"system": "fgs_compressor", "measurement_type": "temperature", "unit": "c", "timescale": "fast", "role": "gas_supply"},
    "fgs_discharge_temp": {"system": "fgs_compressor", "measurement_type": "temperature", "unit": "c", "timescale": "fast", "role": "gas_supply"},
}

assert set(SENSOR_METADATA) == set(NUMERIC_55)
SENSOR_METADATA_FIELDS: List[str] = ["system", "measurement_type", "unit", "timescale", "role"]
SENSOR_METADATA_VOCABS: Dict[str, List[str]] = {
    field: sorted({SENSOR_METADATA[name][field] for name in NUMERIC_55})
    for field in SENSOR_METADATA_FIELDS
}
SENSOR_METADATA_TO_ID: Dict[str, Dict[str, int]] = {
    field: {value: i for i, value in enumerate(values)}
    for field, values in SENSOR_METADATA_VOCABS.items()
}
SENSOR_METADATA_IDS: Dict[str, List[int]] = {
    field: [
        SENSOR_METADATA_TO_ID[field][SENSOR_METADATA[name][field]]
        for name in NUMERIC_55
    ]
    for field in SENSOR_METADATA_FIELDS
}
SENSOR_METADATA_CARDINALITIES: Dict[str, int] = {
    field: len(values) for field, values in SENSOR_METADATA_VOCABS.items()
}


# Label / evaluation columns (NOT fed to the encoder)
BOOLEAN_5: List[str] = [
    "gcu_active",
    "ge1_gas_mode", "ge2_gas_mode", "ge3_gas_mode", "ge4_gas_mode",
]

CATEGORICAL_MODE: List[str] = [
    "vessel_state", "me_mode", "ge12_mode", "ge34_mode",
]

# Raw clip policy: keep negatives only for these (rotation, directional, cryo).
NEGATIVE_KEEP: List[str] = [
    "me1_rpm", "trim", "w_head", "wave_head", "curr_head",
    "liquid_temp",
    "tank1_insulation_temp", "tank2_insulation_temp",
    "tank3_insulation_temp", "tank4_insulation_temp",
    "fgs_suction_temp", "fgs_discharge_temp",
]


# ---------------------------------------------------------------------------
# Vessels (five sister LNG carriers of fleet Beta, built at two yards).
# Placeholder names: replace them by the names of your own vessels; the list
# order fixes the integer vessel ids stored in the fold files.
# ---------------------------------------------------------------------------

VESSELS: List[str] = [
    "Beta-1",  # yard A
    "Beta-2",  # yard B
    "Beta-5",  # yard B
    "Beta-4",  # yard A
    "Beta-3",  # yard A
]
VESSEL_TO_ID: Dict[str, int] = {v: i for i, v in enumerate(VESSELS)}
ID_TO_VESSEL: Dict[int, str] = {i: v for v, i in VESSEL_TO_ID.items()}

VESSEL_YARD: Dict[str, str] = {
    "Beta-1": "A", "Beta-2": "B", "Beta-5": "B",
    "Beta-4": "A", "Beta-3": "A",
}
YARDS: List[str] = ["A", "B"]
YARD_TO_ID: Dict[str, int] = {y: i for i, y in enumerate(YARDS)}


# ---------------------------------------------------------------------------
# Plan v5 §4 — Target families (4-bucket structure for fine-grained tier mask)
# ---------------------------------------------------------------------------
#
# Each family has buckets that are unioned in increasing strictness:
#   direct           — the target sensor itself
#   same_fuel_proxy  — direct measurement of the same physical fuel (e.g. GE FGC for gas_foc)
#   boiler_proxy     — boiler-specific surrogates (only for boiler target)
#   fuel_cross_proxy — flows of *other* fuels (cross-system but adjacent)
#   power_load_proxy — propulsion / generator electrical load
#   cargo_gcu_proxy  — cargo tank state + GCU (boiler-relevant)
#   mode_proxy       — discrete operating-mode columns (Tier 3-strict only)
#
# pilot_foc_tday must NOT appear anywhere — enforced by test_v5_no_pilot_anywhere.

TARGET_FAMILY: Dict[str, Dict[str, List[str]]] = {
    "gas_foc_tday": {
        "direct": ["gas_foc_tday"],
        "same_fuel_proxy": [
            "ge12_fgc_kgh", "ge34_fgc_kgh",
        ],
        "fuel_cross_proxy": [
            "diesel_foc_tday",
            "ge12_foc_kgh", "ge34_foc_kgh",
            "boiler_foc_kgh",
        ],
        "power_load_proxy": [
            "load_sum", "me1_rpm",
            "dg1_power", "dg2_power", "dg3_power", "dg4_power",
            "power_large", "power_small", "capacity_online",
        ],
        "mode_proxy": [
            "vessel_state", "me_mode", "ge12_mode", "ge34_mode",
            "ge1_gas_mode", "ge2_gas_mode", "ge3_gas_mode", "ge4_gas_mode",
        ],
    },
    "diesel_foc_tday": {
        "direct": ["diesel_foc_tday"],
        "same_fuel_proxy": [
            "ge12_foc_kgh", "ge34_foc_kgh",
        ],
        "fuel_cross_proxy": [
            "gas_foc_tday",
            "ge12_fgc_kgh", "ge34_fgc_kgh",
            "boiler_foc_kgh",
        ],
        "power_load_proxy": [
            "load_sum", "me1_rpm", "stw",
            "dg1_power", "dg2_power", "dg3_power", "dg4_power",
            "power_large", "power_small", "capacity_online",
        ],
        "mode_proxy": [
            "vessel_state", "me_mode", "ge12_mode", "ge34_mode",
        ],
    },
    "boiler_foc_kgh": {
        "direct": ["boiler_foc_kgh"],
        "boiler_proxy": [
            "boiler1_burner_load", "boiler2_burner_load",
            "boiler1_steam_pressure", "boiler2_steam_pressure",
        ],
        "fuel_cross_proxy": [
            "diesel_foc_tday", "gas_foc_tday",
            "ge12_foc_kgh", "ge34_foc_kgh",
            "ge12_fgc_kgh", "ge34_fgc_kgh",
        ],
        "cargo_gcu_proxy": [
            "tank1_pressure", "tank2_pressure",
            "tank3_pressure", "tank4_pressure",
            "gcu_flow",
        ],
        "mode_proxy": [
            "vessel_state", "me_mode", "ge12_mode", "ge34_mode",
        ],
    },
}
TARGETS: List[str] = list(TARGET_FAMILY.keys())


# Buckets that are sensor columns vs label columns. Tier mask only removes
# *sensor* names from the encoder input — mode_proxy entries are categorical
# labels (vessel_state, me_mode, ge*_mode, ge*_gas_mode, gcu_active) and are
# never in NUMERIC_55, so they only matter for the diagnostic probes (Plan v5
# §8). Helpers below filter accordingly.
SENSOR_BUCKETS: tuple = (
    "direct", "same_fuel_proxy", "boiler_proxy",
    "fuel_cross_proxy", "power_load_proxy", "cargo_gcu_proxy",
)
LABEL_BUCKETS: tuple = ("mode_proxy",)


def removed_for(target: str, level: str) -> Set[str]:
    """Return the set of *sensor* names to remove for the given tier level.

    Plan v5 §5 tier definitions:
      "direct" — Tier 2: target only (mask-at-extract on Tier 1 model)
      "family" — Tier 3: direct ∪ same_fuel_proxy ∪ (boiler_proxy if present)
      "strict" — Tier 3-strict: family ∪ fuel_cross_proxy ∪ power_load_proxy ∪ cargo_gcu_proxy

    `mode_proxy` is a label bucket — its entries are never in NUMERIC_55, so
    they are not removed from the encoder input. They are only consulted by
    diagnostic probes (z_core / z_context vs me_mode etc.).
    """
    if target not in TARGET_FAMILY:
        raise ValueError(f"unknown target: {target}")
    f = TARGET_FAMILY[target]
    numeric = set(NUMERIC_55)
    direct = set(f.get("direct", [])) & numeric
    same_fuel = set(f.get("same_fuel_proxy", [])) & numeric
    boiler = set(f.get("boiler_proxy", [])) & numeric
    cross = set(f.get("fuel_cross_proxy", [])) & numeric
    power = set(f.get("power_load_proxy", [])) & numeric
    cargo = set(f.get("cargo_gcu_proxy", [])) & numeric

    if level == "direct":
        rm = direct
    elif level == "family":
        rm = direct | same_fuel | boiler
    elif level == "strict":
        rm = direct | same_fuel | boiler | cross | power | cargo
    else:
        raise ValueError(f"unknown level: {level}")

    # Hard guarantee: pilot must never be in a removal set (it's not in
    # NUMERIC_55 anyway, but defense-in-depth).
    rm -= set(DROP_ALWAYS)
    return rm


def active_sensors_for(target: str, level: str) -> List[str]:
    """Returns NUMERIC_55 minus removed sensors, preserving canonical order."""
    rm = removed_for(target, level)
    return [c for c in NUMERIC_55 if c not in rm]


# ---------------------------------------------------------------------------
# ExperimentPlan v4.0 §3.1 — fixed encoder variants (task-agnostic).
# ---------------------------------------------------------------------------
#
# Plan variants exclude a FIXED set of sensors regardless of downstream target
# (one encoder serves all T1..T5 tasks). This is distinct from per-target
# `removed_for(target, level)` used by the existing tier system.
#
# Variants:
#   plan-efull   — 55 sensors (no exclusion). Upper bound.
#   plan-tb      — E-target-blind: exclude gas_foc_tday + diesel_foc_tday (53).
#   plan-t3b     — E-T3-blind (strict cross-system): also exclude ME direct
#                  load + GE FOC/FGC proxies (46).
#   plan-cdrop   — Same input set as plan-tb (53), but channel_dropout_p is
#                  applied during pretraining (handled by the masker config).

PLAN_VARIANT_REMOVE: Dict[str, List[str]] = {
    "plan-efull": [],
    "plan-tb": ["gas_foc_tday", "diesel_foc_tday"],
    "plan-t3b": [
        "gas_foc_tday", "diesel_foc_tday",
        "me1_rpm", "load_sum", "stw",
        "ge12_foc_kgh", "ge34_foc_kgh",
        "ge12_fgc_kgh", "ge34_fgc_kgh",
    ],
    "plan-cdrop": ["gas_foc_tday", "diesel_foc_tday"],
    # Yard-sensor ablation.
    # plan-tb plus removal of yard-specific measurement-point channels
    # (liquid_temp + 5 fgs_* compressor channels) -> 53 - 6 = 47 sensors.
    # Purpose: test whether yard signal in the embedding originates from
    # these measurement-point differences. If yard_acc drops materially
    # under this variant while T1/H2/H3 hold, the yard signal is isolated
    # and the cross-system claim is reinforced.
    "plan-tb-noyd": [
        "gas_foc_tday", "diesel_foc_tday",
        "liquid_temp",
        "fgs_compr_current", "fgs_discharge_pressure",
        "fgs_suction_pressure", "fgs_suction_temp", "fgs_discharge_temp",
    ],
    # T5 cross-system fairness ablation: pretraining-time pressure-blind.
    # plan-tb minus tank1..4_pressure (49 ch). Tests whether the encoder
    # can recover tank-pressure information even when it never saw direct
    # pressure measurements during pretraining.
    "plan-tb-pblind": [
        "gas_foc_tday", "diesel_foc_tday",
        "tank1_pressure", "tank2_pressure",
        "tank3_pressure", "tank4_pressure",
    ],
}


def active_sensors_for_plan(variant: str) -> List[str]:
    """Returns NUMERIC_55 minus plan-variant exclusion, preserving order."""
    if variant not in PLAN_VARIANT_REMOVE:
        raise ValueError(f"unknown plan variant: {variant}")
    rm = set(PLAN_VARIANT_REMOVE[variant])
    unknown = rm - set(NUMERIC_55)
    if unknown:
        raise ValueError(f"plan variant {variant} references non-NUMERIC_55 sensors: {unknown}")
    return [c for c in NUMERIC_55 if c not in rm]


def active_sensor_ids_for(target: str, level: str) -> List[int]:
    return [SENSOR_NAME_TO_ID[c] for c in active_sensors_for(target, level)]


# ---------------------------------------------------------------------------
# Plan v5 §9 — Boiler active-state side-channel
# ---------------------------------------------------------------------------
#
# boiler_foc_kgh has vessel-specific regime semantics. A single R² over all
# rows is not a primary success metric. The audit keeps boiler as a
# protocol-specific target and splits evaluation into active_foc / active_any
# diagnostic slices.

BOILER_ACTIVE_EPS_KGH: float = 1.0   # boiler_foc_kgh threshold for "active"
BOILER_ACTIVE_BURNER_EPS_PCT: float = 1.0   # burner_load threshold

BOILER_ACTIVE_INPUTS: List[str] = [
    "boiler_foc_kgh",
    "boiler1_burner_load",
    "boiler2_burner_load",
]
