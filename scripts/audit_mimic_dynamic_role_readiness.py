#!/usr/bin/env python3
"""Audit temporal-split readiness for the MIMIC dynamic-role prototype."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.configuration import load_json_with_extends


MEASUREMENT_CONCEPTS = [
    "glucose",
    "creatinine",
    "potassium",
    "lactate",
    "heart_rate",
    "mean_arterial_pressure",
    "respiratory_rate",
    "spo2",
    "urine_output",
]

DRIFT_FEATURES = [
    "anchor_age",
    "entry_glucose_last",
    "h_glucose_last",
    "h_glucose_recent_n",
    "h_insulin_any_recent",
    "h_creatinine_last",
    "h_potassium_last",
    "h_lactate_last",
    "h_heart_rate_last",
    "h_mean_arterial_pressure_last",
    "h_respiratory_rate_last",
    "h_spo2_last",
    "h_urine_output_recent_sum",
    "h_pressor_any_recent",
    "h_ventilation_any_recent",
    "h_enteral_nutrition_any_recent",
    "h_parenteral_nutrition_any_recent",
    "h_dextrose_metabolic_any_recent",
    "h_dextrose_carrier_any_recent",
    "h_systemic_steroid_recent_count",
]


def load_json(path: Path) -> dict[str, object]:
    return load_json_with_extends(path)


def required_columns(config: dict[str, object]) -> list[str]:
    columns = [
        "row_id",
        "subject_id",
        "stay_id",
        "intime",
        "deathtime",
        "anchor_year_group",
        "decision_index",
        "decision_hour",
        str(config["cohort"]),
        "full_action_interval_observed",
        "a_insulin_any",
        "a_inputevents_insulin_any",
        "a_emar_insulin_any",
        "y_next_glucose_n",
        "y_next_glucose_mean",
        "y_next_glucose_min",
        "y_next_glucose_max",
    ]
    for values in config["fixed_history_channels"].values():
        columns.extend(values)
    for values in config["candidate_blocks"].values():
        columns.extend(values)
    columns.append(
        str(config["block_signal_protocol"]["targets"]["treatment"]["label"])
    )
    columns.extend(str(value) for value in config.get("action_source_sensitivities", []))
    columns.extend(DRIFT_FEATURES)
    for concept in MEASUREMENT_CONCEPTS:
        columns.extend([f"h_{concept}_last", f"h_{concept}_missing"])
    return list(dict.fromkeys(columns))


def split_mapping(config: dict[str, object]) -> dict[str, str]:
    output: dict[str, str] = {}
    for split, eras in config["temporal_splits"].items():
        for era in eras:
            if era in output:
                raise AssertionError(f"era appears in multiple splits: {era}")
            output[str(era)] = str(split)
    return output


def load_panel(config: dict[str, object]) -> tuple[pd.DataFrame, list[str]]:
    path = Path(str(config["panel"]))
    schema = pl.read_parquet_schema(path)
    required = required_columns(config)
    missing = sorted(set(required) - set(schema))
    if missing:
        raise KeyError(f"panel missing configured columns: {missing}")
    cohort = str(config["cohort"])
    frame = (
        pl.scan_parquet(path)
        .filter(
            pl.col(cohort)
            & pl.col("decision_index").is_in(config["decision_indices"])
        )
        .select(required)
        .collect(engine="streaming")
        .to_pandas()
        .sort_values(["stay_id", "decision_index"])
        .reset_index(drop=True)
    )
    mapping = split_mapping(config)
    frame["temporal_split"] = frame["anchor_year_group"].map(mapping)
    unmapped = sorted(
        frame.loc[frame["temporal_split"].isna(), "anchor_year_group"]
        .dropna()
        .unique()
        .tolist()
    )
    if unmapped:
        raise AssertionError(f"unmapped anchor-year groups: {unmapped}")
    return frame, missing


def add_outcomes(
    frame: pd.DataFrame, config: dict[str, object]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = frame.copy()
    frame["next_glucose_observed"] = frame["y_next_glucose_n"].fillna(0).gt(0)
    frame["window_hypoglycemia_lt54"] = frame["y_next_glucose_min"].lt(54).fillna(False)
    entry = frame.loc[frame["decision_index"].eq(config["decision_indices"][0])].copy()
    if entry["stay_id"].duplicated().any():
        raise AssertionError("duplicate landmark stay")
    hypo = frame.groupby("stay_id")["window_hypoglycemia_lt54"].any()
    landmark = entry["intime"] + pd.to_timedelta(
        entry["decision_hour"], unit="h"
    )
    followup_end = entry["intime"] + pd.to_timedelta(
        int(config["analysis_end_hour"]), unit="h"
    )
    entry["recorded_death_by_end"] = (
        entry["deathtime"].notna()
        & entry["deathtime"].ge(landmark)
        & entry["deathtime"].le(followup_end)
    )
    entry["documented_hypoglycemia_lt54"] = (
        entry["stay_id"].map(hypo).fillna(False).astype(bool)
    )
    entry["primary_outcome"] = (
        entry["recorded_death_by_end"]
        | entry["documented_hypoglycemia_lt54"]
    )
    return frame, entry


def entry_summary(entry: pd.DataFrame, group: str) -> pd.DataFrame:
    return (
        entry.groupby(group, sort=True, observed=True)
        .agg(
            entry_stays=("stay_id", "nunique"),
            subjects=("subject_id", "nunique"),
            primary_outcome_events=("primary_outcome", "sum"),
            primary_outcome_rate=("primary_outcome", "mean"),
            recorded_death_events=("recorded_death_by_end", "sum"),
            recorded_death_rate=("recorded_death_by_end", "mean"),
            documented_hypoglycemia_events=("documented_hypoglycemia_lt54", "sum"),
            documented_hypoglycemia_rate=("documented_hypoglycemia_lt54", "mean"),
            landmark_action_rate=("a_insulin_any", "mean"),
        )
        .reset_index()
    )


def stage_summary(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    return (
        frame.groupby(groups + ["decision_index", "decision_hour"], sort=True, observed=True)
        .agg(
            rows=("row_id", "size"),
            subjects=("subject_id", "nunique"),
            treated=("a_insulin_any", "sum"),
            action_rate=("a_insulin_any", "mean"),
            inputevents_action_rate=("a_inputevents_insulin_any", "mean"),
            emar_action_rate=("a_emar_insulin_any", "mean"),
            next_glucose_observation_fraction=("next_glucose_observed", "mean"),
            window_hypoglycemia_rate=("window_hypoglycemia_lt54", "mean"),
            full_action_interval_fraction=("full_action_interval_observed", "mean"),
        )
        .reset_index()
        .assign(untreated=lambda data: data["rows"] - data["treated"])
    )


def observation_by_action(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby(
            ["temporal_split", "decision_index", "a_insulin_any"],
            sort=True,
            observed=True,
        )
        .agg(
            rows=("row_id", "size"),
            next_glucose_observation_fraction=("next_glucose_observed", "mean"),
            full_action_interval_fraction=("full_action_interval_observed", "mean"),
        )
        .reset_index()
    )
    observation = summary.pivot(
        index=["temporal_split", "decision_index"],
        columns="a_insulin_any",
        values="next_glucose_observation_fraction",
    )
    observation.columns = [f"observation_action_{int(value)}" for value in observation.columns]
    observation = observation.reset_index()
    observation["action_observation_gap"] = (
        observation["observation_action_1"] - observation["observation_action_0"]
    )
    return summary.merge(
        observation,
        on=["temporal_split", "decision_index"],
        how="left",
        validate="many_to_one",
    )


def measurement_missingness(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (split, stage), group in frame.groupby(
        ["temporal_split", "decision_index"], sort=True, observed=True
    ):
        for concept in MEASUREMENT_CONCEPTS:
            value = group[f"h_{concept}_last"]
            flag = group[f"h_{concept}_missing"]
            rows.append(
                {
                    "temporal_split": split,
                    "decision_index": int(stage),
                    "concept": concept,
                    "rows": int(len(group)),
                    "null_value_fraction": float(value.isna().mean()),
                    "recorded_missing_flag_fraction": float(flag.fillna(1).mean()),
                    "observed_mean": float(value.mean()) if value.notna().any() else np.nan,
                    "observed_sd": float(value.std()) if value.notna().sum() > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def numeric_drift(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage in sorted(frame["decision_index"].unique()):
        discovery = frame.loc[
            frame["temporal_split"].eq("discovery")
            & frame["decision_index"].eq(stage)
        ]
        for feature in DRIFT_FEATURES:
            reference = pd.to_numeric(discovery[feature], errors="coerce")
            reference_mean = float(reference.mean())
            reference_sd = float(reference.std())
            reference_missing = float(reference.isna().mean())
            for split, group in frame.loc[
                frame["decision_index"].eq(stage)
            ].groupby("temporal_split", sort=True, observed=True):
                value = pd.to_numeric(group[feature], errors="coerce")
                mean = float(value.mean())
                sd = float(value.std())
                pooled_sd = np.sqrt((reference_sd**2 + sd**2) / 2)
                smd = (mean - reference_mean) / pooled_sd if pooled_sd > 0 else 0.0
                rows.append(
                    {
                        "temporal_split": split,
                        "decision_index": int(stage),
                        "feature": feature,
                        "rows": int(len(group)),
                        "observed_rows": int(value.notna().sum()),
                        "mean": mean,
                        "sd": sd,
                        "missing_fraction": float(value.isna().mean()),
                        "discovery_mean": reference_mean,
                        "discovery_sd": reference_sd,
                        "standardized_mean_difference_vs_discovery": float(smd),
                        "missing_fraction_difference_vs_discovery": float(
                            value.isna().mean() - reference_missing
                        ),
                    }
                )
    return pd.DataFrame(rows)


def subject_overlap(entry: pd.DataFrame, split_order: list[str]) -> pd.DataFrame:
    subjects = {
        split: set(entry.loc[entry["temporal_split"].eq(split), "subject_id"])
        for split in split_order
    }
    rows: list[dict[str, object]] = []
    for left, right in combinations(split_order, 2):
        rows.append(
            {
                "left_split": left,
                "right_split": right,
                "overlapping_subjects": len(subjects[left] & subjects[right]),
            }
        )
    return pd.DataFrame(rows)


def build_gate(
    config: dict[str, object],
    split_entries: pd.DataFrame,
    split_stages: pd.DataFrame,
    observation: pd.DataFrame,
    overlap: pd.DataFrame,
    row_integrity: dict[str, object],
) -> dict[str, object]:
    thresholds = config["readiness_gates"]
    sample_pass = bool(
        split_entries["entry_stays"].ge(
            int(thresholds["minimum_entry_stays_per_split"])
        ).all()
    )
    outcome_pass = bool(
        split_entries["primary_outcome_events"].ge(
            int(thresholds["minimum_primary_outcome_events_per_split"])
        ).all()
    )
    treatment_pass = bool(
        split_stages["treated"].ge(
            int(thresholds["minimum_treated_per_split_stage"])
        ).all()
        and split_stages["untreated"].ge(
            int(thresholds["minimum_untreated_per_split_stage"])
        ).all()
    )
    observation_pass = bool(
        split_stages["next_glucose_observation_fraction"].ge(
            float(thresholds["minimum_next_glucose_observation_fraction"])
        ).all()
    )
    overlap_pass = bool(
        overlap["overlapping_subjects"].le(
            int(thresholds["maximum_subject_overlap_between_splits"])
        ).all()
    )
    gaps = observation.drop_duplicates(["temporal_split", "decision_index"])[
        "action_observation_gap"
    ].abs()
    continuous_pass = bool(
        gaps.le(
            float(
                thresholds[
                    "maximum_action_associated_observation_gap_for_continuous_glycemia"
                ]
            )
        ).all()
    )
    role_ready = bool(
        sample_pass
        and outcome_pass
        and treatment_pass
        and observation_pass
        and overlap_pass
        and row_integrity["pass"]
    )
    source_range = split_stages.groupby("decision_index").agg(
        input_range=("inputevents_action_rate", lambda value: value.max() - value.min()),
        emar_range=("emar_action_rate", lambda value: value.max() - value.min()),
    )
    return {
        "row_integrity_pass": bool(row_integrity["pass"]),
        "minimum_split_sample_size_pass": sample_pass,
        "minimum_split_outcome_events_pass": outcome_pass,
        "per_split_stage_treatment_variation_pass": treatment_pass,
        "next_glucose_observation_fraction_pass": observation_pass,
        "subject_overlap_pass": overlap_pass,
        "role_prototype_readiness_pass": role_ready,
        "continuous_glycemia_gate_pass": continuous_pass,
        "maximum_absolute_action_observation_gap": float(gaps.max()),
        "action_source_sensitivity_required": bool(
            source_range[["input_range", "emar_range"]].to_numpy().max() > 0.1
        ),
        "maximum_inputevents_rate_range_across_splits": float(
            source_range["input_range"].max()
        ),
        "maximum_emar_rate_range_across_splits": float(
            source_range["emar_range"].max()
        ),
        "policy_gate_open": False,
        "clinical_effect_interpretation_gate_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mimic_dynamic_role.json")
    parser.add_argument(
        "--output-root", default="results/mimic_dynamic_roles/readiness_v1"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = Path(args.config)
    config = load_json(config_path)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    frame, missing_schema_columns = load_panel(config)
    frame, entry = add_outcomes(frame, config)
    split_order = list(config["temporal_splits"])
    expected_stages = list(config["decision_indices"])
    duplicate_rows = int(frame.duplicated(["stay_id", "decision_index"]).sum())
    trajectories = frame.groupby("stay_id", sort=False)["decision_index"].apply(list)
    nonconsecutive = int(
        (~trajectories.map(lambda value: value == expected_stages[: len(value)])).sum()
    )
    missing_entry = int(frame["stay_id"].nunique() - entry["stay_id"].nunique())
    row_integrity = {
        "duplicate_stay_decision_rows": duplicate_rows,
        "nonconsecutive_trajectories": nonconsecutive,
        "trajectories_without_landmark": missing_entry,
        "missing_configured_schema_columns": missing_schema_columns,
        "pass": bool(
            duplicate_rows == 0
            and nonconsecutive == 0
            and missing_entry == 0
            and not missing_schema_columns
        ),
    }

    era_entries = entry_summary(entry, "anchor_year_group")
    split_entries = entry_summary(entry, "temporal_split")
    era_stages = stage_summary(frame, ["anchor_year_group"])
    split_stages = stage_summary(frame, ["temporal_split"])
    observation = observation_by_action(frame)
    missingness = measurement_missingness(frame)
    drift = numeric_drift(frame)
    overlap = subject_overlap(entry, split_order)
    gate = build_gate(
        config,
        split_entries,
        split_stages,
        observation,
        overlap,
        row_integrity,
    )

    era_entries.to_csv(output_root / "era_entry_summary.csv", index=False)
    split_entries.to_csv(output_root / "temporal_split_entry_summary.csv", index=False)
    era_stages.to_csv(output_root / "era_stage_summary.csv", index=False)
    split_stages.to_csv(output_root / "temporal_split_stage_summary.csv", index=False)
    observation.to_csv(output_root / "glucose_observation_by_action.csv", index=False)
    missingness.to_csv(
        output_root / "measurement_missingness_by_split_stage.csv", index=False
    )
    drift.to_csv(output_root / "numeric_drift_by_split_stage.csv", index=False)
    overlap.to_csv(output_root / "subject_overlap_audit.csv", index=False)
    (output_root / "readiness_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "config_path": str(config_path),
        "config": config,
        "rows": len(frame),
        "entry_stays": int(entry["stay_id"].nunique()),
        "entry_subjects": int(entry["subject_id"].nunique()),
        "row_integrity": row_integrity,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(split_entries.to_string(index=False))
    print(split_stages.to_string(index=False))
    print(json.dumps(gate, indent=2))
    if not gate["role_prototype_readiness_pass"]:
        raise SystemExit("MIMIC dynamic-role readiness gate failed")


if __name__ == "__main__":
    main()
