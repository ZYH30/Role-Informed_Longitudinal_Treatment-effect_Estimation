#!/usr/bin/env python3
"""Extract the private history-only eICU strict-IV external-validation panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_eicu_strict_iv_outcome_transition import (
    effective_grid_config,
    outcome_ctes,
)


RAW_IDENTIFIER_COLUMNS = {
    "patientunitstayid",
    "patienthealthsystemstayid",
    "uniquepid",
    "hospitalid",
}

KEY_COLUMNS = ["stay_key", "healthsystem_key", "patient_key", "hospital_key"]
OUTCOME_COLUMNS = [
    "recorded_death_by_24h",
    "unit_death_by_24h",
    "hospital_death_by_24h",
    "documented_hypoglycemia_lt54",
    "primary_outcome",
    "followup_glucose_rows",
    "followup_glucose_min",
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def effective_configs(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Path]:
    parent_path = PROJECT_ROOT / str(config["parent_outcome_config"])
    parent = load_json(parent_path)
    grid, _ = effective_grid_config(parent)
    for field in ("billing_project", "dataset", "primary_grid_minutes"):
        if str(config[field]) != str(parent[field]):
            raise AssertionError(f"panel/parent mismatch for {field}")
    if int(config["landmark_minutes"]) != int(parent["landmark_minutes"]):
        raise AssertionError("landmark mismatch")
    if int(config["horizon_minutes"]) != int(parent["horizon_minutes"]):
        raise AssertionError("horizon mismatch")
    return parent, grid, parent_path


def build_panel_query(config: dict[str, Any], parent: dict[str, Any], grid: dict[str, Any]) -> str:
    dataset = str(config["dataset"])
    recent = int(config["recent_history_minutes"])
    laboratory = int(config["laboratory_history_minutes"])
    namespace = str(config["identifier_hash_namespace"])
    glucose_threshold = float(config["severe_hypoglycemia_threshold_mg_dl"])
    ranges = grid["valid_ranges"]
    creatinine_min, creatinine_max = ranges["creatinine_mg_dl"]
    potassium_min, potassium_max = ranges["potassium_mmol_l"]
    lactate_min, lactate_max = ranges["lactate_mmol_l"]
    base = outcome_ctes(parent, grid)
    return f"""
WITH {base},
decision_base AS (
  SELECT
    d.patientunitstayid,
    d.patienthealthsystemstayid,
    d.uniquepid,
    d.hospitalid,
    d.decision_index,
    d.decision_offset,
    d.age_numeric,
    d.gender,
    d.unittype,
    d.admissionweight,
    d.last_entry_glucose,
    d.entry_glucose_rows,
    d.prior_positive_iv,
    d.prior_diabetes,
    a.positive_at_start_locf AS prior_positive_state,
    a.event_in_window AS a_iv_event,
    a.locf_6h AS a_iv_locf_6h
  FROM decision_rows d
  JOIN (SELECT patientunitstayid FROM common_cohort) c USING (patientunitstayid)
  JOIN actions a
    ON d.patientunitstayid = a.patientunitstayid
   AND d.hospitalid = a.hospitalid
   AND d.grid_minutes = a.grid_minutes
   AND d.decision_offset = a.decision_offset
   AND d.decision_index = a.decision_index
  WHERE d.grid_minutes = {int(config['primary_grid_minutes'])}
    AND d.interface_qualified
),
action_history AS (
  SELECT
    *,
    LAG(a_iv_event, 1, FALSE) OVER (
      PARTITION BY patientunitstayid ORDER BY decision_index
    ) AS previous_action_event,
    COALESCE(SUM(CAST(a_iv_event AS INT64)) OVER (
      PARTITION BY patientunitstayid ORDER BY decision_index
      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ), 0) AS prior_action_count
  FROM decision_base
),
glucose_history AS (
  SELECT
    d.patientunitstayid,
    d.decision_index,
    COUNTIF(g.event_offset >= GREATEST(0, d.decision_offset - {recent}))
      AS glucose_recent_count,
    AVG(IF(g.event_offset >= GREATEST(0, d.decision_offset - {recent}), g.glucose_value, NULL))
      AS glucose_recent_mean,
    MIN(IF(g.event_offset >= GREATEST(0, d.decision_offset - {recent}), g.glucose_value, NULL))
      AS glucose_recent_min,
    MAX(IF(g.event_offset >= GREATEST(0, d.decision_offset - {recent}), g.glucose_value, NULL))
      AS glucose_recent_max,
    STDDEV_SAMP(IF(g.event_offset >= GREATEST(0, d.decision_offset - {recent}), g.glucose_value, NULL))
      AS glucose_recent_sd,
    COUNTIF(
      g.event_offset >= GREATEST(0, d.decision_offset - {recent})
      AND REGEXP_CONTAINS(COALESCE(g.sources, ''), r'lab')
    ) AS glucose_recent_lab_count,
    COUNTIF(
      g.event_offset >= GREATEST(0, d.decision_offset - {recent})
      AND REGEXP_CONTAINS(COALESCE(g.sources, ''), r'nursecharting')
    ) AS glucose_recent_nurse_count,
    (ARRAY_AGG(
      IF(g.event_offset IS NOT NULL,
        STRUCT(g.event_offset AS event_offset, g.glucose_value AS value), NULL)
      IGNORE NULLS ORDER BY g.event_offset DESC LIMIT 1
    )[SAFE_OFFSET(0)]).value AS glucose_last,
    d.decision_offset - (ARRAY_AGG(
      IF(g.event_offset IS NOT NULL,
        STRUCT(g.event_offset AS event_offset, g.glucose_value AS value), NULL)
      IGNORE NULLS ORDER BY g.event_offset DESC LIMIT 1
    )[SAFE_OFFSET(0)]).event_offset AS glucose_minutes_since_last
  FROM decision_base d
  LEFT JOIN glucose_events g
    ON d.patientunitstayid = g.patientunitstayid
   AND g.event_offset >= 0
   AND g.event_offset < d.decision_offset
  GROUP BY d.patientunitstayid, d.decision_index, d.decision_offset
),
lab_values AS (
  SELECT
    patientunitstayid,
    labresultoffset AS event_offset,
    LOWER(TRIM(labname)) AS concept,
    CAST(labresult AS FLOAT64) AS value
  FROM `{dataset}.lab`
  WHERE
    (LOWER(TRIM(labname)) = 'creatinine'
      AND labresult BETWEEN {float(creatinine_min)} AND {float(creatinine_max)})
    OR (LOWER(TRIM(labname)) = 'potassium'
      AND labresult BETWEEN {float(potassium_min)} AND {float(potassium_max)})
    OR (LOWER(TRIM(labname)) = 'lactate'
      AND labresult BETWEEN {float(lactate_min)} AND {float(lactate_max)})
),
lab_history AS (
  SELECT
    d.patientunitstayid,
    d.decision_index,
    COUNTIF(l.concept = 'creatinine') AS creatinine_count,
    COUNTIF(l.concept = 'potassium') AS potassium_count,
    COUNTIF(l.concept = 'lactate') AS lactate_count,
    (ARRAY_AGG(IF(l.concept = 'creatinine',
      STRUCT(l.event_offset AS event_offset, l.value AS value), NULL)
      IGNORE NULLS ORDER BY l.event_offset DESC LIMIT 1)[SAFE_OFFSET(0)]).value
      AS creatinine_last,
    (ARRAY_AGG(IF(l.concept = 'potassium',
      STRUCT(l.event_offset AS event_offset, l.value AS value), NULL)
      IGNORE NULLS ORDER BY l.event_offset DESC LIMIT 1)[SAFE_OFFSET(0)]).value
      AS potassium_last,
    (ARRAY_AGG(IF(l.concept = 'lactate',
      STRUCT(l.event_offset AS event_offset, l.value AS value), NULL)
      IGNORE NULLS ORDER BY l.event_offset DESC LIMIT 1)[SAFE_OFFSET(0)]).value
      AS lactate_last,
    d.decision_offset - (ARRAY_AGG(IF(l.concept = 'creatinine',
      STRUCT(l.event_offset AS event_offset, l.value AS value), NULL)
      IGNORE NULLS ORDER BY l.event_offset DESC LIMIT 1)[SAFE_OFFSET(0)]).event_offset
      AS creatinine_minutes_since_last,
    d.decision_offset - (ARRAY_AGG(IF(l.concept = 'potassium',
      STRUCT(l.event_offset AS event_offset, l.value AS value), NULL)
      IGNORE NULLS ORDER BY l.event_offset DESC LIMIT 1)[SAFE_OFFSET(0)]).event_offset
      AS potassium_minutes_since_last,
    d.decision_offset - (ARRAY_AGG(IF(l.concept = 'lactate',
      STRUCT(l.event_offset AS event_offset, l.value AS value), NULL)
      IGNORE NULLS ORDER BY l.event_offset DESC LIMIT 1)[SAFE_OFFSET(0)]).event_offset
      AS lactate_minutes_since_last
  FROM decision_base d
  LEFT JOIN lab_values l
    ON d.patientunitstayid = l.patientunitstayid
   AND l.event_offset >= GREATEST(0, d.decision_offset - {laboratory})
   AND l.event_offset < d.decision_offset
  GROUP BY d.patientunitstayid, d.decision_index, d.decision_offset
),
periodic_vital_history AS (
  SELECT
    d.patientunitstayid,
    d.decision_index,
    COUNTIF(v.heartrate BETWEEN 20 AND 260) AS heart_rate_count,
    AVG(IF(v.heartrate BETWEEN 20 AND 260, v.heartrate, NULL)) AS heart_rate_mean,
    MIN(IF(v.heartrate BETWEEN 20 AND 260, v.heartrate, NULL)) AS heart_rate_min,
    MAX(IF(v.heartrate BETWEEN 20 AND 260, v.heartrate, NULL)) AS heart_rate_max,
    COUNTIF(v.respiration BETWEEN 1 AND 80) AS respiratory_rate_count,
    AVG(IF(v.respiration BETWEEN 1 AND 80, v.respiration, NULL)) AS respiratory_rate_mean,
    MIN(IF(v.respiration BETWEEN 1 AND 80, v.respiration, NULL)) AS respiratory_rate_min,
    MAX(IF(v.respiration BETWEEN 1 AND 80, v.respiration, NULL)) AS respiratory_rate_max,
    COUNTIF(v.sao2 BETWEEN 20 AND 100) AS spo2_count,
    AVG(IF(v.sao2 BETWEEN 20 AND 100, v.sao2, NULL)) AS spo2_mean,
    MIN(IF(v.sao2 BETWEEN 20 AND 100, v.sao2, NULL)) AS spo2_min
  FROM decision_base d
  LEFT JOIN `{dataset}.vitalperiodic` v
    ON d.patientunitstayid = v.patientunitstayid
   AND v.observationoffset >= GREATEST(0, d.decision_offset - {recent})
   AND v.observationoffset < d.decision_offset
  GROUP BY d.patientunitstayid, d.decision_index
),
map_unioned AS (
  SELECT patientunitstayid, observationoffset AS event_offset,
    CAST(systemicmean AS FLOAT64) AS map_value
  FROM `{dataset}.vitalperiodic`
  WHERE systemicmean BETWEEN 20 AND 220
  UNION ALL
  SELECT patientunitstayid, observationoffset AS event_offset,
    CAST(noninvasivemean AS FLOAT64) AS map_value
  FROM `{dataset}.vitalaperiodic`
  WHERE noninvasivemean BETWEEN 20 AND 220
),
map_events AS (
  SELECT patientunitstayid, event_offset, AVG(map_value) AS map_value
  FROM map_unioned
  GROUP BY patientunitstayid, event_offset
),
map_history AS (
  SELECT
    d.patientunitstayid,
    d.decision_index,
    COUNT(m.event_offset) AS map_count,
    AVG(m.map_value) AS map_mean,
    MIN(m.map_value) AS map_min,
    MAX(m.map_value) AS map_max
  FROM decision_base d
  LEFT JOIN map_events m
    ON d.patientunitstayid = m.patientunitstayid
   AND m.event_offset >= GREATEST(0, d.decision_offset - {recent})
   AND m.event_offset < d.decision_offset
  GROUP BY d.patientunitstayid, d.decision_index
),
nutrition_history AS (
  SELECT
    d.patientunitstayid,
    d.decision_index,
    COUNTIF(i.cellvaluenumeric > 0) AS nutrition_positive_count,
    SUM(IF(i.cellvaluenumeric > 0, i.cellvaluenumeric, 0)) AS nutrition_positive_volume
  FROM decision_base d
  LEFT JOIN `{dataset}.intakeoutput` i
    ON d.patientunitstayid = i.patientunitstayid
   AND i.intakeoutputoffset >= GREATEST(0, d.decision_offset - {recent})
   AND i.intakeoutputoffset < d.decision_offset
   AND REGEXP_CONTAINS(LOWER(COALESCE(i.cellpath, '')), r'\\|nutrition \\(ml\\)\\|')
  GROUP BY d.patientunitstayid, d.decision_index
),
final_panel AS (
  SELECT
    TO_HEX(SHA256(CONCAT('{namespace}:stay:', CAST(d.patientunitstayid AS STRING))))
      AS stay_key,
    TO_HEX(SHA256(CONCAT('{namespace}:healthsystem:', CAST(d.patienthealthsystemstayid AS STRING))))
      AS healthsystem_key,
    TO_HEX(SHA256(CONCAT('{namespace}:patient:', CAST(d.uniquepid AS STRING))))
      AS patient_key,
    TO_HEX(SHA256(CONCAT('{namespace}:hospital:', CAST(d.hospitalid AS STRING))))
      AS hospital_key,
    d.decision_index,
    CAST(d.decision_offset / 60 AS INT64) AS decision_hour,
    d.a_iv_event,
    d.a_iv_locf_6h,
    d.prior_positive_state,
    d.previous_action_event,
    d.prior_action_count,
    d.prior_action_count > 0 AS prior_any_action,
    d.age_numeric,
    d.gender,
    d.unittype,
    d.admissionweight,
    d.last_entry_glucose,
    d.entry_glucose_rows,
    d.prior_positive_iv,
    d.prior_diabetes,
    g.* EXCEPT(patientunitstayid, decision_index),
    l.* EXCEPT(patientunitstayid, decision_index),
    v.* EXCEPT(patientunitstayid, decision_index),
    m.* EXCEPT(patientunitstayid, decision_index),
    n.* EXCEPT(patientunitstayid, decision_index),
    n.nutrition_positive_count > 0 AS nutrition_observed,
    o.unit_death_by_horizon AS unit_death_by_24h,
    o.hospital_death_by_horizon AS hospital_death_by_24h,
    (o.unit_death_by_horizon OR o.hospital_death_by_horizon)
      AS recorded_death_by_24h,
    o.documented_hypoglycemia AS documented_hypoglycemia_lt54,
    (o.unit_death_by_horizon OR o.hospital_death_by_horizon
      OR o.documented_hypoglycemia) AS primary_outcome,
    o.followup_glucose_rows,
    o.followup_glucose_min
  FROM action_history d
  JOIN glucose_history g USING (patientunitstayid, decision_index)
  JOIN lab_history l USING (patientunitstayid, decision_index)
  JOIN periodic_vital_history v USING (patientunitstayid, decision_index)
  JOIN map_history m USING (patientunitstayid, decision_index)
  JOIN nutrition_history n USING (patientunitstayid, decision_index)
  JOIN outcomes o USING (patientunitstayid)
)
SELECT *
FROM final_panel
ORDER BY stay_key, decision_index
""".strip()


def validate_panel(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    expected = config["expected"]
    raw_present = sorted(RAW_IDENTIFIER_COLUMNS.intersection(frame.columns))
    duplicate_rows = int(frame.duplicated(["stay_key", "decision_index"]).sum())
    null_keys = int(frame[KEY_COLUMNS].isna().any(axis=1).sum())
    stage_rows = {
        str(int(k)): int(v)
        for k, v in frame.groupby("decision_index", observed=True).size().items()
    }
    stage_action_one = {
        str(int(k)): int(v)
        for k, v in frame.groupby("decision_index", observed=True)["a_iv_event"].sum().items()
    }
    state_counts = (
        frame.groupby(["decision_index", "prior_positive_state"], observed=True)
        .size()
        .to_dict()
    )
    stage_prior_off = {
        str(stage): int(state_counts.get((stage, False), 0)) for stage in range(3)
    }
    stage_prior_on = {
        str(stage): int(state_counts.get((stage, True), 0)) for stage in range(3)
    }
    entry = frame.loc[frame["decision_index"].eq(0)].copy()
    outcome_nonconstant = 0
    for column in OUTCOME_COLUMNS:
        outcome_nonconstant += int(
            (frame.groupby("stay_key", observed=True)[column].nunique(dropna=False) > 1).sum()
        )
    sequences = frame.groupby("stay_key", observed=True)["decision_index"].apply(list)
    nonconsecutive = int(
        (~sequences.map(lambda values: values == list(range(len(values))))).sum()
    )
    checks = {
        "no_raw_identifiers": not raw_present,
        "no_null_hashed_keys": null_keys == 0,
        "no_duplicate_stay_stage": duplicate_rows == 0,
        "consecutive_trajectories": nonconsecutive == 0,
        "outcomes_constant_within_stay": outcome_nonconstant == 0,
        "stage_rows_match_frozen_feasibility": stage_rows == expected["stage_rows"],
        "stage_actions_match_frozen_feasibility": stage_action_one
        == expected["stage_action_one"],
        "prior_off_matches_frozen_feasibility": stage_prior_off
        == expected["stage_prior_off"],
        "prior_on_matches_frozen_feasibility": stage_prior_on
        == expected["stage_prior_on"],
        "landmark_death_matches": int(entry["recorded_death_by_24h"].sum())
        == int(expected["landmark_recorded_death"]),
        "landmark_hypoglycemia_matches": int(entry["documented_hypoglycemia_lt54"].sum())
        == int(expected["landmark_documented_hypoglycemia"]),
        "landmark_composite_matches": int(entry["primary_outcome"].sum())
        == int(expected["landmark_composite"]),
        "hospital_count_matches": int(entry["hospital_key"].nunique())
        == int(expected["hospitals"]),
    }
    return {
        "rows": int(len(frame)),
        "landmark_stays": int(len(entry)),
        "hospitals": int(entry["hospital_key"].nunique()),
        "stage_rows": stage_rows,
        "stage_action_one": stage_action_one,
        "stage_prior_off": stage_prior_off,
        "stage_prior_on": stage_prior_on,
        "raw_identifier_columns_present": raw_present,
        "duplicate_stay_stage_rows": duplicate_rows,
        "null_hashed_key_rows": null_keys,
        "nonconsecutive_trajectories": nonconsecutive,
        "outcome_nonconstant_stay_columns": outcome_nonconstant,
        "checks": checks,
        "all_integrity_checks_pass": all(checks.values()),
        "treatment_outcome_contrasts_computed": False,
    }


def run(config_path: Path) -> dict[str, Any]:
    from google.cloud import bigquery

    config = load_json(config_path)
    parent, grid, parent_path = effective_configs(config)
    query = build_panel_query(config, parent, grid)
    output_root = PROJECT_ROOT / str(config["output_directory"])
    output_root.mkdir(parents=True, exist_ok=True)
    sql_path = output_root / "external_panel.sql"
    sql_path.write_text(query + "\n", encoding="utf-8")

    client = bigquery.Client(project=str(config["billing_project"]))
    dry = client.query(
        query,
        job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False),
    )
    dry_bytes = int(dry.total_bytes_processed or 0)
    if dry_bytes > int(config["maximum_dry_run_bytes"]):
        raise RuntimeError(
            f"dry-run bytes {dry_bytes} exceed frozen maximum "
            f"{config['maximum_dry_run_bytes']}"
        )

    started = time.monotonic()
    job = client.query(query)
    iterator = job.result()
    frame = iterator.to_dataframe(create_bqstorage_client=False)
    audit = validate_panel(frame, config)
    if not audit["all_integrity_checks_pass"]:
        raise AssertionError(json.dumps(audit, indent=2))

    panel_path = PROJECT_ROOT / str(config["private_panel"])
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(panel_path, index=False)
    audit["panel_sha256"] = sha256_file(panel_path)
    audit["panel_bytes"] = panel_path.stat().st_size
    audit["patient_level_panel_location"] = str(panel_path.relative_to(PROJECT_ROOT))
    audit["patient_level_panel_is_private_project_artifact"] = True
    (output_root / "panel_integrity.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    schema = {
        "columns": [{"name": str(c), "dtype": str(frame[c].dtype)} for c in frame.columns],
        "raw_identifiers_persisted": False,
        "hashed_group_keys_persisted": KEY_COLUMNS,
        "history_only_features": True,
    }
    (output_root / "panel_schema.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "job_id": job.job_id,
        "dry_run_bytes": dry_bytes,
        "total_bytes_processed": int(job.total_bytes_processed or 0),
        "total_bytes_billed": int(job.total_bytes_billed or 0),
        "cache_hit": bool(job.cache_hit),
        "rows_returned": int(len(frame)),
        "columns_returned": int(len(frame.columns)),
        "sql_sha256": sha256_file(sql_path),
        "panel_sha256": audit["panel_sha256"],
        "input_sha256": {
            str(config_path.relative_to(PROJECT_ROOT)): sha256_file(config_path),
            str(parent_path.relative_to(PROJECT_ROOT)): sha256_file(parent_path),
            str(PROJECT_ROOT / config["protocol"]): sha256_file(
                PROJECT_ROOT / str(config["protocol"])
            ),
            "scripts/extract_eicu_strict_iv_external_panel.py": sha256_file(Path(__file__)),
        },
        "raw_identifiers_persisted": False,
        "treatment_outcome_contrasts_computed": False,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"integrity": audit, "manifest": manifest}, indent=2))
    return {"integrity": audit, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/eicu_strict_iv_external_panel_v1.json",
    )
    args = parser.parse_args()
    run(PROJECT_ROOT / args.config)


if __name__ == "__main__":
    main()
