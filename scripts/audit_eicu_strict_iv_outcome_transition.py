#!/usr/bin/env python3
"""Aggregate-only eICU strict-IV outcome and transition feasibility audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_eicu_iv_insulin_grid import base_ctes


FORBIDDEN_OUTPUT_COLUMNS = {
    "patientunitstayid",
    "patienthealthsystemstayid",
    "uniquepid",
    "hospitalid",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def effective_grid_config(config: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    parent_path = PROJECT_ROOT / str(config["parent_grid_config"])
    parent = load_json(parent_path)
    grid = str(int(config["primary_grid_minutes"]))
    if grid not in parent["grids"]:
        raise KeyError(f"primary grid absent from parent config: {grid}")
    effective = deepcopy(parent)
    effective["grids"] = {grid: deepcopy(parent["grids"][grid])}
    effective["billing_project"] = config["billing_project"]
    effective["dataset"] = config["dataset"]
    return effective, parent_path


def cohort_ctes(config: dict[str, Any], grid_config: dict[str, Any]) -> str:
    return f"""
{base_ctes(grid_config)},
common_cohort AS (
  SELECT e.*
  FROM eligible e
  WHERE e.grid_minutes = {int(config['primary_grid_minutes'])}
    AND e.interface_qualified
    AND (
      e.last_entry_glucose >= 140
      OR e.prior_positive_iv
      OR e.prior_diabetes
    )
)
""".strip()


def outcome_ctes(config: dict[str, Any], grid_config: dict[str, Any]) -> str:
    dataset = str(config["dataset"])
    landmark = int(config["landmark_minutes"])
    horizon = int(config["horizon_minutes"])
    threshold = float(config["severe_hypoglycemia_threshold_mg_dl"])
    return f"""
{cohort_ctes(config, grid_config)},
cohort_with_outcomes AS (
  SELECT
    c.*,
    p.unitdischargestatus,
    p.hospitaldischargestatus,
    p.hospitaldischargeoffset
  FROM common_cohort c
  JOIN `{dataset}.patient` p USING (patientunitstayid)
),
followup_glucose AS (
  SELECT
    c.patientunitstayid,
    COUNTIF(g.event_offset >= {landmark} AND g.event_offset < {horizon})
      AS followup_glucose_rows,
    MIN(IF(
      g.event_offset >= {landmark} AND g.event_offset < {horizon},
      g.glucose_value,
      NULL
    )) AS followup_glucose_min,
    COUNTIF(
      g.event_offset >= {landmark}
      AND g.event_offset < {horizon}
      AND g.glucose_value < {threshold}
    ) > 0 AS documented_hypoglycemia
  FROM cohort_with_outcomes c
  LEFT JOIN glucose_events g USING (patientunitstayid)
  GROUP BY c.patientunitstayid
),
outcomes AS (
  SELECT
    c.patientunitstayid,
    c.hospitalid,
    c.unitdischargeoffset,
    c.hospitaldischargeoffset,
    f.followup_glucose_rows,
    f.followup_glucose_min,
    f.documented_hypoglycemia,
    (
      LOWER(TRIM(COALESCE(c.unitdischargestatus, ''))) = 'expired'
      AND c.unitdischargeoffset >= {landmark}
      AND c.unitdischargeoffset <= {horizon}
    ) AS unit_death_by_horizon,
    (
      LOWER(TRIM(COALESCE(c.hospitaldischargestatus, ''))) = 'expired'
      AND c.hospitaldischargeoffset >= {landmark}
      AND c.hospitaldischargeoffset <= {horizon}
    ) AS hospital_death_by_horizon
  FROM cohort_with_outcomes c
  JOIN followup_glucose f USING (patientunitstayid)
)
""".strip()


def build_queries(
    config: dict[str, Any], grid_config: dict[str, Any]
) -> dict[str, str]:
    cohort = cohort_ctes(config, grid_config)
    outcomes = outcome_ctes(config, grid_config)
    hospital_rows = 100
    transition_rows = int(config["transition_hospital_minimum_rows"])
    transition_cell = int(config["transition_hospital_minimum_action_cell"])
    outcome_query = f"""
WITH {outcomes},
hospital_outcomes AS (
  SELECT
    hospitalid,
    COUNT(*) AS stays,
    COUNTIF(unit_death_by_horizon OR hospital_death_by_horizon) AS death_events,
    COUNTIF(documented_hypoglycemia) AS hypoglycemia_events,
    COUNTIF(
      unit_death_by_horizon OR hospital_death_by_horizon
      OR documented_hypoglycemia
    ) AS composite_events
  FROM outcomes
  GROUP BY hospitalid
),
hospital_summary AS (
  SELECT
    COUNT(*) AS hospitals,
    COUNTIF(stays >= {hospital_rows}) AS hospitals_with_100_stays,
    COUNTIF(death_events > 0) AS hospitals_with_death,
    COUNTIF(hypoglycemia_events > 0) AS hospitals_with_hypoglycemia,
    COUNTIF(death_events > 0 AND hypoglycemia_events > 0)
      AS hospitals_with_both_components,
    APPROX_QUANTILES(stays, 100)[OFFSET(50)] AS hospital_stays_p50,
    APPROX_QUANTILES(stays, 100)[OFFSET(90)] AS hospital_stays_p90,
    APPROX_QUANTILES(death_events, 100)[OFFSET(50)] AS hospital_deaths_p50,
    APPROX_QUANTILES(death_events, 100)[OFFSET(90)] AS hospital_deaths_p90,
    APPROX_QUANTILES(hypoglycemia_events, 100)[OFFSET(50)] AS hospital_hypoglycemia_p50,
    APPROX_QUANTILES(hypoglycemia_events, 100)[OFFSET(90)] AS hospital_hypoglycemia_p90
  FROM hospital_outcomes
),
stage_zero AS (
  SELECT COUNT(DISTINCT a.patientunitstayid) AS stage_zero_stays
  FROM actions a
  JOIN common_cohort c USING (patientunitstayid)
  WHERE a.decision_index = 0
)
SELECT
  COUNT(*) AS common_cohort_stays,
  COUNT(DISTINCT o.hospitalid) AS cohort_hospitals,
  ANY_VALUE(s.stage_zero_stays) AS stage_zero_action_stays,
  COUNTIF(o.followup_glucose_rows > 0) AS followup_glucose_observed_stays,
  SAFE_DIVIDE(COUNTIF(o.followup_glucose_rows > 0), COUNT(*))
    AS followup_glucose_coverage,
  COUNTIF(o.documented_hypoglycemia) AS documented_hypoglycemia_events,
  COUNTIF(o.unit_death_by_horizon) AS unit_death_events,
  COUNTIF(o.hospital_death_by_horizon) AS hospital_death_events,
  COUNTIF(o.unit_death_by_horizon OR o.hospital_death_by_horizon)
    AS recorded_death_events,
  COUNTIF(
    o.documented_hypoglycemia
    OR o.unit_death_by_horizon
    OR o.hospital_death_by_horizon
  ) AS composite_events,
  COUNTIF(
    o.unit_death_by_horizon != o.hospital_death_by_horizon
  ) AS death_source_disagreement_stays,
  ANY_VALUE(h.hospitals) AS hospitals,
  ANY_VALUE(h.hospitals_with_100_stays) AS hospitals_with_100_stays,
  ANY_VALUE(h.hospitals_with_death) AS hospitals_with_death,
  ANY_VALUE(h.hospitals_with_hypoglycemia) AS hospitals_with_hypoglycemia,
  ANY_VALUE(h.hospitals_with_both_components) AS hospitals_with_both_components,
  ANY_VALUE(h.hospital_stays_p50) AS hospital_stays_p50,
  ANY_VALUE(h.hospital_stays_p90) AS hospital_stays_p90,
  ANY_VALUE(h.hospital_deaths_p50) AS hospital_deaths_p50,
  ANY_VALUE(h.hospital_deaths_p90) AS hospital_deaths_p90,
  ANY_VALUE(h.hospital_hypoglycemia_p50) AS hospital_hypoglycemia_p50,
  ANY_VALUE(h.hospital_hypoglycemia_p90) AS hospital_hypoglycemia_p90
FROM outcomes o
CROSS JOIN hospital_summary h
CROSS JOIN stage_zero s
""".strip()
    transition_query = f"""
WITH {cohort},
transition_rows AS (
  SELECT
    a.decision_index,
    a.decision_offset,
    a.patientunitstayid,
    a.hospitalid,
    a.positive_at_start_locf AS prior_positive_state,
    a.event_in_window AS current_positive_action
  FROM actions a
  JOIN common_cohort c USING (patientunitstayid)
),
hospital_cells AS (
  SELECT
    decision_index,
    prior_positive_state,
    hospitalid,
    COUNT(*) AS cell_rows,
    COUNTIF(current_positive_action) AS action_one,
    COUNTIF(NOT current_positive_action) AS action_zero
  FROM transition_rows
  GROUP BY decision_index, prior_positive_state, hospitalid
),
hospital_support AS (
  SELECT
    decision_index,
    prior_positive_state,
    COUNT(*) AS hospitals_with_rows,
    COUNTIF(
      cell_rows >= {transition_rows}
      AND action_one >= {transition_cell}
      AND action_zero >= {transition_cell}
    ) AS evaluable_hospitals
  FROM hospital_cells
  GROUP BY decision_index, prior_positive_state
)
SELECT
  t.decision_index,
  ANY_VALUE(t.decision_offset) AS decision_offset,
  t.prior_positive_state,
  COUNT(*) AS state_rows,
  COUNTIF(t.current_positive_action) AS current_action_one,
  COUNTIF(NOT t.current_positive_action) AS current_action_zero,
  AVG(CAST(t.current_positive_action AS INT64)) AS current_action_rate,
  ANY_VALUE(h.hospitals_with_rows) AS hospitals_with_rows,
  ANY_VALUE(h.evaluable_hospitals) AS evaluable_hospitals
FROM transition_rows t
JOIN hospital_support h USING (decision_index, prior_positive_state)
GROUP BY t.decision_index, t.prior_positive_state
ORDER BY t.decision_index, t.prior_positive_state
""".strip()
    return {
        "outcome_feasibility": outcome_query,
        "transition_support": transition_query,
    }


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    forbidden = FORBIDDEN_OUTPUT_COLUMNS.intersection(name.lower() for name in fields)
    if forbidden:
        raise AssertionError(f"forbidden identifier output columns: {sorted(forbidden)}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_gate(
    config: dict[str, Any], results: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    outcome = results["outcome_feasibility"][0]
    transitions = results["transition_support"]
    thresholds = config["thresholds"]
    transition_checks = [
        {
            "decision_index": int(row["decision_index"]),
            "prior_positive_state": bool(row["prior_positive_state"]),
            "state_rows": int(row["state_rows"]),
            "current_action_one": int(row["current_action_one"]),
            "current_action_zero": int(row["current_action_zero"]),
            "two_sided_cell_pass": min(
                int(row["current_action_one"]), int(row["current_action_zero"])
            )
            >= int(thresholds["minimum_transition_cell_count"]),
        }
        for row in transitions
    ]
    checks = {
        "common_cohort_size": int(outcome["common_cohort_stays"])
        >= int(thresholds["minimum_common_cohort_stays"]),
        "stage_zero_denominator_alignment": int(outcome["common_cohort_stays"])
        == int(outcome["stage_zero_action_stays"]),
        "death_events": int(outcome["recorded_death_events"])
        >= int(thresholds["minimum_death_events"]),
        "hypoglycemia_events": int(outcome["documented_hypoglycemia_events"])
        >= int(thresholds["minimum_hypoglycemia_events"]),
        "followup_glucose_coverage": float(outcome["followup_glucose_coverage"])
        >= float(thresholds["minimum_followup_glucose_coverage"]),
        "hospital_support": int(outcome["hospitals_with_100_stays"])
        >= int(thresholds["minimum_hospitals_with_100_stays"]),
        "six_transition_cells_complete": len(transition_checks) == 6,
        "all_transition_cells_two_sided": len(transition_checks) == 6
        and all(row["two_sided_cell_pass"] for row in transition_checks),
    }
    return {
        "checks": checks,
        "transition_checks": transition_checks,
        "outcome_transition_feasibility_gate_pass": all(checks.values()),
        "treatment_outcome_contrasts_computed": False,
        "clinical_effect_interpretation_gate_open": False,
        "policy_gate_open": False,
    }


def run(config_path: Path) -> dict[str, Any]:
    from google.cloud import bigquery

    config = load_json(config_path)
    grid_config, parent_path = effective_grid_config(config)
    queries = build_queries(config, grid_config)
    output_root = PROJECT_ROOT / str(config["output_directory"])
    sql_root = output_root / "sql"
    output_root.mkdir(parents=True, exist_ok=True)
    sql_root.mkdir(parents=True, exist_ok=True)
    client = bigquery.Client(project=str(config["billing_project"]))
    dry_run: dict[str, int] = {}
    for name, sql in queries.items():
        sql_path = sql_root / f"{name}.sql"
        sql_path.write_text(sql + "\n", encoding="utf-8")
        job = client.query(
            sql,
            job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False),
        )
        dry_run[name] = int(job.total_bytes_processed or 0)
    total_dry_run = sum(dry_run.values())
    if total_dry_run > int(config["maximum_total_dry_run_bytes"]):
        raise RuntimeError(
            f"dry-run bytes {total_dry_run} exceed frozen maximum "
            f"{config['maximum_total_dry_run_bytes']}"
        )
    started = time.monotonic()
    results: dict[str, list[dict[str, Any]]] = {}
    query_audit: list[dict[str, Any]] = []
    for name, sql in queries.items():
        job = client.query(sql)
        iterator = job.result()
        fields = [field.name for field in iterator.schema]
        rows = [dict(row.items()) for row in iterator]
        if not rows:
            raise AssertionError(f"empty aggregate result: {name}")
        output_path = output_root / f"{name}.csv"
        write_csv(output_path, fields, rows)
        results[name] = rows
        query_audit.append(
            {
                "query": name,
                "job_id": job.job_id,
                "dry_run_bytes": dry_run[name],
                "total_bytes_processed": int(job.total_bytes_processed or 0),
                "total_bytes_billed": int(job.total_bytes_billed or 0),
                "cache_hit": bool(job.cache_hit),
                "rows_returned": len(rows),
                "sql_sha256": sha256_file(output_root / "sql" / f"{name}.sql"),
                "output_sha256": sha256_file(output_path),
                "output_columns": fields,
            }
        )
        print(
            f"{name}: rows={len(rows)} bytes={int(job.total_bytes_processed or 0)}",
            flush=True,
        )
    output_columns = {
        str(column).lower()
        for audit in query_audit
        for column in audit["output_columns"]
    }
    integrity = {
        "expected_queries": len(queries),
        "completed_queries": len(results),
        "total_dry_run_bytes": total_dry_run,
        "dry_run_within_frozen_maximum": total_dry_run
        <= int(config["maximum_total_dry_run_bytes"]),
        "forbidden_identifier_columns": sorted(
            FORBIDDEN_OUTPUT_COLUMNS.intersection(output_columns)
        ),
        "patient_identifiers_persisted": False,
        "hospital_identifiers_persisted": False,
        "treatment_outcome_contrasts_computed": False,
    }
    integrity["all_integrity_checks_pass"] = bool(
        len(results) == len(queries)
        and integrity["dry_run_within_frozen_maximum"]
        and not integrity["forbidden_identifier_columns"]
        and not integrity["patient_identifiers_persisted"]
        and not integrity["hospital_identifiers_persisted"]
        and not integrity["treatment_outcome_contrasts_computed"]
    )
    gate = evaluate_gate(config, results)
    gate["integrity_pass"] = integrity["all_integrity_checks_pass"]
    gate["outcome_transition_feasibility_gate_pass"] = bool(
        gate["outcome_transition_feasibility_gate_pass"]
        and integrity["all_integrity_checks_pass"]
    )
    (output_root / "integrity_audit.json").write_text(
        json.dumps(integrity, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "feasibility_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "query_audit": query_audit,
        "input_sha256": {
            str(config_path.relative_to(PROJECT_ROOT)): sha256_file(config_path),
            str(parent_path.relative_to(PROJECT_ROOT)): sha256_file(parent_path),
            str(config["protocol"]): sha256_file(PROJECT_ROOT / str(config["protocol"])),
            "scripts/audit_eicu_strict_iv_outcome_transition.py": sha256_file(
                Path(__file__).resolve()
            ),
        },
        "patient_level_outputs_persisted": False,
        "hospital_level_identifiers_persisted": False,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {"integrity": integrity, "gate": gate, "manifest": manifest}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/eicu_strict_iv_outcome_transition_v1.json",
    )
    return parser.parse_args()


def main() -> None:
    result = run(parse_args().config.resolve())
    print(json.dumps(result["integrity"], indent=2), flush=True)
    print(json.dumps(result["gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
