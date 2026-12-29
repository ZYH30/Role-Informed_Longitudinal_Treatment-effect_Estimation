#!/usr/bin/env python3
"""Aggregate-only eICU continuous-IV-insulin grid feasibility audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_OUTPUT_COLUMNS = {
    "patientunitstayid",
    "patienthealthsystemstayid",
    "uniquepid",
    "hospitalid",
    "hospitaldischargestatus",
    "unitdischargestatus",
    "diedinhospital",
}
FORBIDDEN_OUTCOME_SQL_TOKENS = {
    "hospitaldischargestatus",
    "unitdischargestatus",
    "diedinhospital",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_spec_sql(config: dict[str, Any]) -> str:
    rows = []
    for raw_grid, specification in config["grids"].items():
        grid = int(raw_grid)
        landmark = int(specification["landmark"])
        decisions = ", ".join(str(int(value)) for value in specification["decisions"])
        rows.append(
            f"SELECT {grid} AS grid_minutes, {landmark} AS landmark_minutes, "
            f"[{decisions}] AS decision_offsets"
        )
    return "\n  UNION ALL\n  ".join(rows)


def base_ctes(config: dict[str, Any]) -> str:
    dataset = str(config["dataset"])
    include = str(config["include_drugname_regex"])
    exclude = str(config["exclude_drugname_regex"])
    interface = config["interface_definition"]
    glucose_min, glucose_max = config["valid_ranges"]["glucose_mg_dl"]
    locf = int(config["locf_max_minutes"])
    if config.get("same_minute_glucose_reducer") == "arithmetic_mean":
        glucose_event_select = """
  SELECT
    patientunitstayid,
    event_offset,
    ROUND(AVG(glucose_value), 3) AS glucose_value,
    STRING_AGG(DISTINCT source ORDER BY source) AS sources
  FROM glucose_unioned
  WHERE glucose_value BETWEEN {glucose_min} AND {glucose_max}
  GROUP BY patientunitstayid, event_offset
""".format(glucose_min=float(glucose_min), glucose_max=float(glucose_max)).strip()
    else:
        glucose_event_select = """
  SELECT
    patientunitstayid,
    event_offset,
    ROUND(glucose_value, 3) AS glucose_value,
    STRING_AGG(DISTINCT source ORDER BY source) AS sources
  FROM glucose_unioned
  WHERE glucose_value BETWEEN {glucose_min} AND {glucose_max}
  GROUP BY patientunitstayid, event_offset, ROUND(glucose_value, 3)
""".format(glucose_min=float(glucose_min), glucose_max=float(glucose_max)).strip()
    return f"""
grid_specs AS (
  {grid_spec_sql(config)}
),
decision_specs AS (
  SELECT
    grid_minutes,
    landmark_minutes,
    decision_offset,
    decision_index
  FROM grid_specs,
  UNNEST(decision_offsets) AS decision_offset WITH OFFSET AS decision_index
),
interface_hospitals AS (
  SELECT p.hospitalid
  FROM `{dataset}.infusiondrug` i
  JOIN `{dataset}.patient` p USING (patientunitstayid)
  GROUP BY p.hospitalid
  HAVING COUNT(*) >= {int(interface['minimum_all_infusion_rows'])}
     AND COUNT(DISTINCT i.patientunitstayid) >= {int(interface['minimum_all_infusion_stays'])}
),
first_units AS (
  SELECT
    p.patientunitstayid,
    p.patienthealthsystemstayid,
    p.uniquepid,
    p.hospitalid,
    p.unitdischargeoffset,
    p.unittype,
    p.admissionweight,
    p.gender,
    CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END AS age_numeric,
    h.hospitalid IS NOT NULL AS interface_qualified
  FROM `{dataset}.patient` p
  LEFT JOIN interface_hospitals h USING (hospitalid)
  WHERE p.unitvisitnumber = 1
    AND CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END >= 18
),
insulin_raw AS (
  SELECT
    i.patientunitstayid,
    i.infusionoffset AS event_offset,
    TRIM(i.drugname) AS drugname,
    SAFE_CAST(
      REGEXP_EXTRACT(TRIM(i.drugrate), r'[-+]?[0-9]*\\.?[0-9]+') AS FLOAT64
    ) AS parsed_drug_rate,
    i.infusionrate AS parsed_infusion_rate,
    REGEXP_CONTAINS(LOWER(COALESCE(i.drugrate, '')), r'off|stop|hold|paused')
      AS explicit_nonpositive
  FROM `{dataset}.infusiondrug` i
  WHERE REGEXP_CONTAINS(LOWER(COALESCE(i.drugname, '')), r'{include}')
    AND NOT REGEXP_CONTAINS(LOWER(COALESCE(i.drugname, '')), r'{exclude}')
),
insulin_rows AS (
  SELECT
    *,
    (COALESCE(parsed_drug_rate, -1) > 0
      OR COALESCE(parsed_infusion_rate, -1) > 0) AS is_positive,
    (parsed_drug_rate IS NOT NULL OR parsed_infusion_rate IS NOT NULL
      OR explicit_nonpositive) AS is_determined
  FROM insulin_raw
),
insulin_states AS (
  SELECT
    patientunitstayid,
    event_offset,
    LOGICAL_OR(is_positive) AS is_positive
  FROM insulin_rows
  WHERE is_determined
  GROUP BY patientunitstayid, event_offset
),
positive_insulin AS (
  SELECT patientunitstayid, event_offset
  FROM insulin_states
  WHERE is_positive
),
glucose_unioned AS (
  SELECT
    patientunitstayid,
    labresultoffset AS event_offset,
    CAST(labresult AS FLOAT64) AS glucose_value,
    'lab' AS source
  FROM `{dataset}.lab`
  WHERE LOWER(TRIM(labname)) IN ('glucose', 'bedside glucose')
    AND labresult BETWEEN {float(glucose_min)} AND {float(glucose_max)}
  UNION ALL
  SELECT
    patientunitstayid,
    nursingchartoffset AS event_offset,
    SAFE_CAST(
      REGEXP_EXTRACT(TRIM(nursingchartvalue), r'[-+]?[0-9]*\\.?[0-9]+') AS FLOAT64
    ) AS glucose_value,
    'nursecharting' AS source
  FROM `{dataset}.nursecharting`
  WHERE LOWER(TRIM(nursingchartcelltypevallabel)) = 'bedside glucose'
),
glucose_events AS (
{glucose_event_select}
),
entry_glucose AS (
  SELECT
    f.patientunitstayid,
    g.grid_minutes,
    g.landmark_minutes,
    ARRAY_AGG(
      STRUCT(e.event_offset AS event_offset, e.glucose_value AS glucose_value)
      ORDER BY e.event_offset DESC LIMIT 1
    )[OFFSET(0)].glucose_value AS last_entry_glucose,
    COUNT(*) AS entry_glucose_rows
  FROM first_units f
  CROSS JOIN grid_specs g
  JOIN glucose_events e USING (patientunitstayid)
  WHERE e.event_offset >= 0
    AND e.event_offset < g.landmark_minutes
    AND f.unitdischargeoffset > g.landmark_minutes
  GROUP BY f.patientunitstayid, g.grid_minutes, g.landmark_minutes
),
prior_iv AS (
  SELECT
    f.patientunitstayid,
    g.grid_minutes,
    COUNT(*) AS prior_positive_iv_rows
  FROM first_units f
  CROSS JOIN grid_specs g
  JOIN positive_insulin i USING (patientunitstayid)
  WHERE i.event_offset >= 0 AND i.event_offset < g.landmark_minutes
  GROUP BY f.patientunitstayid, g.grid_minutes
),
diabetes_history AS (
  SELECT
    f.patientunitstayid,
    g.grid_minutes,
    COUNT(*) AS diabetes_history_rows
  FROM first_units f
  CROSS JOIN grid_specs g
  JOIN `{dataset}.pasthistory` h USING (patientunitstayid)
  WHERE h.pasthistoryoffset < g.landmark_minutes
    AND REGEXP_CONTAINS(
      LOWER(CONCAT(COALESCE(h.pasthistorypath, ''), '|', COALESCE(h.pasthistoryvalue, ''))),
      r'insulin dependent diabetes|non-insulin dependent diabetes'
    )
  GROUP BY f.patientunitstayid, g.grid_minutes
),
home_insulin AS (
  SELECT
    f.patientunitstayid,
    g.grid_minutes,
    COUNT(*) AS home_insulin_rows
  FROM first_units f
  CROSS JOIN grid_specs g
  JOIN `{dataset}.admissiondrug` a USING (patientunitstayid)
  WHERE a.drugoffset < g.landmark_minutes
    AND REGEXP_CONTAINS(LOWER(COALESCE(a.drugname, '')), r'insulin')
    AND NOT REGEXP_CONTAINS(LOWER(COALESCE(a.drugname, '')), r'supply|syringe|needle')
  GROUP BY f.patientunitstayid, g.grid_minutes
),
eligible AS (
  SELECT
    f.*,
    e.grid_minutes,
    e.landmark_minutes,
    e.last_entry_glucose,
    e.entry_glucose_rows,
    COALESCE(i.prior_positive_iv_rows, 0) > 0 AS prior_positive_iv,
    COALESCE(d.diabetes_history_rows, 0) > 0 AS prior_diabetes,
    COALESCE(a.home_insulin_rows, 0) > 0 AS home_insulin
  FROM first_units f
  JOIN entry_glucose e USING (patientunitstayid)
  LEFT JOIN prior_iv i USING (patientunitstayid, grid_minutes)
  LEFT JOIN diabetes_history d USING (patientunitstayid, grid_minutes)
  LEFT JOIN home_insulin a USING (patientunitstayid, grid_minutes)
  WHERE f.unitdischargeoffset > e.landmark_minutes
    AND (
      e.last_entry_glucose >= 140
      OR COALESCE(i.prior_positive_iv_rows, 0) > 0
      OR COALESCE(d.diabetes_history_rows, 0) > 0
      OR COALESCE(a.home_insulin_rows, 0) > 0
    )
),
decision_rows AS (
  SELECT
    e.*,
    d.decision_offset,
    d.decision_index
  FROM eligible e
  JOIN decision_specs d USING (grid_minutes, landmark_minutes)
  WHERE e.unitdischargeoffset > d.decision_offset
),
action_joined AS (
  SELECT
    d.patientunitstayid,
    d.hospitalid,
    d.grid_minutes,
    d.decision_offset,
    d.decision_index,
    COUNTIF(
      s.event_offset >= d.decision_offset
      AND s.event_offset < LEAST(
        d.decision_offset + d.grid_minutes, d.unitdischargeoffset
      )
      AND s.is_positive
    ) > 0 AS event_in_window,
    COALESCE(
      (ARRAY_AGG(
        IF(
          s.event_offset < d.decision_offset,
          STRUCT(s.event_offset AS event_offset, s.is_positive AS is_positive),
          NULL
        ) IGNORE NULLS ORDER BY s.event_offset DESC LIMIT 1
      )[SAFE_OFFSET(0)]).is_positive,
      FALSE
    ) AS positive_at_start_locf
  FROM decision_rows d
  LEFT JOIN insulin_states s
    ON d.patientunitstayid = s.patientunitstayid
   AND s.event_offset >= d.decision_offset - {locf}
   AND s.event_offset < LEAST(
     d.decision_offset + d.grid_minutes, d.unitdischargeoffset
   )
  WHERE d.interface_qualified
  GROUP BY
    d.patientunitstayid, d.hospitalid, d.grid_minutes,
    d.decision_offset, d.decision_index
),
actions AS (
  SELECT
    *,
    event_in_window OR positive_at_start_locf AS locf_6h
  FROM action_joined
)
""".strip()


def build_queries(config: dict[str, Any]) -> dict[str, str]:
    dataset = str(config["dataset"])
    ctes = base_ctes(config)
    hospital_rows = int(config["thresholds"]["hospital_minimum_stage_rows"])
    hospital_cell = int(config["thresholds"]["hospital_minimum_action_cell"])
    recent = int(config["history_windows_minutes"]["recent"])
    laboratory = int(config["history_windows_minutes"]["laboratory"])
    creatinine_min, creatinine_max = config["valid_ranges"]["creatinine_mg_dl"]
    potassium_min, potassium_max = config["valid_ranges"]["potassium_mmol_l"]
    lactate_min, lactate_max = config["valid_ranges"]["lactate_mmol_l"]
    use_aperiodic_map = "vitalaperiodic.noninvasivemean" in config.get(
        "map_history_sources", []
    )
    periodic_vital_cte = f"""
periodic_vital_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(v.heartrate BETWEEN 20 AND 260) > 0 AS heart_rate_observed,
    COUNTIF(v.systemicmean BETWEEN 20 AND 220) > 0 AS periodic_map_observed,
    COUNTIF(v.respiration BETWEEN 1 AND 80) > 0 AS respiratory_rate_observed,
    COUNTIF(v.sao2 BETWEEN 20 AND 100) > 0 AS spo2_observed
  FROM decision_rows d
  LEFT JOIN `{dataset}.vitalperiodic` v
    ON d.patientunitstayid = v.patientunitstayid
   AND v.observationoffset >= GREATEST(0, d.decision_offset - {recent})
   AND v.observationoffset < d.decision_offset
  WHERE d.interface_qualified
  GROUP BY d.grid_minutes, d.decision_index, d.patientunitstayid
)""".strip()
    if use_aperiodic_map:
        vital_history_ctes = periodic_vital_cte + f""",
aperiodic_map_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(a.noninvasivemean BETWEEN 20 AND 220) > 0 AS aperiodic_map_observed
  FROM decision_rows d
  LEFT JOIN `{dataset}.vitalaperiodic` a
    ON d.patientunitstayid = a.patientunitstayid
   AND a.observationoffset >= GREATEST(0, d.decision_offset - {recent})
   AND a.observationoffset < d.decision_offset
  WHERE d.interface_qualified
  GROUP BY d.grid_minutes, d.decision_index, d.patientunitstayid
),
vital_history AS (
  SELECT
    p.grid_minutes, p.decision_index, p.patientunitstayid,
    p.heart_rate_observed,
    p.periodic_map_observed OR a.aperiodic_map_observed AS map_observed,
    p.respiratory_rate_observed,
    p.spo2_observed
  FROM periodic_vital_history p
  JOIN aperiodic_map_history a
    USING (grid_minutes, decision_index, patientunitstayid)
)"""
    else:
        vital_history_ctes = periodic_vital_cte + """,
vital_history AS (
  SELECT
    grid_minutes, decision_index, patientunitstayid,
    heart_rate_observed,
    periodic_map_observed AS map_observed,
    respiratory_rate_observed,
    spo2_observed
  FROM periodic_vital_history
)"""

    queries: dict[str, str] = {}
    queries["action_timing"] = f"""
WITH {ctes},
valid_state_gaps AS (
  SELECT
    s.patientunitstayid,
    s.event_offset,
    s.event_offset - LAG(s.event_offset) OVER (
      PARTITION BY s.patientunitstayid ORDER BY s.event_offset
    ) AS gap_minutes
  FROM insulin_states s
  JOIN first_units f USING (patientunitstayid)
  WHERE s.event_offset >= 0 AND s.event_offset < f.unitdischargeoffset
),
interface_summary AS (
  SELECT
    COUNT(*) AS qualified_hospitals
  FROM interface_hospitals
)
SELECT
  COUNT(*) AS mapped_candidate_rows,
  COUNTIF(r.is_determined) AS status_determinable_rows,
  SAFE_DIVIDE(COUNTIF(r.is_determined), COUNT(*)) AS status_determinability,
  COUNTIF(r.is_positive) AS positive_rows,
  COUNT(DISTINCT IF(r.is_positive, r.patientunitstayid, NULL)) AS positive_stays,
  COUNT(DISTINCT IF(r.is_positive, p.hospitalid, NULL)) AS positive_hospitals,
  ANY_VALUE(q.qualified_hospitals) AS interface_qualified_hospitals,
  COUNTIF(g.gap_minutes IS NOT NULL) AS evaluable_gaps,
  APPROX_QUANTILES(IF(g.gap_minutes >= 0, g.gap_minutes, NULL), 100)[OFFSET(50)]
    AS gap_p50_minutes,
  APPROX_QUANTILES(IF(g.gap_minutes >= 0, g.gap_minutes, NULL), 100)[OFFSET(90)]
    AS gap_p90_minutes,
  APPROX_QUANTILES(IF(g.gap_minutes >= 0, g.gap_minutes, NULL), 100)[OFFSET(95)]
    AS gap_p95_minutes,
  APPROX_QUANTILES(IF(g.gap_minutes >= 0, g.gap_minutes, NULL), 100)[OFFSET(99)]
    AS gap_p99_minutes,
  SAFE_DIVIDE(COUNTIF(g.gap_minutes BETWEEN 0 AND 360), COUNTIF(g.gap_minutes IS NOT NULL))
    AS gap_fraction_le_360
FROM insulin_rows r
JOIN `{dataset}.patient` p USING (patientunitstayid)
LEFT JOIN valid_state_gaps g
  ON r.patientunitstayid = g.patientunitstayid AND r.event_offset = g.event_offset
CROSS JOIN interface_summary q
""".strip()

    queries["cohort_grid_summary"] = f"""
WITH {ctes},
actions_by_stay AS (
  SELECT
    grid_minutes,
    patientunitstayid,
    COUNT(*) AS visible_decisions,
    COUNTIF(event_in_window) AS event_actions,
    COUNTIF(locf_6h) AS locf_actions
  FROM actions
  GROUP BY grid_minutes, patientunitstayid
),
primary_cohort AS (
  SELECT * FROM eligible WHERE interface_qualified
)
SELECT
  e.grid_minutes,
  COUNT(*) AS eligible_stays,
  COUNT(DISTINCT e.hospitalid) AS hospitals,
  COUNTIF(e.unitdischargeoffset >= 1440) AS retained_hour24_stays,
  SAFE_DIVIDE(COUNTIF(e.unitdischargeoffset >= 1440), COUNT(*)) AS retained_hour24_fraction,
  COUNTIF(e.last_entry_glucose >= 140) AS eligible_by_hyperglycemia,
  COUNTIF(e.prior_positive_iv) AS eligible_by_prior_iv,
  COUNTIF(e.prior_diabetes) AS eligible_by_diabetes_history,
  COUNTIF(e.home_insulin) AS eligible_by_home_insulin,
  COUNTIF(a.visible_decisions >= 2) AS stays_with_multiple_visible_decisions,
  COUNTIF(a.event_actions > 0 AND a.event_actions < a.visible_decisions)
    AS event_in_window_switching_stays,
  COUNTIF(a.locf_actions > 0 AND a.locf_actions < a.visible_decisions)
    AS locf_6h_switching_stays,
  AVG(a.visible_decisions) AS mean_visible_decisions
FROM primary_cohort e
LEFT JOIN actions_by_stay a USING (grid_minutes, patientunitstayid)
GROUP BY e.grid_minutes
ORDER BY e.grid_minutes
""".strip()

    queries["stage_action_support"] = f"""
WITH {ctes},
actions_long AS (
  SELECT
    grid_minutes, decision_index, decision_offset, patientunitstayid, hospitalid,
    'event_in_window' AS action_definition, event_in_window AS action
  FROM actions
  UNION ALL
  SELECT
    grid_minutes, decision_index, decision_offset, patientunitstayid, hospitalid,
    'locf_6h' AS action_definition, locf_6h AS action
  FROM actions
),
hospital_cells AS (
  SELECT
    grid_minutes, decision_index, decision_offset, action_definition, hospitalid,
    COUNT(*) AS stage_rows,
    COUNTIF(action) AS treated_rows,
    COUNTIF(NOT action) AS untreated_rows
  FROM actions_long
  GROUP BY grid_minutes, decision_index, decision_offset, action_definition, hospitalid
),
stage_hospitals AS (
  SELECT
    grid_minutes, decision_index, decision_offset, action_definition,
    COUNT(*) AS hospitals_with_rows,
    COUNTIF(
      stage_rows >= {hospital_rows}
      AND treated_rows >= {hospital_cell}
      AND untreated_rows >= {hospital_cell}
    ) AS evaluable_hospitals
  FROM hospital_cells
  GROUP BY grid_minutes, decision_index, decision_offset, action_definition
),
stage_counts AS (
  SELECT
    grid_minutes, decision_index, decision_offset, action_definition,
    COUNT(*) AS at_risk_rows,
    COUNTIF(action) AS treated_rows,
    COUNTIF(NOT action) AS untreated_rows,
    AVG(CAST(action AS INT64)) AS action_rate
  FROM actions_long
  GROUP BY grid_minutes, decision_index, decision_offset, action_definition
)
SELECT s.*, h.hospitals_with_rows, h.evaluable_hospitals
FROM stage_counts s
JOIN stage_hospitals h
  USING (grid_minutes, decision_index, decision_offset, action_definition)
ORDER BY grid_minutes, action_definition, decision_index
""".strip()

    queries["history_coverage"] = f"""
WITH {ctes},
lab_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(
      LOWER(TRIM(l.labname)) = 'creatinine'
      AND l.labresult BETWEEN {float(creatinine_min)} AND {float(creatinine_max)}
    ) > 0 AS creatinine_observed,
    COUNTIF(
      LOWER(TRIM(l.labname)) = 'potassium'
      AND l.labresult BETWEEN {float(potassium_min)} AND {float(potassium_max)}
    ) > 0 AS potassium_observed,
    COUNTIF(
      LOWER(TRIM(l.labname)) = 'lactate'
      AND l.labresult BETWEEN {float(lactate_min)} AND {float(lactate_max)}
    ) > 0 AS lactate_observed
  FROM decision_rows d
  LEFT JOIN `{dataset}.lab` l
    ON d.patientunitstayid = l.patientunitstayid
   AND l.labresultoffset >= GREATEST(0, d.decision_offset - {laboratory})
   AND l.labresultoffset < d.decision_offset
   AND LOWER(TRIM(l.labname)) IN ('creatinine', 'potassium', 'lactate')
  WHERE d.interface_qualified
  GROUP BY d.grid_minutes, d.decision_index, d.patientunitstayid
),
glucose_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNT(e.event_offset) > 0 AS recent_glucose_observed
  FROM decision_rows d
  LEFT JOIN glucose_events e
    ON d.patientunitstayid = e.patientunitstayid
   AND e.event_offset >= GREATEST(0, d.decision_offset - {recent})
   AND e.event_offset < d.decision_offset
  WHERE d.interface_qualified
  GROUP BY d.grid_minutes, d.decision_index, d.patientunitstayid
),
{vital_history_ctes},
nutrition_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(i.cellvaluenumeric > 0) > 0 AS positive_nutrition_observed
  FROM decision_rows d
  LEFT JOIN `{dataset}.intakeoutput` i
    ON d.patientunitstayid = i.patientunitstayid
   AND i.intakeoutputoffset >= GREATEST(0, d.decision_offset - {recent})
   AND i.intakeoutputoffset < d.decision_offset
   AND REGEXP_CONTAINS(LOWER(COALESCE(i.cellpath, '')), r'\\|nutrition \\(ml\\)\\|')
  WHERE d.interface_qualified
  GROUP BY d.grid_minutes, d.decision_index, d.patientunitstayid
)
SELECT
  d.grid_minutes,
  d.decision_index,
  d.decision_offset,
  COUNT(*) AS at_risk_rows,
  AVG(CAST(g.recent_glucose_observed AS INT64)) AS recent_glucose_coverage,
  AVG(CAST(l.creatinine_observed AS INT64)) AS creatinine_coverage,
  AVG(CAST(l.potassium_observed AS INT64)) AS potassium_coverage,
  AVG(CAST(l.lactate_observed AS INT64)) AS lactate_coverage,
  AVG(CAST(v.heart_rate_observed AS INT64)) AS heart_rate_coverage,
  AVG(CAST(v.map_observed AS INT64)) AS map_coverage,
  AVG(CAST(v.respiratory_rate_observed AS INT64)) AS respiratory_rate_coverage,
  AVG(CAST(v.spo2_observed AS INT64)) AS spo2_coverage,
  AVG(CAST(n.positive_nutrition_observed AS INT64)) AS positive_nutrition_record_fraction
FROM decision_rows d
JOIN glucose_history g USING (grid_minutes, decision_index, patientunitstayid)
JOIN lab_history l USING (grid_minutes, decision_index, patientunitstayid)
JOIN vital_history v USING (grid_minutes, decision_index, patientunitstayid)
JOIN nutrition_history n USING (grid_minutes, decision_index, patientunitstayid)
WHERE d.interface_qualified
GROUP BY d.grid_minutes, d.decision_index, d.decision_offset
ORDER BY d.grid_minutes, d.decision_index
""".strip()
    return queries


def validate_query_scope(queries: dict[str, str], config: dict[str, Any]) -> None:
    if config["outcome_columns_used"]:
        raise AssertionError("Outcome columns must remain empty")
    for name, sql in queries.items():
        lower = sql.lower()
        for token in FORBIDDEN_OUTCOME_SQL_TOKENS:
            if token in lower:
                raise AssertionError(f"Outcome token in {name}: {token}")


def write_csv(path: Path, field_names: list[str], rows: list[dict[str, Any]]) -> None:
    forbidden = FORBIDDEN_OUTPUT_COLUMNS.intersection(name.lower() for name in field_names)
    if forbidden:
        raise AssertionError(f"Forbidden output fields: {sorted(forbidden)}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(rows)


def _number(value: Any) -> float:
    return float(value) if value is not None else float("nan")


def evaluate_gate(
    config: dict[str, Any], results: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    timing = results["action_timing"][0]
    cohorts = {int(row["grid_minutes"]): row for row in results["cohort_grid_summary"]}
    stages = results["stage_action_support"]
    histories = results["history_coverage"]
    primary_grid = 360
    primary_event = [
        row
        for row in stages
        if int(row["grid_minutes"]) == primary_grid
        and row["action_definition"] == "event_in_window"
    ]
    primary_locf = {
        int(row["decision_index"]): row
        for row in stages
        if int(row["grid_minutes"]) == primary_grid
        and row["action_definition"] == "locf_6h"
    }
    primary_history = [
        row for row in histories if int(row["grid_minutes"]) == primary_grid
    ]
    event_denominators = {
        (int(row["grid_minutes"]), int(row["decision_index"])): int(
            row["at_risk_rows"]
        )
        for row in stages
        if row["action_definition"] == "event_in_window"
    }
    locf_denominators = {
        (int(row["grid_minutes"]), int(row["decision_index"])): int(
            row["at_risk_rows"]
        )
        for row in stages
        if row["action_definition"] == "locf_6h"
    }
    history_denominators = {
        (int(row["grid_minutes"]), int(row["decision_index"])): int(
            row["at_risk_rows"]
        )
        for row in histories
    }
    stage_zero_denominators = {
        grid: count
        for (grid, stage), count in event_denominators.items()
        if stage == 0
    }
    cohort_denominators = {
        grid: int(row["eligible_stays"]) for grid, row in cohorts.items()
    }
    denominator_alignment = {
        "event_equals_locf": event_denominators == locf_denominators,
        "event_equals_history": event_denominators == history_denominators,
        "stage_zero_equals_cohort": stage_zero_denominators == cohort_denominators,
    }
    expected_primary_stages = len(config["grids"]["360"]["decisions"])
    stage_checks = []
    rate_differences = []
    for row in primary_event:
        locf = primary_locf[int(row["decision_index"])]
        rate_difference = abs(_number(row["action_rate"]) - _number(locf["action_rate"]))
        rate_differences.append(rate_difference)
        stage_checks.append(
            {
                "decision_index": int(row["decision_index"]),
                "treated_pass": int(row["treated_rows"]) >= int(thresholds["minimum_stage_treated"]),
                "untreated_pass": int(row["untreated_rows"]) >= int(thresholds["minimum_stage_untreated"]),
                "action_rate_pass": (
                    float(thresholds["minimum_stage_action_rate"])
                    <= _number(row["action_rate"])
                    <= float(thresholds["maximum_stage_action_rate"])
                ),
                "hospital_support_pass": int(row["evaluable_hospitals"])
                >= int(thresholds["minimum_evaluable_hospitals"]),
                "event_vs_locf_rate_difference": rate_difference,
            }
        )
    history_checks = []
    for row in primary_history:
        history_checks.append(
            {
                "decision_index": int(row["decision_index"]),
                "recent_glucose_pass": _number(row["recent_glucose_coverage"])
                >= float(thresholds["minimum_recent_glucose_coverage"]),
                "creatinine_pass": _number(row["creatinine_coverage"])
                >= float(thresholds["minimum_creatinine_coverage"]),
                "potassium_pass": _number(row["potassium_coverage"])
                >= float(thresholds["minimum_potassium_coverage"]),
                "heart_rate_pass": _number(row["heart_rate_coverage"])
                >= float(thresholds["minimum_vital_coverage"]),
                "map_pass": _number(row["map_coverage"])
                >= float(thresholds["minimum_vital_coverage"]),
                "respiratory_rate_pass": _number(row["respiratory_rate_coverage"])
                >= float(thresholds["minimum_vital_coverage"]),
                "spo2_pass": _number(row["spo2_coverage"])
                >= float(thresholds["minimum_vital_coverage"]),
            }
        )
    cohort = cohorts.get(primary_grid, {})
    checks = {
        "source_status_determinability": _number(timing["status_determinability"])
        >= 0.95,
        "primary_cohort_size": int(cohort.get("eligible_stays", 0))
        >= int(thresholds["minimum_primary_landmark_stays"]),
        "hour24_retention": _number(cohort.get("retained_hour24_fraction"))
        >= float(thresholds["minimum_hour24_retention"]),
        "switching_stays": int(cohort.get("event_in_window_switching_stays", 0))
        >= int(thresholds["minimum_switching_stays"]),
        "primary_stage_count_complete": len(primary_event) == expected_primary_stages,
        "all_primary_stage_support": len(primary_event) == expected_primary_stages
        and all(
            row["treated_pass"]
            and row["untreated_pass"]
            and row["action_rate_pass"]
            and row["hospital_support_pass"]
            for row in stage_checks
        ),
        "event_vs_locf_timing_stability": len(rate_differences)
        == expected_primary_stages
        and max(rate_differences, default=float("inf"))
        <= float(config["maximum_action_rate_difference_event_vs_locf"]),
        "history_coverage": len(history_checks) == expected_primary_stages
        and all(all(value for key, value in row.items() if key.endswith("_pass")) for row in history_checks),
        "exact_denominator_alignment": (
            not bool(config.get("require_exact_denominator_alignment", False))
            or all(denominator_alignment.values())
        ),
    }
    return {
        "integrity_prerequisite": True,
        "treatment_version": config["treatment_version"],
        "original_any_insulin_mapping_gate_pass": False,
        "checks": checks,
        "stage_checks": stage_checks,
        "history_checks": history_checks,
        "denominator_alignment": denominator_alignment,
        "maximum_event_vs_locf_action_rate_difference": max(rate_differences, default=None),
        "iv_grid_feasibility_gate_pass": all(checks.values()),
        "mimic_iv_action_rerun_required_before_external_effect": True,
        "clinical_effect_gate_open": False,
        "continuous_glycemia_gate_open": False,
        "policy_gate_open": False,
    }


def run(config_path: Path) -> dict[str, Any]:
    from google.cloud import bigquery

    config = load_json(config_path)
    queries = build_queries(config)
    validate_query_scope(queries, config)
    output_root = PROJECT_ROOT / str(config["output_directory"])
    sql_root = output_root / "sql"
    output_root.mkdir(parents=True, exist_ok=True)
    sql_root.mkdir(parents=True, exist_ok=True)
    client = bigquery.Client(project=str(config["billing_project"]))
    results: dict[str, list[dict[str, Any]]] = {}
    query_audit: list[dict[str, Any]] = []
    start = time.monotonic()
    for name, sql in queries.items():
        sql_path = sql_root / f"{name}.sql"
        sql_path.write_text(sql + "\n", encoding="utf-8")
        job = client.query(sql)
        iterator = job.result()
        fields = [field.name for field in iterator.schema]
        rows = [dict(row.items()) for row in iterator]
        write_csv(output_root / f"{name}.csv", fields, rows)
        results[name] = rows
        query_audit.append(
            {
                "query": name,
                "job_id": job.job_id,
                "rows_returned": len(rows),
                "total_bytes_processed": int(job.total_bytes_processed or 0),
                "total_bytes_billed": int(job.total_bytes_billed or 0),
                "cache_hit": bool(job.cache_hit),
                "sql_sha256": sha256_file(sql_path),
                "output_sha256": sha256_file(output_root / f"{name}.csv"),
                "output_columns": fields,
            }
        )
        print(f"{name}: rows={len(rows)} bytes={int(job.total_bytes_processed or 0)}", flush=True)

    all_columns = {
        str(column).lower()
        for audit in query_audit
        for column in audit["output_columns"]
    }
    required = set(queries)
    completed = set(results)
    integrity = {
        "expected_queries": len(required),
        "completed_queries": len(completed),
        "missing_queries": sorted(required - completed),
        "all_results_nonempty": all(results[name] for name in required),
        "forbidden_output_columns_present": sorted(
            FORBIDDEN_OUTPUT_COLUMNS.intersection(all_columns)
        ),
        "patient_level_identifiers_persisted": False,
        "outcome_columns_used": list(config["outcome_columns_used"]),
    }
    integrity["all_integrity_checks_pass"] = (
        required == completed
        and integrity["all_results_nonempty"]
        and not integrity["forbidden_output_columns_present"]
        and not integrity["outcome_columns_used"]
    )
    if not integrity["all_integrity_checks_pass"]:
        raise AssertionError(f"Integrity failure: {integrity}")
    gate = evaluate_gate(config, results)
    gate["integrity_prerequisite"] = True
    (output_root / "iv_grid_integrity.json").write_text(
        json.dumps(integrity, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "iv_grid_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - start,
        "billing_project": config["billing_project"],
        "dataset": config["dataset"],
        "query_audit": query_audit,
        "input_sha256": {
            str(config_path.relative_to(PROJECT_ROOT)): sha256_file(config_path),
            str(config.get("mapping_contract", "EICU_IV_INSULIN_ACTION_MAPPING.md")): sha256_file(
                PROJECT_ROOT
                / str(config.get("mapping_contract", "EICU_IV_INSULIN_ACTION_MAPPING.md"))
            ),
            "scripts/audit_eicu_iv_insulin_grid.py": sha256_file(Path(__file__).resolve()),
        },
        "patient_level_outputs_persisted": False,
        "outcome_columns_used": [],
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
        default=PROJECT_ROOT / "configs/eicu_iv_insulin_grid_feasibility_v1_1.json",
    )
    return parser.parse_args()


def main() -> None:
    result = run(parse_args().config.resolve())
    print(json.dumps(result["gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
