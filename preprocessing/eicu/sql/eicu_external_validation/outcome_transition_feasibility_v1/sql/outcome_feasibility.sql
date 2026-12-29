WITH grid_specs AS (
  SELECT 360 AS grid_minutes, 360 AS landmark_minutes, [360, 720, 1080] AS decision_offsets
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
  FROM `physionet-data.eicu_crd.infusiondrug` i
  JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
  GROUP BY p.hospitalid
  HAVING COUNT(*) >= 100
     AND COUNT(DISTINCT i.patientunitstayid) >= 20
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
  FROM `physionet-data.eicu_crd.patient` p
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
      REGEXP_EXTRACT(TRIM(i.drugrate), r'[-+]?[0-9]*\.?[0-9]+') AS FLOAT64
    ) AS parsed_drug_rate,
    i.infusionrate AS parsed_infusion_rate,
    REGEXP_CONTAINS(LOWER(COALESCE(i.drugrate, '')), r'off|stop|hold|paused')
      AS explicit_nonpositive
  FROM `physionet-data.eicu_crd.infusiondrug` i
  WHERE REGEXP_CONTAINS(LOWER(COALESCE(i.drugname, '')), r'insulin')
    AND NOT REGEXP_CONTAINS(LOWER(COALESCE(i.drugname, '')), r'tpn|mg/hr|unknown')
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
  FROM `physionet-data.eicu_crd.lab`
  WHERE LOWER(TRIM(labname)) IN ('glucose', 'bedside glucose')
    AND labresult BETWEEN 10.0 AND 1000.0
  UNION ALL
  SELECT
    patientunitstayid,
    nursingchartoffset AS event_offset,
    SAFE_CAST(
      REGEXP_EXTRACT(TRIM(nursingchartvalue), r'[-+]?[0-9]*\.?[0-9]+') AS FLOAT64
    ) AS glucose_value,
    'nursecharting' AS source
  FROM `physionet-data.eicu_crd.nursecharting`
  WHERE LOWER(TRIM(nursingchartcelltypevallabel)) = 'bedside glucose'
),
glucose_events AS (
SELECT
    patientunitstayid,
    event_offset,
    ROUND(AVG(glucose_value), 3) AS glucose_value,
    STRING_AGG(DISTINCT source ORDER BY source) AS sources
  FROM glucose_unioned
  WHERE glucose_value BETWEEN 10.0 AND 1000.0
  GROUP BY patientunitstayid, event_offset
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
  JOIN `physionet-data.eicu_crd.pasthistory` h USING (patientunitstayid)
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
  JOIN `physionet-data.eicu_crd.admissiondrug` a USING (patientunitstayid)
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
   AND s.event_offset >= d.decision_offset - 360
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
),
common_cohort AS (
  SELECT e.*
  FROM eligible e
  WHERE e.grid_minutes = 360
    AND e.interface_qualified
    AND (
      e.last_entry_glucose >= 140
      OR e.prior_positive_iv
      OR e.prior_diabetes
    )
),
cohort_with_outcomes AS (
  SELECT
    c.*,
    p.unitdischargestatus,
    p.hospitaldischargestatus,
    p.hospitaldischargeoffset
  FROM common_cohort c
  JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
),
followup_glucose AS (
  SELECT
    c.patientunitstayid,
    COUNTIF(g.event_offset >= 360 AND g.event_offset < 1440)
      AS followup_glucose_rows,
    MIN(IF(
      g.event_offset >= 360 AND g.event_offset < 1440,
      g.glucose_value,
      NULL
    )) AS followup_glucose_min,
    COUNTIF(
      g.event_offset >= 360
      AND g.event_offset < 1440
      AND g.glucose_value < 54.0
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
      AND c.unitdischargeoffset >= 360
      AND c.unitdischargeoffset <= 1440
    ) AS unit_death_by_horizon,
    (
      LOWER(TRIM(COALESCE(c.hospitaldischargestatus, ''))) = 'expired'
      AND c.hospitaldischargeoffset >= 360
      AND c.hospitaldischargeoffset <= 1440
    ) AS hospital_death_by_horizon
  FROM cohort_with_outcomes c
  JOIN followup_glucose f USING (patientunitstayid)
),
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
    COUNTIF(stays >= 100) AS hospitals_with_100_stays,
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
