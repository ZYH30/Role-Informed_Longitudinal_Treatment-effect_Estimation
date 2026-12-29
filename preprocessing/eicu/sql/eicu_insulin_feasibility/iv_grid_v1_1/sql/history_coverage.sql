WITH grid_specs AS (
  SELECT 240 AS grid_minutes, 240 AS landmark_minutes, [240, 480, 720, 960, 1200] AS decision_offsets
  UNION ALL
  SELECT 360 AS grid_minutes, 360 AS landmark_minutes, [360, 720, 1080] AS decision_offsets
  UNION ALL
  SELECT 720 AS grid_minutes, 720 AS landmark_minutes, [720] AS decision_offsets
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
lab_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(
      LOWER(TRIM(l.labname)) = 'creatinine'
      AND l.labresult BETWEEN 0.1 AND 30.0
    ) > 0 AS creatinine_observed,
    COUNTIF(
      LOWER(TRIM(l.labname)) = 'potassium'
      AND l.labresult BETWEEN 1.0 AND 10.0
    ) > 0 AS potassium_observed,
    COUNTIF(
      LOWER(TRIM(l.labname)) = 'lactate'
      AND l.labresult BETWEEN 0.1 AND 40.0
    ) > 0 AS lactate_observed
  FROM decision_rows d
  LEFT JOIN `physionet-data.eicu_crd.lab` l
    ON d.patientunitstayid = l.patientunitstayid
   AND l.labresultoffset >= GREATEST(0, d.decision_offset - 1440)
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
   AND e.event_offset >= GREATEST(0, d.decision_offset - 360)
   AND e.event_offset < d.decision_offset
  WHERE d.interface_qualified
  GROUP BY d.grid_minutes, d.decision_index, d.patientunitstayid
),
periodic_vital_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(v.heartrate BETWEEN 20 AND 260) > 0 AS heart_rate_observed,
    COUNTIF(v.systemicmean BETWEEN 20 AND 220) > 0 AS periodic_map_observed,
    COUNTIF(v.respiration BETWEEN 1 AND 80) > 0 AS respiratory_rate_observed,
    COUNTIF(v.sao2 BETWEEN 20 AND 100) > 0 AS spo2_observed
  FROM decision_rows d
  LEFT JOIN `physionet-data.eicu_crd.vitalperiodic` v
    ON d.patientunitstayid = v.patientunitstayid
   AND v.observationoffset >= GREATEST(0, d.decision_offset - 360)
   AND v.observationoffset < d.decision_offset
  WHERE d.interface_qualified
  GROUP BY d.grid_minutes, d.decision_index, d.patientunitstayid
),
aperiodic_map_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(a.noninvasivemean BETWEEN 20 AND 220) > 0 AS aperiodic_map_observed
  FROM decision_rows d
  LEFT JOIN `physionet-data.eicu_crd.vitalaperiodic` a
    ON d.patientunitstayid = a.patientunitstayid
   AND a.observationoffset >= GREATEST(0, d.decision_offset - 360)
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
),
nutrition_history AS (
  SELECT
    d.grid_minutes, d.decision_index, d.patientunitstayid,
    COUNTIF(i.cellvaluenumeric > 0) > 0 AS positive_nutrition_observed
  FROM decision_rows d
  LEFT JOIN `physionet-data.eicu_crd.intakeoutput` i
    ON d.patientunitstayid = i.patientunitstayid
   AND i.intakeoutputoffset >= GREATEST(0, d.decision_offset - 360)
   AND i.intakeoutputoffset < d.decision_offset
   AND REGEXP_CONTAINS(LOWER(COALESCE(i.cellpath, '')), r'\|nutrition \(ml\)\|')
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
