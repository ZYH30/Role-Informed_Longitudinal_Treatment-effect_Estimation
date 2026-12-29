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
  WHERE d.grid_minutes = 360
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
    COUNTIF(g.event_offset >= GREATEST(0, d.decision_offset - 360))
      AS glucose_recent_count,
    AVG(IF(g.event_offset >= GREATEST(0, d.decision_offset - 360), g.glucose_value, NULL))
      AS glucose_recent_mean,
    MIN(IF(g.event_offset >= GREATEST(0, d.decision_offset - 360), g.glucose_value, NULL))
      AS glucose_recent_min,
    MAX(IF(g.event_offset >= GREATEST(0, d.decision_offset - 360), g.glucose_value, NULL))
      AS glucose_recent_max,
    STDDEV_SAMP(IF(g.event_offset >= GREATEST(0, d.decision_offset - 360), g.glucose_value, NULL))
      AS glucose_recent_sd,
    COUNTIF(
      g.event_offset >= GREATEST(0, d.decision_offset - 360)
      AND REGEXP_CONTAINS(COALESCE(g.sources, ''), r'lab')
    ) AS glucose_recent_lab_count,
    COUNTIF(
      g.event_offset >= GREATEST(0, d.decision_offset - 360)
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
  FROM `physionet-data.eicu_crd.lab`
  WHERE
    (LOWER(TRIM(labname)) = 'creatinine'
      AND labresult BETWEEN 0.1 AND 30.0)
    OR (LOWER(TRIM(labname)) = 'potassium'
      AND labresult BETWEEN 1.0 AND 10.0)
    OR (LOWER(TRIM(labname)) = 'lactate'
      AND labresult BETWEEN 0.1 AND 40.0)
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
   AND l.event_offset >= GREATEST(0, d.decision_offset - 1440)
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
  LEFT JOIN `physionet-data.eicu_crd.vitalperiodic` v
    ON d.patientunitstayid = v.patientunitstayid
   AND v.observationoffset >= GREATEST(0, d.decision_offset - 360)
   AND v.observationoffset < d.decision_offset
  GROUP BY d.patientunitstayid, d.decision_index
),
map_unioned AS (
  SELECT patientunitstayid, observationoffset AS event_offset,
    CAST(systemicmean AS FLOAT64) AS map_value
  FROM `physionet-data.eicu_crd.vitalperiodic`
  WHERE systemicmean BETWEEN 20 AND 220
  UNION ALL
  SELECT patientunitstayid, observationoffset AS event_offset,
    CAST(noninvasivemean AS FLOAT64) AS map_value
  FROM `physionet-data.eicu_crd.vitalaperiodic`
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
   AND m.event_offset >= GREATEST(0, d.decision_offset - 360)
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
  LEFT JOIN `physionet-data.eicu_crd.intakeoutput` i
    ON d.patientunitstayid = i.patientunitstayid
   AND i.intakeoutputoffset >= GREATEST(0, d.decision_offset - 360)
   AND i.intakeoutputoffset < d.decision_offset
   AND REGEXP_CONTAINS(LOWER(COALESCE(i.cellpath, '')), r'\|nutrition \(ml\)\|')
  GROUP BY d.patientunitstayid, d.decision_index
),
final_panel AS (
  SELECT
    TO_HEX(SHA256(CONCAT('dynamic-rite-eicu-strict-iv-v1:stay:', CAST(d.patientunitstayid AS STRING))))
      AS stay_key,
    TO_HEX(SHA256(CONCAT('dynamic-rite-eicu-strict-iv-v1:healthsystem:', CAST(d.patienthealthsystemstayid AS STRING))))
      AS healthsystem_key,
    TO_HEX(SHA256(CONCAT('dynamic-rite-eicu-strict-iv-v1:patient:', CAST(d.uniquepid AS STRING))))
      AS patient_key,
    TO_HEX(SHA256(CONCAT('dynamic-rite-eicu-strict-iv-v1:hospital:', CAST(d.hospitalid AS STRING))))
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
