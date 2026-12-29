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
    ROUND(glucose_value, 3) AS glucose_value,
    STRING_AGG(DISTINCT source ORDER BY source) AS sources
  FROM glucose_unioned
  WHERE glucose_value BETWEEN 10.0 AND 1000.0
  GROUP BY patientunitstayid, event_offset, ROUND(glucose_value, 3)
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
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
LEFT JOIN valid_state_gaps g
  ON r.patientunitstayid = g.patientunitstayid AND r.event_offset = g.event_offset
CROSS JOIN interface_summary q
