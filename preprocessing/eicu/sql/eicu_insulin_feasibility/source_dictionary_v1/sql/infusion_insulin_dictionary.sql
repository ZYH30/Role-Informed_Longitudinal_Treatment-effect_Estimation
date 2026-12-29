WITH candidates AS (
  SELECT
    TRIM(i.drugname) AS concept_name,
    i.infusionoffset AS event_offset,
    SAFE_CAST(
      REGEXP_EXTRACT(TRIM(i.drugrate), r'[-+]?[0-9]*\.?[0-9]+') AS FLOAT64
    ) AS parsed_drug_rate,
    i.infusionrate AS parsed_infusion_rate,
    REGEXP_CONTAINS(LOWER(COALESCE(i.drugrate, '')), r'off|stop|hold|paused')
      AS explicit_nonpositive,
    i.patientunitstayid,
    p.hospitalid
  FROM `physionet-data.eicu_crd.infusiondrug` i
  JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
  WHERE REGEXP_CONTAINS(LOWER(COALESCE(i.drugname, '')), r'insulin')
)
SELECT
  'infusiondrug' AS source_table,
  'candidate_actual_continuous_infusion' AS source_semantics,
  concept_name,
  COUNT(*) AS row_count,
  COUNT(DISTINCT patientunitstayid) AS stays,
  COUNT(DISTINCT hospitalid) AS hospitals,
  MIN(event_offset) AS minimum_offset,
  MAX(event_offset) AS maximum_offset,
  COUNTIF(COALESCE(parsed_drug_rate, parsed_infusion_rate) IS NOT NULL
          OR explicit_nonpositive) AS positive_status_determinable_rows,
  COUNTIF(COALESCE(parsed_drug_rate, -1) > 0
          OR COALESCE(parsed_infusion_rate, -1) > 0) AS candidate_positive_rows,
  COUNTIF(
    NOT (COALESCE(parsed_drug_rate, -1) > 0
         OR COALESCE(parsed_infusion_rate, -1) > 0)
    AND (parsed_drug_rate = 0 OR parsed_infusion_rate = 0 OR explicit_nonpositive)
  ) AS candidate_nonpositive_rows,
  COUNTIF(parsed_drug_rate < 0 OR parsed_infusion_rate < 0) AS negative_rate_rows,
  SAFE_DIVIDE(
    COUNTIF(COALESCE(parsed_drug_rate, parsed_infusion_rate) IS NOT NULL
            OR explicit_nonpositive), COUNT(*)
  ) AS positive_status_determinability
FROM candidates
GROUP BY concept_name
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, concept_name
LIMIT 1000
