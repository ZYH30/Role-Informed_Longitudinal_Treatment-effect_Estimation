WITH candidates AS (
  SELECT
    TRIM(n.nursingchartcelltypecat) AS concept_category,
    TRIM(n.nursingchartcelltypevallabel) AS concept_label,
    TRIM(n.nursingchartcelltypevalname) AS concept_name,
    n.nursingchartoffset AS event_offset,
    SAFE_CAST(
      REGEXP_EXTRACT(TRIM(n.nursingchartvalue), r'[-+]?[0-9]*\.?[0-9]+') AS FLOAT64
    ) AS parsed_numeric_value,
    n.patientunitstayid,
    p.hospitalid
  FROM `physionet-data.eicu_crd.nursecharting` n
  JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
  WHERE REGEXP_CONTAINS(
    LOWER(CONCAT(
      COALESCE(n.nursingchartcelltypecat, ''), '|',
      COALESCE(n.nursingchartcelltypevallabel, ''), '|',
      COALESCE(n.nursingchartcelltypevalname, '')
    )), r'insulin|glucose|nutrition|enteral|parenteral|feed|dextrose'
  )
)
SELECT
  'nursecharting' AS source_table,
  'candidate_requires_semantic_unit_positive_audit' AS source_semantics,
  concept_category,
  concept_label,
  concept_name,
  COUNT(*) AS row_count,
  COUNT(DISTINCT patientunitstayid) AS stays,
  COUNT(DISTINCT hospitalid) AS hospitals,
  MIN(event_offset) AS minimum_offset,
  MAX(event_offset) AS maximum_offset,
  COUNTIF(parsed_numeric_value IS NOT NULL) AS numeric_value_rows,
  COUNTIF(parsed_numeric_value > 0) AS positive_numeric_value_rows
FROM candidates
GROUP BY concept_category, concept_label, concept_name
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, concept_category, concept_label, concept_name
LIMIT 1000
