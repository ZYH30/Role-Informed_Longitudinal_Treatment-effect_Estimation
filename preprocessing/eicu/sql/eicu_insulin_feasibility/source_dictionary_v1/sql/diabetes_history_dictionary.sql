WITH concepts AS (
  SELECT
    'pasthistory' AS source_table,
    TRIM(pasthistorypath) AS concept_path,
    TRIM(pasthistoryvalue) AS concept_name,
    pasthistoryoffset AS event_offset,
    patientunitstayid
  FROM `physionet-data.eicu_crd.pasthistory`
  WHERE REGEXP_CONTAINS(
    LOWER(CONCAT(COALESCE(pasthistorypath, ''), '|', COALESCE(pasthistoryvalue, ''))),
    r'diabet'
  )
  UNION ALL
  SELECT
    'diagnosis' AS source_table,
    TRIM(diagnosisstring) AS concept_path,
    TRIM(icd9code) AS concept_name,
    diagnosisoffset AS event_offset,
    patientunitstayid
  FROM `physionet-data.eicu_crd.diagnosis`
  WHERE REGEXP_CONTAINS(LOWER(COALESCE(diagnosisstring, '')), r'diabet')
  UNION ALL
  SELECT
    'admissiondx' AS source_table,
    TRIM(admitdxpath) AS concept_path,
    TRIM(admitdxname) AS concept_name,
    admitdxenteredoffset AS event_offset,
    patientunitstayid
  FROM `physionet-data.eicu_crd.admissiondx`
  WHERE REGEXP_CONTAINS(
    LOWER(CONCAT(COALESCE(admitdxpath, ''), '|', COALESCE(admitdxname, ''))),
    r'diabet'
  )
)
SELECT
  c.source_table,
  c.concept_path,
  c.concept_name,
  COUNT(*) AS row_count,
  COUNT(DISTINCT c.patientunitstayid) AS stays,
  COUNT(DISTINCT p.hospitalid) AS hospitals,
  MIN(c.event_offset) AS minimum_offset,
  MAX(c.event_offset) AS maximum_offset,
  COUNTIF(c.event_offset < 360) AS history_only_before_landmark_rows
FROM concepts c
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
GROUP BY source_table, concept_path, concept_name
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, source_table, concept_path, concept_name
LIMIT 1000
