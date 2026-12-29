SELECT
  'admissiondrug' AS source_table,
  'pre_admission_history_not_current_action' AS source_semantics,
  TRIM(a.drugname) AS concept_name,
  COALESCE(NULLIF(TRIM(a.drugunit), ''), '<missing>') AS drug_unit,
  COUNT(*) AS row_count,
  COUNT(DISTINCT a.patientunitstayid) AS stays,
  COUNT(DISTINCT p.hospitalid) AS hospitals,
  MIN(a.drugoffset) AS minimum_offset,
  MAX(a.drugoffset) AS maximum_offset
FROM `physionet-data.eicu_crd.admissiondrug` a
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
WHERE REGEXP_CONTAINS(LOWER(COALESCE(a.drugname, '')), r'insulin')
GROUP BY concept_name, drug_unit
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, concept_name
LIMIT 1000
