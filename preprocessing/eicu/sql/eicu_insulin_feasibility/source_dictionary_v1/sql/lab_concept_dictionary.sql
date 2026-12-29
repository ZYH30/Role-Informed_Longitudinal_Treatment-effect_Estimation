SELECT
  'lab' AS source_table,
  TRIM(l.labname) AS concept_name,
  COALESCE(NULLIF(TRIM(l.labmeasurenamesystem), ''), '<missing>') AS system_unit,
  COALESCE(NULLIF(TRIM(l.labmeasurenameinterface), ''), '<missing>') AS interface_unit,
  COUNT(*) AS row_count,
  COUNT(DISTINCT l.patientunitstayid) AS stays,
  COUNT(DISTINCT p.hospitalid) AS hospitals,
  MIN(l.labresultoffset) AS minimum_offset,
  MAX(l.labresultoffset) AS maximum_offset,
  COUNTIF(l.labresult IS NOT NULL) AS numeric_result_rows
FROM `physionet-data.eicu_crd.lab` l
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
WHERE REGEXP_CONTAINS(LOWER(COALESCE(l.labname, '')), r'glucose|creatinine|potassium|lactate')
GROUP BY concept_name, system_unit, interface_unit
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, concept_name
LIMIT 1000
