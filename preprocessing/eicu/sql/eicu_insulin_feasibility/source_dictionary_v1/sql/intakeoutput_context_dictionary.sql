SELECT
  'intakeoutput' AS source_table,
  TRIM(i.cellpath) AS concept_path,
  TRIM(i.celllabel) AS concept_label,
  COUNT(*) AS row_count,
  COUNT(DISTINCT i.patientunitstayid) AS stays,
  COUNT(DISTINCT p.hospitalid) AS hospitals,
  MIN(i.intakeoutputoffset) AS minimum_offset,
  MAX(i.intakeoutputoffset) AS maximum_offset,
  COUNTIF(i.cellvaluenumeric IS NOT NULL) AS numeric_value_rows,
  COUNTIF(i.cellvaluenumeric > 0) AS positive_numeric_value_rows
FROM `physionet-data.eicu_crd.intakeoutput` i
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
WHERE REGEXP_CONTAINS(
  LOWER(CONCAT(COALESCE(i.cellpath, ''), '|', COALESCE(i.celllabel, ''))),
  r'insulin|glucose|nutrition|enteral|parenteral|feed|dextrose'
)
GROUP BY concept_path, concept_label
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, concept_path, concept_label
LIMIT 1000
