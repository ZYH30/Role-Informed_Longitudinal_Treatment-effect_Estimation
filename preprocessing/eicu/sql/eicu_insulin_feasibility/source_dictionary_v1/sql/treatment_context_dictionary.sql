SELECT
  'treatment' AS source_table,
  'care_process_context_not_primary_action' AS source_semantics,
  TRIM(t.treatmentstring) AS concept_name,
  COUNT(*) AS row_count,
  COUNT(DISTINCT t.patientunitstayid) AS stays,
  COUNT(DISTINCT p.hospitalid) AS hospitals,
  MIN(t.treatmentoffset) AS minimum_offset,
  MAX(t.treatmentoffset) AS maximum_offset
FROM `physionet-data.eicu_crd.treatment` t
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
WHERE REGEXP_CONTAINS(
  LOWER(COALESCE(t.treatmentstring, '')), r'insulin|diabetes|nutrition|enteral|parenteral|feed|dextrose'
)
GROUP BY concept_name
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, concept_name
LIMIT 1000
