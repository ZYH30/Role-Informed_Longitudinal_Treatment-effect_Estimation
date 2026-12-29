SELECT
  'medication' AS source_table,
  'order_only_not_administration' AS source_semantics,
  TRIM(m.drugname) AS concept_name,
  COALESCE(NULLIF(TRIM(m.routeadmin), ''), '<missing>') AS route_admin,
  COALESCE(NULLIF(TRIM(m.drugordercancelled), ''), '<missing>') AS order_cancelled,
  COUNT(*) AS row_count,
  COUNT(DISTINCT m.patientunitstayid) AS stays,
  COUNT(DISTINCT p.hospitalid) AS hospitals,
  MIN(m.drugstartoffset) AS minimum_start_offset,
  MAX(m.drugstartoffset) AS maximum_start_offset,
  COUNTIF(m.drugstartoffset IS NOT NULL) AS start_offset_present_rows,
  COUNTIF(LOWER(COALESCE(m.drugordercancelled, '')) = 'yes') AS cancelled_rows
FROM `physionet-data.eicu_crd.medication` m
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
WHERE REGEXP_CONTAINS(LOWER(COALESCE(m.drugname, '')), r'insulin')
GROUP BY concept_name, route_admin, order_cancelled
HAVING COUNT(*) >= 10
ORDER BY row_count DESC, concept_name, route_admin
LIMIT 1000
