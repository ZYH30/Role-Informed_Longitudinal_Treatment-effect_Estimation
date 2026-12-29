WITH patient_flags AS (
  SELECT
    *,
    CASE WHEN age = '> 89' THEN 90 ELSE SAFE_CAST(age AS INT64) END AS age_numeric
  FROM `physionet-data.eicu_crd.patient`
)
SELECT
  COUNT(*) AS unit_stays,
  COUNT(DISTINCT patienthealthsystemstayid) AS health_system_stays,
  COUNT(DISTINCT uniquepid) AS unique_patients,
  COUNT(DISTINCT hospitalid) AS hospitals,
  COUNTIF(unitvisitnumber = 1) AS first_unit_stays,
  COUNTIF(unitvisitnumber = 1 AND unitdischargeoffset > 360) AS first_unit_at_landmark,
  COUNTIF(
    unitvisitnumber = 1 AND age_numeric >= 18 AND unitdischargeoffset > 360
  ) AS adult_first_unit_at_landmark,
  COUNTIF(
    unitvisitnumber = 1 AND age_numeric >= 18 AND unitdischargeoffset >= 1440
  ) AS adult_first_unit_retained_hour24
FROM patient_flags
