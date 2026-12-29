# Validation status

## Historical validation retained

- Frozen design/config hashes and source/output hashes from run manifests.
- Aggregate-only checkpoint identities and recovery/resume records for the main simulation blocks.
- Formula-level and independent audits for V3.1A/V3.1B, MIMIC strict-IV, eICU target-only, and real source qualification.
- Explicit provenance checks that source rows do not enter transition, basis construction, or effect evaluation in OOA/SCB.

## Checks performed during packaging

- File existence, size, and SHA-256 inventory.
- CSV/JSON readability and table-schema inventory.
- Deterministic cached-value verification using `analysis/verify_cached_results.py`.
- Python syntax compilation without importing or executing scientific modules.
- Static local-import and relative-path inspection.
- Non-English text, private absolute path, credential-pattern, and controlled-data extension scan within the code package.
- ZIP file-list and CRC verification after archive creation.
- Static execution of the eICU acquisition `plan` action and three isolated unit tests for the dependency list, password-safe Wget construction, and checksum parsing; no network request was made.

## Not performed during packaging

- No simulation, model fitting, cross-fitting, bootstrap, multiplier test, or new inference.
- No RAW download/extraction, panel reconstruction, or patient-level inspection.
- No full test suite or end-to-end reproduction.
- No GitHub push or data publication.

Accordingly, the code status is `prepared_with_documented_gaps`, and end-to-end reproduction for this round is `not_run`.
