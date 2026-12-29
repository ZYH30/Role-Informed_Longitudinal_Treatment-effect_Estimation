# Data access

MIMIC-IV and eICU are credentialed clinical datasets. The separate local archives classify RAW files, derived panels, fold/linkage maps, and patient-level contributions as restricted. They must not be committed to a public repository or sent to an unauthorized reviewer.

The code snapshot contains only aggregate result tables and query/preprocessing definitions. Authorized users should obtain the upstream datasets through their official access routes and comply with the applicable data-use agreements.

For eICU-CRD v2.0, `preprocessing/eicu/acquire_eicu_crd_raw.py` provides a credential-aware acquisition and official-checksum workflow for the manuscript dependency subset. Run its `plan` action without network access, then consult `preprocessing/eicu/EICU_RAW_ACQUISITION.md`. The download action requires an explicit access acknowledgement and either an interactive Wget password prompt or a user-managed private `.netrc`; the helper does not accept or persist passwords. Each user must hold individual PhysioNet authorization.

The local RAW archive contains the actual MIMIC-IV v3.1 files used by the declared manuscript dependency scope. It is not a complete MIMIC database backup. Original eICU RAW files were not persisted locally; only the derived analysis panel, fold map, contributions, query lineage, and the new reacquisition helper are available. Downloading the pinned v2.0 CSV subset is a future recovery action, not proof that newly acquired bytes were the historical BigQuery source snapshot.
