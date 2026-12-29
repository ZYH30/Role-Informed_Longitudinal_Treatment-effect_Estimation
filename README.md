# RILTE: role-informed longitudinal treatment-effect estimation

## Overview

Code accompanying *Role-Informed Causal Effect Estimation for Longitudinal Treatments with Selective Cross-Site Data Borrowing* (final ICML manuscript).

The repository implements Role-Informed Longitudinal Treatment-effect Estimation (RILTE), including protected decision-time roles, fixed-target longitudinal estimation, history-standardized source qualification, target-relevant Q selection, outcome-only auxiliary fitting, safety-continuous borrowing, finite-group refit inference, and repeated strict-IV-insulin analyses.

The interface is designed to connect local causal-role learning to established longitudinal estimators. It does not by itself establish sequential exchangeability, solve unmeasured confounding, or learn a bedside policy.

The experiment code was assembled from frozen artifacts on 2026-09-23. Experimental Python files retain their frozen versions. JSON configs differ only where a private absolute workspace prefix was converted to a relative path; `docs/code_provenance.csv` records original and packaged hashes. Figure-production code now follows the final ICML manuscript numbering for the exported result figures: simulation evidence (Figure 2) and the clinical ICU analysis (Figure 3). The packaged figure scripts redraw these figures from frozen aggregate inputs and do not rerun simulations, model fitting, clinical extraction, or end-to-end experiments.

## Repository structure

- `src/`: causal roles, qualification, estimation, inference, and simulation modules required by the retained P1/P2 results.
- `scripts/`: original experiment, preprocessing, audit, and adjudication entry points in their dependency-preserving layout.
- `configs/`: frozen scientific configs and their dependency closure; local workspace paths are adapted to relative paths.
- `preprocessing/eicu/`: credential-aware eICU-CRD v2.0 acquisition helper, dependency list, access guide, and preserved SQL from the executed extraction/feasibility records.
- `tests/`: relevant existing tests; they were not run in this packaging round.
- `analysis/verify_cached_results.py`: deterministic cached-result verification with no model fitting.
- `results_reference/`: reviewed aggregate result tables only; no patient-level data.
- `docs/`: data access, input schema, code provenance, reproduction mapping, and validation status.
- `environment/`: environment provenance.
- `figure_generation/`: standalone production code and frozen aggregate inputs for the final manuscript result Figures 2–3; see its [English usage guide](figure_generation/README.md).
- `figures/`: exported paper figures, including the final Figure 2 and Figure 3 in PDF (and optional PNG) format.

The original script names are retained because several frozen runners import one another. The manuscript-facing map in `docs/reproduction_map.csv` groups them by scientific function instead of development chronology.

## Requirements and installation

Python 3.13.5 and the core package versions in `requirements.txt` match the V3.1B validation manifest where available. Clinical I/O/learner packages are recorded from the packaging environment when no complete historical lock was present; see `environment/ENVIRONMENT_PROVENANCE.md`.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

No environment installation was performed for this snapshot.

For the optional BigQuery clinical-extraction path, install the additional dependencies without changing the frozen core list:

```bash
.venv/bin/pip install -r requirements-data-access.txt
```

## Data access and input layout

MIMIC-IV and eICU inputs are credentialed/restricted and are not included here. The separate local analysis-input and RAW archives document their access class and lineage.

For a future authorized run, place the supplied analysis inputs at the paths expected by the configs, for example:

```text
data/derived/insulin_longitudinal/...
data/derived/eicu_strict_iv_external_v1/...
data/derived/mimic_eicu_source_qualification_v1/...
results/simulation/known_graph_v1/oracle_roles.csv
```

To rebuild MIMIC analysis inputs, place the declared MIMIC-IV v3.1 dependency subset under `data/raw_external/mimic-iv-3.1/` and use the documented preprocessing entry points. Original eICU RAW files were not locally persisted. An individually authorized user can inspect the pinned acquisition plan with:

```bash
python preprocessing/eicu/acquire_eicu_crd_raw.py plan
```

The authenticated download and official-checksum workflow is documented in `preprocessing/eicu/EICU_RAW_ACQUISITION.md`. It acquires only the manuscript dependency subset by default and never stores a password. The historical extraction used the separately preserved BigQuery code/query definitions; reacquiring CSV files does not retroactively prove byte identity with that historical cloud snapshot. Do not publish patient-level panels, contributions, linkage, or RAW files.

## Using the supplied result tables

Run the deterministic verifier from the repository root:

```bash
python analysis/verify_cached_results.py
```

It checks representative manuscript values against the supplied JSON/CSV rows. It does not fit models or establish scientific validity. The full evidence package contains task-level comparison tables and historical independent audits.

## Reproducing manuscript experiments

To reproduce the final paper figures (Figure 2 and Figure 3) without running any experiments or accessing restricted clinical data, follow [figure_generation/README.md](figure_generation/README.md). The figure renderers use frozen aggregate inputs and preserve the approved panel designs and physical sizes.

Future authorized users should follow `docs/reproduction_map.csv`. Representative entry points are:

```bash
python scripts/run_v3_confirmation_role.py --help
python scripts/run_v3_confirmation_effect.py --help
python scripts/run_v3_confirmation_source.py --help
python scripts/run_v3_confirmation_q.py --help
python scripts/run_v31b_validation_candidate.py --help
python scripts/run_v31b_validation_companion.py --help
python scripts/run_mimic_insulin_classical_baselines.py --help
python scripts/run_eicu_strict_iv_target_only.py --help
python scripts/run_mimic_eicu_strict_iv_source_qualification.py --help
```

These commands are navigation examples only and were not executed during packaging. Consult the frozen config and contract for each experiment before a run; several formal runners intentionally require explicit mode/authorization flags and fixed inputs.

## Expected outputs

Simulation runners write aggregate-only checkpoints, task-level CSV files, gate/integrity JSON, and manifests below their configured `results/simulation/` directory. Clinical runners write aggregate/fold outputs under `results/` and restricted contributions under the configured private/derived path. Do not redirect restricted output into `results_reference/`.

## Validation status

See `docs/validation_status.md`. In summary, historical manifests and audits are preserved, cached aggregate values are statically verifiable, and Python syntax/import paths are checked. End-to-end reproduction was not run in this packaging task.

## License and citation

A code license and publication citation metadata (authors and DOI) remain to be specified before public release. Third-party packages retain their own licenses; see `THIRD_PARTY_NOTICES.md`.
