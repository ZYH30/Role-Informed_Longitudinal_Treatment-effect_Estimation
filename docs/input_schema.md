# Input schema overview

Exact file-level schemas are in the restricted analysis-input archive's `DATA_DICTIONARY.csv`.

## Simulations

Simulation entry points read JSON configs and known-graph role/truth tables. Most simulated trajectories are generated deterministically from stored seeds and were not persisted. Existing truth tables, design validations, and aggregate-only checkpoints are supplied separately.

## MIMIC strict-IV panel

The primary panel is one stay-stage row at decision hours 6, 12, and 18. It includes subject/stay identifiers in the restricted copy, the strict-IV action, pre-action glucose and clinical history, prior actions, availability/missingness variables, trajectory/censoring state, and the composite/death/hypoglycemia outcomes. The strict-IV action audit and subject-level cross-fit contributions are separate restricted files.

## eICU strict-IV panel

The primary panel is one stay-stage row with the harmonized IV-insulin event, prior-on/off state, pre-action measurements, hospital/patient/health-system identifiers, and outcome fields. A hospital–patient connected-component map fixes the three folds. Cross-fitted propensity and contribution tables remain restricted.

The optional local RAW-recovery layout is `data/raw_external/eicu-crd-2.0/`. Its manuscript dependency subset is listed in `preprocessing/eicu/eicu_crd_v2_dependency_files.txt` and consists of the official compressed CSV files plus release license/checksum metadata. The historical panel builder queried BigQuery rather than these local files, so local CSV-to-panel rebuilding requires a compatible database load or a separately versioned query adapter.

## Cross-source common panel

One deterministically selected eligible stay per patient is represented as a trajectory with a common glucose unit, age/sex/diabetes/IV-history fields, and pre-action 6-hour monitoring/value summaries. The source-qualification analysis is outcome-free.
