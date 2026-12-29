#!/usr/bin/env python3
"""Outcome-free fold, feature, and action-cell audit for eICU target-only analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDENTIFIER_COLUMNS = [
    "stay_key",
    "healthsystem_key",
    "patient_key",
    "hospital_key",
]
STRUCTURE_COLUMNS = [
    "decision_index",
    "decision_hour",
    "a_iv_event",
    "a_iv_locf_6h",
    "prior_positive_state",
]
FORBIDDEN_OUTCOME_COLUMNS = {
    "primary_outcome",
    "recorded_death_by_24h",
    "documented_hypoglycemia_lt54",
    "unit_death_by_24h",
    "hospital_death_by_24h",
    "followup_glucose_rows",
    "followup_glucose_min",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readiness_columns(config: dict[str, Any]) -> list[str]:
    columns = list(
        dict.fromkeys(IDENTIFIER_COLUMNS + STRUCTURE_COLUMNS + list(config["features"]))
    )
    forbidden = sorted(FORBIDDEN_OUTCOME_COLUMNS.intersection(columns))
    if forbidden:
        raise AssertionError(f"outcomes requested by readiness audit: {forbidden}")
    return columns


class UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def hospital_patient_components(entry: pd.DataFrame) -> pd.DataFrame:
    hospitals = sorted(entry["hospital_key"].astype(str).unique())
    union = UnionFind(hospitals)
    for hospital_values in entry.groupby("patient_key", observed=True)[
        "hospital_key"
    ].unique():
        values = sorted(str(value) for value in hospital_values)
        for other in values[1:]:
            union.union(values[0], other)
    members: dict[str, list[str]] = {}
    for hospital in hospitals:
        members.setdefault(union.find(hospital), []).append(hospital)
    rows: list[dict[str, Any]] = []
    for values in members.values():
        signature = hashlib.sha256("|".join(sorted(values)).encode("utf-8")).hexdigest()
        for hospital in values:
            rows.append(
                {
                    "hospital_key": hospital,
                    "component_key": signature,
                    "component_hospitals": len(values),
                }
            )
    return pd.DataFrame(rows).sort_values("hospital_key").reset_index(drop=True)


def assign_component_folds(
    entry: pd.DataFrame, mapping: pd.DataFrame, folds: int, seed: int
) -> pd.DataFrame:
    joined = entry[["stay_key", "hospital_key"]].merge(
        mapping, on="hospital_key", how="left", validate="many_to_one"
    )
    if joined["component_key"].isna().any():
        raise AssertionError("component assignment incomplete")
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignment = np.full(len(joined), -1, dtype=np.int8)
    dummy = np.zeros((len(joined), 1), dtype=float)
    for fold, (_, valid) in enumerate(
        splitter.split(dummy, groups=joined["component_key"])
    ):
        assignment[valid] = fold
    joined["fold_id"] = assignment
    if (assignment < 0).any():
        raise AssertionError("fold assignment incomplete")
    hospital_fold = (
        joined.groupby("hospital_key", observed=True)
        .agg(
            component_key=("component_key", "first"),
            fold_id=("fold_id", "first"),
            entry_stays=("stay_key", "size"),
        )
        .reset_index()
        .merge(
            mapping[["hospital_key", "component_hospitals"]],
            on="hospital_key",
            how="left",
            validate="one_to_one",
        )
    )
    return hospital_fold


def fold_overlap(entry: pd.DataFrame, key: str) -> int:
    return int((entry.groupby(key, observed=True)["fold_id"].nunique() > 1).sum())


def run(config_path: Path) -> dict[str, Any]:
    config = load_json(config_path)
    panel_path = PROJECT_ROOT / str(config["panel"])
    observed_hash = sha256_file(panel_path)
    if observed_hash != str(config["panel_sha256"]):
        raise AssertionError("panel hash mismatch")
    columns = readiness_columns(config)
    frame = pd.read_parquet(panel_path, columns=columns)
    entry = frame.loc[frame["decision_index"].eq(min(config["decision_indices"]))].copy()
    mapping = hospital_patient_components(entry)
    hospital_fold = assign_component_folds(
        entry, mapping, int(config["folds"]), int(config["seed"])
    )
    frame = frame.merge(
        hospital_fold[["hospital_key", "fold_id", "component_key"]],
        on="hospital_key",
        how="left",
        validate="many_to_one",
    )
    entry = entry.merge(
        hospital_fold[["hospital_key", "fold_id", "component_key"]],
        on="hospital_key",
        how="left",
        validate="many_to_one",
    )

    support = (
        frame.groupby(
            ["fold_id", "decision_index", "prior_positive_state"], observed=True
        )
        .agg(
            rows=("stay_key", "size"),
            action_one=("a_iv_event", "sum"),
            hospitals=("hospital_key", "nunique"),
            patients=("patient_key", "nunique"),
        )
        .reset_index()
    )
    support["action_one"] = support["action_one"].astype(int)
    support["action_zero"] = support["rows"] - support["action_one"]
    support["action_rate"] = support["action_one"] / support["rows"]
    support["training_rows"] = support.groupby(
        ["decision_index", "prior_positive_state"], observed=True
    )["rows"].transform("sum") - support["rows"]
    support["training_action_one"] = support.groupby(
        ["decision_index", "prior_positive_state"], observed=True
    )["action_one"].transform("sum") - support["action_one"]
    support["training_action_zero"] = support.groupby(
        ["decision_index", "prior_positive_state"], observed=True
    )["action_zero"].transform("sum") - support["action_zero"]

    missing_rows: list[dict[str, Any]] = []
    for stage, group in frame.groupby("decision_index", observed=True):
        for feature in config["features"]:
            missing_rows.append(
                {
                    "decision_index": int(stage),
                    "feature": str(feature),
                    "rows": int(len(group)),
                    "missing_n": int(group[feature].isna().sum()),
                    "missing_fraction": float(group[feature].isna().mean()),
                    "unique_nonmissing": int(group[feature].nunique(dropna=True)),
                }
            )
    missingness = pd.DataFrame(missing_rows)
    thresholds = config["readiness_thresholds"]
    expected_cells = int(config["folds"]) * len(config["decision_indices"]) * 2
    overlaps = {
        "hospital": fold_overlap(entry, "hospital_key"),
        "patient": fold_overlap(entry, "patient_key"),
        "healthsystem": fold_overlap(entry, "healthsystem_key"),
    }
    checks = {
        "panel_hash_matches": True,
        "outcome_columns_not_loaded": not bool(
            FORBIDDEN_OUTCOME_COLUMNS.intersection(frame.columns)
        ),
        "all_rows_have_fold": not bool(frame["fold_id"].isna().any()),
        "expected_fold_stage_state_cells": len(support) == expected_cells,
        "evaluation_state_action_support": len(support) == expected_cells
        and bool(
            (
                support[["action_one", "action_zero"]].min(axis=1)
                >= int(thresholds["minimum_evaluation_state_action_cell"])
            ).all()
        ),
        "training_state_action_support": len(support) == expected_cells
        and bool(
            (
                support[["training_action_one", "training_action_zero"]].min(axis=1)
                >= int(thresholds["minimum_training_state_action_cell"])
            ).all()
        ),
        "hospital_fold_overlap": overlaps["hospital"]
        <= int(thresholds["maximum_hospital_fold_overlap"]),
        "patient_fold_overlap": overlaps["patient"]
        <= int(thresholds["maximum_patient_fold_overlap"]),
        "healthsystem_fold_overlap": overlaps["healthsystem"]
        <= int(thresholds["maximum_healthsystem_fold_overlap"]),
    }
    component_sizes = (
        hospital_fold.groupby("component_key", observed=True)
        .agg(hospitals=("hospital_key", "size"), entry_stays=("entry_stays", "sum"))
        .reset_index()
    )
    integrity = {
        "rows": int(len(frame)),
        "landmark_stays": int(len(entry)),
        "hospitals": int(entry["hospital_key"].nunique()),
        "patients": int(entry["patient_key"].nunique()),
        "healthsystem_stays": int(entry["healthsystem_key"].nunique()),
        "patients_observed_in_multiple_hospitals": int(
            (entry.groupby("patient_key", observed=True)["hospital_key"].nunique() > 1).sum()
        ),
        "hospital_patient_components": int(len(component_sizes)),
        "largest_component_hospitals": int(component_sizes["hospitals"].max()),
        "largest_component_entry_stays": int(component_sizes["entry_stays"].max()),
        "fold_entry_stays": {
            str(int(key)): int(value)
            for key, value in entry.groupby("fold_id", observed=True).size().items()
        },
        "fold_hospitals": {
            str(int(key)): int(value)
            for key, value in entry.groupby("fold_id", observed=True)[
                "hospital_key"
            ].nunique().items()
        },
        "fold_overlap_counts": overlaps,
        "checks": checks,
        "target_only_readiness_pass": all(checks.values()),
        "outcomes_loaded": False,
        "treatment_outcome_contrasts_computed": False,
    }

    output = PROJECT_ROOT / str(config["readiness_output"])
    private = PROJECT_ROOT / str(config["private_directory"])
    output.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    support.to_csv(output / "fold_state_action_support.csv", index=False)
    missingness.to_csv(output / "feature_missingness.csv", index=False)
    hospital_fold.to_parquet(PROJECT_ROOT / str(config["hospital_fold_map"]), index=False)
    (output / "readiness_integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha256_file(config_path),
        "panel_sha256": observed_hash,
        "hospital_fold_map_sha256": sha256_file(
            PROJECT_ROOT / str(config["hospital_fold_map"])
        ),
        "features": list(config["features"]),
        "categorical_features": list(config["categorical_features"]),
        "outcome_columns_loaded": [],
        "source_borrowing_enabled": False,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"integrity": integrity, "manifest": manifest}, indent=2))
    return {"integrity": integrity, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eicu_strict_iv_target_only_v1.json")
    args = parser.parse_args()
    run(PROJECT_ROOT / args.config)


if __name__ == "__main__":
    main()
