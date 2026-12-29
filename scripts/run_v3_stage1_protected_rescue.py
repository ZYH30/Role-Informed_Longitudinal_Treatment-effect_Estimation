#!/usr/bin/env python3
"""Run frozen V3 Stage-1.1 protected nonlinear-rescue development."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v3_stage1_nonlinear_roles import (  # noqa: E402
    METRIC_COLUMNS,
    _empty_selection,
    _full_selection,
    _replication_seed,
    _selector_config,
    _v2_safe_records,
    d2_comparisons,
    guardrail_comparisons,
    load_json,
    metric_uncertainty,
    sha256,
    summarize,
)
from src.roles.dynamic_role_learner import (  # noqa: E402
    RoleThresholds,
    learn_dynamic_roles,
)
from src.roles.v2_competitor_selectors import (  # noqa: E402
    derived_role_records,
    loal_algorithmic_selection,
    outcome_lasso_selection,
    role_and_safety_metrics,
    treatment_lasso_selection,
)
from src.roles.v3_nonlinear_role_learner import (  # noqa: E402
    NonlinearEvidenceConfig,
)
from src.roles.v3_protected_role_learner import (  # noqa: E402
    ProtectedEvidenceConfig,
    build_protected_role_records,
    protected_nonlinear_evidence,
)
from src.simulation.v3_nonlinear_role_dgp import (  # noqa: E402
    simulate_v3_nonlinear_role_dgp,
)


def _protected_config(config: dict[str, Any]) -> ProtectedEvidenceConfig:
    bounds = config["binary_prediction_bounds"]
    nonlinear = NonlinearEvidenceConfig(
        folds=int(config["evidence_folds"]),
        ridge_alpha=float(config["ridge_alpha"]),
        binary_lower=float(bounds[0]),
        binary_upper=float(bounds[1]),
        present_margin=float(config["present_minimum_risk_increment"]),
        present_z=float(config["present_minimum_z"]),
        equivalence_z=float(config["equivalence_upper_z"]),
        equivalence_margin=float(config["equivalence_risk_margin"]),
    )
    return ProtectedEvidenceConfig(
        nonlinear=nonlinear,
        conditional_correlation_margin=float(
            config["conditional_score_correlation_margin"]
        ),
        conditional_z_threshold=float(config["conditional_score_z_threshold"]),
    )


def run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    with threadpool_limits(limits=1):
        return _run_replication(payload)


def _run_replication(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        config,
        base_dgp,
        role_config,
        truth_records,
        cell,
        cell_index,
        replication,
    ) = payload
    seed = _replication_seed(int(config["random_seed"]), cell_index, replication)
    data = simulate_v3_nonlinear_role_dgp(
        n=int(cell["n"]),
        seed=seed,
        base_config=base_dgp,
        confounding_strength=float(cell["confounding_strength"]),
        nonlinearity=str(cell["nonlinearity"]),
        positivity_strength=float(cell["positivity_strength"]),
    )
    truth = pd.DataFrame(truth_records)
    selector_config = _selector_config(config)
    treatment, treatment_diagnostics = treatment_lasso_selection(
        data, selector_config, seed + 101
    )
    outcome, outcome_diagnostics = outcome_lasso_selection(
        data, selector_config, seed + 211
    )
    loal, loal_diagnostics = loal_algorithmic_selection(
        data, selector_config, seed + 307
    )
    full = _full_selection()
    empty = _empty_selection()
    records_by_method: dict[str, pd.DataFrame] = {
        "observed_full_history": derived_role_records(
            "observed_full_history", full, full, full
        ),
        "treatment_lasso": derived_role_records(
            "treatment_lasso", treatment, empty, treatment
        ),
        "outcome_lasso": derived_role_records(
            "outcome_lasso", empty, outcome, outcome
        ),
        "longitudinal_double_selection": derived_role_records(
            "longitudinal_double_selection",
            treatment,
            outcome,
            {stage: treatment[stage] | outcome[stage] for stage in range(3)},
        ),
        "loal_algorithmic_adaptation": derived_role_records(
            "loal_algorithmic_adaptation", loal, outcome, loal
        ),
    }
    thresholds = RoleThresholds(
        t_statistic=float(role_config["role_t_statistic"]),
        present_probability=float(role_config["role_present_probability"]),
        absent_probability=float(role_config["role_absent_probability"]),
        forced_probability=float(role_config["role_forced_probability"]),
    )
    v2_roles = learn_dynamic_roles(
        data,
        bootstraps=int(config["v2_role_bootstraps"]),
        seed=seed + 401,
        forced=False,
        thresholds=thresholds,
    )
    records_by_method["v2_dynamic_role_safe_abstain"] = _v2_safe_records(v2_roles)
    evidence, nonlinear_diagnostics, evidence_integrity = (
        protected_nonlinear_evidence(
            data,
            _protected_config(config),
            seed=seed + 503,
        )
    )
    for method in config["role_methods"][1:]:
        records_by_method[method] = build_protected_role_records(
            evidence, v2_roles, method
        )
    expected_methods = list(config["external_methods"]) + list(config["role_methods"])
    if list(records_by_method) != expected_methods:
        raise AssertionError("Stage-1.1 method order differs from frozen config")

    common = {
        "cell_id": cell["cell_id"],
        "family": cell["family"],
        "primary_d1": bool(cell["primary_d1"]),
        "identification_track": config["identification_track"],
        "n": int(cell["n"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": cell["nonlinearity"],
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": replication,
        "seed": seed,
    }
    metric_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    for method, records in records_by_method.items():
        metrics, classes = role_and_safety_metrics(records, truth)
        metric_rows.append(
            {
                **common,
                "method": method,
                **metrics,
                "evidence_integrity_pass": bool(
                    evidence_integrity["integrity_pass"]
                ),
            }
        )
        class_rows.extend(
            {**common, "method": method, **row}
            for row in classes.to_dict("records")
        )
        assignment_rows.extend(
            {**common, **row} for row in records.to_dict("records")
        )

    selector_rows: list[dict[str, Any]] = []
    for method, rows in (
        ("treatment_lasso", treatment_diagnostics),
        ("outcome_lasso", outcome_diagnostics),
        ("loal_algorithmic_adaptation", loal_diagnostics),
    ):
        selector_rows.extend({**common, "method": method, **row} for row in rows)
    return {
        "metrics": metric_rows,
        "classes": class_rows,
        "assignments": assignment_rows,
        "selector_diagnostics": selector_rows,
        "nonlinear_diagnostics": [
            {**common, **row}
            for row in nonlinear_diagnostics.to_dict("records")
        ],
        "evidence": [
            {**common, **row} for row in evidence.to_dict("records")
        ],
        "integrity": [{**common, **evidence_integrity}],
    }


def integrity_audit(
    frames: dict[str, pd.DataFrame],
    config: dict[str, Any],
    replications: int,
) -> dict[str, Any]:
    cells = len(config["cells"])
    methods = len(config["external_methods"]) + len(config["role_methods"])
    expected = {
        "metrics": cells * replications * methods,
        "classes": cells * replications * methods * 3,
        "assignments": cells * replications * methods * 21,
        "evidence": cells * replications * 10,
        "nonlinear_diagnostics": cells * replications * 65,
        "integrity": cells * replications,
    }
    observed = {name: len(frames[name]) for name in expected}
    duplicates = {
        "metrics": int(
            frames["metrics"].duplicated(
                ["cell_id", "replication", "method"]
            ).sum()
        ),
        "classes": int(
            frames["classes"].duplicated(
                ["cell_id", "replication", "method", "role"]
            ).sum()
        ),
        "assignments": int(
            frames["assignments"].duplicated(
                ["cell_id", "replication", "method", "decision_time", "variable"]
            ).sum()
        ),
        "evidence": int(
            frames["evidence"].duplicated(
                ["cell_id", "replication", "decision_time", "variable"]
            ).sum()
        ),
    }
    nonfinite_metrics = int(
        (~np.isfinite(frames["metrics"][METRIC_COLUMNS].to_numpy(float))).sum()
    )
    evidence_numeric = frames["evidence"].select_dtypes(include=[np.number])
    nonfinite_evidence = int((~np.isfinite(evidence_numeric)).sum().sum())
    pass_flag = bool(
        expected == observed
        and all(value == 0 for value in duplicates.values())
        and nonfinite_metrics == 0
        and nonfinite_evidence == 0
        and frames["integrity"]["integrity_pass"].astype(bool).all()
        and frames["metrics"]["history_only_violations"].max() == 0
    )
    return {
        "expected_rows": expected,
        "observed_rows": observed,
        "duplicate_rows": duplicates,
        "nonfinite_metric_values": nonfinite_metrics,
        "nonfinite_evidence_values": nonfinite_evidence,
        "maximum_history_only_violations": float(
            frames["metrics"]["history_only_violations"].max()
        ),
        "all_replication_evidence_integrity_pass": bool(
            frames["integrity"]["integrity_pass"].astype(bool).all()
        ),
        "integrity_pass": pass_flag,
    }


def build_gate(
    metrics: pd.DataFrame,
    replication_integrity: pd.DataFrame,
    config: dict[str, Any],
    mode: str,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate = str(config["eligible_candidate"])
    draws = int(config["bootstrap_draws"])
    seed = int(config["bootstrap_seed"])
    thresholds = config["gates"]
    uncertainty = metric_uncertainty(metrics, draws, seed)
    d2, d2_overall = d2_comparisons(
        metrics,
        [candidate],
        list(config["external_methods"]),
        draws,
        seed + 1,
    )
    guardrails = guardrail_comparisons(
        metrics, [candidate], draws, seed + 2
    )
    means = metrics.loc[metrics["method"].eq(candidate)].groupby(
        ["cell_id", "primary_d1"], as_index=False
    ).agg(
        macro_f1=("macro_f1", "mean"),
        confounder_recall=("confounder_recall", "mean"),
        harmful_exclusion_rate=("harmful_exclusion_rate", "mean"),
        abstention_rate=("abstention_rate", "mean"),
        history_only_violations=("history_only_violations", "max"),
    )
    primary = means.loc[means["primary_d1"]]
    minimum_recall = float(primary["confounder_recall"].min())
    maximum_her = float(primary["harmful_exclusion_rate"].max())
    d1_pass = bool(
        minimum_recall
        >= float(thresholds["minimum_confounder_recall_each_primary_cell"])
        and maximum_her
        <= float(thresholds["maximum_harmful_exclusion_each_primary_cell"])
    )
    per_cell = guardrails.loc[guardrails["cell_id"].ne("ALL_CELLS")]
    maximum_instrument_difference = float(
        per_cell.loc[
            per_cell["metric"].eq("instrument_inclusion_rate"),
            "mean_difference_vs_v2",
        ].max()
    )
    maximum_collider_difference = float(
        per_cell.loc[
            per_cell["metric"].eq("collider_inclusion_rate"),
            "mean_difference_vs_v2",
        ].max()
    )
    mean_collider_difference = float(
        guardrails.loc[
            guardrails["cell_id"].eq("ALL_CELLS"),
            "mean_difference_vs_v2",
        ].iloc[0]
    )
    guardrail_pass = bool(
        maximum_instrument_difference
        <= float(
            thresholds["maximum_instrument_inclusion_increase_vs_v2_each_cell"]
        )
        and maximum_collider_difference
        <= float(
            thresholds["maximum_collider_inclusion_increase_vs_v2_each_cell"]
        )
        and mean_collider_difference
        <= float(thresholds["maximum_mean_collider_inclusion_increase_vs_v2"])
    )
    d2_values = d2_overall[candidate]
    d2_pass = bool(
        d2_values["mean_macro_f1_gain"]
        >= float(thresholds["minimum_macro_f1_gain_vs_strongest_external"])
        and d2_values["bootstrap_ci_lower"]
        > float(thresholds["minimum_macro_f1_gain_ci_lower"])
    )
    integrity_pass = bool(
        replication_integrity["integrity_pass"].astype(bool).all()
        and means["history_only_violations"].max()
        <= float(thresholds["maximum_history_only_violations"])
    )
    eligible = bool(d1_pass and d2_pass and guardrail_pass and integrity_pass)
    formal = mode == "development"
    evaluation = pd.DataFrame(
        [
            {
                "candidate": candidate,
                "integrity_pass": integrity_pass,
                "minimum_primary_confounder_recall": minimum_recall,
                "maximum_primary_harmful_exclusion_rate": maximum_her,
                "d1_pass": d1_pass,
                "maximum_cell_instrument_difference_vs_v2": maximum_instrument_difference,
                "maximum_cell_collider_difference_vs_v2": maximum_collider_difference,
                "mean_collider_difference_vs_v2": mean_collider_difference,
                "harmful_variable_guardrail_pass": guardrail_pass,
                "d2_mean_macro_f1_gain": d2_values["mean_macro_f1_gain"],
                "d2_bootstrap_ci_lower": d2_values["bootstrap_ci_lower"],
                "d2_bootstrap_ci_upper": d2_values["bootstrap_ci_upper"],
                "d2_pass": d2_pass,
                "eligible": eligible,
            }
        ]
    )
    gate = {
        "stage": "V3_Stage_1_1_protected_nonlinear_rescue",
        "mode": mode,
        "development_only": True,
        "formal_development_complete": formal,
        "tested_candidate": candidate,
        "selected_candidate": candidate if formal and eligible else None,
        "stage1_pass": bool(formal and eligible),
        "d1_confounder_safety_pass": bool(formal and d1_pass),
        "d2_role_superiority_preserved": bool(formal and d2_pass),
        "harmful_variable_guardrails_pass": bool(formal and guardrail_pass),
        "history_and_model_integrity_pass": integrity_pass,
        "minimum_primary_confounder_recall": minimum_recall,
        "maximum_primary_harmful_exclusion_rate": maximum_her,
        "ideal_primary_family_her_at_most_0_01": bool(
            formal
            and maximum_her
            <= float(thresholds["ideal_maximum_harmful_exclusion_primary_family"])
        ),
        "d2_mean_macro_f1_gain": d2_values["mean_macro_f1_gain"],
        "d2_bootstrap_ci_lower": d2_values["bootstrap_ci_lower"],
        "d2_bootstrap_ci_upper": d2_values["bootstrap_ci_upper"],
        "maximum_cell_instrument_difference_vs_v2": maximum_instrument_difference,
        "maximum_cell_collider_difference_vs_v2": maximum_collider_difference,
        "mean_collider_difference_vs_v2": mean_collider_difference,
        "stage2_bias_variance_open": bool(formal and eligible),
        "source_stage_open": False,
        "whole_pipeline_inference_open": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "note": (
            "Smoke is engineering-only and cannot unlock Stage 2."
            if not formal
            else "Development cannot unlock confirmation, clinical effect, or policy."
        ),
    }
    return gate, uncertainty, d2, guardrails, evaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/v3_stage1_protected_rescue_v1.json"
    )
    parser.add_argument("--mode", choices=["smoke", "development"], required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    if args.workers <= 0:
        raise SystemExit("workers must be positive")
    started = time.perf_counter()
    config = load_json(args.config)
    base_dgp = load_json(config["base_dgp_config"])
    role_config = load_json("configs/dynamic_role_benchmark.json")
    truth = pd.read_csv(PROJECT_ROOT / config["oracle_roles_path"])
    replications = int(
        config[
            "smoke_replications"
            if args.mode == "smoke"
            else "development_replications"
        ]
    )
    output_root = PROJECT_ROOT / (
        args.output_root
        or f"results/simulation/v3_stage1_protected_rescue_v1/{args.mode}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    payloads = [
        (
            config,
            base_dgp,
            role_config,
            truth.to_dict("records"),
            cell,
            cell_index,
            replication,
        )
        for cell_index, cell in enumerate(config["cells"])
        for replication in range(replications)
    ]
    outputs: list[dict[str, list[dict[str, Any]]]] = []
    if args.workers == 1:
        for index, payload in enumerate(payloads):
            outputs.append(run_replication(payload))
            if index == 0 or (index + 1) % 10 == 0:
                print(f"completed {index + 1}/{len(payloads)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, output in enumerate(executor.map(run_replication, payloads)):
                outputs.append(output)
                if index == 0 or (index + 1) % 10 == 0:
                    print(f"completed {index + 1}/{len(payloads)}", flush=True)

    def frame(name: str) -> pd.DataFrame:
        return pd.DataFrame([row for output in outputs for row in output[name]])

    frames = {name: frame(name) for name in outputs[0]}
    frames["metrics"] = frames["metrics"].sort_values(
        ["cell_id", "replication", "method"]
    )
    frames["classes"] = frames["classes"].sort_values(
        ["cell_id", "replication", "method", "role"]
    )
    frames["assignments"] = frames["assignments"].sort_values(
        ["cell_id", "replication", "method", "decision_time", "variable"]
    )
    frames["selector_diagnostics"] = frames["selector_diagnostics"].sort_values(
        ["cell_id", "replication", "method", "channel", "decision_time"]
    )
    frames["nonlinear_diagnostics"] = frames["nonlinear_diagnostics"].sort_values(
        ["cell_id", "replication", "decision_time", "fold", "channel", "variable"]
    )
    frames["evidence"] = frames["evidence"].sort_values(
        ["cell_id", "replication", "decision_time", "variable"]
    )
    frames["integrity"] = frames["integrity"].sort_values(
        ["cell_id", "replication"]
    )
    summary = summarize(frames["metrics"]).sort_values(["cell_id", "method"])
    audit = integrity_audit(frames, config, replications)
    gate, uncertainty, d2, guardrails, evaluation = build_gate(
        frames["metrics"], frames["integrity"], config, args.mode
    )
    gate["full_output_integrity_pass"] = bool(audit["integrity_pass"])
    if not audit["integrity_pass"]:
        gate["stage1_pass"] = False
        gate["stage2_bias_variance_open"] = False

    tables = {
        "v3_stage1_1_role_metrics_by_replication.csv": frames["metrics"],
        "v3_stage1_1_role_metrics_by_cell.csv": summary,
        "v3_stage1_1_role_class_metrics.csv": frames["classes"],
        "v3_stage1_1_role_assignments.csv": frames["assignments"],
        "v3_stage1_1_selector_diagnostics.csv": frames["selector_diagnostics"],
        "v3_stage1_1_nonlinear_model_diagnostics.csv": frames[
            "nonlinear_diagnostics"
        ],
        "v3_stage1_1_nonlinear_evidence.csv": frames["evidence"],
        "v3_stage1_1_replication_integrity.csv": frames["integrity"],
        "v3_stage1_1_metric_uncertainty.csv": uncertainty,
        "v3_stage1_1_d2_comparison.csv": d2,
        "v3_stage1_1_guardrail_comparison.csv": guardrails,
        "v3_stage1_1_candidate_evaluation.csv": evaluation,
    }
    for filename, table in tables.items():
        table.to_csv(output_root / filename, index=False)
    pd.DataFrame(config["cells"]).to_csv(
        output_root / "v3_stage1_1_cell_manifest.csv", index=False
    )
    (output_root / "v3_stage1_1_integrity.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_root / "v3_stage1_1_gate.json").write_text(
        json.dumps(gate, indent=2, allow_nan=False), encoding="utf-8"
    )
    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "mode": args.mode,
        "development_only": True,
        "config_path": args.config,
        "config_sha256": sha256(PROJECT_ROOT / args.config),
        "contract_sha256": sha256(PROJECT_ROOT / config["contract"]),
        "rca_sha256": sha256(PROJECT_ROOT / config["rca"]),
        "failure_literature_audit_sha256": sha256(
            PROJECT_ROOT / config["failure_literature_audit"]
        ),
        "base_dgp_sha256": sha256(PROJECT_ROOT / config["base_dgp_config"]),
        "oracle_roles_sha256": sha256(PROJECT_ROOT / config["oracle_roles_path"]),
        "dgp_code_sha256": sha256(
            PROJECT_ROOT / "src/simulation/v3_nonlinear_role_dgp.py"
        ),
        "protected_role_code_sha256": sha256(
            PROJECT_ROOT / "src/roles/v3_protected_role_learner.py"
        ),
        "runner_code_sha256": sha256(Path(__file__)),
        "replications_per_cell": replications,
        "cells": len(config["cells"]),
        "workers_execution_only": args.workers,
        "patient_level_trajectories_persisted": False,
        "methods": list(config["external_methods"]) + list(config["role_methods"]),
        "eligible_candidate": config["eligible_candidate"],
        "output_sha256": {
            filename: sha256(output_root / filename) for filename in tables
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
