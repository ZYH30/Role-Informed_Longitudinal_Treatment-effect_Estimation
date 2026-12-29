#!/usr/bin/env python3
"""Run the frozen paired full-fit tau-selection matrix for V3.1B SCB."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib-v31b"))
os.environ.setdefault("TMPDIR", str(ROOT / ".tmp"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import run_v31_outcome_only_auxiliary_development as v31a  # noqa: E402
from scripts import run_v31b_scb_development as scb_smoke  # noqa: E402
from scripts import run_v3_confirmation_integrated as pipeline  # noqa: E402
from scripts import run_v3_stage5c2d_full_source_cc_str_inference as stage5c2d  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from src.estimation.v31_outcome_only_auxiliary import (  # noqa: E402
    crossfit_selected_q_contrast_outcome_only_auxiliary,
)
from src.estimation.v31b_safety_continuous_borrowing import (  # noqa: E402
    SupportThresholds,
    safety_continuous_borrowing_weight,
)
from src.estimation.v3_honest_refit_inference import apply_precision_role  # noqa: E402
from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    environment_profile,
    simulate_v3_stage5b_factorial_source_dgp,
)


TARGET = "fixed_delta_2_minus_delta_0.5"
METHOD_TARGET = "target_only"
METHOD_BINARY = "v31a_binary"


def _load(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return json.loads(candidate.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _combined_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


def _sanitize(data: pd.DataFrame) -> pd.DataFrame:
    return pipeline._sanitize(data)


def _fit_weight(
    target: pd.DataFrame,
    source: pd.DataFrame,
    assignments: np.ndarray,
    selection: dict[str, Any],
    stage2: dict[str, Any],
    execution: dict[str, Any],
    q_seed: int,
    weight: float,
) -> tuple[float, pd.DataFrame]:
    target = apply_precision_role(target, bool(selection["include_precision_s"]))
    source = apply_precision_role(source, bool(selection["include_precision_s"]))
    values, diagnostics = crossfit_selected_q_contrast_outcome_only_auxiliary(
        target,
        assignments,
        source if weight > 0.0 else None,
        float(weight),
        str(selection["selected_architecture"]),
        stage2["fixed_policy"],
        execution["target_shift"]["deltas"],
        execution["factorized"],
        int(q_seed),
    )
    return float(values.mean()), diagnostics


def _run_task(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    (
        execution,
        block,
        tau_candidates,
        support_thresholds,
        stage2,
        stage1,
        role_config,
        oracle_role_records,
        base_dgp,
        stage4,
        stage4b,
        parent_source,
        observation_parent,
        sentinel,
        sentinel_index,
        cell,
        scenario,
        replication,
        truth_record,
    ) = payload
    offsets = execution["seed_offsets"]
    base_seed = (
        int(block["random_seed"])
        + int(sentinel_index) * int(execution["seed_stride"]["sentinel"])
        + int(replication) * int(execution["seed_stride"]["replication"])
    )
    seeds = {name: base_seed + int(value) for name, value in offsets.items()}
    selection_n = int(block["selection_n_per_source"])
    estimation_n = int(block["estimation_n_per_source"])

    def simulate(n: int, seed_name: str, environment: str) -> pd.DataFrame:
        return _sanitize(
            simulate_v3_stage5b_factorial_source_dgp(
                n,
                seeds[seed_name],
                base_dgp,
                float(cell["confounding_strength"]),
                str(cell["nonlinearity"]),
                float(cell["positivity_strength"]),
                scenario,
                environment,
                parent_source["treatment_policy_shift"],
            )
        )

    selection_source = simulate(selection_n, "selection_source", "discovery")
    selection_target = simulate(selection_n, "selection_target", "test")
    estimation_source = simulate(estimation_n, "estimation_source", "discovery")
    estimation_target = simulate(estimation_n, "estimation_target", "test")
    observed_source = _sanitize(
        stage5c2d.stage5a.attach_observation_process(
            selection_source,
            stage5c2d.stage5a.build_observation_profile(
                observation_parent, parent_source, scenario, "discovery"
            ),
            seeds["selection_observation_source"],
        )
    )
    observed_target = _sanitize(
        stage5c2d.stage5a.attach_observation_process(
            selection_target,
            stage5c2d.stage5a.build_observation_profile(
                observation_parent, parent_source, scenario, "test"
            ),
            seeds["selection_observation_target"],
        )
    )
    oracle_roles = pd.DataFrame(oracle_role_records)
    selection_assignments = stage5c2d.fold_assignments(
        len(selection_target),
        int(execution["crossfit_folds"]),
        seeds["selection_fold"],
    )
    estimation_assignments = stage5c2d.fold_assignments(
        len(estimation_target),
        int(execution["crossfit_folds"]),
        seeds["estimation_fold"],
    )
    selection = pipeline._complete_selection(
        selection_source,
        selection_target,
        observed_source,
        observed_target,
        selection_assignments,
        scenario,
        stage2,
        stage1,
        role_config,
        oracle_roles,
        stage4,
        stage4b,
        execution,
        block,
        seeds["source_multiplier"],
        seeds["role"],
        seeds["selection_q_fit"],
        seeds["behavior_fit"],
    )
    common = {
        "sentinel_id": str(sentinel["sentinel_id"]),
        "effect_cell": str(cell["cell_id"]),
        "source_scenario": str(scenario["name"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        "target": TARGET,
        "truth": float(truth_record["truth"]),
        "truth_mc_se": float(truth_record["mc_se"]),
    }
    thresholds = SupportThresholds(**support_thresholds)
    method_weights: list[tuple[str, float, float | None, bool, float]] = [
        (METHOD_TARGET, 0.0, None, False, np.nan),
        (
            METHOD_BINARY,
            1.0 if bool(selection["final_source_borrowing"]) else 0.0,
            None,
            bool(selection["final_source_borrowing"]),
            np.nan,
        ),
    ]
    scb_results = {}
    for tau in map(float, tau_candidates):
        result = safety_continuous_borrowing_weight(selection, tau, thresholds)
        label = f"tau_{tau:.2f}"
        scb_results[label] = result
        method_weights.append(
            (label, result.weight, tau, result.eligible, result.minimum_slack)
        )

    estimate_rows: list[dict[str, Any]] = []
    semantic = {
        "source_transition_rows": 0,
        "source_basis_rows": 0,
        "effect_evaluation_source_rows": 0,
        "nonconverged_q_fits": 0,
        "weight_formula_violations": 0,
        "nonpass_positive_weight_violations": 0,
    }
    for method, weight, tau, eligible, minimum_slack in method_weights:
        estimate, diagnostics = _fit_weight(
            estimation_target,
            estimation_source,
            estimation_assignments,
            selection,
            stage2,
            execution,
            seeds["estimation_q_fit"],
            weight,
        )
        semantic["source_transition_rows"] += int(
            diagnostics["source_transition_rows"].sum()
        )
        semantic["source_basis_rows"] += int(diagnostics["source_basis_rows"].sum())
        semantic["effect_evaluation_source_rows"] += int(
            diagnostics["effect_evaluation_source_rows"].sum()
        )
        semantic["nonconverged_q_fits"] += int(
            (~diagnostics["outcome_converged"].astype(bool)).sum()
        )
        if method.startswith("tau_"):
            expected = scb_results[method].weight
            semantic["weight_formula_violations"] += int(abs(weight - expected) > 1e-15)
            semantic["nonpass_positive_weight_violations"] += int(
                str(selection["decision"]["gate_state"]) != "PASS" and weight != 0.0
            )
        estimate_rows.append(
            {
                **common,
                "method": method,
                "tau": tau,
                "source_outcome_weight": float(weight),
                "scb_eligible": bool(eligible),
                "scb_minimum_slack": float(minimum_slack),
                "estimate": estimate,
                "error": estimate - float(truth_record["truth"]),
                "squared_error": (estimate - float(truth_record["truth"])) ** 2,
                "selected_architecture": str(selection["selected_architecture"]),
                "source_gate_state": str(selection["decision"]["gate_state"]),
                "role_core_complete": bool(selection["role_core_complete"]),
                "outcome_source_rows": int(diagnostics["outcome_source_rows"].max()),
                "source_transition_rows": int(diagnostics["source_transition_rows"].sum()),
                "source_basis_rows": int(diagnostics["source_basis_rows"].sum()),
                "effect_evaluation_source_rows": int(
                    diagnostics["effect_evaluation_source_rows"].sum()
                ),
            }
        )

    profile = environment_profile(scenario, "test")
    selection_row = {
        **common,
        "source_gate_state": str(selection["decision"]["gate_state"]),
        "source_gate_reason": str(selection["decision"]["gate_reason"]),
        "history_sufficiency_qualified": bool(
            selection["decision"]["history_sufficiency_qualified"]
        ),
        "support_qualified": bool(selection["decision"]["support_qualified"]),
        "role_core_complete": bool(selection["role_core_complete"]),
        "include_precision_s": bool(selection["include_precision_s"]),
        "selected_architecture": str(selection["selected_architecture"]),
        "role_confounder_recall": float(selection["role_metrics"]["confounder_recall"]),
        "role_harmful_exclusion_rate": float(
            selection["role_metrics"]["harmful_exclusion_rate"]
        ),
        "source_component_signature": str(selection["source_component_signature"]),
        "role_signature": str(selection["role_signature"]),
        "target_c_mean_parameter": float(profile["c_mean"]),
    }
    component_rows = [
        {**common, **row} for row in selection["components"].to_dict("records")
    ]
    task_integrity = {
        **common,
        **semantic,
        "estimate_rows": int(len(estimate_rows)),
        "source_component_rows": int(len(component_rows)),
        "role_history_only_violations": int(
            selection["role_metrics"]["history_only_violations"]
        ),
        "source_history_only_violations": int(
            selection["source_history_only_violations"]
        ),
        "source_outcome_access_violations": int(
            selection["source_outcome_access_violations"]
        ),
        "selection_truth_or_oracle_use": int(
            bool(selection["selector"]["selection_uses_truth"])
            or bool(selection["selector"]["selection_uses_oracle_u"])
            or bool(selection["selector"]["selection_uses_dgp_structure_label"])
        ),
        "patient_trajectory_written": False,
        "hidden_u_written": False,
    }
    return {
        "estimates": estimate_rows,
        "selection": [selection_row],
        "source_components": component_rows,
        "task_integrity": [task_integrity],
    }


def run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = _run_task(payload)
    return task_id, result, float(time.time() - started)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported value: {type(value)!r}")


def _validate_result(result: dict[str, Any]) -> None:
    if set(result) != {"estimates", "selection", "source_components", "task_integrity"}:
        raise AssertionError("V3.1B tau-selection checkpoint schema mismatch")
    if len(result["estimates"]) != 5 or len(result["selection"]) != 1:
        raise AssertionError("V3.1B tau-selection row counts mismatch")
    if len(result["source_components"]) != 6 or len(result["task_integrity"]) != 1:
        raise AssertionError("V3.1B tau-selection aggregate diagnostics incomplete")
    integrity = result["task_integrity"][0]
    if integrity["patient_trajectory_written"] or integrity["hidden_u_written"]:
        raise AssertionError("V3.1B checkpoint contains patient/oracle output")


def _write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    elapsed: float,
    config_hash: str,
    code_hash: str,
) -> None:
    _validate_result(result)
    envelope = {
        "schema": "v31b_tau_selection_aggregate_v1",
        "task_id": task_id,
        "config_sha256": config_hash,
        "code_sha256": code_hash,
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "task_elapsed_seconds": float(elapsed),
        "result": result,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(envelope, handle, sort_keys=True, default=_json_default)
    os.replace(temporary, path)


def _read_checkpoint(
    path: Path, task_id: str, config_hash: str, code_hash: str
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "schema": envelope.get("schema") == "v31b_tau_selection_aggregate_v1",
        "task": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_hash,
        "code": envelope.get("code_sha256") == code_hash,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        raise AssertionError(
            f"invalid V3.1B tau checkpoint: {[k for k, v in checks.items() if not v]}"
        )
    result = envelope["result"]
    _validate_result(result)
    return result, float(envelope["task_elapsed_seconds"])


def _summaries(estimates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = (
        estimates.groupby("method", as_index=False)
        .agg(
            tasks=("error", "size"),
            mse=("squared_error", "mean"),
            bias=("error", "mean"),
            borrowing_rate=("source_outcome_weight", lambda x: float((x > 0).mean())),
            mean_source_outcome_weight=("source_outcome_weight", "mean"),
        )
    )
    overall["rmse"] = np.sqrt(overall["mse"])
    by_profile = (
        estimates.groupby(["method", "source_scenario"], as_index=False)
        .agg(
            tasks=("error", "size"),
            mse=("squared_error", "mean"),
            bias=("error", "mean"),
            borrowing_rate=("source_outcome_weight", lambda x: float((x > 0).mean())),
            mean_source_outcome_weight=("source_outcome_weight", "mean"),
        )
    )
    by_profile["rmse"] = np.sqrt(by_profile["mse"])
    return overall, by_profile


def _adjudicate(
    config: dict[str, Any],
    estimates: pd.DataFrame,
    selection: pd.DataFrame,
    task: pd.DataFrame,
    overall: pd.DataFrame,
    profiles: pd.DataFrame,
) -> dict[str, Any]:
    rule = config["tau_selection_rule"]
    overall_index = overall.set_index("method")
    profile_index = profiles.set_index(["method", "source_scenario"])
    target_rmse = float(overall_index.loc[METHOD_TARGET, "rmse"])
    binary_rmse = float(overall_index.loc[METHOD_BINARY, "rmse"])
    target_profiles = profiles.loc[profiles["method"].eq(METHOD_TARGET)].set_index(
        "source_scenario"
    )
    candidates: list[dict[str, Any]] = []
    for tau in map(float, config["candidate"]["tau_candidates"]):
        method = f"tau_{tau:.2f}"
        row = overall_index.loc[method]
        candidate_profiles = profiles.loc[profiles["method"].eq(method)].set_index(
            "source_scenario"
        )
        ratios = candidate_profiles["rmse"] / target_profiles["rmse"]
        bias_increase = (
            candidate_profiles["bias"].abs() - target_profiles["bias"].abs()
        ).clip(lower=0.0)
        method_rows = estimates.loc[estimates["method"].eq(method)]
        nonpass_positive = int(
            (
                ~method_rows["source_gate_state"].eq("PASS")
                & method_rows["source_outcome_weight"].ne(0.0)
            ).sum()
        )
        weights_valid = bool(
            np.isfinite(method_rows["source_outcome_weight"]).all()
            and method_rows["source_outcome_weight"].between(0.0, 1.0).all()
        )
        metrics = {
            "tau": tau,
            "method": method,
            "mse": float(row["mse"]),
            "rmse": float(row["rmse"]),
            "overall_rmse_ratio_vs_target_only": float(row["rmse"] / target_rmse),
            "maximum_profile_rmse_ratio_vs_target_only": float(ratios.max()),
            "overall_rmse_ratio_vs_binary": float(row["rmse"] / binary_rmse),
            "maximum_absolute_profile_bias_increase_vs_target_only": float(
                bias_increase.max()
            ),
            "nonpass_positive_weight_violations": nonpass_positive,
            "weights_valid": weights_valid,
            "positive_weight_rate": float(
                method_rows["source_outcome_weight"].gt(0.0).mean()
            ),
            "mean_source_outcome_weight": float(
                method_rows["source_outcome_weight"].mean()
            ),
        }
        checks = {
            "nonpass_zero": nonpass_positive == 0,
            "weights_valid": weights_valid,
            "overall_rmse_vs_target": metrics[
                "overall_rmse_ratio_vs_target_only"
            ]
            <= float(rule["maximum_overall_rmse_ratio_vs_target_only"]),
            "profile_rmse_vs_target": metrics[
                "maximum_profile_rmse_ratio_vs_target_only"
            ]
            <= float(rule["maximum_profile_rmse_ratio_vs_target_only"]),
            "overall_rmse_vs_binary": metrics["overall_rmse_ratio_vs_binary"]
            <= float(rule["maximum_overall_rmse_ratio_vs_binary"]),
            "profile_bias_guardrail": metrics[
                "maximum_absolute_profile_bias_increase_vs_target_only"
            ]
            <= float(rule["maximum_absolute_profile_bias_increase_vs_target_only"]),
            "positive_weight_reachable": metrics["positive_weight_rate"] > 0.0,
        }
        candidates.append(
            {**metrics, "checks": checks, "feasible": bool(all(checks.values()))}
        )

    feasible = [row for row in candidates if row["feasible"]]
    selected_tau = None
    near_optimal: list[float] = []
    if feasible:
        minimum_mse = min(row["mse"] for row in feasible)
        near_optimal = [
            float(row["tau"])
            for row in feasible
            if row["mse"]
            <= float(rule["near_optimal_mse_multiplier"]) * minimum_mse
        ]
        selected_tau = max(near_optimal)
    semantic_columns = (
        "source_transition_rows",
        "source_basis_rows",
        "effect_evaluation_source_rows",
        "nonconverged_q_fits",
        "weight_formula_violations",
        "nonpass_positive_weight_violations",
        "role_history_only_violations",
        "source_history_only_violations",
        "source_outcome_access_violations",
        "selection_truth_or_oracle_use",
    )
    semantic = {name: int(task[name].sum()) for name in semantic_columns}
    integrity_checks = {
        "task_count": len(task) == len(selection) == 48,
        "estimate_count": len(estimates) == 48 * 5,
        "semantic_zero": sum(semantic.values()) == 0,
        "minimum_confounder_recall": float(selection["role_confounder_recall"].min())
        >= float(config["validation_gates"]["minimum_confounder_recall"]),
        "maximum_harmful_exclusion": float(
            selection["role_harmful_exclusion_rate"].max()
        )
        <= float(config["validation_gates"]["maximum_harmful_exclusion"]),
        "patient_or_hidden_not_written": not bool(
            task[["patient_trajectory_written", "hidden_u_written"]]
            .astype(bool)
            .any()
            .any()
        ),
    }
    return {
        "stage": "V3.1B_SCB_Tau_Selection_Adjudication",
        "candidates": candidates,
        "feasible_tau": [float(row["tau"]) for row in feasible],
        "near_optimal_tau": near_optimal,
        "selected_tau": selected_tau,
        "selection_rule": deepcopy(rule),
        "integrity_checks": integrity_checks,
        "semantic_violations": semantic,
        "tau_selection_pass": bool(
            selected_tau is not None and all(integrity_checks.values())
        ),
        "coverage_claim_allowed": False,
        "validation_open": bool(
            selected_tau is not None and all(integrity_checks.values())
        ),
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31b_scb_development_v1.json")
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = _load(config_path)
    base_path = ROOT / config["base_config"]
    base = _load(base_path)
    composed = scb_smoke._compose_config(config, base)
    parent_path = ROOT / base["parent_config"]
    parent = _load(parent_path)
    execution = v31a.build_execution_config(composed, parent)
    execution["inference"]["primary_method"] = config["candidate_name"]
    execution["execution"] = deepcopy(config["execution"])
    block = config["development"]["tau_selection"]
    for name, value in config["execution"]["thread_environment"].items():
        os.environ[str(name)] = str(value)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    stage2_path = ROOT / base["stage2_config"]
    stage1_path = ROOT / base["stage1_config"]
    role_path = ROOT / base["role_threshold_config"]
    oracle_path = ROOT / base["oracle_roles_path"]
    base_dgp_path = ROOT / base["base_dgp_config"]
    stage4_path = ROOT / base["stage4_config"]
    stage4b_path = ROOT / base["stage4b_config"]
    stage2 = _load(stage2_path)
    stage1 = _load(stage1_path)
    role_config = _load(role_path)
    base_dgp = _load(base_dgp_path)
    stage4 = _load(stage4_path)
    stage4b = _load(stage4b_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    observation_path = ROOT / parent_source["parent_observation_config"]
    observation_parent = _load(observation_path)
    oracle_roles = pd.read_csv(oracle_path)

    output_root = ROOT / config["output_directory"]
    design_path = output_root / "design/design_validation.json"
    design = _load(design_path)
    if not bool(design["design_validation_pass"]):
        raise AssertionError("V3.1B design validation failed")
    truth_path = output_root / "truth/v31b_truth.csv"
    truth_integrity_path = output_root / "truth/v31b_truth_integrity.json"
    truth_manifest_path = output_root / "truth/run_manifest.json"
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    if not bool(truth_integrity["integrity_pass"]):
        raise AssertionError("V3.1B truth integrity failed")
    truth_index = truth.loc[
        truth["target"].eq(TARGET) & truth["matrix"].eq("selection")
    ].set_index("sentinel_id")

    cells = {str(row["cell_id"]): row for row in config["effect_cells"]}
    profiles = {str(row["name"]): row for row in config["source_profiles"]}
    sentinels = config["development"]["selection_sentinels"][
        : int(block["sentinel_limit"])
    ]
    records: list[tuple[str, tuple[Any, ...]]] = []
    for sentinel_index, sentinel in enumerate(sentinels):
        cell = cells[str(sentinel["effect_cell"])]
        profile = profiles[str(sentinel["source_profile"])]
        for replication in range(int(block["replications"])):
            task_id = f"s{sentinel_index:02d}_r{replication:03d}"
            records.append(
                (
                    task_id,
                    (
                        execution,
                        block,
                        config["candidate"]["tau_candidates"],
                        config["support_thresholds"],
                        stage2,
                        stage1,
                        role_config,
                        oracle_roles.to_dict("records"),
                        base_dgp,
                        stage4,
                        stage4b,
                        parent_source,
                        observation_parent,
                        sentinel,
                        sentinel_index,
                        cell,
                        profile,
                        replication,
                        truth_index.loc[str(sentinel["sentinel_id"])].to_dict(),
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    code_paths = [
        runner_path,
        ROOT / "scripts/run_v31b_scb_development.py",
        ROOT / "src/estimation/v31b_safety_continuous_borrowing.py",
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
        ROOT / "scripts/run_v3_confirmation_integrated.py",
    ]
    config_hash = _sha256(config_path)
    code_hash = _combined_hash(code_paths)
    checkpoint_dir = ROOT / config["checkpointing"]["directory"] / "tau_selection"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collected = {
        "estimates": [],
        "selection": [],
        "source_components": [],
        "task_integrity": [],
    }
    pending = []
    task_times: dict[str, float] = {}
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, elapsed = _read_checkpoint(
                checkpoint, task_id, config_hash, code_hash
            )
            for name in collected:
                collected[name].extend(result[name])
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(config["execution"]["workers"])
    print(
        f"V3.1B tau selection: datasets={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, fits/dataset=5, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, record): record[0] for record in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                _write_checkpoint(
                    checkpoint_dir / f"{task_id}.json.gz",
                    task_id,
                    result,
                    elapsed,
                    config_hash,
                    code_hash,
                )
                for name in collected:
                    collected[name].extend(result[name])
                task_times[task_id] = elapsed
                print(
                    f"V3.1B tau selection completed {resumed + completed}/{len(records)}; "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
    elapsed_seconds = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every V3.1B tau-selection task completed")

    output_dir = output_root / "tau_selection"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    sort_keys = {
        "estimates": ["sentinel_id", "replication", "method"],
        "selection": ["sentinel_id", "replication"],
        "source_components": ["sentinel_id", "replication", "component"],
        "task_integrity": ["sentinel_id", "replication"],
    }
    for name, frame in frames.items():
        frame.sort_values(sort_keys[name], inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v31b_tau_{name}.csv", index=False)
    overall, profiles_summary = _summaries(frames["estimates"])
    adjudication = _adjudicate(
        config,
        frames["estimates"],
        frames["selection"],
        frames["task_integrity"],
        overall,
        profiles_summary,
    )
    overall.to_csv(output_dir / "v31b_tau_overall_summary.csv", index=False)
    profiles_summary.to_csv(output_dir / "v31b_tau_profile_summary.csv", index=False)
    (output_dir / "v31b_tau_selection_adjudication.json").write_text(
        json.dumps(adjudication, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    integrity = {
        "stage": "V3.1B_SCB_Tau_Selection_Integrity",
        "integrity_pass": bool(all(adjudication["integrity_checks"].values())),
        "checks": adjudication["integrity_checks"],
        "facts": {
            "datasets": len(records),
            "estimate_rows": len(frames["estimates"]),
            "source_component_rows": len(frames["source_components"]),
            "resumed_tasks": resumed,
            "new_tasks": len(pending),
            "sum_task_seconds": float(sum(task_times.values())),
            "invocation_seconds": elapsed_seconds,
            "semantic_violations": adjudication["semantic_violations"],
        },
    }
    (output_dir / "v31b_tau_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        ROOT / config["contract"],
        ROOT / config["root_cause_analysis"],
        base_path,
        parent_path,
        stage2_path,
        stage1_path,
        role_path,
        oracle_path,
        base_dgp_path,
        stage4_path,
        stage4b_path,
        parent_source_path,
        observation_path,
        design_path,
        truth_path,
        truth_integrity_path,
        truth_manifest_path,
        *code_paths,
    ]
    output_paths = sorted(
        path for path in output_dir.iterdir() if path.name != "run_manifest.json"
    )
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3.1B_SCB_Tau_Selection",
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "effective_resource_seconds": max(
            elapsed_seconds, float(sum(task_times.values()) / workers)
        ),
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "datasets": len(records),
        "fits_per_dataset": 5,
        "total_q_fits": 5 * len(records),
        "resumed_tasks": resumed,
        "new_tasks": len(pending),
        "package_versions": util.package_versions(),
        "config_sha256": config_hash,
        "code_sha256": code_hash,
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in output_paths
        },
        "checkpoint_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in checkpoint_paths
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(adjudication, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

