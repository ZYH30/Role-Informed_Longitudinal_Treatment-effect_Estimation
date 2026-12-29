#!/usr/bin/env python3
"""Run the frozen effect-efficiency block of V3 integrated confirmation."""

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
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v3_stage2l_factorized_shared_action_adjudication import (  # noqa: E402
    _replication as run_reference_replication,
    load_json,
)
from scripts.run_v3_stage5d1_ssrhq_dual_sentinel import fold_assignments  # noqa: E402
from scripts.validate_v3_confirmation_design import validate as validate_design  # noqa: E402
from src.estimation.v3_history_necessity_target_equivalence import (  # noqa: E402
    ANCHOR,
    HISTORY,
    PRIMARY as HNTEG_PRIMARY,
    independent_selection_estimation_hnteg,
)
from src.simulation.v2_factorial_role_dgp import simulate_v2_factorial_role_dgp  # noqa: E402


RESULT_NAMES = (
    "estimates",
    "reference_weights",
    "role_metrics",
    "q_fit_diagnostics",
    "behavior_diagnostics",
    "shift_diagnostics",
    "selectors",
    "integrity",
)
EXPECTED_ROWS = {
    "estimates": 8,
    "reference_weights": 14,
    "role_metrics": 1,
    "q_fit_diagnostics": 12,
    "behavior_diagnostics": 9,
    "shift_diagnostics": 4,
    "selectors": 1,
    "integrity": 1,
}
ORACLE_COLUMNS = ("U_hidden", "g0", "g1", "g2", "outcome_probability")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_result(result: dict[str, Any]) -> None:
    if set(result) != set(RESULT_NAMES):
        raise AssertionError("effect confirmation checkpoint schema mismatch")
    bad = {
        name: (len(result[name]), expected)
        for name, expected in EXPECTED_ROWS.items()
        if len(result[name]) != expected
    }
    if bad:
        raise AssertionError(f"effect confirmation checkpoint row mismatch: {bad}")
    if not bool(result["integrity"][0]["integrity_pass"]):
        row = result["integrity"][0]
        diagnostics = {
            key: value
            for key, value in row.items()
            if key.startswith(("reference_", "candidate_", "seed_", "oracle_"))
        }
        raise AssertionError(
            f"effect confirmation task integrity failed: {diagnostics}"
        )


def _write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    elapsed: float,
    config_hash: str,
    runner_hash: str,
) -> None:
    _validate_result(result)
    envelope = {
        "task_id": task_id,
        "config_sha256": config_hash,
        "runner_sha256": runner_hash,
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


def _load_checkpoint(
    path: Path,
    task_id: str,
    config_hash: str,
    runner_hash: str,
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "task": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_hash,
        "runner": envelope.get("runner_sha256") == runner_hash,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid effect confirmation checkpoint {path}: {failed}")
    result = envelope["result"]
    _validate_result(result)
    return result, float(envelope["task_elapsed_seconds"])


def _prepare_reference_templates(
    confirmation: dict[str, Any],
) -> tuple[dict[str, Any], ...]:
    config = load_json(confirmation["stage2l_config"])
    # Stage-2l injects this mode-specific field in main; keep a placeholder in
    # the reusable template and replace it with each task's frozen master seed.
    config["random_seed"] = int(
        confirmation["effect_confirmation"]["smoke"]["random_seed"]
    )
    config["discovery_seed_offset"] = int(confirmation["seed_offsets"]["selection_target"])
    config["estimation_seed_offset"] = int(confirmation["seed_offsets"]["estimation_target"])
    config["fold_seed_offset"] = int(confirmation["seed_offsets"]["estimation_fold"])
    config["bootstrap_seed"] = int(confirmation["effect_confirmation"]["bootstrap_seed"])
    config["bootstrap_draws"] = int(confirmation["effect_confirmation"]["bootstrap_draws"])
    config["feasible_reference_envelope"] = list(
        confirmation["effect_confirmation"]["feasible_reference_envelope"]
    )
    anchor = load_json(config["stage2f_config"])
    candidate = next(
        deepcopy(item)
        for item in anchor["candidates"]
        if str(item["method"]) == "sq_safe_quadratic_c1_projected"
    )
    anchor["candidates"] = [candidate]
    anchor["active_candidates"] = [candidate]
    baseline = load_json(config["stage2d_baseline_config"])
    for target in (anchor, baseline):
        for key in (
            "random_seed",
            "discovery_seed_offset",
            "estimation_seed_offset",
            "fold_seed_offset",
            "crossfit_folds",
        ):
            target[key] = config[key]
        target["q_backend"] = deepcopy(config["shallow_q_backend"])
    stage2 = load_json(config["stage2_config"])
    base_dgp = load_json(baseline["base_dgp_config"])
    stage1 = load_json(baseline["stage1_config"])
    role_benchmark = load_json(baseline["role_benchmark_config"])
    role_config = load_json(baseline["role_threshold_config"])
    oracle_roles = pd.read_csv(ROOT / baseline["oracle_roles_path"]).to_dict("records")
    hnteg = load_json("configs/v3_stage5d4_hnteg_dual_sentinel_v1.json")
    hnteg["crossfit_folds"] = int(confirmation["candidate"]["crossfit_folds"])
    hnteg["factorized"] = deepcopy(confirmation["candidate"]["factorized"])
    hnteg["target_shift"] = {
        "deltas": list(map(float, confirmation["candidate"]["deltas"])),
        **deepcopy(confirmation["candidate"]["hnteg"]),
    }
    return (
        config,
        anchor,
        baseline,
        stage2,
        base_dgp,
        stage1,
        role_benchmark,
        role_config,
        oracle_roles,
        hnteg,
    )


def _run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    (
        confirmation,
        block,
        reference_config,
        anchor_template,
        baseline_template,
        stage2,
        base_dgp,
        stage1,
        role_benchmark,
        role_config,
        oracle_records,
        hnteg,
        cell,
        cell_index,
        replication,
        truth,
    ) = payload
    started = time.time()
    with threadpool_limits(limits=1):
        base_seed = (
            int(block["random_seed"])
            + int(cell_index) * int(confirmation["seed_stride"]["effect_cell"])
            + int(replication) * int(confirmation["seed_stride"]["replication"])
        )
        # The inherited reference engine internally adds cell*1e6 + replication*1e3.
        # Shift its master seed so the externally frozen 1e4 replication stride is exact.
        task_config = deepcopy(reference_config)
        task_config["random_seed"] = (
            base_seed - int(cell_index) * 1_000_000 - int(replication) * 1_000
        )
        anchor = deepcopy(anchor_template)
        baseline = deepcopy(baseline_template)
        for target in (anchor, baseline):
            target["random_seed"] = task_config["random_seed"]
        task_cell = deepcopy(cell)
        task_cell["n"] = int(block["selection_n"])
        reference = run_reference_replication(
            (
                task_config,
                anchor,
                baseline,
                stage2,
                base_dgp,
                stage1,
                role_benchmark,
                role_config,
                pd.DataFrame(oracle_records),
                task_cell,
                cell_index,
                replication,
            )
        )
        reference_integrity = reference["integrity"][0]
        expected_selection_seed = base_seed + int(confirmation["seed_offsets"]["selection_target"])
        expected_estimation_seed = base_seed + int(confirmation["seed_offsets"]["estimation_target"])
        if int(reference_integrity["discovery_seed"]) != expected_selection_seed:
            raise AssertionError("reference selection seed mismatch")
        if int(reference_integrity["estimation_seed"]) != expected_estimation_seed:
            raise AssertionError("reference estimation seed mismatch")

        selection = simulate_v2_factorial_role_dgp(
            int(block["selection_n"]),
            expected_selection_seed,
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
        ).drop(columns=list(ORACLE_COLUMNS), errors="ignore")
        estimation = simulate_v2_factorial_role_dgp(
            int(block["estimation_n"]),
            expected_estimation_seed,
            base_dgp,
            float(cell["confounding_strength"]),
            str(cell["nonlinearity"]),
            float(cell["positivity_strength"]),
        ).drop(columns=list(ORACLE_COLUMNS), errors="ignore")
        seeds = {
            "selection_fold": base_seed + int(confirmation["seed_offsets"]["selection_fold"]),
            "estimation_fold": base_seed + int(confirmation["seed_offsets"]["estimation_fold"]),
            "selection_q": base_seed + int(confirmation["seed_offsets"]["selection_q"]),
            "estimation_q": base_seed + int(confirmation["seed_offsets"]["estimation_q"]),
            "behavior": base_seed + int(confirmation["seed_offsets"]["behavior"]),
        }
        selection_folds = fold_assignments(
            len(selection), int(hnteg["crossfit_folds"]), seeds["selection_fold"]
        )
        estimation_folds = fold_assignments(
            len(estimation), int(hnteg["crossfit_folds"]), seeds["estimation_fold"]
        )
        predictions, q_fits, behavior_fits, shift_rows, selector = (
            independent_selection_estimation_hnteg(
                selection,
                selection_folds,
                estimation,
                estimation_folds,
                stage2["fixed_policy"],
                hnteg,
                seeds["selection_q"],
                seeds["estimation_q"],
                seeds["behavior"],
            )
        )

    common = {
        "cell_id": str(cell["cell_id"]),
        "family": str(cell["family"]),
        "selection_n": int(block["selection_n"]),
        "estimation_n": int(block["estimation_n"]),
        "confounding_strength": float(cell["confounding_strength"]),
        "nonlinearity": str(cell["nonlinearity"]),
        "positivity_strength": float(cell["positivity_strength"]),
        "replication": int(replication),
        "base_seed": int(base_seed),
        "selection_data_seed": int(expected_selection_seed),
        "estimation_data_seed": int(expected_estimation_seed),
        **{f"{name}_seed": int(value) for name, value in seeds.items()},
        "target": confirmation["target"],
        "truth": float(truth),
    }
    reference_frame = pd.DataFrame(reference["estimates"])
    envelope = set(confirmation["effect_confirmation"]["feasible_reference_envelope"])
    reference_rows = reference_frame.loc[
        reference_frame["target"].eq(confirmation["target"])
        & reference_frame["estimator"].eq("sdr")
        & reference_frame["base_method"].isin(envelope)
    ]
    if set(reference_rows["base_method"]) != envelope or len(reference_rows) != len(envelope):
        raise AssertionError("incomplete frozen effect reference envelope")
    estimates: list[dict[str, Any]] = []
    for row in reference_rows.to_dict("records"):
        estimate = float(row["estimate"])
        estimates.append(
            {
                **common,
                "method": str(row["base_method"]),
                "estimator": "sdr",
                "estimate": estimate,
                "error": estimate - float(truth),
                "squared_error": (estimate - float(truth)) ** 2,
                "standard_error": float(row["se"]),
                "if_variance": float(row["if_variance"]),
                "primary_candidate": False,
            }
        )
    candidate_values = np.asarray(predictions[HNTEG_PRIMARY], dtype=float)
    candidate_estimate = float(candidate_values.mean())
    estimates.append(
        {
            **common,
            "method": confirmation["candidate_name"],
            "estimator": "gcomp",
            "estimate": candidate_estimate,
            "error": candidate_estimate - float(truth),
            "squared_error": (candidate_estimate - float(truth)) ** 2,
            "standard_error": float(candidate_values.std(ddof=1) / np.sqrt(len(candidate_values))),
            "if_variance": float(candidate_values.var(ddof=1)),
            "primary_candidate": True,
        }
    )

    weights = [
        {**common, **row}
        for row in reference["weights"]
        if str(row["base_method"]) in envelope
    ]
    role_metrics = [{**common, **reference["roles"][0]}]
    q_rows = [{**common, **row} for row in q_fits.to_dict("records")]
    behavior_rows = [{**common, **row} for row in behavior_fits.to_dict("records")]
    shift_output = [{**common, **row} for row in shift_rows.to_dict("records")]
    selector_output = {
        **common,
        **selector,
        "anchor_estimate": float(np.mean(predictions[ANCHOR])),
        "history_estimate": float(np.mean(predictions[HISTORY])),
        "candidate_estimate": candidate_estimate,
    }
    expected_values = (
        predictions[HISTORY]
        if float(selector["selected_alpha"]) == 1.0
        else predictions[ANCHOR]
    )
    seed_values = [
        expected_selection_seed,
        expected_estimation_seed,
        *seeds.values(),
    ]
    task_integrity = {
        **common,
        "reference_estimate_rows": len(reference_rows),
        "reference_weight_rows": len(weights),
        "q_fit_rows": len(q_rows),
        "behavior_fit_rows": len(behavior_rows),
        "shift_rows": len(shift_output),
        "seed_collisions": len(seed_values) - len(set(seed_values)),
        "oracle_columns_after_drop": len(set(ORACLE_COLUMNS).intersection(selection.columns))
        + len(set(ORACLE_COLUMNS).intersection(estimation.columns)),
        "reference_q_identity_error": float(reference_integrity["q_identity_error"]),
        "reference_probability_bound_violations": int(
            reference_integrity["probability_bound_violations"]
        ),
        "reference_factorized_nonconvergence": int(
            reference_integrity["factorized_outcome_nonconvergence"]
        ),
        "reference_fold_unassigned": int(reference_integrity["fold_unassigned"]),
        "reference_fold_support_violations": int(
            reference_integrity["fold_support_violations"]
        ),
        "reference_history_only_violations": int(
            reference_integrity["history_only_violations"]
        ),
        "reference_effect_outcome_access": int(
            reference_integrity["evaluation_outcome_access_violations"]
        ),
        "reference_nonlinear_integrity": bool(
            reference_integrity["nonlinear_evidence_integrity"]
        ),
        "candidate_q_nonconvergence": int((~q_fits["outcome_converged"].astype(bool)).sum()),
        "candidate_behavior_nonconvergence": int(
            (~behavior_fits["converged"].astype(bool)).sum()
        ),
        "candidate_history_only_violations": int(
            (~behavior_fits["history_only"].astype(bool)).sum()
            + behavior_fits["contains_treatment_induced_k"].astype(bool).sum()
        ),
        "candidate_oracle_u_use": int(q_fits["oracle_u_used"].astype(bool).sum())
        + int(bool(selector["selection_uses_oracle_u"])),
        "candidate_truth_or_structure_selection": int(
            bool(selector["selection_uses_truth"])
            or bool(selector["selection_uses_dgp_structure_label"])
        ),
        "candidate_effect_outcome_access": int(
            q_fits["effect_evaluation_outcome_columns_read"].sum()
            + int(selector["effect_evaluation_outcome_columns_read"])
        ),
        "candidate_endpoint_identity_error": float(selector["endpoint_identity_error"]),
        "candidate_selected_identity_error": float(
            np.max(np.abs(np.asarray(predictions[HNTEG_PRIMARY]) - np.asarray(expected_values)))
        ),
        "candidate_raw_weight_p99": float(selector["raw_weight_p99"]),
        "candidate_capped_weight_fraction": float(selector["capped_weight_fraction"]),
        "candidate_weight_brake_pass": bool(selector["weight_brake_pass"]),
        "candidate_convergence_brake_pass": bool(selector["convergence_brake_pass"]),
        "patient_trajectory_written": False,
        "hidden_u_written": False,
    }
    task_integrity["integrity_pass"] = bool(
        task_integrity["reference_estimate_rows"] == 7
        and task_integrity["reference_weight_rows"] == 14
        and task_integrity["q_fit_rows"] == 12
        and task_integrity["behavior_fit_rows"] == 9
        and task_integrity["shift_rows"] == 4
        and task_integrity["seed_collisions"] == 0
        and task_integrity["oracle_columns_after_drop"] == 0
        and task_integrity["reference_q_identity_error"] <= 1e-10
        and task_integrity["reference_probability_bound_violations"] == 0
        and task_integrity["reference_factorized_nonconvergence"] == 0
        and task_integrity["reference_fold_unassigned"] == 0
        and task_integrity["reference_fold_support_violations"] == 0
        and task_integrity["reference_history_only_violations"] == 0
        and task_integrity["reference_effect_outcome_access"] == 0
        and task_integrity["reference_nonlinear_integrity"]
        and task_integrity["candidate_q_nonconvergence"] == 0
        and task_integrity["candidate_behavior_nonconvergence"] == 0
        and task_integrity["candidate_history_only_violations"] == 0
        and task_integrity["candidate_oracle_u_use"] == 0
        and task_integrity["candidate_truth_or_structure_selection"] == 0
        and task_integrity["candidate_effect_outcome_access"] == 0
        and task_integrity["candidate_endpoint_identity_error"] <= 1e-12
        and task_integrity["candidate_selected_identity_error"] <= 1e-12
        and task_integrity["candidate_weight_brake_pass"]
        and task_integrity["candidate_convergence_brake_pass"]
    )
    result = {
        "estimates": estimates,
        "reference_weights": weights,
        "role_metrics": role_metrics,
        "q_fit_diagnostics": q_rows,
        "behavior_diagnostics": behavior_rows,
        "shift_diagnostics": shift_output,
        "selectors": [selector_output],
        "integrity": [task_integrity],
    }
    _validate_result(result)
    return task_id, result, float(time.time() - started)


def _performance(estimates: pd.DataFrame) -> pd.DataFrame:
    return (
        estimates.groupby(["cell_id", "family", "method", "estimator"], as_index=False)
        .agg(
            truth=("truth", "first"),
            mean_estimate=("estimate", "mean"),
            bias=("error", "mean"),
            empirical_sd=("estimate", "std"),
            rmse=("squared_error", lambda x: float(np.sqrt(x.mean()))),
            mean_standard_error=("standard_error", "mean"),
            replications=("replication", "size"),
        )
        .sort_values(["cell_id", "method"])
        .reset_index(drop=True)
    )


def _science_gate(
    estimates: pd.DataFrame,
    performance: pd.DataFrame,
    selectors: pd.DataFrame,
    integrity_pass: bool,
    config: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    candidate = config["candidate_name"]
    references = config["effect_confirmation"]["feasible_reference_envelope"]
    comparisons = []
    selected: dict[str, str] = {}
    for cell in config["effect_confirmation"]["cells"]:
        cell_id = cell["cell_id"]
        available = performance.loc[
            performance["cell_id"].eq(cell_id) & performance["method"].isin(references)
        ].sort_values(["rmse", "method"])
        if set(available["method"]) != set(references):
            raise AssertionError(f"incomplete feasible reference envelope: {cell_id}")
        strongest = available.iloc[0]
        proposed = performance.loc[
            performance["cell_id"].eq(cell_id) & performance["method"].eq(candidate)
        ].iloc[0]
        loal = performance.loc[
            performance["cell_id"].eq(cell_id)
            & performance["method"].eq("loal_algorithmic_adaptation")
        ].iloc[0]
        selected[cell_id] = str(strongest["method"])
        comparisons.append(
            {
                "cell_id": cell_id,
                "strongest_feasible_method": str(strongest["method"]),
                "strongest_feasible_rmse": float(strongest["rmse"]),
                "candidate_rmse": float(proposed["rmse"]),
                "relative_rmse_improvement": 1.0
                - float(proposed["rmse"]) / float(strongest["rmse"]),
                "candidate_absolute_bias": abs(float(proposed["bias"])),
                "loal_absolute_bias": abs(float(loal["bias"])),
                "absolute_bias_increase_vs_loal": abs(float(proposed["bias"]))
                - abs(float(loal["bias"])),
            }
        )
    comparison = pd.DataFrame(comparisons)
    draws = int(config["effect_confirmation"]["bootstrap_draws"])
    rng = np.random.default_rng(int(config["effect_confirmation"]["bootstrap_seed"]))
    mean_draw = np.zeros(draws)
    for cell_id, reference in selected.items():
        frame = estimates.loc[
            estimates["cell_id"].eq(cell_id)
            & estimates["method"].isin((candidate, reference))
        ].pivot(index="replication", columns="method", values="error")
        index = rng.integers(0, len(frame), size=(draws, len(frame)))
        candidate_rmse = np.sqrt(np.mean(np.square(frame[candidate].to_numpy()[index]), axis=1))
        reference_rmse = np.sqrt(np.mean(np.square(frame[reference].to_numpy()[index]), axis=1))
        mean_draw += (1.0 - candidate_rmse / reference_rmse) / len(selected)
    bootstrap = pd.DataFrame(
        [
            {
                "metric": "mean_relative_rmse_improvement",
                "bootstrap_mean": float(mean_draw.mean()),
                "ci_lower": float(np.quantile(mean_draw, 0.025)),
                "ci_upper": float(np.quantile(mean_draw, 0.975)),
                "draws": draws,
                "seed": int(config["effect_confirmation"]["bootstrap_seed"]),
            }
        ]
    )
    gates = config["gates"]
    mean_improvement = float(comparison["relative_rmse_improvement"].mean())
    cells_improved = int(comparison["relative_rmse_improvement"].gt(0.0).sum())
    bootstrap_lower = float(bootstrap["ci_lower"].iloc[0])
    d5 = bool(
        mean_improvement >= float(gates["d5_minimum_mean_rmse_improvement"])
        and cells_improved >= int(gates["d5_minimum_cells_improved"])
        and bootstrap_lower > float(gates["d5_minimum_bootstrap_improvement_lower"])
    )
    mean_candidate_bias = float(comparison["candidate_absolute_bias"].mean())
    mean_loal_bias = float(comparison["loal_absolute_bias"].mean())
    bias_ratio = mean_candidate_bias / max(mean_loal_bias, 1e-15)
    maximum_bias_increase = float(comparison["absolute_bias_increase_vs_loal"].max())
    d6 = bool(
        bias_ratio <= float(gates["d6_maximum_mean_absolute_bias_ratio_vs_loal"])
        and maximum_bias_increase
        <= float(gates["d6_maximum_cell_absolute_bias_increase_vs_loal"])
    )
    d9 = bool(
        float(selectors["endpoint_identity_error"].max())
        <= float(gates["maximum_formula_error"])
        and int(selectors["selection_uses_truth"].astype(bool).sum()) == 0
        and int(selectors["selection_uses_oracle_u"].astype(bool).sum()) == 0
        and int(selectors["selection_uses_dgp_structure_label"].astype(bool).sum()) == 0
        and int(selectors["effect_evaluation_outcome_columns_read"].sum()) == 0
        and float(selectors["raw_weight_p99"].max())
        <= float(config["candidate"]["hnteg"]["maximum_raw_weight_p99"])
        and float(selectors["capped_weight_fraction"].max())
        <= float(config["candidate"]["hnteg"]["maximum_capped_weight_fraction"])
    )
    effect_pass = bool(integrity_pass and d5)
    gate = {
        "stage": "V3_Confirmation_Effect",
        "mode": "formal",
        "scientific_interpretation_allowed": True,
        "effect_confirmation_pass": effect_pass,
        "d5_confirmation_pass": d5,
        "d6_confirmation_pass": d6,
        "d9_diagnostic_pass": d9,
        "integrity_pass": bool(integrity_pass),
        "mean_relative_rmse_improvement": mean_improvement,
        "cells_improved": cells_improved,
        "bootstrap_ci_lower": bootstrap_lower,
        "bootstrap_ci_upper": float(bootstrap["ci_upper"].iloc[0]),
        "mean_absolute_bias_ratio_vs_loal": bias_ratio,
        "maximum_cell_absolute_bias_increase_vs_loal": maximum_bias_increase,
        "maximum_selector_raw_weight_p99": float(selectors["raw_weight_p99"].max()),
        "maximum_selector_capped_weight_fraction": float(
            selectors["capped_weight_fraction"].max()
        ),
        "top_tier_candidate_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    return gate, comparison, bootstrap


def _sort_frames(frames: dict[str, pd.DataFrame]) -> None:
    orders = {
        "estimates": ["cell_id", "replication", "method"],
        "reference_weights": ["cell_id", "replication", "base_method", "delta"],
        "role_metrics": ["cell_id", "replication"],
        "q_fit_diagnostics": ["cell_id", "replication", "cohort", "architecture", "fold"],
        "behavior_diagnostics": ["cell_id", "replication", "stage", "fold"],
        "shift_diagnostics": ["cell_id", "replication", "row_type", "fold"],
        "selectors": ["cell_id", "replication"],
        "integrity": ["cell_id", "replication"],
    }
    for name, columns in orders.items():
        frames[name].sort_values(columns, inplace=True, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v3_confirmation_v1.json")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        raise SystemExit("formal effect confirmation requires --authorize-formal")

    config_path = ROOT / args.config
    confirmation = load_json(config_path)
    design = validate_design(config_path)
    if not design["design_pass"]:
        raise AssertionError("V3 confirmation design validation failed")
    for variable, expected in confirmation["execution"]["thread_environment"].items():
        if os.environ.get(variable) != str(expected):
            raise AssertionError(f"thread environment mismatch: {variable}")

    truth_path = ROOT / confirmation["output_directory"] / "truth/effect_truth.csv"
    truth_manifest_path = truth_path.with_name("effect_truth_manifest.json")
    if not truth_path.is_file() or not truth_manifest_path.is_file():
        raise AssertionError("frozen effect truth and manifest must be built before running")
    truth_manifest = load_json(truth_manifest_path)
    truth_hash_ok = truth_manifest["output_sha256"].get(str(truth_path.relative_to(ROOT))) == _sha256(
        truth_path
    )
    if not truth_hash_ok:
        raise AssertionError("effect truth hash mismatch")
    truth = pd.read_csv(truth_path)
    truth_map = truth.loc[truth["target"].eq(confirmation["target"])].set_index("cell_id")[
        "truth"
    ]

    templates = _prepare_reference_templates(confirmation)
    block = confirmation["effect_confirmation"][args.mode]
    cells = confirmation["effect_confirmation"]["cells"][: int(block["cell_limit"])]
    replications = int(block["replications"])
    records: list[tuple[str, tuple[Any, ...]]] = []
    for cell_index, cell in enumerate(cells):
        for replication in range(replications):
            task_id = f"c{cell_index:02d}_r{replication:03d}"
            records.append(
                (
                    task_id,
                    (
                        confirmation,
                        block,
                        *templates,
                        cell,
                        cell_index,
                        replication,
                        float(truth_map.loc[cell["cell_id"]]),
                    ),
                )
            )

    runner_path = Path(__file__).resolve()
    config_hash = _sha256(config_path)
    runner_hash = _sha256(runner_path)
    checkpoint_dir = ROOT / confirmation["checkpointing"]["directory"] / "effect" / args.mode
    outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in RESULT_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        path = checkpoint_dir / f"{task_id}.json.gz"
        if path.is_file():
            result, elapsed = _load_checkpoint(path, task_id, config_hash, runner_hash)
            for name in RESULT_NAMES:
                outputs[name].extend(result[name])
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(confirmation["execution"]["workers"])
    print(
        f"V3 confirmation effect {args.mode}: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, workers={workers}",
        flush=True,
    )
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run_task, record): record[0] for record in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                task_id, result, elapsed = future.result()
                _write_checkpoint(
                    checkpoint_dir / f"{task_id}.json.gz",
                    task_id,
                    result,
                    elapsed,
                    config_hash,
                    runner_hash,
                )
                for name in RESULT_NAMES:
                    outputs[name].extend(result[name])
                task_times[task_id] = elapsed
                step = max(1, min(10, len(pending) // 10))
                if completed % step == 0 or completed == len(pending):
                    print(
                        f"newly completed {completed}/{len(pending)}; "
                        f"total={resumed + completed}/{len(records)}; "
                        f"elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )

    if len(task_times) != len(records):
        raise AssertionError("effect confirmation task/checkpoint count mismatch")
    frames = {name: pd.DataFrame(rows) for name, rows in outputs.items()}
    _sort_frames(frames)
    integrity_frame = frames["integrity"]
    duplicate_counts = {
        "estimates": int(frames["estimates"].duplicated(["cell_id", "replication", "method"]).sum()),
        "tasks": int(integrity_frame.duplicated(["cell_id", "replication"]).sum()),
    }
    integrity = {
        "expected_tasks": len(records),
        "observed_tasks": len(integrity_frame),
        "expected_estimates": len(records) * 8,
        "observed_estimates": len(frames["estimates"]),
        "duplicate_counts": duplicate_counts,
        "failed_task_integrity": int((~integrity_frame["integrity_pass"].astype(bool)).sum()),
        "nonfinite_estimates": int(
            (~np.isfinite(frames["estimates"][["estimate", "error", "squared_error"]].to_numpy(float))).sum()
        ),
        "maximum_endpoint_identity_error": float(
            integrity_frame["candidate_endpoint_identity_error"].max()
        ),
        "maximum_selected_identity_error": float(
            integrity_frame["candidate_selected_identity_error"].max()
        ),
        "history_only_violations": int(
            integrity_frame["reference_history_only_violations"].sum()
            + integrity_frame["candidate_history_only_violations"].sum()
        ),
        "truth_or_oracle_selection_violations": int(
            integrity_frame["candidate_oracle_u_use"].sum()
            + integrity_frame["candidate_truth_or_structure_selection"].sum()
        ),
        "effect_evaluation_outcome_access": int(
            integrity_frame["reference_effect_outcome_access"].sum()
            + integrity_frame["candidate_effect_outcome_access"].sum()
        ),
        "seed_collisions": int(integrity_frame["seed_collisions"].sum()),
        "patient_or_hidden_output": int(
            integrity_frame[["patient_trajectory_written", "hidden_u_written"]]
            .astype(bool)
            .sum()
            .sum()
        ),
        "truth_hash_ok": bool(truth_hash_ok),
        "confirmation_design_pass": bool(design["design_pass"]),
    }
    integrity["integrity_pass"] = bool(
        integrity["observed_tasks"] == integrity["expected_tasks"]
        and integrity["observed_estimates"] == integrity["expected_estimates"]
        and not any(duplicate_counts.values())
        and integrity["failed_task_integrity"] == 0
        and integrity["nonfinite_estimates"] == 0
        and integrity["maximum_endpoint_identity_error"] <= 1e-12
        and integrity["maximum_selected_identity_error"] <= 1e-12
        and integrity["history_only_violations"] == 0
        and integrity["truth_or_oracle_selection_violations"] == 0
        and integrity["effect_evaluation_outcome_access"] == 0
        and integrity["seed_collisions"] == 0
        and integrity["patient_or_hidden_output"] == 0
        and integrity["truth_hash_ok"]
        and integrity["confirmation_design_pass"]
    )
    performance = _performance(frames["estimates"])
    if args.mode == "formal":
        gate, comparison, bootstrap = _science_gate(
            frames["estimates"],
            performance,
            frames["selectors"],
            integrity["integrity_pass"],
            confirmation,
        )
    else:
        comparison = pd.DataFrame()
        bootstrap = pd.DataFrame()
        gate = {
            "stage": "V3_Confirmation_Effect",
            "mode": "smoke",
            "scientific_interpretation_allowed": False,
            "effect_confirmation_pass": False,
            "integrity_pass": bool(integrity["integrity_pass"]),
            "top_tier_candidate_open": False,
            "clinical_effect_open": False,
            "external_validation_open": False,
            "policy_open": False,
        }

    output_dir = ROOT / confirmation["output_directory"] / "effect" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "estimates": frames["estimates"],
        "performance_by_cell": performance,
        "comparison_by_cell": comparison,
        "bootstrap": bootstrap,
        "reference_weights": frames["reference_weights"],
        "role_metrics": frames["role_metrics"],
        "q_fit_diagnostics": frames["q_fit_diagnostics"],
        "behavior_diagnostics": frames["behavior_diagnostics"],
        "shift_diagnostics": frames["shift_diagnostics"],
        "selectors": frames["selectors"],
        "task_integrity": frames["integrity"],
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"v3_confirmation_effect_{name}.csv", index=False)
    (output_dir / "v3_confirmation_effect_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v3_confirmation_effect_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        config_path,
        ROOT / confirmation["contract"],
        ROOT / confirmation["feasibility_audit"],
        ROOT / confirmation["stage2l_config"],
        ROOT / confirmation["stage2_config"],
        ROOT / confirmation["base_dgp_config"],
        truth_path,
        truth_manifest_path,
        runner_path,
        ROOT / "scripts/build_v3_confirmation_effect_truth.py",
        ROOT / "scripts/run_v3_stage2l_factorized_shared_action_adjudication.py",
        ROOT / "src/estimation/v3_history_necessity_target_equivalence.py",
        ROOT / "src/simulation/v2_factorial_role_dgp.py",
    ]
    output_paths = sorted(path for path in output_dir.iterdir() if path.name != "run_manifest.json")
    checkpoint_paths = sorted(checkpoint_dir.glob("*.json.gz"))
    manifest = {
        "stage": "V3_Confirmation_Effect",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.time() - started),
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": len(records),
        "resumed_tasks": resumed,
        "new_tasks": len(pending),
        "formal_authorized": bool(args.authorize_formal),
        "selection_n": int(block["selection_n"]),
        "estimation_n": int(block["estimation_n"]),
        "replications_per_cell": replications,
        "cells": len(cells),
        "python": platform.python_version(),
        "source_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in source_paths},
        "output_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in output_paths},
        "checkpoint_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in checkpoint_paths},
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
