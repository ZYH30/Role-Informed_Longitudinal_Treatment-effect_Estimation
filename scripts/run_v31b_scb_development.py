#!/usr/bin/env python3
"""Run the short V3.1B safety-continuous-borrowing development smoke.

The mature V3 whole-pipeline machinery is reused without editing frozen V3.1A
sources.  Only the terminal-outcome source weight is replaced, and every
delete-group refit recomputes that weight from its own Gate and role result.
"""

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
from scripts import run_v3_confirmation_integrated as pipeline  # noqa: E402
from scripts import run_v3_stage5c2d_full_source_cc_str_inference as stage5c2d  # noqa: E402
from scripts import run_v3_stage5d1_ssrhq_dual_sentinel as util  # noqa: E402
from src.estimation.v31_outcome_only_auxiliary import (  # noqa: E402
    crossfit_selected_q_contrast_outcome_only_auxiliary,
)
from src.estimation.v31b_safety_continuous_borrowing import (  # noqa: E402
    SupportThresholds,
    safety_continuous_borrowing_weight,
    smoothstep_weight,
)
from src.estimation.v3_honest_refit_inference import apply_precision_role  # noqa: E402


TARGET = "fixed_delta_2_minus_delta_0.5"
PRIMARY = "v31b_safety_continuous_outcome_only_auxiliary_hnteg_fv"
FRAME_NAMES = pipeline.FRAME_NAMES
_ORIGINAL_RUN_INNER = pipeline._run_replication_inner
_ORIGINAL_REFIT_ROW = pipeline._refit_row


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


def _combined_code_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


def _compose_config(overlay: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    config = deepcopy(base)
    config["version"] = overlay["version"]
    config["contract"] = overlay["contract"]
    config["candidate_name"] = overlay["candidate_name"]
    config["output_directory"] = overlay["output_directory"]
    config["effect_cells"] = deepcopy(overlay["effect_cells"])
    config["source_profiles"] = deepcopy(overlay["source_profiles"])
    config["seed_stride"] = deepcopy(overlay["seed_stride"])
    config["seed_offsets"] = deepcopy(overlay["seed_offsets"])
    config["checkpointing"] = deepcopy(overlay["checkpointing"])
    config["execution"] = deepcopy(overlay["execution"])
    config["development"] = {
        "sentinels": deepcopy(overlay["development"]["selection_sentinels"]),
        "smoke": deepcopy(overlay["development"]["smoke"]),
    }
    return config


def _thresholds(execution: dict[str, Any]) -> SupportThresholds:
    return SupportThresholds(**execution["scb_support_thresholds"])


def _weight(selection: dict[str, Any], execution: dict[str, Any]):
    return safety_continuous_borrowing_weight(
        selection,
        float(execution["scb_tau"]),
        _thresholds(execution),
    )


def _effect_fit(
    target: pd.DataFrame,
    source: pd.DataFrame,
    assignments: np.ndarray,
    selection: dict[str, Any],
    stage2: dict[str, Any],
    execution: dict[str, Any],
    q_seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    target = apply_precision_role(target, bool(selection["include_precision_s"]))
    source = apply_precision_role(source, bool(selection["include_precision_s"]))
    result = _weight(selection, execution)
    auxiliary = source if result.weight > 0.0 else None
    values, diagnostics = crossfit_selected_q_contrast_outcome_only_auxiliary(
        target,
        assignments,
        auxiliary,
        result.weight,
        str(selection["selected_architecture"]),
        stage2["fixed_policy"],
        execution["target_shift"]["deltas"],
        execution["factorized"],
        int(q_seed),
    )
    diagnostics = diagnostics.copy()
    diagnostics["requested_source_outcome_weight"] = result.weight
    diagnostics["scb_tau"] = float(execution["scb_tau"])
    diagnostics["scb_minimum_slack"] = result.minimum_slack
    diagnostics["scb_component_minimum_slack"] = result.component_minimum_slack
    diagnostics["scb_overlap_slack"] = result.overlap_slack
    diagnostics["scb_ess_slack"] = result.ess_slack
    diagnostics["scb_clipping_slack"] = result.clipping_slack
    diagnostics["scb_balance_slack"] = result.balance_slack
    diagnostics["scb_eligible"] = result.eligible
    diagnostics["scb_zero_reason"] = result.zero_reason
    diagnostics["scb_weight_formula_violation"] = int(
        abs(
            result.weight
            - (
                smoothstep_weight(result.minimum_slack, float(execution["scb_tau"]))
                if result.eligible
                else 0.0
            )
        )
        > 1e-15
    )
    diagnostics["v31b_scb_backend"] = True
    return values, diagnostics


def _refit_row(
    deleted_source: str,
    group: int,
    estimate: float,
    selection: dict[str, Any],
    diagnostics: pd.DataFrame,
    full_selection: dict[str, Any],
    row_counts: dict[str, int],
) -> dict[str, Any]:
    row = _ORIGINAL_REFIT_ROW(
        deleted_source,
        group,
        estimate,
        selection,
        diagnostics,
        full_selection,
        row_counts,
    )
    weight = float(diagnostics["source_outcome_weight"].max())
    requested = float(diagnostics["requested_source_outcome_weight"].max())
    full_result = safety_continuous_borrowing_weight(
        full_selection,
        float(diagnostics["scb_tau"].max()),
        SupportThresholds(),
    )
    eligible = bool(diagnostics["scb_eligible"].all())
    gate_state = str(selection["decision"]["gate_state"])
    row.update(
        {
            "effect_source_transition_rows": int(
                diagnostics["source_transition_rows"].sum()
            ),
            "effect_source_basis_rows": int(diagnostics["source_basis_rows"].sum()),
            "effect_evaluation_source_rows": int(
                diagnostics["effect_evaluation_source_rows"].sum()
            ),
            "effect_outcome_source_rows": int(
                diagnostics["outcome_source_rows"].max()
            ),
            "source_outcome_weight": weight,
            "source_outcome_weight_violation": int(
                abs(weight - requested) > 1e-15
                or not 0.0 <= weight <= 1.0
                or (gate_state != "PASS" and weight != 0.0)
                or int(diagnostics["scb_weight_formula_violation"].sum()) > 0
            ),
            "final_source_borrowing": bool(weight > 0.0),
            "borrowing_switched_from_full": bool(weight > 0.0)
            != bool(full_result.weight > 0.0),
            "scb_tau": float(diagnostics["scb_tau"].max()),
            "scb_minimum_slack": float(diagnostics["scb_minimum_slack"].max()),
            "scb_component_minimum_slack": float(
                diagnostics["scb_component_minimum_slack"].max()
            ),
            "scb_overlap_slack": float(diagnostics["scb_overlap_slack"].max()),
            "scb_ess_slack": float(diagnostics["scb_ess_slack"].max()),
            "scb_clipping_slack": float(diagnostics["scb_clipping_slack"].max()),
            "scb_balance_slack": float(diagnostics["scb_balance_slack"].max()),
            "scb_eligible": eligible,
            "scb_zero_reason": str(diagnostics["scb_zero_reason"].iloc[0]),
            "scb_weight_recomputed": True,
            "source_outcome_weight_absolute_change_from_full": abs(
                weight - full_result.weight
            ),
            "v31b_scb_backend_violations": int(
                (~diagnostics["v31b_scb_backend"].astype(bool)).sum()
            ),
        }
    )
    return row


def _run_replication_inner(payload: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    previous_effect = pipeline._effect_fit
    previous_refit = pipeline._refit_row
    pipeline._effect_fit = _effect_fit
    pipeline._refit_row = _refit_row
    try:
        result = _ORIGINAL_RUN_INNER(payload)
    finally:
        pipeline._effect_fit = previous_effect
        pipeline._refit_row = previous_refit

    full_q = pd.DataFrame(result["full_q_diagnostics"])
    refits = pd.DataFrame(result["refits"])
    selection = result["selection"][0]
    full_weight = float(full_q["source_outcome_weight"].max())
    full_requested = float(full_q["requested_source_outcome_weight"].max())
    full_eligible = bool(full_q["scb_eligible"].all())
    full_gate = str(selection["source_gate_state"])
    full_fields = {
        "source_outcome_weight": full_weight,
        "scb_tau": float(full_q["scb_tau"].max()),
        "scb_minimum_slack": float(full_q["scb_minimum_slack"].max()),
        "scb_component_minimum_slack": float(
            full_q["scb_component_minimum_slack"].max()
        ),
        "scb_overlap_slack": float(full_q["scb_overlap_slack"].max()),
        "scb_ess_slack": float(full_q["scb_ess_slack"].max()),
        "scb_clipping_slack": float(full_q["scb_clipping_slack"].max()),
        "scb_balance_slack": float(full_q["scb_balance_slack"].max()),
        "scb_eligible": full_eligible,
        "scb_zero_reason": str(full_q["scb_zero_reason"].iloc[0]),
        "final_source_borrowing": bool(full_weight > 0.0),
    }
    result["selection"][0].update(full_fields)
    result["inference"][0].update(full_fields)

    semantic = {
        "source_transition_rows": int(full_q["source_transition_rows"].sum())
        + int(refits["effect_source_transition_rows"].sum()),
        "source_basis_rows": int(full_q["source_basis_rows"].sum())
        + int(refits["effect_source_basis_rows"].sum()),
        "effect_evaluation_source_rows": int(
            full_q["effect_evaluation_source_rows"].sum()
        )
        + int(refits["effect_evaluation_source_rows"].sum()),
        "source_outcome_weight_violations": int(
            abs(full_weight - full_requested) > 1e-15
            or not 0.0 <= full_weight <= 1.0
            or (full_gate != "PASS" and full_weight != 0.0)
            or int(full_q["scb_weight_formula_violation"].sum()) > 0
        )
        + int(refits["source_outcome_weight_violation"].sum()),
        "v31b_scb_backend_violations": int(
            (~full_q["v31b_scb_backend"].astype(bool)).sum()
        )
        + int(refits["v31b_scb_backend_violations"].sum()),
        "scb_refit_recomputation_violations": int(
            (~refits["scb_weight_recomputed"].astype(bool)).sum()
        ),
        "scb_nonpass_positive_weight_violations": int(
            (full_gate != "PASS" and full_weight != 0.0)
        )
        + int(
            (
                ~refits["source_gate_state"].eq("PASS")
                & refits["source_outcome_weight"].ne(0.0)
            ).sum()
        ),
    }
    result["task_integrity"][0].update(semantic)
    return result


def run_task(record: tuple[str, tuple[Any, ...]]) -> tuple[str, dict[str, Any], float]:
    task_id, payload = record
    started = time.time()
    with threadpool_limits(limits=1):
        result = _run_replication_inner(payload)
    return task_id, result, float(time.time() - started)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported checkpoint value: {type(value)!r}")


def _validate_result(result: dict[str, Any], groups: int) -> None:
    pipeline._validate_checkpoint_result(result, groups)
    required = {
        "source_transition_rows",
        "source_basis_rows",
        "effect_evaluation_source_rows",
        "source_outcome_weight_violations",
        "v31b_scb_backend_violations",
        "scb_refit_recomputation_violations",
        "scb_nonpass_positive_weight_violations",
    }
    if not required.issubset(result["task_integrity"][0]):
        raise AssertionError("V3.1B checkpoint lacks semantic provenance")


def _write_checkpoint(
    path: Path,
    task_id: str,
    result: dict[str, Any],
    elapsed: float,
    config_hash: str,
    code_hash: str,
    groups: int,
) -> None:
    _validate_result(result, groups)
    envelope = {
        "schema": "v31b_scb_aggregate_v1",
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
    path: Path,
    task_id: str,
    config_hash: str,
    code_hash: str,
    groups: int,
) -> tuple[dict[str, Any], float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelope = json.load(handle)
    checks = {
        "schema": envelope.get("schema") == "v31b_scb_aggregate_v1",
        "task": envelope.get("task_id") == task_id,
        "config": envelope.get("config_sha256") == config_hash,
        "code": envelope.get("code_sha256") == code_hash,
        "aggregate": bool(envelope.get("aggregate_only")),
        "no_patient": not bool(envelope.get("patient_trajectories_written")),
        "no_hidden": not bool(envelope.get("hidden_u_written")),
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise AssertionError(f"invalid V3.1B checkpoint {path}: {failed}")
    result = envelope["result"]
    _validate_result(result, groups)
    return result, float(envelope["task_elapsed_seconds"])


def _design_checks(
    overlay: dict[str, Any],
    execution: dict[str, Any],
    truth: pd.DataFrame,
    truth_integrity: dict[str, Any],
    design: dict[str, Any],
) -> dict[str, bool]:
    block = overlay["development"]["smoke"]
    source_hash = design["source_sha256"]
    checks = {
        "frozen_design_validation": bool(design["design_validation_pass"]),
        "config_hash_matches_design": _sha256(
            ROOT / "configs/v31b_scb_development_v1.json"
        )
        == source_hash["configs/v31b_scb_development_v1.json"],
        "contract_hash_matches_design": _sha256(ROOT / overlay["contract"])
        == source_hash[overlay["contract"]],
        "weight_module_hash_matches_design": _sha256(
            ROOT / "src/estimation/v31b_safety_continuous_borrowing.py"
        )
        == source_hash["src/estimation/v31b_safety_continuous_borrowing.py"],
        "candidate_exact": overlay["candidate_name"] == PRIMARY,
        "target_fixed": execution["inference"]["target"] == TARGET,
        "smoke_budget": int(block["replications"]) == 1
        and int(block["sentinel_limit"]) == 1
        and int(block["delete_groups"]) == 9,
        "tau_in_frozen_grid": float(block["tau"])
        in set(map(float, overlay["candidate"]["tau_candidates"])),
        "truth_integrity": bool(truth_integrity["integrity_pass"]),
        "truth_complete": len(truth.loc[truth["target"].eq(TARGET)]) == 12,
        "three_fold_crossfit": int(execution["crossfit_folds"]) == 3,
        "seeds_uint32": int(block["random_seed"])
        + max(map(int, execution["seed_offsets"].values()))
        < 2**32,
        "checkpoint_inside_project": (
            ROOT / overlay["checkpointing"]["directory"]
        )
        .resolve()
        .is_relative_to(ROOT),
        "output_inside_project": (ROOT / overlay["output_directory"])
        .resolve()
        .is_relative_to(ROOT),
        "downstream_closed": not any(
            bool(overlay[name])
            for name in (
                "confirmation_open",
                "clinical_effect_open",
                "external_validation_open",
                "policy_open",
            )
        ),
    }
    return {name: bool(value) for name, value in checks.items()}


def _performance(inference: pd.DataFrame) -> pd.DataFrame:
    output = pipeline.build_performance(inference)
    profile_rows = [
        pipeline._performance_row("source_profile", str(group), frame)
        for group, frame in inference.groupby("source_scenario", sort=True)
    ]
    return pd.concat([output, pd.DataFrame(profile_rows)], ignore_index=True)


def _integrity(
    overlay: dict[str, Any],
    execution: dict[str, Any],
    block: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    design: dict[str, bool],
    effective_seconds: float,
) -> dict[str, Any]:
    adapter = {
        "gates": {
            "maximum_formula_error": overlay["validation_gates"][
                "maximum_formula_error"
            ]
        }
    }
    base = pipeline.build_integrity(
        adapter, execution, block, frames, design, effective_seconds
    )
    task = frames["task_integrity"]
    semantic_names = (
        "source_transition_rows",
        "source_basis_rows",
        "effect_evaluation_source_rows",
        "source_outcome_weight_violations",
        "v31b_scb_backend_violations",
        "scb_refit_recomputation_violations",
        "scb_nonpass_positive_weight_violations",
    )
    semantic = {name: int(task[name].sum()) for name in semantic_names}
    weights = pd.concat(
        [
            frames["selection"][["source_outcome_weight"]],
            frames["refits"][["source_outcome_weight"]],
        ],
        ignore_index=True,
    )["source_outcome_weight"].to_numpy(dtype=float)
    minimum_recall = float(frames["selection"]["role_confounder_recall"].min())
    maximum_harmful = float(
        frames["selection"]["role_harmful_exclusion_rate"].max()
    )
    base["facts"]["v31b_semantic_violations"] = semantic
    base["facts"]["minimum_source_outcome_weight"] = float(weights.min())
    base["facts"]["maximum_source_outcome_weight"] = float(weights.max())
    base["facts"]["minimum_confounder_recall"] = minimum_recall
    base["facts"]["maximum_harmful_exclusion"] = maximum_harmful
    base["checks"]["v31b_scb_semantics"] = sum(semantic.values()) == 0
    base["checks"]["v31b_weight_bounds"] = bool(
        np.isfinite(weights).all() and (weights >= 0.0).all() and (weights <= 1.0).all()
    )
    base["checks"]["v31b_role_safety"] = (
        minimum_recall
        >= float(overlay["validation_gates"]["minimum_confounder_recall"])
        and maximum_harmful
        <= float(overlay["validation_gates"]["maximum_harmful_exclusion"])
    )
    base["integrity_pass"] = bool(all(base["checks"].values()))
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31b_scb_development_v1.json")
    parser.add_argument("--mode", choices=["smoke"], default="smoke")
    args = parser.parse_args()

    overlay_path = ROOT / args.config
    overlay = _load(overlay_path)
    base_path = ROOT / overlay["base_config"]
    base = _load(base_path)
    config = _compose_config(overlay, base)
    parent_path = ROOT / base["parent_config"]
    parent = _load(parent_path)
    execution = v31a.build_execution_config(config, parent)
    block = overlay["development"]["smoke"]
    execution["inference"]["primary_method"] = PRIMARY
    execution["execution"] = deepcopy(overlay["execution"])
    execution["execution"]["maximum_formal_wall_minutes"] = int(
        block["maximum_wall_minutes"]
    )
    execution["scb_tau"] = float(block["tau"])
    execution["scb_support_thresholds"] = deepcopy(overlay["support_thresholds"])
    for name, value in overlay["execution"]["thread_environment"].items():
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

    output_root = ROOT / overlay["output_directory"]
    design_path = output_root / "design/design_validation.json"
    truth_path = output_root / "truth/v31b_truth.csv"
    truth_integrity_path = output_root / "truth/v31b_truth_integrity.json"
    truth_manifest_path = output_root / "truth/run_manifest.json"
    design_report = _load(design_path)
    truth = pd.read_csv(truth_path)
    truth_integrity = _load(truth_integrity_path)
    truth_manifest = _load(truth_manifest_path)
    if any(
        _sha256(ROOT / relative) != expected
        for relative, expected in truth_manifest["output_sha256"].items()
    ):
        raise AssertionError("V3.1B truth output hashes changed")
    design = _design_checks(
        overlay, execution, truth, truth_integrity, design_report
    )
    if not all(design.values()):
        raise AssertionError(
            f"V3.1B design validation failed: {[k for k, v in design.items() if not v]}"
        )

    cells = {str(row["cell_id"]): row for row in overlay["effect_cells"]}
    profiles = {str(row["name"]): row for row in overlay["source_profiles"]}
    sentinels = overlay["development"]["selection_sentinels"][
        : int(block["sentinel_limit"])
    ]
    truth_index = truth.loc[truth["target"].eq(TARGET)].set_index("sentinel_id")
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
        ROOT / "src/estimation/v31b_safety_continuous_borrowing.py",
        ROOT / "src/estimation/v31_outcome_only_auxiliary.py",
        ROOT / "scripts/run_v31_outcome_only_auxiliary_development.py",
        ROOT / "scripts/run_v3_confirmation_integrated.py",
    ]
    config_hash = _sha256(overlay_path)
    code_hash = _combined_code_hash(code_paths)
    checkpoint_dir = ROOT / overlay["checkpointing"]["directory"] / args.mode
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in FRAME_NAMES}
    task_times: dict[str, float] = {}
    pending: list[tuple[str, tuple[Any, ...]]] = []
    resumed = 0
    for task_id, payload in records:
        checkpoint = checkpoint_dir / f"{task_id}.json.gz"
        if checkpoint.is_file():
            result, elapsed = _read_checkpoint(
                checkpoint,
                task_id,
                config_hash,
                code_hash,
                int(block["delete_groups"]),
            )
            for name in FRAME_NAMES:
                collected[name].extend(result[name])
            task_times[task_id] = elapsed
            resumed += 1
        else:
            pending.append((task_id, payload))

    started = time.time()
    workers = int(execution["execution"]["workers"])
    print(
        f"V3.1B smoke: tasks={len(records)}, resumed={resumed}, "
        f"pending={len(pending)}, refits/task={2 * int(block['delete_groups'])}, "
        f"workers={workers}, tau={execution['scb_tau']}",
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
                    int(block["delete_groups"]),
                )
                for name in FRAME_NAMES:
                    collected[name].extend(result[name])
                task_times[task_id] = elapsed
                print(
                    f"V3.1B smoke completed {resumed + completed}/{len(records)}; "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
    invocation_seconds = float(time.time() - started)
    if len(task_times) != len(records):
        raise AssertionError("not every V3.1B task has a validated checkpoint")
    effective_seconds = max(invocation_seconds, float(sum(task_times.values()) / workers))

    output_dir = output_root / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    sort_preference = [
        "sentinel_id",
        "replication",
        "component",
        "channel",
        "decision_time",
        "variable",
        "architecture",
        "stage",
        "row_type",
        "fold",
        "deleted_source",
        "deleted_group",
    ]
    for name, frame in frames.items():
        columns = [column for column in sort_preference if column in frame.columns]
        frame.sort_values(columns, inplace=True, ignore_index=True)
        frame.to_csv(output_dir / f"v31b_{name}.csv", index=False)

    performance = _performance(frames["inference"])
    selection_summary = pipeline.build_selection_summary(
        frames["selection"], frames["refits"]
    )
    integrity = _integrity(
        overlay, execution, block, frames, design, effective_seconds
    )
    integrity["facts"].update(
        {
            "resumed_tasks": resumed,
            "new_tasks": len(pending),
            "sum_task_seconds": float(sum(task_times.values())),
            "invocation_seconds": invocation_seconds,
        }
    )
    selection_row = frames["selection"].iloc[0]
    gate = {
        "stage": "V3.1B_SCB_Development",
        "mode": "smoke",
        "smoke_pass": bool(integrity["integrity_pass"]),
        "integrity_pass": bool(integrity["integrity_pass"]),
        "full_fit_source_gate_state": str(selection_row["source_gate_state"]),
        "full_fit_scb_eligible": bool(selection_row["scb_eligible"]),
        "full_fit_source_outcome_weight": float(
            selection_row["source_outcome_weight"]
        ),
        "tau_selection_open": bool(integrity["integrity_pass"]),
        "coverage_success_claim_allowed": False,
        "confirmation_open": False,
        "clinical_effect_open": False,
        "external_validation_open": False,
        "policy_open": False,
    }
    performance.to_csv(output_dir / "v31b_performance.csv", index=False)
    selection_summary.to_csv(output_dir / "v31b_selection_summary.csv", index=False)
    (output_dir / "v31b_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "v31b_gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_paths = [
        overlay_path,
        ROOT / overlay["contract"],
        ROOT / overlay["root_cause_analysis"],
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
        "stage": "V3.1B_SCB_Development",
        "mode": args.mode,
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": invocation_seconds,
        "effective_resource_seconds": effective_seconds,
        "sum_task_seconds": float(sum(task_times.values())),
        "workers": workers,
        "tasks": len(records),
        "tau": float(execution["scb_tau"]),
        "whole_pipeline_refits_per_task": 2 * int(block["delete_groups"]),
        "total_whole_pipeline_refits": len(records) * 2 * int(block["delete_groups"]),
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
    print(json.dumps(gate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

