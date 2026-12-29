#!/usr/bin/env python3
"""Build independent paired Monte Carlo truth for V3.1B development cells."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.simulation.v3_stage5b_factorial_source_dgp import (  # noqa: E402
    simulate_v3_stage5b_factorial_source_dgp,
)


TARGET = "fixed_delta_2_minus_delta_0.5"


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v31b_scb_development_v1.json")
    parser.add_argument("--authorize-build", action="store_true")
    args = parser.parse_args()
    if not args.authorize_build:
        raise SystemExit("V3.1B truth construction requires --authorize-build")

    started = time.time()
    config_path = ROOT / args.config
    config = _load(config_path)
    base_path = ROOT / config["base_config"]
    base = _load(base_path)
    design_path = ROOT / config["output_directory"] / "design/design_validation.json"
    design = _load(design_path)
    if not bool(design["design_validation_pass"]):
        raise AssertionError("V3.1B design validation did not pass")

    stage2_path = ROOT / base["stage2_config"]
    stage4_path = ROOT / base["stage4_config"]
    base_dgp_path = ROOT / base["base_dgp_config"]
    stage2 = _load(stage2_path)
    stage4 = _load(stage4_path)
    parent_source_path = ROOT / stage4["parent_v2_1_config"]
    parent_source = _load(parent_source_path)
    base_dgp = _load(base_dgp_path)
    cells = {str(row["cell_id"]): row for row in config["effect_cells"]}
    profiles = {str(row["name"]): row for row in config["source_profiles"]}
    sentinels = (
        config["development"]["selection_sentinels"]
        + config["development"]["validation_sentinels"]
    )
    deltas = sorted(map(float, base["candidate"]["deltas"]))
    if deltas != [0.5, 2.0] or base["target"] != TARGET:
        raise ValueError("V3.1B truth target or intervention levels changed")

    output_dir = ROOT / config["output_directory"] / "truth"
    output_dir.mkdir(parents=True, exist_ok=True)
    truth_path = output_dir / "v31b_truth.csv"
    integrity_path = output_dir / "v31b_truth_integrity.json"
    manifest_path = output_dir / "run_manifest.json"
    if any(path.exists() for path in (truth_path, integrity_path, manifest_path)):
        raise SystemExit("V3.1B truth already exists; refusing to overwrite it")

    n = int(config["development"]["truth_monte_carlo_n"])
    master_seed = int(config["development"]["truth_random_seed"])
    rows: list[dict[str, Any]] = []
    for index, sentinel in enumerate(sentinels):
        cell = cells[str(sentinel["effect_cell"])]
        profile = profiles[str(sentinel["source_profile"])]
        seed = master_seed + 100 * index
        outcomes: dict[float, np.ndarray] = {}
        for delta in deltas:
            frame = simulate_v3_stage5b_factorial_source_dgp(
                n,
                seed,
                base_dgp,
                float(cell["confounding_strength"]),
                str(cell["nonlinearity"]),
                float(cell["positivity_strength"]),
                profile,
                "test",
                parent_source["treatment_policy_shift"],
                intervention="fixed_stochastic",
                delta=delta,
                fixed_policy=stage2["fixed_policy"],
                sample_outcome=False,
            )
            probability = frame["outcome_probability"].to_numpy(dtype=float).copy()
            outcomes[delta] = probability
            rows.append(
                {
                    "sentinel_id": str(sentinel["sentinel_id"]),
                    "matrix": str(cell["matrix"]),
                    "effect_cell": str(cell["cell_id"]),
                    "source_profile": str(profile["name"]),
                    "target": f"psi_fixed_delta_{delta:g}",
                    "delta": delta,
                    "truth": float(probability.mean()),
                    "mc_se": float(probability.std(ddof=1) / np.sqrt(n)),
                    "n": n,
                    "seed": seed,
                }
            )
            del frame
        contrast = outcomes[deltas[1]] - outcomes[deltas[0]]
        rows.append(
            {
                "sentinel_id": str(sentinel["sentinel_id"]),
                "matrix": str(cell["matrix"]),
                "effect_cell": str(cell["cell_id"]),
                "source_profile": str(profile["name"]),
                "target": TARGET,
                "delta": np.nan,
                "truth": float(contrast.mean()),
                "mc_se": float(contrast.std(ddof=1) / np.sqrt(n)),
                "n": n,
                "seed": seed,
            }
        )
        print(f"V3.1B truth {index + 1}/{len(sentinels)}: {sentinel['sentinel_id']}", flush=True)

    truth = pd.DataFrame(rows).sort_values(["sentinel_id", "target"]).reset_index(drop=True)
    target_rows = truth.loc[truth["target"].eq(TARGET)]
    expected_rows = 3 * len(sentinels)
    integrity = {
        "expected_rows": expected_rows,
        "observed_rows": int(len(truth)),
        "target_rows": int(len(target_rows)),
        "selection_target_rows": int(target_rows["matrix"].eq("selection").sum()),
        "validation_target_rows": int(target_rows["matrix"].eq("validation").sum()),
        "duplicate_keys": int(truth.duplicated(["sentinel_id", "target"]).sum()),
        "nonfinite_truth": int((~np.isfinite(truth["truth"])).sum()),
        "nonpositive_or_nonfinite_mc_se": int(
            ((truth["mc_se"] <= 0.0) | ~np.isfinite(truth["mc_se"])).sum()
        ),
        "patient_trajectories_written": False,
        "hidden_u_written": False,
    }
    integrity["integrity_pass"] = bool(
        integrity["observed_rows"] == expected_rows
        and integrity["target_rows"] == len(sentinels)
        and integrity["selection_target_rows"] == 6
        and integrity["validation_target_rows"] == 6
        and integrity["duplicate_keys"] == 0
        and integrity["nonfinite_truth"] == 0
        and integrity["nonpositive_or_nonfinite_mc_se"] == 0
    )
    if not integrity["integrity_pass"]:
        raise RuntimeError(f"V3.1B truth integrity failed: {integrity}")

    truth.to_csv(truth_path, index=False)
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    runner_path = Path(__file__).resolve()
    source_paths = [
        config_path,
        ROOT / config["contract"],
        design_path,
        base_path,
        stage2_path,
        stage4_path,
        parent_source_path,
        base_dgp_path,
        runner_path,
        ROOT / "src/simulation/v3_stage5b_factorial_source_dgp.py",
    ]
    manifest = {
        "stage": "V3.1B_SCB_Fresh_Development_Truth",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.time() - started),
        "truth_random_seed": master_seed,
        "truth_monte_carlo_n": n,
        "sentinels": [str(row["sentinel_id"]) for row in sentinels],
        "deltas": deltas,
        "rows": int(len(truth)),
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "python": platform.python_version(),
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in source_paths
        },
        "output_sha256": {
            str(truth_path.relative_to(ROOT)): _sha256(truth_path),
            str(integrity_path.relative_to(ROOT)): _sha256(integrity_path),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(integrity, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

