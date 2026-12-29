#!/usr/bin/env python3
"""Build the pre-specified Monte Carlo truth for V3 mild-Q confirmation."""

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

from src.simulation.v3_q_robustness_dgp import simulate_v3_q_robustness_dgp  # noqa: E402


TARGET = "fixed_delta_2_minus_delta_0.5"


def _load(path: Path | str) -> dict[str, Any]:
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
    parser.add_argument("--config", default="configs/v3_confirmation_v1.json")
    parser.add_argument("--authorize-build", action="store_true")
    args = parser.parse_args()
    if not args.authorize_build:
        raise SystemExit("Q truth build requires --authorize-build")

    started = time.time()
    config_path = ROOT / args.config
    config = _load(config_path)
    block = config["q_confirmation"]
    stage2_path = ROOT / config["stage2_config"]
    stage3_path = ROOT / config["stage3_config"]
    base_path = ROOT / config["base_dgp_config"]
    stage2 = _load(stage2_path)
    stage3 = _load(stage3_path)
    base_dgp = _load(base_path)
    structures = {
        str(row["name"]): row for row in stage3["structures"]
    }
    selected_structures = [structures[str(name)] for name in block["structures"]]
    deltas = sorted(float(value) for value in config["candidate"]["deltas"])
    if len(deltas) != 2:
        raise ValueError("Q truth builder requires exactly two deltas")

    output_dir = ROOT / config["output_directory"] / "truth"
    output_dir.mkdir(parents=True, exist_ok=True)
    truth_path = output_dir / "q_truth.csv"
    integrity_path = output_dir / "q_truth_integrity.json"
    manifest_path = output_dir / "q_truth_manifest.json"
    if any(path.exists() for path in (truth_path, integrity_path, manifest_path)):
        raise SystemExit("Q truth already exists; refusing to overwrite frozen truth")

    n = int(block["truth_monte_carlo_n"])
    master_seed = int(block["truth_random_seed"])
    rows: list[dict[str, Any]] = []
    for structure_index, structure in enumerate(selected_structures):
        for cell_index, cell in enumerate(block["cells"]):
            # Common random numbers across the two interventions reduce contrast MC error.
            seed = master_seed + structure_index * 1000 + cell_index * 100
            outcomes: dict[float, np.ndarray] = {}
            for delta in deltas:
                data = simulate_v3_q_robustness_dgp(
                    n,
                    seed,
                    base_dgp,
                    float(cell["confounding_strength"]),
                    str(cell["nonlinearity"]),
                    float(cell["positivity_strength"]),
                    structure,
                    intervention="fixed_stochastic",
                    delta=delta,
                    fixed_policy=stage2["fixed_policy"],
                    sample_outcome=False,
                )
                outcome = data["Y"].to_numpy(dtype=float).copy()
                outcomes[delta] = outcome
                rows.append(
                    {
                        "structure": str(structure["name"]),
                        "cell_id": str(cell["cell_id"]),
                        "family": str(cell["family"]),
                        "target": f"psi_fixed_delta_{delta:g}",
                        "delta": delta,
                        "truth": float(outcome.mean()),
                        "mc_se": float(outcome.std(ddof=1) / np.sqrt(n)),
                        "n": n,
                        "seed": seed,
                    }
                )
                del data
            contrast = outcomes[deltas[1]] - outcomes[deltas[0]]
            rows.append(
                {
                    "structure": str(structure["name"]),
                    "cell_id": str(cell["cell_id"]),
                    "family": str(cell["family"]),
                    "target": TARGET,
                    "delta": np.nan,
                    "truth": float(contrast.mean()),
                    "mc_se": float(contrast.std(ddof=1) / np.sqrt(n)),
                    "n": n,
                    "seed": seed,
                }
            )
            print(
                f"Q truth completed {structure['name']} / {cell['cell_id']}",
                flush=True,
            )
            del outcomes, contrast

    truth = pd.DataFrame(rows).sort_values(
        ["structure", "cell_id", "target"]
    ).reset_index(drop=True)
    expected = len(selected_structures) * len(block["cells"]) * 3
    integrity = {
        "expected_rows": expected,
        "observed_rows": int(len(truth)),
        "duplicate_keys": int(
            truth.duplicated(["structure", "cell_id", "target"]).sum()
        ),
        "nonfinite_truth": int((~np.isfinite(truth["truth"])).sum()),
        "nonpositive_or_nonfinite_mc_se": int(
            ((truth["mc_se"] <= 0.0) | ~np.isfinite(truth["mc_se"])).sum()
        ),
        "target_rows": int(truth["target"].eq(TARGET).sum()),
        "patient_trajectories_written": False,
        "hidden_u_written": False,
    }
    integrity["integrity_pass"] = bool(
        integrity["observed_rows"] == integrity["expected_rows"]
        and integrity["duplicate_keys"] == 0
        and integrity["nonfinite_truth"] == 0
        and integrity["nonpositive_or_nonfinite_mc_se"] == 0
        and integrity["target_rows"]
        == len(selected_structures) * len(block["cells"])
    )
    if not integrity["integrity_pass"]:
        raise RuntimeError(f"Q truth integrity failed: {integrity}")

    truth.to_csv(truth_path, index=False)
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    runner_path = Path(__file__).resolve()
    source_paths = [
        config_path,
        stage2_path,
        stage3_path,
        base_path,
        runner_path,
        ROOT / "src/simulation/v3_q_robustness_dgp.py",
        ROOT / config["contract"],
    ]
    manifest = {
        "stage": "V3_Confirmation_Q_Truth",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.time() - started),
        "truth_random_seed": master_seed,
        "truth_monte_carlo_n": n,
        "structures": list(block["structures"]),
        "cells": [str(row["cell_id"]) for row in block["cells"]],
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
