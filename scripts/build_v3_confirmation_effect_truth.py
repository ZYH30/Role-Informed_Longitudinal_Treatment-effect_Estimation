#!/usr/bin/env python3
"""Build the pre-specified Monte Carlo truth for V3 effect confirmation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.simulation.v2_factorial_role_dgp import simulate_v2_factorial_role_dgp  # noqa: E402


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
        raise SystemExit("effect truth build requires --authorize-build")

    config_path = ROOT / args.config
    config = _load(config_path)
    block = config["effect_confirmation"]
    stage2 = _load(config["stage2_config"])
    base_path = ROOT / config["base_dgp_config"]
    base_dgp = _load(base_path)
    output_dir = ROOT / config["output_directory"] / "truth"
    output_dir.mkdir(parents=True, exist_ok=True)
    truth_path = output_dir / "effect_truth.csv"
    manifest_path = output_dir / "effect_truth_manifest.json"
    if truth_path.exists() or manifest_path.exists():
        raise SystemExit("effect truth already exists; refusing to overwrite frozen truth")

    n = int(block["truth_monte_carlo_n"])
    master_seed = int(block["truth_random_seed"])
    rows: list[dict[str, Any]] = []
    for cell_index, cell in enumerate(block["cells"]):
        levels: dict[float, float] = {}
        variances: dict[float, float] = {}
        for delta_index, delta_value in enumerate(config["candidate"]["deltas"]):
            delta = float(delta_value)
            seed = master_seed + cell_index * 100 + delta_index
            data = simulate_v2_factorial_role_dgp(
                n,
                seed,
                base_dgp,
                float(cell["confounding_strength"]),
                str(cell["nonlinearity"]),
                float(cell["positivity_strength"]),
                intervention="fixed_stochastic",
                delta=delta,
                fixed_policy=stage2["fixed_policy"],
                sample_outcome=False,
            )
            outcome = data["outcome_probability"].to_numpy(dtype=float)
            levels[delta] = float(outcome.mean())
            variances[delta] = float(outcome.var(ddof=1))
            rows.append(
                {
                    "cell_id": cell["cell_id"],
                    "family": cell["family"],
                    "target": f"psi_fixed_delta_{delta:g}",
                    "delta": delta,
                    "truth": levels[delta],
                    "mc_se": float(np.sqrt(variances[delta] / n)),
                    "n": n,
                    "seed": seed,
                }
            )
            del data, outcome
        low, high = min(levels), max(levels)
        rows.append(
            {
                "cell_id": cell["cell_id"],
                "family": cell["family"],
                "target": config["target"],
                "delta": np.nan,
                "truth": levels[high] - levels[low],
                "mc_se": float(np.sqrt((variances[high] + variances[low]) / n)),
                "n": n,
                "seed": master_seed + cell_index * 100,
            }
        )
        print(f"truth completed {cell_index + 1}/{len(block['cells'])}: {cell['cell_id']}", flush=True)

    truth = pd.DataFrame(rows).sort_values(["cell_id", "target"]).reset_index(drop=True)
    truth.to_csv(truth_path, index=False)
    runner_path = Path(__file__).resolve()
    manifest = {
        "stage": "V3_Confirmation_Effect_Truth",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "truth_random_seed": master_seed,
        "truth_monte_carlo_n": n,
        "cells": len(block["cells"]),
        "deltas": list(map(float, config["candidate"]["deltas"])),
        "rows": len(truth),
        "aggregate_only": True,
        "patient_trajectories_written": False,
        "hidden_u_written": False,
        "python": platform.python_version(),
        "source_sha256": {
            str(config_path.relative_to(ROOT)): _sha256(config_path),
            str(base_path.relative_to(ROOT)): _sha256(base_path),
            str(runner_path.relative_to(ROOT)): _sha256(runner_path),
            "src/simulation/v2_factorial_role_dgp.py": _sha256(
                ROOT / "src/simulation/v2_factorial_role_dgp.py"
            ),
        },
        "output_sha256": {str(truth_path.relative_to(ROOT)): _sha256(truth_path)},
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(truth.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
