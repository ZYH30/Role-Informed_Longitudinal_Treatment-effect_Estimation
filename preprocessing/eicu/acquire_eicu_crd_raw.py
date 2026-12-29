#!/usr/bin/env python3
"""Acquire and verify the eICU-CRD v2.0 files used by this project.

The full eICU-CRD is a credentialed PhysioNet resource. This helper does
not bypass access controls and never accepts a password on the command line.
Each user must hold individual access and comply with the applicable DUA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


RELEASE = "2.0"
PROJECT_PAGE = "https://physionet.org/content/eicu-crd/2.0/"
BASE_URL = "https://physionet.org/files/eicu-crd/2.0"
DEFAULT_DESTINATION = Path("data/raw_external/eicu-crd-2.0")
MANIFEST_NAME = "TASK2_EICU_RAW_ACQUISITION_MANIFEST.json"

# This is the manuscript dependency subset, not the complete eICU release.
# Names follow the official v2.0 CSV distribution; BigQuery table identifiers
# are case-normalized and therefore differ from some source filenames.
DATA_FILES: tuple[str, ...] = (
    "admissionDrug.csv.gz",
    "admissionDx.csv.gz",
    "diagnosis.csv.gz",
    "infusionDrug.csv.gz",
    "intakeOutput.csv.gz",
    "lab.csv.gz",
    "medication.csv.gz",
    "nurseCharting.csv.gz",
    "pastHistory.csv.gz",
    "patient.csv.gz",
    "treatment.csv.gz",
    "vitalAperiodic.csv.gz",
    "vitalPeriodic.csv.gz",
)
SUPPORT_FILES: tuple[str, ...] = ("LICENSE.txt", "SHA256SUMS.txt")
DOWNLOAD_FILES: tuple[str, ...] = SUPPORT_FILES + DATA_FILES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_official_checksums(path: Path) -> dict[str, str]:
    """Parse the GNU sha256sum format used by PhysioNet release manifests."""
    checksums: dict[str, str] = {}
    pattern = re.compile(r"^([0-9a-fA-F]{64})\s+[ *](.+?)\s*$")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            checksums[Path(match.group(2)).name] = match.group(1).lower()
    return checksums


def build_wget_command(
    destination: Path,
    auth_mode: str,
    physionet_user: str | None,
    executable: str = "wget",
) -> list[str]:
    command = [
        executable,
        "--continue",
        "--no-verbose",
        "--timeout=60",
        "--waitretry=2",
        "--directory-prefix",
        str(destination),
    ]
    if auth_mode == "prompt":
        if not physionet_user:
            raise ValueError("--physionet-user is required with --auth-mode prompt")
        command.extend(["--user", physionet_user, "--ask-password"])
    elif auth_mode == "netrc":
        command.append("--netrc")
    else:
        raise ValueError(f"unsupported auth mode: {auth_mode}")
    command.extend(f"{BASE_URL}/{name}" for name in DOWNLOAD_FILES)
    return command


def verify_dependency_subset(destination: Path, write_manifest: bool) -> dict[str, Any]:
    checksum_path = destination / "SHA256SUMS.txt"
    official = parse_official_checksums(checksum_path) if checksum_path.is_file() else {}
    records: list[dict[str, Any]] = []
    for name in DOWNLOAD_FILES:
        path = destination / name
        exists = path.is_file()
        observed = sha256_file(path) if exists else None
        expected = official.get(name)
        records.append(
            {
                "filename": name,
                "exists": exists,
                "bytes": path.stat().st_size if exists else 0,
                "sha256": observed,
                "official_sha256": expected,
                "official_checksum_match": (
                    observed == expected if observed is not None and expected is not None else None
                ),
            }
        )

    data_records = [record for record in records if record["filename"] in DATA_FILES]
    all_present = all(bool(record["exists"]) for record in records)
    all_data_checksums_available = all(
        record["official_sha256"] is not None for record in data_records
    )
    all_data_checksums_match = all(
        record["official_checksum_match"] is True for record in data_records
    )
    result: dict[str, Any] = {
        "manifest_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "eICU Collaborative Research Database",
        "release": RELEASE,
        "official_project_page": PROJECT_PAGE,
        "official_file_base_url": BASE_URL,
        "scope": "task2_manuscript_dependency_subset",
        "destination": str(destination.resolve()),
        "credential_material_persisted": False,
        "files": records,
        "all_required_files_present": all_present,
        "all_data_checksums_available": all_data_checksums_available,
        "all_data_checksums_match": all_data_checksums_match,
        "verification_pass": (
            all_present and all_data_checksums_available and all_data_checksums_match
        ),
    }
    if write_manifest:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / MANIFEST_NAME).write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return result


def print_plan(destination: Path) -> None:
    plan = {
        "dataset": "eICU Collaborative Research Database",
        "release": RELEASE,
        "access": "credentialed PhysioNet account, approved training, and signed DUA",
        "individual_access_only": True,
        "project_page": PROJECT_PAGE,
        "destination": str(destination),
        "scope": "task2_manuscript_dependency_subset",
        "files": list(DOWNLOAD_FILES),
        "credentials_are_never_stored_by_this_helper": True,
    }
    print(json.dumps(plan, indent=2))


def run_download(args: argparse.Namespace) -> int:
    if not args.acknowledge_credentialed_access:
        raise SystemExit(
            "Download refused: pass --acknowledge-credentialed-access only after "
            "your individual PhysioNet access, training, and DUA are active."
        )
    executable = shutil.which("wget")
    if executable is None:
        raise SystemExit("GNU Wget is required for the authenticated download path.")
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    command = build_wget_command(
        destination=destination,
        auth_mode=args.auth_mode,
        physionet_user=args.physionet_user,
        executable=executable,
    )
    print(
        f"Downloading {len(DOWNLOAD_FILES)} authorized release files to {destination}. "
        "No password or credential token will be written by this helper."
    )
    subprocess.run(command, check=True)
    result = verify_dependency_subset(destination, write_manifest=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["verification_pass"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan, acquire, or verify the credentialed eICU-CRD v2.0 dependency subset."
    )
    parser.add_argument("action", choices=("plan", "download", "verify"))
    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_DESTINATION,
        help=f"Restricted local directory (default: {DEFAULT_DESTINATION})",
    )
    parser.add_argument(
        "--auth-mode",
        choices=("prompt", "netrc"),
        default="prompt",
        help="Use an interactive password prompt or an existing private .netrc file.",
    )
    parser.add_argument(
        "--physionet-user",
        help="PhysioNet username; required for prompt mode. Passwords are never accepted here.",
    )
    parser.add_argument(
        "--acknowledge-credentialed-access",
        action="store_true",
        help="Confirm that the current user has active individual access and accepts the DUA.",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="For verify, write the local acquisition manifest beside the data files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.action == "plan":
        print_plan(args.destination)
        return 0
    if args.action == "download":
        return run_download(args)
    result = verify_dependency_subset(args.destination.resolve(), args.write_manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["verification_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
