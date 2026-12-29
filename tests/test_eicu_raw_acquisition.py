from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "preprocessing"
    / "eicu"
    / "acquire_eicu_crd_raw.py"
)
SPEC = importlib.util.spec_from_file_location("acquire_eicu_crd_raw", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
ACQUIRE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ACQUIRE)


class EicuRawAcquisitionTest(unittest.TestCase):
    def test_dependency_subset_covers_panel_tables(self) -> None:
        required = {
            "admissionDrug.csv.gz",
            "infusionDrug.csv.gz",
            "intakeOutput.csv.gz",
            "lab.csv.gz",
            "nurseCharting.csv.gz",
            "pastHistory.csv.gz",
            "patient.csv.gz",
            "vitalAperiodic.csv.gz",
            "vitalPeriodic.csv.gz",
        }
        self.assertTrue(required.issubset(set(ACQUIRE.DATA_FILES)))

    def test_prompt_command_never_contains_a_password_argument(self) -> None:
        command = ACQUIRE.build_wget_command(
            Path("restricted"), "prompt", "authorized-user", executable="wget"
        )
        self.assertIn("--ask-password", command)
        self.assertNotIn("--password", command)
        self.assertEqual(command.count("authorized-user"), 1)

    def test_checksum_parser_uses_release_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "SHA256SUMS.txt"
            digest = "a" * 64
            path.write_text(f"{digest}  patient.csv.gz\n", encoding="utf-8")
            self.assertEqual(
                ACQUIRE.parse_official_checksums(path), {"patient.csv.gz": digest}
            )


if __name__ == "__main__":
    unittest.main()
