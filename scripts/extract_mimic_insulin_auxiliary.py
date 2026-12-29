#!/usr/bin/env python3
"""Extract nutrition, dextrose, glucocorticoid and diabetes-history signals."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv


MEDICATION_PATTERNS = {
    "insulin_emar": r"\binsulin\b|humalog|novolog|glargine|lantus|lispro|aspart|\bnph\b",
    "glucocorticoid": r"hydrocortisone|dexamethasone|methylprednisolone|prednisone|prednisolone",
    "diuretic_emar": r"furosemide|\blasix\b|bumetanide|\bbumex\b|torsemide",
    "dextrose_emar": r"\bdextrose\b|\bd50w\b|\bd10w\b",
}
MEDICATION_REGEX = re.compile("|".join(f"(?:{x})" for x in MEDICATION_PATTERNS.values()), re.I)


def write_parquet_frames(frames: list[pd.DataFrame], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        pd.DataFrame().to_parquet(output, index=False)
        return 0
    frame = pd.concat(frames, ignore_index=True, sort=False)
    frame.to_parquet(output, index=False)
    return len(frame)


def extract_input_auxiliary(root: Path, output: Path) -> dict[str, object]:
    items = pd.read_csv(root / "icu/d_items.csv.gz")
    concept_map: dict[int, str] = {}
    nutrition = items.loc[
        (items["linksto"] == "inputevents")
        & items["category"].fillna("").isin(["Nutrition - Enteral", "Nutrition - Parenteral"])
    ]
    for itemid, category in nutrition[["itemid", "category"]].itertuples(index=False):
        concept_map[int(itemid)] = "enteral_nutrition" if category.endswith("Enteral") else "parenteral_nutrition"
    dextrose = items.loc[
        (items["linksto"] == "inputevents")
        & items["label"].fillna("").str.contains(r"^Dextrose", case=False, regex=True)
    ]
    for itemid in dextrose["itemid"]:
        concept_map[int(itemid)] = "dextrose"

    columns = [
        "subject_id", "hadm_id", "stay_id", "starttime", "endtime", "storetime", "itemid",
        "amount", "amountuom", "rate", "rateuom", "orderid", "statusdescription",
        "ordercategoryname", "ordercategorydescription",
    ]
    reader = pacsv.open_csv(
        pa.input_stream(root / "icu/inputevents.csv.gz"),
        read_options=pacsv.ReadOptions(block_size=64 * 1024 * 1024, use_threads=True),
        convert_options=pacsv.ConvertOptions(include_columns=columns),
    )
    value_set = pa.array(sorted(concept_map), type=pa.int64())
    frames: list[pd.DataFrame] = []
    scanned = 0
    for batch_no, batch in enumerate(reader, start=1):
        scanned += batch.num_rows
        item_col = batch.column(batch.schema.get_field_index("itemid"))
        selected = batch.filter(pc.is_in(item_col, value_set=value_set))
        if selected.num_rows:
            frame = selected.to_pandas()
            frame.insert(0, "concept", frame["itemid"].map(concept_map))
            frames.append(frame)
        if batch_no % 10 == 0:
            logging.info("input auxiliary batches=%s scanned=%s kept=%s", batch_no, scanned, sum(len(x) for x in frames))
    kept = write_parquet_frames(frames, output)
    return {"source": "inputevents", "scanned_rows": scanned, "kept_rows": kept, "output": str(output)}


def classify_medication(value: str) -> str | None:
    for concept, pattern in MEDICATION_PATTERNS.items():
        if re.search(pattern, value, flags=re.I):
            return concept
    return None


def extract_emar(root: Path, output: Path) -> dict[str, object]:
    columns = [
        "subject_id", "hadm_id", "emar_id", "emar_seq", "poe_id", "pharmacy_id",
        "charttime", "medication", "event_txt", "scheduletime", "storetime",
    ]
    reader = pacsv.open_csv(
        pa.input_stream(root / "hosp/emar.csv.gz"),
        read_options=pacsv.ReadOptions(block_size=64 * 1024 * 1024, use_threads=True),
        convert_options=pacsv.ConvertOptions(include_columns=columns),
    )
    frames: list[pd.DataFrame] = []
    scanned = 0
    for batch_no, batch in enumerate(reader, start=1):
        scanned += batch.num_rows
        frame = batch.to_pandas()
        medication = frame["medication"].fillna("").astype(str)
        mask = medication.str.contains(MEDICATION_REGEX, regex=True)
        if mask.any():
            selected = frame.loc[mask].copy()
            selected.insert(0, "concept", medication.loc[mask].map(classify_medication))
            frames.append(selected)
        if batch_no % 10 == 0:
            logging.info("emar batches=%s scanned=%s kept=%s", batch_no, scanned, sum(len(x) for x in frames))
    kept = write_parquet_frames(frames, output)
    return {"source": "emar", "scanned_rows": scanned, "kept_rows": kept, "output": str(output)}


def build_diagnosis_flags(root: Path, output: Path) -> dict[str, object]:
    diagnoses = pd.read_csv(root / "hosp/diagnoses_icd.csv.gz", dtype={"icd_code": str, "icd_version": int})
    code = diagnoses["icd_code"].fillna("").str.upper().str.replace(".", "", regex=False)
    diagnoses["diabetes"] = ((diagnoses["icd_version"] == 9) & code.str.startswith("250")) | (
        (diagnoses["icd_version"] == 10) & code.str.match(r"E0[89]|E1[013]")
    )
    diagnoses["sepsis"] = ((diagnoses["icd_version"] == 9) & code.str.match(r"9959[12]|038")) | (
        (diagnoses["icd_version"] == 10) & code.str.match(r"A4[01]|R652")
    )
    diagnoses["heart_failure"] = ((diagnoses["icd_version"] == 9) & code.str.startswith("428")) | (
        (diagnoses["icd_version"] == 10) & code.str.startswith("I50")
    )
    diagnoses["chronic_kidney_disease"] = ((diagnoses["icd_version"] == 9) & code.str.startswith("585")) | (
        (diagnoses["icd_version"] == 10) & code.str.startswith("N18")
    )
    flags = diagnoses.groupby("hadm_id")[["diabetes", "sepsis", "heart_failure", "chronic_kidney_disease"]].max().reset_index()
    output.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(output, index=False)
    return {"source": "diagnoses_icd", "scanned_rows": len(diagnoses), "kept_rows": len(flags), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/raw_external/mimic-iv-3.1")
    parser.add_argument("--output-root", default="data/derived/feasibility/insulin_auxiliary")
    parser.add_argument("--summary", default="results/feasibility/insulin_auxiliary_extraction.json")
    parser.add_argument("--log", default="logs/mimic_insulin_auxiliary_scan.log")
    args = parser.parse_args()

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    start = time.time()
    summaries = [
        extract_input_auxiliary(root, output_root / "nutrition_dextrose_events.parquet"),
        extract_emar(root, output_root / "emar_candidate_medications.parquet"),
        build_diagnosis_flags(root, output_root / "diagnosis_flags.parquet"),
    ]
    payload = {"elapsed_seconds": time.time() - start, "sources": summaries}
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

