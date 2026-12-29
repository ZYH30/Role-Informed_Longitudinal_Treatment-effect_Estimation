#!/usr/bin/env python3
"""Stream eMAR detail and retain rows for positively administered insulin events."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


COLUMNS = [
    "subject_id",
    "emar_id",
    "emar_seq",
    "parent_field_ordinal",
    "administration_type",
    "pharmacy_id",
    "complete_dose_not_given",
    "dose_due",
    "dose_due_unit",
    "dose_given",
    "dose_given_unit",
    "will_remainder_of_dose_be_given",
    "product_amount_given",
    "product_unit",
    "product_code",
    "product_description",
    "product_description_other",
    "prior_infusion_rate",
    "infusion_rate",
    "infusion_rate_adjustment",
    "infusion_rate_adjustment_amount",
    "infusion_rate_unit",
    "route",
    "infusion_complete",
    "new_iv_bag_hung",
    "continued_infusion_in_other_location",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/insulin_longitudinal.json")
    parser.add_argument(
        "--emar",
        default="data/derived/feasibility/insulin_auxiliary/emar_candidate_medications.parquet",
    )
    parser.add_argument(
        "--source", default="data/raw_external/mimic-iv-3.1/hosp/emar_detail.csv.gz"
    )
    parser.add_argument(
        "--output",
        default="data/derived/feasibility/insulin_auxiliary/insulin_emar_details.parquet",
    )
    parser.add_argument(
        "--summary", default="results/feasibility/insulin_emar_detail_extraction.json"
    )
    parser.add_argument("--log", default="logs/mimic_insulin_emar_detail_scan.log")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    selected = pd.read_parquet(
        args.emar, columns=["concept", "emar_id", "event_txt"]
    )
    selected = selected.loc[
        selected["concept"].eq("insulin_emar")
        & selected["event_txt"]
        .fillna("")
        .str.lower()
        .str.contains(str(config["emar_administration_regex"]), regex=True)
    ]
    selected_ids = pa.array(
        selected["emar_id"].dropna().astype(str).drop_duplicates().tolist(),
        type=pa.string(),
    )

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    reader = pacsv.open_csv(
        pa.input_stream(args.source),
        read_options=pacsv.ReadOptions(block_size=64 * 1024 * 1024, use_threads=True),
        # Detail fields mix numeric values, free text and the MIMIC redaction
        # token "___". Preserve them as strings and parse only audited fields
        # downstream instead of relying on fragile batch-level inference.
        convert_options=pacsv.ConvertOptions(
            include_columns=COLUMNS,
            column_types={column: pa.string() for column in COLUMNS},
        ),
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # A failed streaming write is not a valid Parquet dataset. This exact file
    # is a reproducible generated artifact, so replace it before a fresh scan.
    output_path.unlink(missing_ok=True)
    writer: pq.ParquetWriter | None = None
    scanned = 0
    kept = 0
    start = time.time()
    try:
        for batch_number, batch in enumerate(reader, start=1):
            scanned += batch.num_rows
            emar_id = batch.column(batch.schema.get_field_index("emar_id"))
            retained = batch.filter(pc.is_in(emar_id, value_set=selected_ids))
            if retained.num_rows:
                if writer is None:
                    writer = pq.ParquetWriter(
                        output_path, retained.schema, compression="zstd"
                    )
                writer.write_batch(retained)
                kept += retained.num_rows
            if batch_number % 10 == 0:
                logging.info(
                    "batches=%s scanned=%s kept=%s",
                    batch_number,
                    scanned,
                    kept,
                )
    finally:
        if writer is not None:
            writer.close()
    payload = {
        "selected_positive_insulin_emar_ids": len(selected_ids),
        "scanned_detail_rows": scanned,
        "kept_detail_rows": kept,
        "elapsed_seconds": time.time() - start,
        "output": str(output_path),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logging.info("completed %s", json.dumps(payload, sort_keys=True))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
