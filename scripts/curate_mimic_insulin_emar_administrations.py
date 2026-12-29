#!/usr/bin/env python3
"""Collapse eMAR detail rows into one audited insulin administration record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl


DETAIL_FIELDS = [
    "administration_type",
    "dose_due",
    "dose_due_unit",
    "dose_given",
    "dose_given_unit",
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
]


def nonempty_first(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .filter(pl.col(column).fill_null("").str.strip_chars() != "")
        .first()
        .alias(column)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--details",
        default="data/derived/feasibility/insulin_auxiliary/insulin_emar_details.parquet",
    )
    parser.add_argument(
        "--emar",
        default="data/derived/feasibility/insulin_auxiliary/emar_candidate_medications.parquet",
    )
    parser.add_argument(
        "--output",
        default="data/derived/feasibility/insulin_auxiliary/insulin_emar_administrations.parquet",
    )
    parser.add_argument(
        "--summary", default="results/feasibility/insulin_emar_administration_curation.json"
    )
    args = parser.parse_args()

    details = (
        pl.scan_parquet(args.details)
        .with_columns(pl.col("emar_seq").cast(pl.Int64, strict=False))
        .group_by("emar_id", "emar_seq")
        .agg(*[nonempty_first(column) for column in DETAIL_FIELDS])
    )
    emar = (
        pl.scan_parquet(args.emar)
        .filter(pl.col("concept") == "insulin_emar")
        .select(
            "subject_id",
            "hadm_id",
            "emar_id",
            "emar_seq",
            "charttime",
            "storetime",
            "medication",
            "event_txt",
        )
    )
    administrations = (
        details.join(emar, on=["emar_id", "emar_seq"], how="inner")
        .with_columns(
            pl.col("administration_type").fill_null("").str.to_lowercase().alias("administration_type_lower"),
            pl.col("dose_given").str.strip_chars().cast(pl.Float64, strict=False).alias("dose_given_numeric"),
            pl.col("dose_given_unit").fill_null("").str.to_lowercase().str.strip_chars().alias("dose_given_unit_normalized"),
        )
        .with_columns(
            pl.when(
                pl.col("administration_type_lower").str.contains(
                    "iv drip|iv infusion|insinf"
                )
            )
            .then(pl.lit("intravenous_infusion"))
            .when(
                pl.col("administration_type_lower").str.contains(
                    "insulin sc|sliding scale|fixed dose|carb counting|sc pump|insss|insfix"
                )
            )
            .then(pl.lit("non_iv"))
            .otherwise(pl.lit("unknown"))
            .alias("emar_insulin_mode"),
            pl.col("dose_given_unit_normalized")
            .str.contains(r"^units?$|^u$|^iu$|^units? ")
            .alias("dose_unit_is_insulin_units"),
        )
        .drop("administration_type_lower")
        .collect(engine="streaming")
        .sort("subject_id", "charttime", "emar_id")
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    administrations.write_parquet(output_path, compression="zstd")
    mode = (
        administrations.group_by("emar_insulin_mode")
        .agg(
            pl.len().alias("n_events"),
            pl.col("dose_given_numeric").is_not_null().sum().alias("n_numeric_dose"),
            pl.col("dose_unit_is_insulin_units").sum().alias("n_insulin_unit_dose"),
        )
        .sort("n_events", descending=True)
    )
    payload = {
        "n_administrations": administrations.height,
        "n_unique_emar_ids": int(administrations["emar_id"].n_unique()),
        "mode_counts": mode.to_dicts(),
        "dose_numeric_fraction": float(administrations["dose_given_numeric"].is_not_null().mean()),
        "insulin_unit_dose_fraction": float(administrations["dose_unit_is_insulin_units"].mean()),
        "route_field_nonempty_fraction": float(
            administrations["route"].fill_null("").str.strip_chars().ne("").mean()
        ),
        "mode_rule": "administration_type; route is empty in this extract",
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
