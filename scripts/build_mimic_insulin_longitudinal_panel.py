#!/usr/bin/env python3
"""Build history-only MIMIC insulin decision panels on fixed time grids.

The panel starts after one full history interval. At decision time d, history
uses events with timestamp < d, action uses events overlapping [d, d+grid),
and next-interval glucose summaries are outcome-only columns. ICU exit during
the action interval is retained and explicitly marked, never selected away.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl


BASE_EXPOSURE_COLUMNS = [
    "insulin_any",
    "insulin_start",
    "insulin_active_at_start",
    "insulin_iv",
    "insulin_non_iv",
    "insulin_tpn",
    "insulin_other",
    "insulin_dose_units",
    "pressor_any",
    "ventilation_any",
    "enteral_nutrition_any",
    "parenteral_nutrition_any",
    "dextrose_metabolic_any",
    "dextrose_carrier_any",
    "enteral_nutrition_hours",
    "parenteral_nutrition_hours",
    "dextrose_metabolic_hours",
    "dextrose_carrier_hours",
]

EXPOSURE_RECENT_COLUMNS = BASE_EXPOSURE_COLUMNS + [
    "inputevents_insulin_any",
    "emar_insulin_any",
]


def read_config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def prior_admission_flags(
    cohort: pd.DataFrame,
    admissions: pd.DataFrame,
    diagnosis_flags: pd.DataFrame,
) -> pd.DataFrame:
    flag_names = [
        "diabetes",
        "sepsis",
        "heart_failure",
        "chronic_kidney_disease",
    ]
    history = admissions[["subject_id", "hadm_id", "dischtime"]].merge(
        diagnosis_flags, on="hadm_id", how="left"
    )
    history[flag_names] = history[flag_names].astype("boolean").fillna(False).astype(bool)
    history = history.loc[history["dischtime"].notna()].sort_values(
        ["subject_id", "dischtime", "hadm_id"]
    )
    lookup: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for subject_id, frame in history.groupby("subject_id", sort=False):
        times = frame["dischtime"].to_numpy(dtype="datetime64[ns]")
        cumulative = np.maximum.accumulate(frame[flag_names].to_numpy(dtype=np.int8), axis=0)
        lookup[int(subject_id)] = (times, cumulative)

    output = np.zeros((len(cohort), len(flag_names)), dtype=np.int8)
    for row_no, row in enumerate(cohort[["subject_id", "intime"]].itertuples(index=False)):
        subject_history = lookup.get(int(row.subject_id))
        if subject_history is None:
            continue
        times, cumulative = subject_history
        index = np.searchsorted(times, np.datetime64(row.intime), side="left") - 1
        if index >= 0:
            output[row_no, :] = cumulative[index, :]
    return pd.DataFrame(
        output.astype(bool),
        columns=[f"prior_{name}" for name in flag_names],
        index=cohort.index,
    )


def build_rich_cohort(root: Path, diagnosis_path: Path, output: Path) -> pd.DataFrame:
    stays = pd.read_csv(
        root / "icu/icustays.csv.gz", parse_dates=["intime", "outtime"]
    )
    patients = pd.read_csv(
        root / "hosp/patients.csv.gz",
        parse_dates=["dod"],
    )
    admissions = pd.read_csv(
        root / "hosp/admissions.csv.gz",
        parse_dates=["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    )
    diagnosis_flags = pd.read_parquet(diagnosis_path)

    cohort = (
        stays.sort_values(["hadm_id", "intime", "stay_id"])
        .drop_duplicates("hadm_id", keep="first")
        .merge(patients, on="subject_id", how="left")
        .merge(admissions, on=["subject_id", "hadm_id"], how="left")
    )
    cohort = cohort.loc[cohort["anchor_age"] >= 18].copy()
    cohort["los_hours"] = (
        cohort["outtime"] - cohort["intime"]
    ).dt.total_seconds() / 3600.0
    cohort = cohort.loc[cohort["los_hours"] > 0].copy()
    cohort = cohort.sort_values(["subject_id", "intime", "stay_id"]).reset_index(drop=True)

    prior = prior_admission_flags(cohort, admissions, diagnosis_flags)
    cohort = pd.concat([cohort, prior], axis=1)
    discharge_flags = diagnosis_flags.rename(
        columns={name: f"discharge_coded_{name}" for name in diagnosis_flags.columns if name != "hadm_id"}
    )
    cohort = cohort.merge(discharge_flags, on="hadm_id", how="left")
    discharge_columns = [c for c in cohort if c.startswith("discharge_coded_")]
    cohort[discharge_columns] = (
        cohort[discharge_columns].astype("boolean").fillna(False).astype(bool)
    )
    cohort["subject_admission_number"] = cohort.groupby("subject_id").cumcount() + 1
    cohort["icu_death"] = (
        cohort["deathtime"].notna()
        & (cohort["deathtime"] >= cohort["intime"])
        & (cohort["deathtime"] <= cohort["outtime"])
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(output, index=False)
    return cohort


def make_decisions(cohort: pd.DataFrame, grid: int, horizon: int) -> pl.DataFrame:
    decision_hours = np.arange(grid, horizon, grid, dtype=np.int16)
    n_times = len(decision_hours)
    repeated_index = np.repeat(np.arange(len(cohort)), n_times)
    tiled_hours = np.tile(decision_hours, len(cohort))
    keep = tiled_hours < cohort["los_hours"].to_numpy()[repeated_index]
    repeated_index = repeated_index[keep]
    tiled_hours = tiled_hours[keep]
    panel = cohort.iloc[repeated_index].copy().reset_index(drop=True)
    panel["decision_hour"] = tiled_hours.astype(np.int16)
    panel["decision_index"] = (panel["decision_hour"] // grid - 1).astype(np.int16)
    panel["history_bin"] = panel["decision_index"].astype(np.int16)
    panel["action_bin"] = (panel["history_bin"] + 1).astype(np.int16)
    panel["grid_hours"] = np.int16(grid)
    panel["full_action_interval_observed"] = (
        panel["los_hours"] >= panel["decision_hour"] + grid
    )
    panel["hours_until_icu_exit"] = panel["los_hours"] - panel["decision_hour"]
    panel.insert(0, "row_id", np.arange(len(panel), dtype=np.int64))
    return pl.from_pandas(panel, nan_to_null=True)


def measurement_event_frame(
    measurement_root: Path,
    cohort_path: Path,
    config: dict[str, object],
    horizon: int,
) -> pl.LazyFrame:
    cohort_stay = pl.scan_parquet(cohort_path).select(
        pl.col("stay_id").cast(pl.Int64), "intime", "outtime"
    )
    cohort_hadm = pl.scan_parquet(cohort_path).select(
        pl.col("hadm_id").cast(pl.Int64),
        pl.col("stay_id").cast(pl.Int64),
        "intime",
        "outtime",
    )
    chart = (
        pl.scan_parquet(measurement_root / "chartevents_core.parquet")
        .select("stay_id", "concept", "charttime", "storetime", pl.col("valuenum").alias("numeric_value"))
        .with_columns(pl.col("stay_id").cast(pl.Int64))
        .join(cohort_stay, on="stay_id", how="inner")
    )
    lab = (
        pl.scan_parquet(measurement_root / "labevents_core.parquet")
        .filter(pl.col("hadm_id").is_not_null())
        .select(
            pl.col("hadm_id").cast(pl.Int64),
            "concept",
            "charttime",
            "storetime",
            pl.col("valuenum").alias("numeric_value"),
        )
        .join(cohort_hadm, on="hadm_id", how="inner")
        .drop("hadm_id")
    )
    urine = (
        pl.scan_parquet(measurement_root / "outputevents_core.parquet")
        .select("stay_id", "concept", "charttime", "storetime", pl.col("value").alias("numeric_value"))
        .with_columns(pl.col("stay_id").cast(pl.Int64))
        .join(cohort_stay, on="stay_id", how="inner")
    )
    events = pl.concat([chart, lab, urine], how="diagonal_relaxed").with_columns(
        ((pl.col("charttime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("relative_hours"),
        ((pl.col("storetime") - pl.col("charttime")).dt.total_seconds() / 3600.0).alias("store_delay_hours"),
    )
    ranges: dict[str, list[float]] = config["measurement_value_ranges"]  # type: ignore[assignment]
    quality = pl.any_horizontal(
        [
            (pl.col("concept") == concept)
            & pl.col("numeric_value").is_between(bounds[0], bounds[1], closed="both")
            for concept, bounds in ranges.items()
        ]
    )
    return events.filter(
        pl.col("relative_hours").is_between(-24.0, float(horizon), closed="left")
        & (pl.col("charttime") < pl.col("outtime"))
        & quality
    ).select("stay_id", "concept", "relative_hours", "numeric_value", "store_delay_hours")


def aggregate_measurements(events: pl.LazyFrame, grid: int, output: Path) -> pl.DataFrame:
    stats = (
        events.with_columns(
            (pl.col("relative_hours") / grid).floor().cast(pl.Int16).alias("bin_index")
        )
        .group_by("stay_id", "concept", "bin_index")
        .agg(
            pl.len().cast(pl.Int32).alias("n"),
            pl.col("numeric_value").sum().alias("sum"),
            pl.col("numeric_value").mean().alias("mean"),
            pl.col("numeric_value").min().alias("min"),
            pl.col("numeric_value").max().alias("max"),
            pl.col("numeric_value").sort_by("relative_hours").last().alias("last"),
            pl.col("relative_hours").max().alias("last_time"),
            pl.col("store_delay_hours").median().alias("store_delay_median"),
        )
        .collect(engine="streaming")
        .sort("stay_id", "concept", "bin_index")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    stats.write_parquet(output, compression="zstd")
    return stats


def expand_intervals(frame: pl.LazyFrame, grid: int, horizon: int) -> pl.LazyFrame:
    prepared = (
        frame.with_columns(
            pl.max_horizontal(pl.col("relative_start"), pl.lit(0.0)).alias("clipped_start"),
            pl.min_horizontal(pl.col("relative_end"), pl.lit(float(horizon))).alias("clipped_end_raw"),
        )
        .with_columns(
            pl.max_horizontal(
                pl.col("clipped_end_raw"), pl.col("clipped_start") + 1.0 / 60.0
            ).alias("clipped_end")
        )
        .filter((pl.col("clipped_start") < horizon) & (pl.col("clipped_end") > 0))
        .with_columns(
            (pl.col("clipped_start") / grid).floor().cast(pl.Int16).alias("start_bin"),
            ((pl.col("clipped_end") - 1e-9) / grid).floor().cast(pl.Int16).alias("end_bin"),
        )
        .with_columns(pl.int_ranges("start_bin", pl.col("end_bin") + 1).alias("bin_index"))
        .explode("bin_index")
        .with_columns(
            (pl.col("bin_index") * grid).cast(pl.Float64).alias("bin_start"),
            ((pl.col("bin_index") + 1) * grid).cast(pl.Float64).alias("bin_end"),
        )
        .with_columns(
            (
                pl.min_horizontal("clipped_end", "bin_end")
                - pl.max_horizontal("clipped_start", "bin_start")
            )
            .clip(lower_bound=0.0)
            .alias("overlap_hours"),
            (
                (pl.col("relative_start") >= pl.col("bin_start"))
                & (pl.col("relative_start") < pl.col("bin_end"))
            ).alias("starts_in_bin"),
            (
                (pl.col("relative_start") <= pl.col("bin_start"))
                & (pl.col("relative_end") > pl.col("bin_start"))
            ).alias("active_at_bin_start"),
        )
    )
    return prepared


def aggregate_interval_exposures(
    action_path: Path,
    nutrition_path: Path,
    cohort_path: Path,
    grid: int,
    horizon: int,
    output: Path,
) -> pl.DataFrame:
    cohort = pl.scan_parquet(cohort_path).select(
        pl.col("stay_id").cast(pl.Int64), "intime", "outtime"
    )
    actions = (
        pl.scan_parquet(action_path)
        .filter(pl.col("candidate").is_in(["repeated_insulin", "vasopressor", "ventilation_oxygen"]))
        .with_columns(pl.col("stay_id").cast(pl.Int64))
        .join(cohort, on="stay_id", how="inner")
        .with_columns(
            ((pl.col("starttime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("relative_start"),
            ((pl.col("endtime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("relative_end_raw"),
            pl.when(pl.col("ordercategoryname") == "01-Drips")
            .then(pl.lit("intravenous_infusion"))
            .when(pl.col("ordercategoryname") == "06-Insulin (Non IV)")
            .then(pl.lit("non_iv"))
            .when(pl.col("ordercategoryname") == "12-Parenteral Nutrition")
            .then(pl.lit("parenteral_nutrition"))
            .otherwise(pl.lit("other"))
            .alias("insulin_mode"),
        )
        .with_columns(
            pl.when(pl.col("relative_end_raw").is_null())
            .then(pl.col("relative_start") + 1.0 / 60.0)
            .otherwise(pl.col("relative_end_raw"))
            .alias("relative_end")
        )
        .filter((pl.col("starttime") < pl.col("outtime")) & (pl.col("endtime") > pl.col("intime")))
    )
    expanded_actions = expand_intervals(actions, grid, horizon).with_columns(
        pl.when((pl.col("relative_end") - pl.col("relative_start")) > 1.0 / 60.0)
        .then(
            pl.col("amount").fill_null(0.0)
            * pl.col("overlap_hours")
            / (pl.col("relative_end") - pl.col("relative_start"))
        )
        .otherwise(pl.when("starts_in_bin").then(pl.col("amount").fill_null(0.0)).otherwise(0.0))
        .alias("allocated_amount")
    )
    action_bins = expanded_actions.group_by("stay_id", "bin_index").agg(
        (pl.col("candidate") == "repeated_insulin").any().cast(pl.Int8).alias("insulin_any"),
        ((pl.col("candidate") == "repeated_insulin") & pl.col("starts_in_bin")).any().cast(pl.Int8).alias("insulin_start"),
        ((pl.col("candidate") == "repeated_insulin") & pl.col("active_at_bin_start")).any().cast(pl.Int8).alias("insulin_active_at_start"),
        ((pl.col("candidate") == "repeated_insulin") & (pl.col("insulin_mode") == "intravenous_infusion")).any().cast(pl.Int8).alias("insulin_iv"),
        ((pl.col("candidate") == "repeated_insulin") & (pl.col("insulin_mode") == "non_iv")).any().cast(pl.Int8).alias("insulin_non_iv"),
        ((pl.col("candidate") == "repeated_insulin") & (pl.col("insulin_mode") == "parenteral_nutrition")).any().cast(pl.Int8).alias("insulin_tpn"),
        ((pl.col("candidate") == "repeated_insulin") & (pl.col("insulin_mode") == "other")).any().cast(pl.Int8).alias("insulin_other"),
        pl.when(pl.col("candidate") == "repeated_insulin").then("allocated_amount").otherwise(0.0).sum().alias("insulin_dose_units"),
        (pl.col("candidate") == "vasopressor").any().cast(pl.Int8).alias("pressor_any"),
        (pl.col("candidate") == "ventilation_oxygen").any().cast(pl.Int8).alias("ventilation_any"),
    )

    nutrition = (
        pl.scan_parquet(nutrition_path)
        .with_columns(pl.col("stay_id").cast(pl.Int64))
        .join(cohort, on="stay_id", how="inner")
        .with_columns(
            ((pl.col("starttime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("relative_start"),
            ((pl.col("endtime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("relative_end_raw"),
            pl.when(
                (pl.col("concept") == "dextrose")
                & (pl.col("ordercategoryname") == "08-Antibiotics (IV)")
            )
            .then(pl.lit("dextrose_carrier"))
            .when(pl.col("concept") == "dextrose")
            .then(pl.lit("dextrose_metabolic"))
            .otherwise(pl.col("concept"))
            .alias("exposure"),
        )
        .with_columns(
            pl.when(pl.col("relative_end_raw").is_null())
            .then(pl.col("relative_start") + 1.0 / 60.0)
            .otherwise(pl.col("relative_end_raw"))
            .alias("relative_end")
        )
        .filter((pl.col("starttime") < pl.col("outtime")) & (pl.col("endtime") > pl.col("intime")))
    )
    expanded_nutrition = expand_intervals(nutrition, grid, horizon)
    nutrition_bins = expanded_nutrition.group_by("stay_id", "bin_index").agg(
        (pl.col("exposure") == "enteral_nutrition").any().cast(pl.Int8).alias("enteral_nutrition_any"),
        (pl.col("exposure") == "parenteral_nutrition").any().cast(pl.Int8).alias("parenteral_nutrition_any"),
        (pl.col("exposure") == "dextrose_metabolic").any().cast(pl.Int8).alias("dextrose_metabolic_any"),
        (pl.col("exposure") == "dextrose_carrier").any().cast(pl.Int8).alias("dextrose_carrier_any"),
        pl.when(pl.col("exposure") == "enteral_nutrition").then("overlap_hours").otherwise(0.0).sum().alias("enteral_nutrition_hours"),
        pl.when(pl.col("exposure") == "parenteral_nutrition").then("overlap_hours").otherwise(0.0).sum().alias("parenteral_nutrition_hours"),
        pl.when(pl.col("exposure") == "dextrose_metabolic").then("overlap_hours").otherwise(0.0).sum().alias("dextrose_metabolic_hours"),
        pl.when(pl.col("exposure") == "dextrose_carrier").then("overlap_hours").otherwise(0.0).sum().alias("dextrose_carrier_hours"),
    )
    exposures = (
        action_bins.join(nutrition_bins, on=["stay_id", "bin_index"], how="full", coalesce=True)
        .with_columns(
            [pl.col(column).fill_null(0) for column in BASE_EXPOSURE_COLUMNS]
        )
        .collect(engine="streaming")
        .sort("stay_id", "bin_index")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    exposures.write_parquet(output, compression="zstd")
    return exposures


def aggregate_emar_medications(
    emar_path: Path,
    insulin_administration_path: Path,
    cohort_path: Path,
    config: dict[str, object],
    grid: int,
    horizon: int,
    output: Path,
) -> pl.DataFrame:
    cohort = pl.scan_parquet(cohort_path).select(
        pl.col("hadm_id").cast(pl.Int64),
        pl.col("stay_id").cast(pl.Int64),
        "intime",
        "outtime",
    )
    steroids = (
        pl.scan_parquet(emar_path)
        .filter(
            pl.col("hadm_id").is_not_null()
            & pl.col("event_txt")
            .fill_null("")
            .str.to_lowercase()
            .str.contains(str(config["emar_administration_regex"]))
            & (pl.col("concept") == "glucocorticoid")
            & ~pl.col("medication")
            .fill_null("")
            .str.to_lowercase()
            .str.contains(str(config["systemic_glucocorticoid_exclusion_regex"]))
        )
        .with_columns(pl.col("hadm_id").cast(pl.Int64))
        .join(cohort, on="hadm_id", how="inner")
        .with_columns(
            ((pl.col("charttime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("relative_hours")
        )
        .filter(
            pl.col("relative_hours").is_between(-24.0, float(horizon), closed="left")
            & (pl.col("charttime") < pl.col("outtime"))
        )
        .unique(["stay_id", "emar_id", "emar_seq"])
        .with_columns(
            (pl.col("relative_hours") / grid).floor().cast(pl.Int16).alias("bin_index")
        )
        .group_by("stay_id", "bin_index")
        .agg(pl.len().cast(pl.Int16).alias("systemic_steroid_count"))
    )
    insulin = (
        pl.scan_parquet(insulin_administration_path)
        .filter(pl.col("hadm_id").is_not_null())
        .with_columns(pl.col("hadm_id").cast(pl.Int64))
        .join(cohort, on="hadm_id", how="inner")
        .with_columns(
            ((pl.col("charttime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias("relative_hours")
        )
        .filter(
            pl.col("relative_hours").is_between(-24.0, float(horizon), closed="left")
            & (pl.col("charttime") < pl.col("outtime"))
        )
        .with_columns(
            (pl.col("relative_hours") / grid).floor().cast(pl.Int16).alias("bin_index")
        )
        .group_by("stay_id", "bin_index")
        .agg(
            pl.len().cast(pl.Int16).alias("emar_insulin_count"),
            (pl.col("emar_insulin_mode") == "intravenous_infusion")
            .any()
            .cast(pl.Int8)
            .alias("emar_insulin_iv"),
            (pl.col("emar_insulin_mode") == "non_iv")
            .any()
            .cast(pl.Int8)
            .alias("emar_insulin_non_iv"),
            (pl.col("emar_insulin_mode") == "unknown")
            .any()
            .cast(pl.Int8)
            .alias("emar_insulin_unknown"),
            pl.when(pl.col("dose_unit_is_insulin_units"))
            .then(pl.col("dose_given_numeric"))
            .otherwise(0.0)
            .sum()
            .alias("emar_insulin_dose_units"),
        )
    )
    medications = (
        steroids.join(
            insulin, on=["stay_id", "bin_index"], how="full", coalesce=True
        )
        .with_columns(
            pl.col("systemic_steroid_count").fill_null(0),
            pl.col("emar_insulin_count").fill_null(0),
            pl.col("emar_insulin_iv").fill_null(0),
            pl.col("emar_insulin_non_iv").fill_null(0),
            pl.col("emar_insulin_unknown").fill_null(0),
            pl.col("emar_insulin_dose_units").fill_null(0.0),
        )
        .collect(engine="streaming")
        .sort("stay_id", "bin_index")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    medications.write_parquet(output, compression="zstd")
    return medications


def harmonize_insulin_sources(
    exposures: pl.DataFrame, emar_medications: pl.DataFrame
) -> pl.DataFrame:
    emar = emar_medications.select(
        "stay_id",
        "bin_index",
        (pl.col("emar_insulin_count") > 0).cast(pl.Int8).alias("emar_insulin_any"),
        "emar_insulin_iv",
        "emar_insulin_non_iv",
        "emar_insulin_unknown",
        "emar_insulin_dose_units",
    )
    combined = exposures.join(
        emar, on=["stay_id", "bin_index"], how="full", coalesce=True
    ).with_columns(
        [pl.col(column).fill_null(0) for column in BASE_EXPOSURE_COLUMNS]
        + [
            pl.col("emar_insulin_any").fill_null(0),
            pl.col("emar_insulin_iv").fill_null(0),
            pl.col("emar_insulin_non_iv").fill_null(0),
            pl.col("emar_insulin_unknown").fill_null(0),
            pl.col("emar_insulin_dose_units").fill_null(0.0),
        ]
    )
    return (
        combined.with_columns(
            pl.col("insulin_any").alias("inputevents_insulin_any")
        )
        .with_columns(
            pl.max_horizontal("inputevents_insulin_any", "emar_insulin_any")
            .cast(pl.Int8)
            .alias("insulin_any"),
            pl.max_horizontal("insulin_start", "emar_insulin_any")
            .cast(pl.Int8)
            .alias("insulin_start"),
            pl.max_horizontal("insulin_iv", "emar_insulin_iv")
            .cast(pl.Int8)
            .alias("insulin_iv"),
            pl.max_horizontal("insulin_non_iv", "emar_insulin_non_iv")
            .cast(pl.Int8)
            .alias("insulin_non_iv"),
            pl.max_horizontal("insulin_other", "emar_insulin_unknown")
            .cast(pl.Int8)
            .alias("insulin_other"),
        )
        .sort("stay_id", "bin_index")
    )


def join_measurement_history(
    panel: pl.DataFrame,
    stats: pl.DataFrame,
    concepts: list[str],
    grid: int,
    horizon: int,
) -> pl.DataFrame:
    max_history_bin = horizon // grid - 2
    lookback_bins = math.ceil(24 / grid)
    for concept in concepts:
        subset = stats.filter(pl.col("concept") == concept).drop("concept")
        prefix = f"h_{concept}"
        recent = subset.select(
            "stay_id",
            pl.col("bin_index").alias("history_bin"),
            *[
                pl.col(column).alias(f"{prefix}_recent_{column}")
                for column in ["n", "sum", "mean", "min", "max", "last"]
            ],
        )
        panel = panel.join(recent, on=["stay_id", "history_bin"], how="left")

        rolling = (
            subset.with_columns(
                pl.int_ranges(
                    pl.col("bin_index"), pl.col("bin_index") + lookback_bins
                ).alias("history_bin")
            )
            .explode("history_bin")
            .filter(pl.col("history_bin").is_between(0, max_history_bin, closed="both"))
            .group_by("stay_id", "history_bin")
            .agg(
                pl.col("n").sum().alias(f"{prefix}_24h_n"),
                pl.col("sum").sum().alias(f"{prefix}_24h_sum"),
                pl.col("min").min().alias(f"{prefix}_24h_min"),
                pl.col("max").max().alias(f"{prefix}_24h_max"),
            )
            .with_columns(
                (pl.col(f"{prefix}_24h_sum") / pl.col(f"{prefix}_24h_n")).alias(
                    f"{prefix}_24h_mean"
                )
            )
        )
        panel = panel.join(rolling, on=["stay_id", "history_bin"], how="left")

        left = panel.select("row_id", "stay_id", "history_bin", "decision_hour").sort(
            "stay_id", "history_bin"
        )
        right = subset.select(
            "stay_id", "bin_index", "last", "last_time"
        ).sort("stay_id", "bin_index")
        last = left.join_asof(
            right,
            left_on="history_bin",
            right_on="bin_index",
            by="stay_id",
            strategy="backward",
            check_sortedness=False,
        ).with_columns(
            (pl.col("decision_hour") - pl.col("last_time")).alias(
                f"{prefix}_time_since_hours"
            )
        )
        last = last.select(
            "row_id",
            pl.when(pl.col(f"{prefix}_time_since_hours") <= 24.0)
            .then(pl.col("last"))
            .otherwise(None)
            .alias(f"{prefix}_last"),
            pl.when(pl.col(f"{prefix}_time_since_hours") <= 24.0)
            .then(pl.col(f"{prefix}_time_since_hours"))
            .otherwise(None)
            .alias(f"{prefix}_time_since_hours"),
        )
        panel = panel.join(last, on="row_id", how="left")
        panel = panel.with_columns(
            pl.col(f"{prefix}_last").is_null().cast(pl.Int8).alias(f"{prefix}_missing")
        )
    return panel


def join_exposure_history(
    panel: pl.DataFrame,
    exposures: pl.DataFrame,
    emar_medications: pl.DataFrame,
    grid: int,
    horizon: int,
) -> pl.DataFrame:
    history = exposures.select(
        "stay_id",
        pl.col("bin_index").alias("history_bin"),
        *[pl.col(column).alias(f"h_{column}_recent") for column in EXPOSURE_RECENT_COLUMNS],
    )
    panel = panel.join(history, on=["stay_id", "history_bin"], how="left")
    panel = panel.with_columns(
        [pl.col(f"h_{column}_recent").fill_null(0) for column in EXPOSURE_RECENT_COLUMNS]
    )

    cumulative = exposures.sort("stay_id", "bin_index").with_columns(
        pl.col("insulin_any").cum_sum().over("stay_id").alias("cum_insulin_intervals"),
        pl.col("insulin_dose_units").cum_sum().over("stay_id").alias("cum_insulin_dose_units"),
        pl.col("pressor_any").cum_sum().over("stay_id").alias("cum_pressor_intervals"),
        pl.col("ventilation_any").cum_sum().over("stay_id").alias("cum_ventilation_intervals"),
    )
    left = panel.select("row_id", "stay_id", "history_bin").sort("stay_id", "history_bin")
    right = cumulative.select(
        "stay_id",
        "bin_index",
        "cum_insulin_intervals",
        "cum_insulin_dose_units",
        "cum_pressor_intervals",
        "cum_ventilation_intervals",
    ).sort("stay_id", "bin_index")
    cumulative_at_decision = left.join_asof(
        right,
        left_on="history_bin",
        right_on="bin_index",
        by="stay_id",
        strategy="backward",
        check_sortedness=False,
    ).select(
        "row_id",
        pl.col("cum_insulin_intervals").fill_null(0).alias("h_cumulative_insulin_intervals"),
        pl.col("cum_insulin_dose_units").fill_null(0).alias("h_cumulative_insulin_dose_units"),
        pl.col("cum_pressor_intervals").fill_null(0).alias("h_cumulative_pressor_intervals"),
        pl.col("cum_ventilation_intervals").fill_null(0).alias("h_cumulative_ventilation_intervals"),
    )
    panel = panel.join(cumulative_at_decision, on="row_id", how="left")

    steroid_recent = emar_medications.select(
        "stay_id",
        pl.col("bin_index").alias("history_bin"),
        pl.col("systemic_steroid_count").alias("h_systemic_steroid_recent_count"),
    )
    panel = panel.join(steroid_recent, on=["stay_id", "history_bin"], how="left")
    lookback_bins = math.ceil(24 / grid)
    max_history_bin = horizon // grid - 2
    steroid_24h = (
        emar_medications.with_columns(
            pl.int_ranges(
                pl.col("bin_index"), pl.col("bin_index") + lookback_bins
            ).alias("history_bin")
        )
        .explode("history_bin")
        .filter(pl.col("history_bin").is_between(0, max_history_bin, closed="both"))
        .group_by("stay_id", "history_bin")
        .agg(pl.col("systemic_steroid_count").sum().alias("h_systemic_steroid_24h_count"))
    )
    panel = panel.join(steroid_24h, on=["stay_id", "history_bin"], how="left")
    panel = panel.with_columns(
        pl.col("h_systemic_steroid_recent_count").fill_null(0),
        pl.col("h_systemic_steroid_24h_count").fill_null(0),
    )

    action = exposures.select(
        "stay_id",
        pl.col("bin_index").alias("action_bin"),
        pl.col("insulin_any").alias("a_insulin_any"),
        pl.col("insulin_start").alias("a_insulin_start"),
        pl.col("insulin_active_at_start").alias("a_insulin_active_at_decision"),
        pl.col("insulin_iv").alias("a_insulin_iv"),
        pl.col("insulin_non_iv").alias("a_insulin_non_iv"),
        pl.col("insulin_tpn").alias("a_insulin_tpn"),
        pl.col("insulin_other").alias("a_insulin_other"),
        pl.col("insulin_dose_units").alias("a_insulin_dose_units"),
        pl.col("inputevents_insulin_any").alias("a_inputevents_insulin_any"),
        pl.col("emar_insulin_any").alias("a_emar_insulin_any"),
    )
    panel = panel.join(action, on=["stay_id", "action_bin"], how="left")
    action_columns = [
        "a_insulin_any",
        "a_insulin_start",
        "a_insulin_active_at_decision",
        "a_insulin_iv",
        "a_insulin_non_iv",
        "a_insulin_tpn",
        "a_insulin_other",
        "a_insulin_dose_units",
        "a_inputevents_insulin_any",
        "a_emar_insulin_any",
    ]
    return panel.with_columns([pl.col(column).fill_null(0) for column in action_columns])


def join_next_glucose(panel: pl.DataFrame, stats: pl.DataFrame) -> pl.DataFrame:
    outcome = stats.filter(pl.col("concept") == "glucose").select(
        "stay_id",
        pl.col("bin_index").alias("action_bin"),
        pl.col("n").alias("y_next_glucose_n"),
        pl.col("mean").alias("y_next_glucose_mean"),
        pl.col("min").alias("y_next_glucose_min"),
        pl.col("max").alias("y_next_glucose_max"),
        pl.col("last").alias("y_next_glucose_last"),
    )
    return panel.join(outcome, on=["stay_id", "action_bin"], how="left").with_columns(
        (pl.col("y_next_glucose_min") < 70).cast(pl.Int8).alias("y_next_hypoglycemia_lt70"),
        (pl.col("y_next_glucose_min") < 54).cast(pl.Int8).alias("y_next_hypoglycemia_lt54"),
        (pl.col("y_next_glucose_max") > 180).cast(pl.Int8).alias("y_next_hyperglycemia_gt180"),
    )


def add_entry_cohorts(panel: pl.DataFrame) -> pl.DataFrame:
    entry = (
        panel.filter(pl.col("decision_index") == 0)
        .select(
            "stay_id",
            pl.col("h_glucose_recent_n").fill_null(0).alias("entry_glucose_n"),
            pl.col("h_glucose_last").alias("entry_glucose_last"),
            pl.col("h_insulin_any_recent").alias("entry_prior_insulin"),
            "prior_diabetes",
        )
        .with_columns(
            (pl.col("entry_glucose_n") > 0).alias("cohort_broad_glucose"),
            (
                (pl.col("entry_glucose_n") > 0)
                & (
                    (pl.col("entry_glucose_last") >= 140)
                    | (pl.col("entry_prior_insulin") > 0)
                    | pl.col("prior_diabetes")
                )
            ).alias("cohort_glycemic_management"),
            (
                (pl.col("entry_glucose_n") > 0)
                & (pl.col("entry_glucose_last") >= 180)
            ).alias("cohort_baseline_hyperglycemia"),
        )
    )
    return panel.join(entry, on="stay_id", how="left")


def validate_and_summarize(panel: pl.DataFrame, grid: int, horizon: int) -> dict[str, object]:
    history_last_columns = [c for c in panel.columns if c.endswith("_time_since_hours")]
    negative_time_since = {
        column: int(panel.select((pl.col(column) < 0).sum()).item())
        for column in history_last_columns
    }
    if any(negative_time_since.values()):
        raise AssertionError(f"future leakage detected in history timestamps: {negative_time_since}")
    if panel.select((pl.col("history_bin") >= pl.col("action_bin")).any()).item():
        raise AssertionError("history/action bin order violated")

    by_time = (
        panel.group_by("decision_index", "decision_hour")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("stay_id").n_unique().alias("n_stays"),
            pl.col("a_insulin_any").mean().alias("action_rate"),
            pl.col("a_insulin_start").mean().alias("start_rate"),
            pl.col("a_insulin_active_at_decision").mean().alias("active_at_decision_rate"),
            pl.col("full_action_interval_observed").mean().alias("full_interval_fraction"),
        )
        .sort("decision_index")
    )
    cohort_counts = {}
    for cohort_name in [
        "cohort_broad_glucose",
        "cohort_glycemic_management",
        "cohort_baseline_hyperglycemia",
    ]:
        subset = panel.filter(pl.col(cohort_name))
        cohort_counts[cohort_name] = {
            "n_stays": int(subset["stay_id"].n_unique()),
            "n_rows": subset.height,
            "action_rate": float(subset["a_insulin_any"].mean()) if subset.height else None,
        }
    return {
        "grid_hours": grid,
        "horizon_hours": horizon,
        "n_rows": panel.height,
        "n_stays": int(panel["stay_id"].n_unique()),
        "n_subjects": int(panel["subject_id"].n_unique()),
        "negative_history_time_since_counts": negative_time_since,
        "cohort_counts": cohort_counts,
        "by_decision_time": by_time.to_dicts(),
        "action_semantics": {
            "main": "union of inputevents insulin overlap and positively administered eMAR insulin in [decision, decision+grid)",
            "inputevents_source_rate": float(panel["a_inputevents_insulin_any"].mean()),
            "emar_source_rate": float(panel["a_emar_insulin_any"].mean()),
            "start_sensitivity": "inputevents start or point eMAR administration in [decision, decision+grid)",
            "active_sensitivity": "an inputevents insulin interval overlaps the exact decision boundary",
        },
        "selection_rule": "row retained if in ICU at decision; full interval observation is a covariate/censoring flag, not an inclusion criterion",
    }


def build_grid(
    cohort: pd.DataFrame,
    cohort_path: Path,
    measurement_events: pl.LazyFrame,
    config: dict[str, object],
    grid: int,
    horizon: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    output_root = Path(args.output_root)
    intermediate = output_root / "intermediate"
    stats_path = intermediate / f"measurement_stats_{grid}h_{horizon}h.parquet"
    if args.reuse_intermediates and stats_path.exists():
        stats = pl.read_parquet(stats_path)
    else:
        stats = aggregate_measurements(measurement_events, grid, stats_path)
    exposure_path = intermediate / f"interval_exposures_{grid}h_{horizon}h.parquet"
    if args.reuse_intermediates and exposure_path.exists():
        exposures = pl.read_parquet(exposure_path)
    else:
        exposures = aggregate_interval_exposures(
            Path(args.actions),
            Path(args.nutrition),
            cohort_path,
            grid,
            horizon,
            exposure_path,
        )
    emar_path = intermediate / f"emar_medications_{grid}h_{horizon}h.parquet"
    emar_medications = aggregate_emar_medications(
        Path(args.emar),
        Path(args.emar_insulin_administrations),
        cohort_path,
        config,
        grid,
        horizon,
        emar_path,
    )
    exposures = harmonize_insulin_sources(exposures, emar_medications)
    exposures.write_parquet(
        intermediate / f"harmonized_interval_exposures_{grid}h_{horizon}h.parquet",
        compression="zstd",
    )
    panel = make_decisions(cohort, grid, horizon)
    panel = join_measurement_history(
        panel,
        stats,
        list(config["primary_history_concepts"]),
        grid,
        horizon,
    )
    panel = join_exposure_history(panel, exposures, emar_medications, grid, horizon)
    panel = join_next_glucose(panel, stats)
    panel = add_entry_cohorts(panel).sort("stay_id", "decision_index")
    summary = validate_and_summarize(panel, grid, horizon)
    output_root.mkdir(parents=True, exist_ok=True)
    panel_path = output_root / f"mimic_insulin_panel_{grid}h_{horizon}h.parquet"
    panel.write_parquet(panel_path, compression="zstd")
    summary["panel_path"] = str(panel_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/insulin_longitudinal.json")
    parser.add_argument("--data-root", default="data/raw_external/mimic-iv-3.1")
    parser.add_argument(
        "--diagnoses",
        default="data/derived/feasibility/insulin_auxiliary/diagnosis_flags.parquet",
    )
    parser.add_argument(
        "--measurements", default="data/derived/feasibility/core_measurements"
    )
    parser.add_argument(
        "--actions", default="data/derived/feasibility/candidate_action_events.parquet"
    )
    parser.add_argument(
        "--nutrition",
        default="data/derived/feasibility/insulin_auxiliary/nutrition_dextrose_events.parquet",
    )
    parser.add_argument(
        "--emar",
        default="data/derived/feasibility/insulin_auxiliary/emar_candidate_medications.parquet",
    )
    parser.add_argument(
        "--emar-insulin-administrations",
        default="data/derived/feasibility/insulin_auxiliary/insulin_emar_administrations.parquet",
    )
    parser.add_argument(
        "--output-root", default="data/derived/insulin_longitudinal"
    )
    parser.add_argument(
        "--summary", default="results/feasibility/insulin_longitudinal_panel_summary.json"
    )
    parser.add_argument("--grids", nargs="+", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--reuse-intermediates", action="store_true")
    args = parser.parse_args()

    config = read_config(Path(args.config))
    grids = args.grids or [int(x) for x in config["grids_hours"]]
    horizon = args.horizon or int(
        config.get("panel_build_horizon_hours", config["primary_horizon_hours"])
    )
    if any(horizon % grid != 0 for grid in grids):
        raise ValueError("horizon must be divisible by every grid")

    output_root = Path(args.output_root)
    cohort_path = output_root / "mimic_insulin_cohort.parquet"
    cohort = build_rich_cohort(Path(args.data_root), Path(args.diagnoses), cohort_path)
    events = measurement_event_frame(
        Path(args.measurements), cohort_path, config, horizon
    )
    summaries = [
        build_grid(cohort, cohort_path, events, config, grid, horizon, args)
        for grid in grids
    ]
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    previous: list[dict[str, object]] = []
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
    keyed = {
        (int(item["grid_hours"]), int(item["horizon_hours"])): item
        for item in previous
    }
    for item in summaries:
        keyed[(int(item["grid_hours"]), int(item["horizon_hours"]))] = item
    combined = [keyed[key] for key in sorted(keyed)]
    summary_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
