#!/usr/bin/env python3
"""Build and audit an outcome-blind, strict MIMIC continuous-IV-insulin action."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PANEL_COLUMNS = [
    "row_id",
    "subject_id",
    "hadm_id",
    "stay_id",
    "intime",
    "outtime",
    "anchor_year_group",
    "decision_index",
    "decision_hour",
    "action_bin",
    "full_action_interval_observed",
    "entry_glucose_n",
    "entry_glucose_last",
    "prior_diabetes",
    "cohort_glycemic_management",
    "a_insulin_iv",
]
FORBIDDEN_OUTCOME_COLUMNS = {
    "deathtime",
    "dod",
    "icu_death",
    "hospital_expire_flag",
    "primary_outcome",
    "y_next_glucose_n",
    "y_next_glucose_mean",
    "y_next_glucose_min",
    "y_next_glucose_max",
    "y_next_hypoglycemia_lt54",
    "y_next_hypoglycemia_lt70",
}
RESULT_IDENTIFIER_COLUMNS = {"row_id", "subject_id", "hadm_id", "stay_id"}


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def temporal_mapping(config: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for split, eras in config["temporal_splits"].items():
        for era in eras:
            if era in mapping:
                raise AssertionError(f"era assigned twice: {era}")
            mapping[str(era)] = str(split)
    return mapping


def inputevent_qualification_expr(config: dict[str, Any]) -> pl.Expr:
    rule = config["source_rules"]["inputevents"]
    status = pl.col("statusdescription").fill_null("").str.to_lowercase()
    positive = pl.col("rate").fill_null(0.0).gt(0.0) | pl.col("amount").fill_null(0.0).gt(0.0)
    return (
        pl.col("candidate").eq(rule["candidate"])
        & pl.col("ordercategoryname").eq(rule["ordercategoryname"])
        & ~status.is_in(rule["excluded_statuses_lower"])
        & pl.col("starttime").is_not_null()
        & pl.col("endtime").is_not_null()
        & pl.col("endtime").gt(pl.col("starttime"))
        & positive
    )


def expand_positive_intervals(
    events: pl.DataFrame, grid_hours: int, horizon_hours: int
) -> pl.DataFrame:
    """Map positive intervals to every left-closed/right-open bin they overlap."""
    if events.is_empty():
        return pl.DataFrame(
            schema={"stay_id": pl.Int64, "bin_index": pl.Int16, "inputevents_iv": pl.Int8}
        )
    expanded = (
        events.with_columns(
            pl.max_horizontal("relative_start", pl.lit(0.0)).alias("clipped_start"),
            pl.min_horizontal(
                "relative_end", "icu_los_hours", pl.lit(float(horizon_hours))
            ).alias("clipped_end"),
        )
        .filter(
            pl.col("clipped_start").lt(float(horizon_hours))
            & pl.col("clipped_end").gt(0.0)
            & pl.col("clipped_end").gt(pl.col("clipped_start"))
        )
        .with_columns(
            (pl.col("clipped_start") / grid_hours)
            .floor()
            .cast(pl.Int16)
            .alias("start_bin"),
            ((pl.col("clipped_end") - 1e-9) / grid_hours)
            .floor()
            .cast(pl.Int16)
            .alias("end_bin"),
        )
        .with_columns(
            pl.int_ranges("start_bin", pl.col("end_bin") + 1).alias("bin_index")
        )
        .explode("bin_index")
        .group_by("stay_id", "bin_index")
        .agg(pl.lit(1, dtype=pl.Int8).alias("inputevents_iv"))
        .sort("stay_id", "bin_index")
    )
    return expanded


def load_panel(config: dict[str, Any], grid: int) -> pl.DataFrame:
    template = config["mimic"]["panel_template"]
    path = project_path(str(template).format(grid=grid))
    schema = pl.read_parquet_schema(path)
    missing = sorted(set(REQUIRED_PANEL_COLUMNS) - set(schema))
    if missing:
        raise KeyError(f"panel missing columns: {missing}")
    configured_hours = config["grids"][str(grid)]["decision_hours"]
    panel = (
        pl.scan_parquet(path)
        .filter(pl.col("decision_hour").is_in(configured_hours))
        .select(REQUIRED_PANEL_COLUMNS)
        .collect(engine="streaming")
        .sort("stay_id", "decision_index")
    )
    mapping = temporal_mapping(config)
    panel = panel.with_columns(
        pl.col("anchor_year_group").replace_strict(mapping).alias("temporal_split")
    )
    return panel


def source_stays(panel: pl.DataFrame) -> pl.DataFrame:
    stays = panel.select("stay_id", "hadm_id", "intime", "outtime").unique()
    if stays["stay_id"].n_unique() != stays.height:
        raise AssertionError("stay_id maps to multiple cohort records")
    return stays.with_columns(
        ((pl.col("outtime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias(
            "icu_los_hours"
        )
    )


def build_inputevents_bins(
    config: dict[str, Any], stays: pl.DataFrame, grid: int
) -> tuple[pl.DataFrame, dict[str, int]]:
    raw_path = project_path(config["mimic"]["candidate_actions"])
    raw = (
        pl.scan_parquet(raw_path)
        .filter(
            pl.col("candidate").eq(config["source_rules"]["inputevents"]["candidate"])
            & pl.col("ordercategoryname").eq(
                config["source_rules"]["inputevents"]["ordercategoryname"]
            )
        )
        .select(
            "stay_id",
            "candidate",
            "starttime",
            "endtime",
            "amount",
            "rate",
            "ordercategoryname",
            "statusdescription",
        )
        .join(stays.lazy(), on="stay_id", how="inner")
        .with_columns(
            ((pl.col("starttime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias(
                "relative_start"
            ),
            ((pl.col("endtime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias(
                "relative_end"
            ),
        )
        .collect(engine="streaming")
    )
    status_excluded = (
        raw["statusdescription"]
        .fill_null("")
        .str.to_lowercase()
        .is_in(config["source_rules"]["inputevents"]["excluded_statuses_lower"])
    )
    positive = raw["rate"].fill_null(0.0).gt(0.0) | raw["amount"].fill_null(0.0).gt(0.0)
    duration = raw["endtime"].is_not_null() & raw["starttime"].is_not_null() & raw[
        "endtime"
    ].gt(raw["starttime"])
    overlaps_icu = raw["relative_start"].lt(raw["icu_los_hours"]) & raw[
        "relative_end"
    ].gt(0.0)
    qualified_mask = ~status_excluded & positive & duration & overlaps_icu
    qualified = raw.filter(qualified_mask)
    audit = {
        "iv_drip_rows_in_panel_stays": raw.height,
        "iv_drip_stays": int(raw["stay_id"].n_unique()),
        "status_permitted_rows": int((~status_excluded).sum()),
        "positive_evidence_rows": int(positive.sum()),
        "positive_duration_rows": int(duration.sum()),
        "icu_overlap_rows": int(overlaps_icu.fill_null(False).sum()),
        "strict_qualified_rows": qualified.height,
        "strict_qualified_stays": int(qualified["stay_id"].n_unique()),
    }
    return expand_positive_intervals(
        qualified.select("stay_id", "relative_start", "relative_end", "icu_los_hours"),
        grid,
        int(config["analysis_end_hour"]),
    ), audit


def build_emar_bins(
    config: dict[str, Any], stays: pl.DataFrame, grid: int
) -> tuple[pl.DataFrame, dict[str, int]]:
    path = project_path(config["mimic"]["positive_emar_administrations"])
    modes = config["source_rules"]["emar"]["allowed_modes"]
    raw = (
        pl.scan_parquet(path)
        .select("hadm_id", "charttime", "emar_insulin_mode")
        .filter(pl.col("hadm_id").is_not_null())
        .with_columns(pl.col("hadm_id").cast(pl.Int64))
        .join(stays.lazy(), on="hadm_id", how="inner")
        .with_columns(
            ((pl.col("charttime") - pl.col("intime")).dt.total_seconds() / 3600.0).alias(
                "relative_hours"
            )
        )
        .collect(engine="streaming")
    )
    in_icu = (
        raw["relative_hours"].ge(0.0)
        & raw["relative_hours"].lt(raw["icu_los_hours"])
        & raw["relative_hours"].lt(float(config["analysis_end_hour"]))
    )
    qualified = raw.filter(in_icu & raw["emar_insulin_mode"].is_in(modes))
    bins = (
        qualified.with_columns(
            (pl.col("relative_hours") / grid)
            .floor()
            .cast(pl.Int16)
            .alias("bin_index")
        )
        .group_by("stay_id", "bin_index")
        .agg(pl.lit(1, dtype=pl.Int8).alias("emar_iv"))
        .sort("stay_id", "bin_index")
    )
    audit = {
        "positive_emar_rows_joined_to_panel_stays": raw.height,
        "positive_emar_stays": int(raw["stay_id"].n_unique()),
        "positive_emar_rows_in_icu_to_hour24": int(in_icu.sum()),
        "strict_iv_emar_rows": qualified.height,
        "strict_iv_emar_stays": int(qualified["stay_id"].n_unique()),
    }
    return bins, audit


def join_actions(
    config: dict[str, Any], panel: pl.DataFrame, input_bins: pl.DataFrame, emar_bins: pl.DataFrame
) -> pl.DataFrame:
    bins = (
        input_bins.join(emar_bins, on=["stay_id", "bin_index"], how="full", coalesce=True)
        .with_columns(
            pl.col("inputevents_iv").fill_null(0).cast(pl.Int8),
            pl.col("emar_iv").fill_null(0).cast(pl.Int8),
        )
        .with_columns(
            pl.max_horizontal("inputevents_iv", "emar_iv")
            .cast(pl.Int8)
            .alias("strict_iv_union")
        )
    )
    prior = bins.filter(pl.col("bin_index").eq(0)).select(
        "stay_id", pl.col("strict_iv_union").alias("entry_prior_strict_iv")
    )
    output = (
        panel.join(
            bins.rename({"bin_index": "action_bin"}),
            on=["stay_id", "action_bin"],
            how="left",
        )
        .join(prior, on="stay_id", how="left")
        .with_columns(
            pl.col("inputevents_iv").fill_null(0).cast(pl.Int8),
            pl.col("emar_iv").fill_null(0).cast(pl.Int8),
            pl.col("strict_iv_union").fill_null(0).cast(pl.Int8),
            pl.col("entry_prior_strict_iv").fill_null(0).cast(pl.Int8),
        )
        .with_columns(
            pl.col("cohort_glycemic_management").alias("cohort_mimic_glycemic_management"),
            (
                pl.col("entry_glucose_n").fill_null(0).gt(0)
                & (
                    pl.col("entry_glucose_last").ge(140)
                    | pl.col("entry_prior_strict_iv").eq(1)
                    | pl.col("prior_diabetes").fill_null(False)
                )
            ).alias("cohort_core_shared_evidence"),
            pl.col("strict_iv_union")
            .ne(pl.col("a_insulin_iv").cast(pl.Int8))
            .cast(pl.Int8)
            .alias("legacy_action_disagreement"),
        )
    )
    return output


def summarize_stage(frame: pl.DataFrame, grid: int, cohort_name: str) -> pl.DataFrame:
    cohort_column = f"cohort_{cohort_name}"
    return (
        frame.filter(pl.col(cohort_column))
        .group_by("decision_index", "decision_hour")
        .agg(
            pl.len().alias("at_risk_rows"),
            pl.col("strict_iv_union").sum().alias("treated_rows"),
            pl.col("inputevents_iv").sum().alias("inputevents_treated_rows"),
            pl.col("emar_iv").sum().alias("emar_treated_rows"),
            (pl.col("inputevents_iv").eq(1) & pl.col("emar_iv").eq(1))
            .sum()
            .alias("both_source_rows"),
            pl.col("strict_iv_union").mean().alias("action_rate"),
            pl.col("inputevents_iv").mean().alias("inputevents_action_rate"),
            pl.col("emar_iv").mean().alias("emar_action_rate"),
            pl.col("a_insulin_iv").mean().alias("legacy_action_rate"),
            pl.col("legacy_action_disagreement").mean().alias(
                "legacy_action_disagreement_fraction"
            ),
        )
        .with_columns(
            (pl.col("at_risk_rows") - pl.col("treated_rows")).alias("untreated_rows"),
            pl.lit(grid).alias("grid_hours"),
            pl.lit(cohort_name).alias("cohort_version"),
        )
        .select(
            "cohort_version",
            "grid_hours",
            "decision_index",
            "decision_hour",
            "at_risk_rows",
            "treated_rows",
            "untreated_rows",
            "action_rate",
            "inputevents_treated_rows",
            "inputevents_action_rate",
            "emar_treated_rows",
            "emar_action_rate",
            "both_source_rows",
            "legacy_action_rate",
            "legacy_action_disagreement_fraction",
        )
        .sort("decision_index")
    )


def summarize_split_stage(frame: pl.DataFrame, cohort_name: str) -> pl.DataFrame:
    cohort_column = f"cohort_{cohort_name}"
    return (
        frame.filter(pl.col(cohort_column))
        .group_by("temporal_split", "decision_index", "decision_hour")
        .agg(
            pl.len().alias("at_risk_rows"),
            pl.col("strict_iv_union").sum().alias("treated_rows"),
            pl.col("strict_iv_union").mean().alias("action_rate"),
            pl.col("inputevents_iv").mean().alias("inputevents_action_rate"),
            pl.col("emar_iv").mean().alias("emar_action_rate"),
            pl.col("legacy_action_disagreement").mean().alias(
                "legacy_action_disagreement_fraction"
            ),
        )
        .with_columns(
            (pl.col("at_risk_rows") - pl.col("treated_rows")).alias("untreated_rows"),
            pl.lit(cohort_name).alias("cohort_version"),
        )
        .select(
            "cohort_version",
            "temporal_split",
            "decision_index",
            "decision_hour",
            "at_risk_rows",
            "treated_rows",
            "untreated_rows",
            "action_rate",
            "inputevents_action_rate",
            "emar_action_rate",
            "legacy_action_disagreement_fraction",
        )
        .sort("temporal_split", "decision_index")
    )


def switching_count(frame: pl.DataFrame, cohort_column: str) -> int:
    trajectory = (
        frame.filter(pl.col(cohort_column))
        .group_by("stay_id")
        .agg(
            pl.len().alias("visible_decisions"),
            pl.col("strict_iv_union").min().alias("minimum_action"),
            pl.col("strict_iv_union").max().alias("maximum_action"),
        )
    )
    return int(
        trajectory.select(
            (
                pl.col("visible_decisions").ge(2)
                & pl.col("minimum_action").ne(pl.col("maximum_action"))
            ).sum()
        ).item()
    )


def summarize_cohort(frame: pl.DataFrame, grid: int, cohort_name: str) -> dict[str, Any]:
    cohort_column = f"cohort_{cohort_name}"
    subset = frame.filter(pl.col(cohort_column))
    entry = subset.filter(pl.col("decision_index").eq(0))
    last_hour = int(frame["decision_hour"].max())
    retained = subset.filter(
        pl.col("decision_hour").eq(last_hour) & pl.col("full_action_interval_observed")
    )["stay_id"].n_unique()
    entry_stays = entry["stay_id"].n_unique()
    return {
        "cohort_version": cohort_name,
        "grid_hours": grid,
        "eligible_stays": int(entry_stays),
        "visible_rows": subset.height,
        "hour24_retained_stays": int(retained),
        "hour24_retention_fraction": float(retained / entry_stays) if entry_stays else None,
        "switching_stays": switching_count(frame, cohort_column),
        "legacy_action_disagreement_fraction": float(
            subset["legacy_action_disagreement"].mean()
        )
        if subset.height
        else None,
    }


def split_entry_and_overlap(
    frame: pl.DataFrame, cohort_name: str, split_order: list[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    cohort_column = f"cohort_{cohort_name}"
    entry = frame.filter(pl.col(cohort_column) & pl.col("decision_index").eq(0))
    entry_summary = (
        entry.group_by("temporal_split")
        .agg(
            pl.col("stay_id").n_unique().alias("entry_stays"),
            pl.col("subject_id").n_unique().alias("entry_subjects"),
        )
        .with_columns(pl.lit(cohort_name).alias("cohort_version"))
        .select("cohort_version", "temporal_split", "entry_stays", "entry_subjects")
        .sort("temporal_split")
    )
    subjects = {
        split: set(entry.filter(pl.col("temporal_split").eq(split))["subject_id"].to_list())
        for split in split_order
    }
    rows = [
        {
            "cohort_version": cohort_name,
            "left_split": left,
            "right_split": right,
            "overlapping_subjects": len(subjects[left] & subjects[right]),
        }
        for left, right in combinations(split_order, 2)
    ]
    return entry_summary, pl.DataFrame(rows)


def result_headers_have_no_identifiers(output_root: Path) -> bool:
    for path in output_root.glob("*.csv"):
        columns = set(pl.scan_csv(path).collect_schema().names())
        if columns & RESULT_IDENTIFIER_COLUMNS:
            return False
    return True


def build_gate(
    config: dict[str, Any],
    cohort_summary: pl.DataFrame,
    split_entry: pl.DataFrame,
    split_stage: pl.DataFrame,
    overlap: pl.DataFrame,
    integrity: dict[str, Any],
    cohort_name: str,
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    primary = cohort_summary.filter(
        pl.col("cohort_version").eq(cohort_name)
        & pl.col("grid_hours").eq(config["primary_grid_hours"])
    ).row(0, named=True)
    entries = split_entry.filter(pl.col("cohort_version").eq(cohort_name))
    stages = split_stage.filter(pl.col("cohort_version").eq(cohort_name))
    overlaps = overlap.filter(pl.col("cohort_version").eq(cohort_name))
    ranges = stages.group_by("decision_index").agg(
        (pl.col("action_rate").max() - pl.col("action_rate").min()).alias("rate_range")
    )
    checks = {
        "minimum_landmark_sample_pass": primary["eligible_stays"]
        >= thresholds["minimum_primary_landmark_stays"],
        "minimum_split_sample_pass": bool(
            entries["entry_stays"].ge(thresholds["minimum_entry_stays_per_split"]).all()
        ),
        "stage_cell_counts_pass": bool(
            stages["treated_rows"].ge(thresholds["minimum_stage_treated"]).all()
            and stages["untreated_rows"].ge(thresholds["minimum_stage_untreated"]).all()
        ),
        "stage_action_rates_pass": bool(
            stages["action_rate"].ge(thresholds["minimum_stage_action_rate"]).all()
            and stages["action_rate"].le(thresholds["maximum_stage_action_rate"]).all()
        ),
        "switching_pass": primary["switching_stays"]
        >= thresholds["minimum_switching_stays"],
        "hour24_retention_pass": primary["hour24_retention_fraction"]
        >= thresholds["minimum_hour24_retention"],
        "temporal_action_rate_range_pass": bool(
            ranges["rate_range"]
            .le(thresholds["maximum_union_action_rate_range_across_splits"])
            .all()
        ),
        "subject_overlap_pass": bool(
            overlaps["overlapping_subjects"]
            .le(thresholds["maximum_subject_overlap_between_splits"])
            .all()
        ),
        "integrity_pass": bool(integrity["pass"]),
    }
    checks["maximum_union_action_rate_range_across_splits"] = float(
        ranges["rate_range"].max()
    )
    checks["minimum_split_stage_treated"] = int(stages["treated_rows"].min())
    checks["minimum_split_stage_untreated"] = int(stages["untreated_rows"].min())
    checks["minimum_split_stage_action_rate"] = float(stages["action_rate"].min())
    checks["maximum_split_stage_action_rate"] = float(stages["action_rate"].max())
    pass_keys = [key for key in checks if key.endswith("_pass")]
    checks["gate_pass"] = bool(all(checks[key] for key in pass_keys))
    return checks


def write_eicu_alignment(
    config: dict[str, Any], stage_summary: pl.DataFrame, output: Path
) -> None:
    eicu = pl.read_csv(
        project_path(config["eicu_reference"]["grid_results"])
        / "stage_action_support.csv"
    ).filter(
        pl.col("grid_minutes").eq(360)
        & pl.col("action_definition").eq("event_in_window")
    )
    mimic = stage_summary.filter(pl.col("grid_hours").eq(6)).select(
        "cohort_version",
        "decision_index",
        pl.col("at_risk_rows").alias("mimic_at_risk_rows"),
        pl.col("action_rate").alias("mimic_action_rate"),
    )
    alignment = mimic.join(
        eicu.select(
            "decision_index",
            pl.col("at_risk_rows").alias("eicu_at_risk_rows"),
            pl.col("action_rate").alias("eicu_action_rate"),
        ),
        on="decision_index",
        how="left",
    ).with_columns(
        (pl.col("mimic_action_rate") - pl.col("eicu_action_rate"))
        .abs()
        .alias("absolute_crude_action_rate_difference"),
        pl.lit(False).alias("cohort_mapping_exact"),
        pl.lit("descriptive_not_a_transport_gate").alias("interpretation"),
    )
    alignment.write_csv(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/mimic_eicu_iv_treatment_harmonization_v1.json"
    )
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = project_path(args.config)
    config = load_json(config_path)
    if set(REQUIRED_PANEL_COLUMNS) & FORBIDDEN_OUTCOME_COLUMNS:
        raise AssertionError("outcome column entered required panel columns")
    if config["outcome_columns_used"]:
        raise AssertionError("harmonization audit must remain outcome blind")

    output_root = project_path(config["mimic"]["output_directory"])
    derived_root = project_path(config["mimic"]["derived_action_directory"])
    output_root.mkdir(parents=True, exist_ok=True)
    derived_root.mkdir(parents=True, exist_ok=True)

    cohort_names = list(config["cohorts"])
    stage_frames: list[pl.DataFrame] = []
    cohort_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    derived_hashes: dict[str, str] = {}
    primary_frame: pl.DataFrame | None = None

    integrity: dict[str, Any] = {
        "duplicate_stay_decision_rows_by_grid": {},
        "union_mismatch_rows_by_grid": {},
        "unexpected_action_values_by_grid": {},
        "unexpected_temporal_splits_by_grid": {},
    }
    for raw_grid in config["grids"]:
        grid = int(raw_grid)
        panel = load_panel(config, grid)
        stays = source_stays(panel)
        input_bins, input_audit = build_inputevents_bins(config, stays, grid)
        emar_bins, emar_audit = build_emar_bins(config, stays, grid)
        frame = join_actions(config, panel, input_bins, emar_bins)

        duplicate = int(frame.select(pl.struct("stay_id", "decision_index").is_duplicated().sum()).item())
        union_mismatch = int(
            frame.select(
                pl.col("strict_iv_union")
                .ne(pl.max_horizontal("inputevents_iv", "emar_iv"))
                .sum()
            ).item()
        )
        unexpected_values = int(
            frame.select(
                (~pl.col("strict_iv_union").is_in([0, 1])
                 | ~pl.col("inputevents_iv").is_in([0, 1])
                 | ~pl.col("emar_iv").is_in([0, 1])).sum()
            ).item()
        )
        unexpected_splits = sorted(
            set(frame["temporal_split"].to_list()) - set(config["temporal_splits"])
        )
        integrity["duplicate_stay_decision_rows_by_grid"][str(grid)] = duplicate
        integrity["union_mismatch_rows_by_grid"][str(grid)] = union_mismatch
        integrity["unexpected_action_values_by_grid"][str(grid)] = unexpected_values
        integrity["unexpected_temporal_splits_by_grid"][str(grid)] = unexpected_splits

        derived = frame.select(
            "row_id",
            "subject_id",
            "hadm_id",
            "stay_id",
            "decision_index",
            "decision_hour",
            "action_bin",
            "temporal_split",
            "cohort_mimic_glycemic_management",
            "cohort_core_shared_evidence",
            "entry_prior_strict_iv",
            "inputevents_iv",
            "emar_iv",
            "strict_iv_union",
            pl.col("a_insulin_iv").cast(pl.Int8).alias("legacy_a_insulin_iv"),
            "legacy_action_disagreement",
        ).sort("stay_id", "decision_index")
        derived_path = derived_root / f"mimic_iv_actions_{grid}h_24h.parquet"
        derived.write_parquet(derived_path, compression="zstd")
        derived_hashes[str(derived_path.relative_to(PROJECT_ROOT))] = sha256_file(derived_path)

        source_rows.append({"grid_hours": grid, "source": "inputevents", **input_audit})
        source_rows.append({"grid_hours": grid, "source": "emar", **emar_audit})
        for cohort_name in cohort_names:
            stage_frames.append(summarize_stage(frame, grid, cohort_name))
            cohort_rows.append(summarize_cohort(frame, grid, cohort_name))
        if grid == int(config["primary_grid_hours"]):
            primary_frame = frame

    if primary_frame is None:
        raise AssertionError("primary grid was not built")

    stage_summary = pl.concat(stage_frames, how="diagonal_relaxed").sort(
        "cohort_version", "grid_hours", "decision_index"
    )
    cohort_summary = pl.DataFrame(cohort_rows).sort("cohort_version", "grid_hours")
    source_summary = pl.DataFrame(source_rows).sort("grid_hours", "source")
    split_stage_frames: list[pl.DataFrame] = []
    split_entry_frames: list[pl.DataFrame] = []
    overlap_frames: list[pl.DataFrame] = []
    split_order = list(config["temporal_splits"])
    for cohort_name in cohort_names:
        split_stage_frames.append(summarize_split_stage(primary_frame, cohort_name))
        entry, overlap = split_entry_and_overlap(primary_frame, cohort_name, split_order)
        split_entry_frames.append(entry)
        overlap_frames.append(overlap)
    split_stage = pl.concat(split_stage_frames).sort(
        "cohort_version", "temporal_split", "decision_index"
    )
    split_entry = pl.concat(split_entry_frames).sort("cohort_version", "temporal_split")
    overlap = pl.concat(overlap_frames).sort("cohort_version", "left_split", "right_split")

    stage_summary.write_csv(output_root / "grid_stage_support.csv")
    cohort_summary.write_csv(output_root / "grid_cohort_summary.csv")
    source_summary.write_csv(output_root / "source_mapping_summary.csv")
    split_stage.write_csv(output_root / "temporal_split_stage_support.csv")
    split_entry.write_csv(output_root / "temporal_split_entry_summary.csv")
    overlap.write_csv(output_root / "subject_overlap_audit.csv")
    write_eicu_alignment(config, stage_summary, output_root / "mimic_eicu_action_alignment.csv")

    integrity["result_headers_exclude_patient_identifiers"] = result_headers_have_no_identifiers(
        output_root
    )
    integrity["outcome_columns_used"] = config["outcome_columns_used"]
    integrity["pass"] = bool(
        all(value == 0 for value in integrity["duplicate_stay_decision_rows_by_grid"].values())
        and all(value == 0 for value in integrity["union_mismatch_rows_by_grid"].values())
        and all(value == 0 for value in integrity["unexpected_action_values_by_grid"].values())
        and all(not value for value in integrity["unexpected_temporal_splits_by_grid"].values())
        and integrity["result_headers_exclude_patient_identifiers"]
        and not integrity["outcome_columns_used"]
    )
    (output_root / "integrity.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )

    gates = {
        cohort_name: build_gate(
            config,
            cohort_summary,
            split_entry,
            split_stage,
            overlap,
            integrity,
            cohort_name,
        )
        for cohort_name in cohort_names
    }
    primary_cohort = "mimic_glycemic_management"
    core_cohort = "core_shared_evidence"
    primary_grid_summary = cohort_summary.filter(
        pl.col("cohort_version").eq(primary_cohort)
        & pl.col("grid_hours").eq(config["primary_grid_hours"])
    ).row(0, named=True)
    legacy_reuse = bool(
        primary_grid_summary["legacy_action_disagreement_fraction"]
        <= config["thresholds"]["maximum_legacy_action_disagreement_fraction_for_reuse"]
    )
    gate_payload = {
        "cohort_gates": gates,
        "mimic_strict_iv_variation_gate_pass": gates[primary_cohort]["gate_pass"],
        "core_shared_evidence_external_readiness_pass": gates[core_cohort]["gate_pass"],
        "legacy_a_insulin_iv_reuse_gate_pass": legacy_reuse,
        "legacy_disagreement_fraction_primary_grid_primary_cohort": primary_grid_summary[
            "legacy_action_disagreement_fraction"
        ],
        "role_and_propensity_audit_unlocked": gates[primary_cohort]["gate_pass"],
        "external_nuisance_support_unlocked": bool(
            gates[primary_cohort]["gate_pass"] and gates[core_cohort]["gate_pass"]
        ),
        "clinical_effect_interpretation_gate_open": False,
        "continuous_glycemia_gate_open": False,
        "policy_gate_open": False,
    }
    (output_root / "harmonization_gate.json").write_text(
        json.dumps(gate_payload, indent=2), encoding="utf-8"
    )

    manifest = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256_file(config_path),
        "contract_sha256": sha256_file(project_path(config["contract"])),
        "input_sha256": {
            config["mimic"]["candidate_actions"]: sha256_file(
                project_path(config["mimic"]["candidate_actions"])
            ),
            config["mimic"]["positive_emar_administrations"]: sha256_file(
                project_path(config["mimic"]["positive_emar_administrations"])
            ),
        },
        "derived_action_sha256": derived_hashes,
        "outcome_columns_used": [],
        "patient_identifiers_persisted_only_under_data_derived": True,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(stage_summary)
    print(split_stage)
    print(json.dumps(gate_payload, indent=2))
    if not integrity["pass"]:
        raise SystemExit("MIMIC IV harmonization integrity gate failed")


if __name__ == "__main__":
    main()
