"""Feature IC analysis utilities for FI-2010 order-book factors."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fi2010_ml.pipeline import _select_feature_columns, prepare_lobster_dataset
from fi2010_ml.features import build_feature_variant
from fi2010_ml.fi2010_adapter import convert_fi2010_file
from fi2010_ml.labels import (
    add_adaptive_balanced_horizon_labels,
    add_adaptive_horizon_labels,
    add_fixed_horizon_labels,
    add_quantile_horizon_labels,
)


def _apply_label_mode(
    featured: pd.DataFrame,
    label_mode: str,
    horizon: int,
    fixed_threshold: float,
    volatility_window: int,
    volatility_scale: float,
    quantile_bounds: tuple[float, float],
) -> pd.DataFrame:
    if label_mode == "fixed":
        return add_fixed_horizon_labels(featured, horizon=horizon, threshold=fixed_threshold)
    if label_mode == "adaptive":
        return add_adaptive_horizon_labels(
            featured,
            horizon=horizon,
            volatility_window=volatility_window,
            volatility_scale=volatility_scale,
        )
    if label_mode == "adaptive_balanced":
        return add_adaptive_balanced_horizon_labels(
            featured,
            horizon=horizon,
            volatility_window=volatility_window,
            base_scale=volatility_scale,
            balance_scale=0.5,
        )
    if label_mode == "quantile":
        return add_quantile_horizon_labels(
            featured,
            horizon=horizon,
            lower_quantile=quantile_bounds[0],
            upper_quantile=quantile_bounds[1],
        )
    raise ValueError(f"Unsupported label mode: {label_mode}")


def prepare_labeled_feature_frame(
    input_path: str | Path,
    converted_dir: str | Path,
    *,
    levels: int,
    snapshot_frequency: str,
    trading_start_seconds: float,
    trading_end_seconds: float,
    feature_variant: str,
    rolling_windows: list[int] | None,
    depth_levels: list[int] | None,
    aggregate_windows: list[int] | None,
    label_mode: str,
    horizon: int,
    fixed_threshold: float,
    volatility_window: int,
    volatility_scale: float,
    quantile_bounds: tuple[float, float],
) -> pd.DataFrame:
    """Prepare a labeled feature frame from a raw FI-2010 matrix file."""
    message_path, orderbook_path = convert_fi2010_file(input_path, converted_dir)
    dataset = prepare_lobster_dataset(
        message_path=message_path,
        orderbook_path=orderbook_path,
        levels=levels,
        snapshot_frequency=snapshot_frequency,
        trading_start_seconds=trading_start_seconds,
        trading_end_seconds=trading_end_seconds,
    )
    featured = build_feature_variant(
        dataset,
        feature_variant=feature_variant,
        rolling_windows=rolling_windows,
        depth_levels=depth_levels,
        aggregate_windows=aggregate_windows,
    )
    labeled = _apply_label_mode(
        featured=featured,
        label_mode=label_mode,
        horizon=horizon,
        fixed_threshold=fixed_threshold,
        volatility_window=volatility_window,
        volatility_scale=volatility_scale,
        quantile_bounds=quantile_bounds,
    )
    return labeled


def compute_feature_ic_table(
    frame: pd.DataFrame,
    *,
    target_column: str = "future_return",
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute Pearson and Spearman IC values for each feature against a target."""
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' not found in frame.")

    feature_columns = feature_columns or _select_feature_columns(frame)
    rows: list[dict[str, float | str | int]] = []
    for feature_name in feature_columns:
        if feature_name not in frame.columns:
            continue
        pair = frame[[feature_name, target_column]].dropna()
        if len(pair) < 3:
            continue

        pearson_ic = pair[feature_name].corr(pair[target_column], method="pearson")
        spearman_ic = pair[feature_name].corr(pair[target_column], method="spearman")
        rows.append(
            {
                "feature": feature_name,
                "pearson_ic": pearson_ic,
                "spearman_ic": spearman_ic,
                "abs_pearson_ic": abs(pearson_ic) if pd.notna(pearson_ic) else None,
                "abs_spearman_ic": abs(spearman_ic) if pd.notna(spearman_ic) else None,
                "sample_size": len(pair),
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["abs_spearman_ic", "abs_pearson_ic"], ascending=False).reset_index(drop=True)


def summarize_ic_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate IC results across splits and dataset parts."""
    if results.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "mean_pearson_ic",
                "std_pearson_ic",
                "mean_spearman_ic",
                "std_spearman_ic",
                "mean_abs_pearson_ic",
                "mean_abs_spearman_ic",
                "mean_sample_size",
                "run_count",
            ]
        )

    summary = (
        results.groupby("feature", as_index=False)
        .agg(
            mean_pearson_ic=("pearson_ic", "mean"),
            std_pearson_ic=("pearson_ic", "std"),
            mean_spearman_ic=("spearman_ic", "mean"),
            std_spearman_ic=("spearman_ic", "std"),
            mean_abs_pearson_ic=("abs_pearson_ic", "mean"),
            mean_abs_spearman_ic=("abs_spearman_ic", "mean"),
            mean_sample_size=("sample_size", "mean"),
            run_count=("feature", "count"),
        )
        .sort_values(["mean_abs_spearman_ic", "mean_abs_pearson_ic"], ascending=False)
        .reset_index(drop=True)
    )
    return summary
