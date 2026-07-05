"""CLI for benchmark-style IC analysis of engineered order-book features."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fi2010_ml.config import load_config
from fi2010_ml.ic_analysis import (
    compute_feature_ic_table,
    prepare_labeled_feature_frame,
    summarize_ic_results,
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for feature IC analysis."""
    parser = argparse.ArgumentParser(
        description="Run FI-2010 benchmark IC analysis on engineered order-book features."
    )
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--results",
        default="results/feature_ic_results.csv",
        help="Path to save split-level IC result table.",
    )
    parser.add_argument(
        "--summary",
        default="results/feature_ic_summary.csv",
        help="Path to save aggregated IC summary table.",
    )
    return parser


def _resolve_split_paths(benchmark_root: Path, split_id: int) -> tuple[Path, Path]:
    train_path = benchmark_root / "NoAuction_DecPre_Training" / f"Train_Dst_NoAuction_DecPre_CF_{split_id}.txt"
    test_path = benchmark_root / "NoAuction_DecPre_Testing" / f"Test_Dst_NoAuction_DecPre_CF_{split_id}.txt"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing benchmark pair for CF_{split_id}: {train_path} / {test_path}")
    return train_path, test_path


def main() -> None:
    """Run feature IC analysis on FI-2010 benchmark splits."""
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    benchmark_root = Path(config["data"]["benchmark_root"])
    split_ids = config.get("benchmark", {}).get("cf_splits", [7])
    label_mode = config["labels"]["modes"][0]
    horizon = config["labels"]["horizons"][0]
    feature_variant = config["features"].get("feature_variants", ["depth_plus_window"])[0]

    rows: list[pd.DataFrame] = []
    for split_id in split_ids:
        train_path, test_path = _resolve_split_paths(benchmark_root, split_id)
        for split_part, input_path in [("train", train_path), ("test", test_path)]:
            labeled = prepare_labeled_feature_frame(
                input_path=input_path,
                converted_dir=Path("data/processed") / f"ic_cf_{split_id}" / split_part,
                levels=config["features"]["levels"],
                snapshot_frequency=config["data"]["snapshot_frequency"],
                trading_start_seconds=config["data"]["trading_start_seconds"],
                trading_end_seconds=config["data"]["trading_end_seconds"],
                feature_variant=feature_variant,
                rolling_windows=config["features"].get("rolling_windows"),
                depth_levels=config["features"].get("depth_levels"),
                aggregate_windows=config["features"].get("aggregate_windows"),
                label_mode=label_mode,
                horizon=horizon,
                fixed_threshold=config["labels"]["fixed_threshold"],
                volatility_window=config["labels"].get("volatility_window", 20),
                volatility_scale=config["labels"].get("volatility_scale", 0.5),
                quantile_bounds=(
                    config["labels"].get("quantile_lower", 0.25),
                    config["labels"].get("quantile_upper", 0.75),
                ),
            )
            ic_table = compute_feature_ic_table(labeled, target_column="future_return")
            if ic_table.empty:
                continue
            ic_table["split_id"] = split_id
            ic_table["split_part"] = split_part
            ic_table["label_mode"] = label_mode
            ic_table["feature_variant"] = feature_variant
            ic_table["horizon"] = horizon
            ic_table["volatility_window"] = config["labels"].get("volatility_window", 20)
            ic_table["volatility_scale"] = config["labels"].get("volatility_scale", 0.5)
            rows.append(ic_table)

    results = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    summary = summarize_ic_results(results)

    results_path = Path(args.results)
    summary_path = Path(args.summary)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Saved feature IC results to {results_path}")
    print(f"Saved feature IC summary to {summary_path}")
    if not summary.empty:
        print("Top IC features:")
        print(summary.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
