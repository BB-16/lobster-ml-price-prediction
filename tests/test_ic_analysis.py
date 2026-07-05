"""Tests for feature IC computation against future-return labels."""

from __future__ import annotations

import pandas as pd

from fi2010_ml.ic_analysis import compute_feature_ic_table, summarize_ic_results
from fi2010_ml.labels import add_fixed_horizon_labels


def test_future_return_is_derived_from_mid_price():
    frame = pd.DataFrame({"mid_price": [100.0, 101.0, 102.0, 103.0]})

    labeled = add_fixed_horizon_labels(frame, horizon=1, threshold=0.0)

    expected = [(101.0 - 100.0) / 100.0, (102.0 - 101.0) / 101.0, (103.0 - 102.0) / 102.0]
    actual = labeled["future_return"].dropna().tolist()
    assert actual == expected


def test_compute_feature_ic_table_returns_ordered_feature_scores():
    frame = pd.DataFrame(
        {
            "order_imbalance_1": [1, 2, 3, 4, 5, 6],
            "spread": [6, 5, 4, 3, 2, 1],
            "future_return": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    )

    result = compute_feature_ic_table(frame, target_column="future_return")

    assert not result.empty
    assert set(result["feature"]) == {"order_imbalance_1", "spread"}
    assert result.iloc[0]["feature"] == "order_imbalance_1"
    assert result.loc[result["feature"] == "order_imbalance_1", "spearman_ic"].iloc[0] == 1.0
    assert result.loc[result["feature"] == "spread", "spearman_ic"].iloc[0] == -1.0


def test_summarize_ic_results_aggregates_across_splits():
    results = pd.DataFrame(
        {
            "feature": ["order_imbalance_1", "order_imbalance_1", "spread"],
            "pearson_ic": [0.2, 0.4, -0.1],
            "spearman_ic": [0.3, 0.5, -0.2],
            "abs_pearson_ic": [0.2, 0.4, 0.1],
            "abs_spearman_ic": [0.3, 0.5, 0.2],
            "sample_size": [100, 120, 110],
        }
    )

    summary = summarize_ic_results(results)

    top = summary.iloc[0]
    assert top["feature"] == "order_imbalance_1"
    assert round(top["mean_spearman_ic"], 6) == 0.4
