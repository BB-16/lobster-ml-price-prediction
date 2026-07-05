"""Tests for converting row-wise FI-2010 features into fixed-length sequences."""

from __future__ import annotations

import pandas as pd

from fi2010_ml.sequence import build_sequence_dataset


def test_build_sequence_dataset_returns_overlapping_windows():
    feature_frame = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0],
            "x2": [10.0, 20.0, 30.0, 40.0],
        }
    )
    labels = pd.Series(["a", "b", "c", "d"])

    features, output_labels = build_sequence_dataset(feature_frame, labels, sequence_length=3)

    assert features.shape == (2, 3, 2)
    assert output_labels.tolist() == ["c", "d"]
