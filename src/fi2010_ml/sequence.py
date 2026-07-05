"""Sequence helpers for neural models that consume rolling feature windows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_sequence_dataset(
    feature_frame: pd.DataFrame,
    labels: pd.Series,
    sequence_length: int,
) -> tuple[np.ndarray, pd.Series]:
    """Convert row-wise features into overlapping fixed-length sequences."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive.")

    features = feature_frame.to_numpy(dtype=np.float32)
    label_series = labels.reset_index(drop=True)
    if len(features) != len(label_series):
        raise ValueError("feature_frame and labels must have the same length.")
    if len(features) < sequence_length:
        raise ValueError("Not enough rows to build at least one sequence.")

    sequences = []
    output_labels = []
    for end_index in range(sequence_length - 1, len(features)):
        start_index = end_index - sequence_length + 1
        sequences.append(features[start_index : end_index + 1])
        output_labels.append(label_series.iloc[end_index])

    return np.stack(sequences), pd.Series(output_labels, dtype=label_series.dtype)
