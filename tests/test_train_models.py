"""Tests for supported estimator construction and model fitting entrypoints."""

import importlib.util

import pandas as pd
import pytest

from fi2010_ml.train import build_model, train_model


def test_build_model_supports_random_forest():
    model = build_model("random_forest")
    assert hasattr(model, "fit")
    assert hasattr(model, "predict")


def test_build_model_supports_xgboost():
    model = build_model("xgboost")
    assert hasattr(model, "fit")
    assert hasattr(model, "predict")


def test_build_model_supports_lightgbm_when_installed():
    if importlib.util.find_spec("lightgbm") is None:
        with pytest.raises(ImportError, match="lightgbm is not installed"):
            build_model("lightgbm")
        return

    model = build_model("lightgbm")
    assert hasattr(model, "fit")
    assert hasattr(model, "predict")


def test_build_model_supports_catboost_when_installed():
    if importlib.util.find_spec("catboost") is None:
        with pytest.raises(ImportError, match="catboost is not installed"):
            build_model("catboost")
        return

    model = build_model("catboost")
    assert hasattr(model, "fit")
    assert hasattr(model, "predict")


def test_train_model_supports_lstm_sequence_input():
    features = [
        [[0.0, 1.0], [0.1, 1.1], [0.2, 1.2]],
        [[1.0, 0.0], [1.1, 0.1], [1.2, 0.2]],
        [[2.0, -1.0], [2.1, -0.9], [2.2, -0.8]],
        [[-1.0, 2.0], [-0.9, 2.1], [-0.8, 2.2]],
        [[-2.0, 3.0], [-1.9, 3.1], [-1.8, 3.2]],
        [[3.0, -2.0], [3.1, -1.9], [3.2, -1.8]],
    ]
    labels = pd.Series(["flat", "flat", "up", "up", "down", "down"])

    model = train_model("lstm", features, labels)

    predictions = model.predict(features)
    assert len(predictions) == len(labels)


def test_train_model_fits_requested_estimator():
    features = pd.DataFrame(
        {
            "x1": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "x2": [1.0, 1.0, 0.0, 0.0, -1.0, -1.0],
        }
    )
    labels = pd.Series(["flat", "flat", "up", "up", "down", "down"])

    model = train_model("random_forest", features, labels)

    assert hasattr(model, "predict")
