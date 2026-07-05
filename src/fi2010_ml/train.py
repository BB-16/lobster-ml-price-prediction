"""Model-building and training utilities for linear, bagging, and boosting baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - exercised through explicit error path tests
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:  # pragma: no cover - exercised through explicit error path tests
    CatBoostClassifier = None


ENCODED_LABEL_MODELS = {"xgboost", "lightgbm", "catboost"}
SEQUENCE_MODELS = {"lstm"}


class LSTMClassifier(nn.Module):
    """A minimal LSTM classifier for fixed-length feature sequences."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.lstm(inputs)
        last_hidden = outputs[:, -1, :]
        return self.classifier(last_hidden)


def encode_labels_for_model(model_name: str, labels: pd.Series) -> tuple[pd.Series, dict[str, int] | None]:
    """
    Encode labels for a given model.
    """
    if model_name not in ENCODED_LABEL_MODELS:
        return labels, None

    classes = sorted(labels.dropna().unique().tolist())
    mapping = {label: index for index, label in enumerate(classes)}
    encoded = labels.map(mapping)
    return encoded, mapping


def decode_predictions_for_model(
    model_name: str,
    predictions,
    mapping: dict[str, int] | None,
) -> pd.Series:
    """
    Decode predictions for a given model.
    """
    if model_name not in ENCODED_LABEL_MODELS.union(SEQUENCE_MODELS) or mapping is None:
        return pd.Series(predictions)

    inverse_mapping = {value: key for key, value in mapping.items()}
    return pd.Series(predictions).map(inverse_mapping)


def build_model(model_name: str):
    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softmax",
            eval_metric="mlogloss",
            random_state=42,
        )
    if model_name == "lightgbm":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed. Install it to use the lightgbm model.")
        return LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            objective="multiclass",
            random_state=42,
            verbosity=-1,
        )
    if model_name == "catboost":
        if CatBoostClassifier is None:
            raise ImportError("catboost is not installed. Install it to use the catboost model.")
        return CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function="MultiClass",
            random_seed=42,
            verbose=False,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def _train_lstm_model(
    features,
    labels: pd.Series,
    *,
    hidden_size: int = 64,
    num_layers: int = 1,
    dropout: float = 0.1,
    epochs: int = 8,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
):
    """Train a compact LSTM classifier on sequence inputs."""
    classes = sorted(labels.dropna().unique().tolist())
    mapping = {label: index for index, label in enumerate(classes)}
    encoded = labels.map(mapping).to_numpy(dtype=np.int64)

    feature_array = np.asarray(features, dtype=np.float32)
    if feature_array.ndim != 3:
        raise ValueError("LSTM training expects features with shape (batch, seq_len, feature_dim).")

    dataset = TensorDataset(
        torch.from_numpy(feature_array),
        torch.from_numpy(encoded),
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = LSTMClassifier(
        input_size=feature_array.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=len(classes),
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for batch_features, batch_labels in dataloader:
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

    class WrappedLSTMModel:
        def __init__(self, classifier, label_mapping):
            self.classifier = classifier
            self._label_mapping = label_mapping
            self._model_name = "lstm"

        def predict(self, features):
            self.classifier.eval()
            feature_tensor = torch.as_tensor(features, dtype=torch.float32)
            with torch.no_grad():
                logits = self.classifier(feature_tensor)
                return torch.argmax(logits, dim=1).cpu().numpy()

    return WrappedLSTMModel(model, mapping)


def train_model(
    model_name: str,
    features: pd.DataFrame,
    labels: pd.Series,
):
    """
    Train a model.
    """
    if model_name == "lstm":
        return _train_lstm_model(features, labels)

    model = build_model(model_name)
    encoded_labels, mapping = encode_labels_for_model(model_name, labels)
    model.fit(features, encoded_labels)
    setattr(model, "_label_mapping", mapping)
    setattr(model, "_model_name", model_name)
    return model


def train_logistic_regression(
    features: pd.DataFrame,
    labels: pd.Series,
) -> Pipeline:
    return train_model("logistic_regression", features, labels)
