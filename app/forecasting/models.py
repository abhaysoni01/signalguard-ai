"""Rights-gated, provider-independent probability estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.schemas import DataMode


class TrainingRightsError(PermissionError):
    pass


@dataclass(frozen=True)
class TrainingSet:
    features: pd.DataFrame
    target: pd.Series
    training_permitted: bool
    source_ids: tuple[str, ...]
    data_mode: DataMode
    simulation: bool = False


class ForecastModel(Protocol):
    model_id: str

    def fit(self, training: TrainingSet) -> "ForecastModel": ...
    def predict_probability(self, features: pd.DataFrame) -> np.ndarray: ...
    def feature_contributions(self, features: pd.DataFrame) -> list[dict]: ...


class RightsGatedModel:
    model_id = "abstract"

    @staticmethod
    def _authorized(training: TrainingSet) -> tuple[pd.DataFrame, pd.Series]:
        # This check is deliberately before every estimator/preprocessor fit call.
        if not training.training_permitted:
            raise TrainingRightsError("provider terms do not permit model training or calibration")
        if training.data_mode == DataMode.SYNTHETIC and not training.simulation:
            raise TrainingRightsError("synthetic fixtures cannot be fitted as public forecasts")
        if not training.source_ids:
            raise TrainingRightsError("training data must have source provenance")
        X = training.features.replace([np.inf, -np.inf], np.nan)
        usable = X.notna().all(axis=1) & training.target.notna()
        X = X.loc[usable]
        y = training.target.loc[usable].astype(int)
        if len(y) < 2 or y.nunique() < 2:
            raise ValueError("training data must contain both target classes")
        return X, y


class HistoricalEmpiricalBaseline(RightsGatedModel):
    """Empirical frequency baseline; it is an estimator and requires training rights."""

    model_id = "historical_empirical_baseline"

    def __init__(self) -> None:
        self.probability: float | None = None

    def fit(self, training: TrainingSet) -> "HistoricalEmpiricalBaseline":
        _, y = self._authorized(training)
        self.probability = float(y.mean())
        return self

    def predict_probability(self, features: pd.DataFrame) -> np.ndarray:
        if self.probability is None:
            raise RuntimeError("model has not been fitted")
        return np.full(len(features), self.probability, dtype=float)

    def feature_contributions(self, features: pd.DataFrame) -> list[dict]:
        return []


class LogisticForecastModel(RightsGatedModel):
    model_id = "logistic_regression"

    def __init__(self, *, random_state: int = 17) -> None:
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.feature_names: tuple[str, ...] = ()

    def fit(self, training: TrainingSet) -> "LogisticForecastModel":
        X, y = self._authorized(training)
        self.feature_names = tuple(X.columns)
        self.pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(solver="liblinear", random_state=self.random_state, max_iter=1000)),
        ])
        # StandardScaler is inside the pipeline, so each fit sees training rows only.
        self.pipeline.fit(X, y)
        return self

    def predict_probability(self, features: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("model has not been fitted")
        return self.pipeline.predict_proba(features.loc[:, self.feature_names])[:, 1]

    def feature_contributions(self, features: pd.DataFrame) -> list[dict]:
        if self.pipeline is None:
            return []
        scaler = self.pipeline.named_steps["scale"]
        classifier = self.pipeline.named_steps["logistic"]
        scaled = (features.loc[:, self.feature_names].iloc[-1].to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
        raw = scaled * classifier.coef_[0]
        rows = []
        current_values = features.loc[:, self.feature_names].iloc[-1].to_numpy(dtype=float)
        for name, value, contribution in zip(self.feature_names, current_values, raw):
            direction = "supports" if contribution >= 0 else "weighs against"
            rows.append({
                "feature": name,
                "value": float(value),
                "contribution_to_logit": float(contribution),
                "interpretation": f"This fitted association {direction} benchmark outperformance; it does not establish causation.",
            })
        rows.sort(key=lambda item: abs(item["contribution_to_logit"]), reverse=True)
        # Keep strongest signals while preserving model sign, not a causal explanation.
        return rows[:5]


def new_model(model_id: str, *, random_state: int = 17) -> ForecastModel:
    if model_id == HistoricalEmpiricalBaseline.model_id:
        return HistoricalEmpiricalBaseline()
    if model_id == LogisticForecastModel.model_id:
        return LogisticForecastModel(random_state=random_state)
    raise ValueError(f"unknown forecasting model: {model_id}")
