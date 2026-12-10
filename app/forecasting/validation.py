"""Purged, chronological expanding-window model evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.forecasting.features import FEATURE_NAMES, HORIZON
from app.forecasting.models import ForecastModel, TrainingSet, new_model
from app.schemas import DataMode


@dataclass(frozen=True)
class Evaluation:
    model_id: str
    sample_count: int
    fold_count: int
    brier_score: float
    log_loss: float
    directional_accuracy: float
    calibration_error: float | None


def purged_training_indices(session_positions: np.ndarray, test_start_position: int, horizon: int) -> np.ndarray:
    """Return indices whose complete forward label ends strictly before test start."""
    return np.flatnonzero(session_positions < test_start_position - horizon)


def walk_forward_evaluate(
    frame: pd.DataFrame,
    *,
    training_permitted: bool,
    source_ids: tuple[str, ...],
    data_mode: DataMode,
    simulation: bool = False,
    horizon: int = HORIZON,
    min_train_samples: int = 40,
    test_block_size: int = 20,
    model_ids: tuple[str, ...] = ("historical_empirical_baseline", "logistic_regression"),
) -> dict[str, Evaluation | None]:
    """No training target may overlap the first forecast target in each test fold."""
    results: dict[str, Evaluation | None] = {}
    if not training_permitted:
        return {model_id: None for model_id in model_ids}
    if (data_mode == DataMode.SYNTHETIC and not simulation) or not source_ids:
        return {model_id: None for model_id in model_ids}

    valid = frame.loc[:, [*FEATURE_NAMES, "target"]].replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return {model_id: None for model_id in model_ids}
    # Position is a common trading session. A horizon-sized embargo purges all
    # training examples whose forward labels could touch this test block.
    positions = np.array([frame.index.get_loc(idx) for idx in valid.index], dtype=int)
    probabilities_by_model: dict[str, list[float]] = {model_id: [] for model_id in model_ids}
    actual_by_model: dict[str, list[int]] = {model_id: [] for model_id in model_ids}
    folds = {model_id: 0 for model_id in model_ids}
    first_test_valid_index = min_train_samples + horizon
    for start in range(first_test_valid_index, len(valid), test_block_size):
        block_end = min(start + test_block_size, len(valid))
        test = valid.iloc[start:block_end]
        if test.empty:
            continue
        first_test_position = positions[start]
        train_indices = purged_training_indices(positions[:start], first_test_position, horizon)
        train = valid.iloc[train_indices]
        if len(train) < min_train_samples or train["target"].nunique() < 2:
            continue
        target_fold = test["target"].astype(int).tolist()
        fold_predictions: dict[str, list[float]] = {}
        for model_id in model_ids:
            estimator: ForecastModel = new_model(model_id)
            try:
                estimator.fit(TrainingSet(
                    features=train.loc[:, FEATURE_NAMES],
                    target=train["target"],
                    training_permitted=True,
                    source_ids=source_ids,
                    data_mode=data_mode, simulation=simulation,
                ))
                probs = estimator.predict_probability(test.loc[:, FEATURE_NAMES])
            except (ValueError, PermissionError):
                continue
            fold_predictions[model_id] = probs.tolist()
            folds[model_id] += 1
        if not fold_predictions:
            continue
        for model_id, probs in fold_predictions.items():
            probabilities_by_model[model_id].extend(probs)
            actual_by_model[model_id].extend(target_fold)

    for model_id in model_ids:
        probs = np.asarray(probabilities_by_model[model_id], dtype=float)
        # Folds can be skipped for an estimator; only score paired observations.
        if folds[model_id] == 0 or probs.size == 0:
            results[model_id] = None
            continue
        y = np.asarray(actual_by_model[model_id], dtype=int)
        probs = np.clip(probs, 1e-15, 1 - 1e-15)
        brier = float(np.mean((probs - y) ** 2))
        logloss = float(-np.mean(y * np.log(probs) + (1 - y) * np.log(1 - probs)))
        directional = float(np.mean((probs >= 0.5) == y))
        calibration = None
        if len(y) >= 30:
            ece = 0.0
            for lower in np.linspace(0, 0.8, 5):
                mask = (probs >= lower) & (probs < lower + 0.2)
                if mask.any():
                    ece += float(mask.mean() * abs(probs[mask].mean() - y[mask].mean()))
            calibration = ece
        results[model_id] = Evaluation(
            model_id=model_id,
            sample_count=int(probs.size),
            fold_count=folds[model_id],
            brier_score=brier,
            log_loss=logloss,
            directional_accuracy=directional,
            calibration_error=calibration,
        )
    return results
