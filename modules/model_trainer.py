"""Reusable train/test splitting and isolated model training utilities."""

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from modules.preprocessor import build_model_pipeline


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for model training."""

    test_size: float = 0.20
    random_state: int = 42
    problem_type: str = "classification"


@dataclass
class TrainingResult:
    """Complete split and per-model training outcome."""

    trained_pipelines: dict[str, Pipeline]
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    statuses: dict[str, dict[str, Any]]


def split_data(
    dataframe: pd.DataFrame,
    target_column: str,
    config: TrainingConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target without modifying the source DataFrame."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The dataset must be a Pandas DataFrame.")
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")

    config = config or TrainingConfig()
    if not 0.0 < config.test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")

    usable = dataframe.dropna(subset=[target_column]).copy(deep=True)
    if usable.empty:
        raise ValueError("No rows remain after removing missing target values.")

    x = usable.drop(columns=[target_column])
    y = usable[target_column]
    if x.shape[1] == 0:
        raise ValueError("No feature columns are available for training.")
    if len(usable) < 2:
        raise ValueError("At least two usable rows are required for splitting.")

    stratify = None
    if config.problem_type.lower() == "classification":
        class_counts = y.value_counts()
        if len(class_counts) > 1 and int(class_counts.min()) >= 2:
            stratify = y

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=stratify,
        )
    except ValueError as exc:
        raise ValueError(f"Could not create a valid train/test split: {exc}") from exc

    if x_train.empty or x_test.empty:
        raise ValueError("Train/test split produced an empty partition.")

    return x_train, x_test, y_train, y_test


def train_selected_models(
    dataframe: pd.DataFrame,
    target_column: str,
    selected_estimators: Mapping[str, BaseEstimator],
    preprocessor: Pipeline,
    problem_type: str,
    test_size: float = 0.20,
    random_state: int = 42,
) -> TrainingResult:
    """Train cloned estimators and pipelines independently."""
    if not isinstance(selected_estimators, Mapping) or not selected_estimators:
        raise ValueError("At least one estimator must be selected.")
    if problem_type.lower() not in {"classification", "regression"}:
        raise ValueError("Problem type must be 'classification' or 'regression'.")

    config = TrainingConfig(
        test_size=test_size,
        random_state=random_state,
        problem_type=problem_type,
    )
    x_train, x_test, y_train, y_test = split_data(
        dataframe,
        target_column,
        config,
    )

    trained_pipelines: dict[str, Pipeline] = {}
    statuses: dict[str, dict[str, Any]] = {}

    for name, estimator in selected_estimators.items():
        try:
            cloned_preprocessor = clone(preprocessor)
            cloned_estimator = clone(estimator)
            pipeline = build_model_pipeline(
                cloned_preprocessor,
                cloned_estimator,
            )
            pipeline.fit(x_train, y_train)
            trained_pipelines[name] = pipeline
            statuses[name] = {
                "status": "trained",
                "error": None,
                "estimator": type(cloned_estimator).__name__,
            }
        except Exception as exc:
            statuses[name] = {
                "status": "failed",
                "error": str(exc),
                "estimator": type(estimator).__name__,
            }

    return TrainingResult(
        trained_pipelines=trained_pipelines,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        statuses=statuses,
    )
