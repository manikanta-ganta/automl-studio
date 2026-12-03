"""Limited randomized hyperparameter optimization for complete pipelines."""

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class OptimizationConfig:
    """Configuration for randomized model tuning."""

    n_iter: int = 5
    cv: int = 3
    random_state: int = 42


@dataclass
class OptimizationResult:
    """Optimized pipelines and status information."""

    optimized_pipelines: dict[str, Pipeline]
    statuses: dict[str, dict[str, Any]]


def get_parameter_distributions(model_name: str) -> dict[str, Any]:
    """Return limited model-prefixed parameter distributions."""
    distributions: dict[str, dict[str, Any]] = {
        "Logistic Regression": {
            "model__C": stats.loguniform(0.01, 100),
            "model__solver": ["lbfgs", "liblinear"],
        },
        "Decision Tree Classifier": {
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_leaf": stats.randint(1, 8),
        },
        "Random Forest Classifier": {
            "model__n_estimators": stats.randint(50, 151),
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_leaf": stats.randint(1, 5),
        },
        "KNN Classifier": {
            "model__n_neighbors": stats.randint(2, 16),
            "model__weights": ["uniform", "distance"],
        },
        "Gaussian Naive Bayes": {
            "model__var_smoothing": stats.loguniform(1e-11, 1e-7),
        },
        "SVM": {
            "model__C": stats.loguniform(0.01, 100),
            "model__gamma": stats.loguniform(1e-4, 10),
        },
        "XGBoost Classifier": {
            "model__n_estimators": stats.randint(50, 151),
            "model__max_depth": stats.randint(2, 8),
            "model__learning_rate": stats.loguniform(0.01, 0.3),
        },
        "Linear Regression": {},
        "Ridge": {
            "model__alpha": stats.loguniform(0.01, 100),
        },
        "Lasso": {
            "model__alpha": stats.loguniform(0.001, 10),
        },
        "Decision Tree Regressor": {
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_leaf": stats.randint(1, 8),
        },
        "Random Forest Regressor": {
            "model__n_estimators": stats.randint(50, 151),
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_leaf": stats.randint(1, 5),
        },
        "KNN Regressor": {
            "model__n_neighbors": stats.randint(2, 16),
            "model__weights": ["uniform", "distance"],
        },
        "SVR": {
            "model__C": stats.loguniform(0.01, 100),
            "model__gamma": stats.loguniform(1e-4, 10),
            "model__epsilon": stats.loguniform(0.01, 1),
        },
        "XGBoost Regressor": {
            "model__n_estimators": stats.randint(50, 151),
            "model__max_depth": stats.randint(2, 8),
            "model__learning_rate": stats.loguniform(0.01, 0.3),
        },
    }
    return distributions.get(model_name, {})


def get_scoring_metric(problem_type: str) -> str:
    """Return a suitable default tuning metric."""
    normalized = problem_type.lower()
    if normalized == "classification":
        return "f1_macro"
    if normalized == "regression":
        return "r2"
    raise ValueError("Problem type must be 'classification' or 'regression'.")


def optimize_model(
    model_name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    problem_type: str,
    config: OptimizationConfig | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Optimize one complete pipeline using training data only."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Model pipeline must be a sklearn Pipeline.")
    if x_train is None or y_train is None:
        raise ValueError("Training features and target are required.")
    if len(x_train) == 0 or len(y_train) == 0:
        raise ValueError("Training data is empty.")
    if len(x_train) != len(y_train):
        raise ValueError("Training features and target lengths do not match.")

    config = config or OptimizationConfig()
    if config.n_iter < 1:
        raise ValueError("n_iter must be at least 1.")
    if config.cv < 2:
        raise ValueError("cv must be at least 2.")
    if len(x_train) < config.cv:
        raise ValueError(
            f"At least {config.cv} training rows are required for cross-validation."
        )

    distributions = get_parameter_distributions(model_name)
    if not distributions:
        return clone(pipeline), {
            "status": "unchanged",
            "reason": "No bounded parameter search is defined for this model.",
            "best_params": {},
            "best_score": None,
        }

    scoring = get_scoring_metric(problem_type)
    try:
        search = RandomizedSearchCV(
            estimator=clone(pipeline),
            param_distributions=distributions,
            n_iter=min(config.n_iter, 10),
            cv=config.cv,
            scoring=scoring,
            random_state=config.random_state,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        return search.best_estimator_, {
            "status": "optimized",
            "reason": "Randomized search completed successfully.",
            "best_params": dict(search.best_params_),
            "best_score": float(search.best_score_)
        }
    except Exception as exc:
        return clone(pipeline), {
            "status": "failed",
            "reason": str(exc),
            "best_params": {},
            "best_score": None,
        }


def optimize_selected_models(
    trained_pipelines: Mapping[str, Pipeline],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    problem_type: str,
    selected_names: list[str] | None = None,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    """Optimize selected complete pipelines independently."""
    if not isinstance(trained_pipelines, Mapping) or not trained_pipelines:
        raise ValueError("At least one trained pipeline is required.")

    normalized = problem_type.lower()
    if normalized not in {"classification", "regression"}:
        raise ValueError("Problem type must be 'classification' or 'regression'.")

    names = (
        list(trained_pipelines.keys())
        if selected_names is None
        else list(selected_names)
    )
    optimized: dict[str, Pipeline] = {}
    statuses: dict[str, dict[str, Any]] = {}

    for name in names:
        pipeline = trained_pipelines.get(name)
        if pipeline is None:
            statuses[name] = {
                "status": "unsupported",
                "reason": "The model is not in the trained pipeline collection.",
                "best_params": {},
                "best_score": None,
            }
            continue

        try:
            optimized_pipeline, status = optimize_model(
                name,
                pipeline,
                x_train,
                y_train,
                normalized,
                config,
            )
            optimized[name] = optimized_pipeline
            statuses[name] = status
        except Exception as exc:
            optimized[name] = clone(pipeline)
            statuses[name] = {
                "status": "failed",
                "reason": str(exc),
                "best_params": {},
                "best_score": None,
            }

    return OptimizationResult(
        optimized_pipelines=optimized,
        statuses=statuses,
    )
