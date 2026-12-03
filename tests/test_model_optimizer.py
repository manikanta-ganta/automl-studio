"""Focused tests for bounded randomized model optimization."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from modules.model_optimizer import (
    OptimizationConfig,
    get_parameter_distributions,
    get_scoring_metric,
    optimize_model,
    optimize_selected_models,
)
from modules.preprocessor import build_preprocessor, build_model_pipeline


def test_classification_randomized_search():
    dataframe = pd.DataFrame(
        {
            "feature": list(range(24)),
            "target": [0, 1] * 12,
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = build_model_pipeline(preprocessor, LogisticRegression(random_state=42))

    optimized, status = optimize_model(
        "Logistic Regression",
        pipeline,
        dataframe.drop(columns=["target"]),
        dataframe["target"],
        "classification",
        OptimizationConfig(n_iter=2, cv=3, random_state=42),
    )

    assert status["status"] == "optimized"
    assert status["best_params"]
    assert status["best_score"] is not None
    assert "model__C" in status["best_params"]
    assert hasattr(optimized.named_steps["model"], "C")


def test_regression_randomized_search():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "target": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = build_model_pipeline(preprocessor, Ridge(random_state=42))

    optimized, status = optimize_model(
        "Ridge",
        pipeline,
        dataframe.drop(columns=["target"]),
        dataframe["target"],
        "regression",
        OptimizationConfig(n_iter=2, cv=3, random_state=42),
    )

    assert status["status"] == "optimized"
    assert "model__alpha" in status["best_params"]
    assert hasattr(optimized.named_steps["model"], "alpha")


def test_no_parameter_model_is_unchanged():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "target": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = build_model_pipeline(
        preprocessor,
        Ridge(random_state=42),
    )

    optimized, status = optimize_model(
        "Linear Regression",
        pipeline,
        dataframe.drop(columns=["target"]),
        dataframe["target"],
        "regression",
    )

    assert status["status"] == "unchanged"
    assert optimized.named_steps["model"] is not None


def test_selected_models_failure_is_isolated():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = build_model_pipeline(
        preprocessor,
        LogisticRegression(random_state=42),
    )

    result = optimize_selected_models(
        {"Unsupported Model": pipeline, "Logistic Regression": pipeline},
        dataframe.drop(columns=["target"]),
        dataframe["target"],
        "classification",
        config=OptimizationConfig(n_iter=2, cv=3),
    )

    assert "Logistic Regression" in result.optimized_pipelines
    assert result.statuses["Unsupported Model"]["status"] == "unchanged"


def test_unsupported_selected_name_is_reported():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0],
            "target": [0, 1, 0, 1],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = build_model_pipeline(
        preprocessor,
        LogisticRegression(random_state=42),
    )

    result = optimize_selected_models(
        {"Known": pipeline},
        dataframe.drop(columns=["target"]),
        dataframe["target"],
        "classification",
        selected_names=["Missing"],
    )

    assert "Missing" in result.statuses
    assert result.statuses["Missing"]["status"] == "unsupported"


def test_invalid_config_and_problem_type():
    dataframe = pd.DataFrame({"feature": [1.0, 2.0], "target": [0, 1]})
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = build_model_pipeline(
        preprocessor,
        LogisticRegression(random_state=42),
    )

    with pytest.raises(ValueError, match="n_iter"):
        optimize_model(
            "Logistic Regression",
            pipeline,
            dataframe.drop(columns=["target"]),
            dataframe["target"],
            "classification",
            OptimizationConfig(n_iter=0),
        )

    with pytest.raises(ValueError, match="classification.*regression"):
        get_scoring_metric("clustering")


def test_training_data_is_the_only_search_input():
    x_train = pd.DataFrame({"feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    y_train = pd.Series([0, 1, 0, 1, 0, 1])
    x_test = pd.DataFrame({"feature": [1000.0, 2000.0]})

    preprocessor, _ = build_preprocessor(
        pd.concat([x_train, x_test], ignore_index=True).assign(target=0),
        target_column="target",
    )
    pipeline = build_model_pipeline(
        preprocessor,
        LogisticRegression(random_state=42),
    )

    optimized, status = optimize_model(
        "Logistic Regression",
        pipeline,
        x_train,
        y_train,
        "classification",
        OptimizationConfig(n_iter=1, cv=3),
    )

    assert status["status"] == "optimized"
    predictions = optimized.predict(x_test)
    assert len(predictions) == len(x_test)


def test_parameter_distributions_are_limited():
    logistic = get_parameter_distributions("Logistic Regression")
    ridge = get_parameter_distributions("Ridge")

    assert "model__C" in logistic
    assert "model__alpha" in ridge
    assert get_parameter_distributions("Unknown") == {}
