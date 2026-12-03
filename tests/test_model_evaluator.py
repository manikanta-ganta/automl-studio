"""Focused tests for model evaluation and comparison."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from modules.model_evaluator import (
    evaluate_models,
    generate_comparison_table,
    get_best_model,
)
from modules.model_trainer import train_selected_models
from modules.preprocessor import build_preprocessor


def test_binary_classification_evaluation():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "target": [0, 1] * 4,
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    training = train_selected_models(
        dataframe,
        "target",
        {"Logistic": LogisticRegression(random_state=42)},
        preprocessor,
        "classification",
        test_size=0.25,
        random_state=42,
    )

    results = evaluate_models(
        training.trained_pipelines,
        training.x_test,
        training.y_test,
        "classification",
    )
    result = results["Logistic"]

    assert result["Status"] == "evaluated"
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["precision"] <= 1.0
    assert 0.0 <= result["recall"] <= 1.0
    assert 0.0 <= result["f1_score"] <= 1.0
    assert result["confusion_matrix"].shape == (2, 2)


def test_multiclass_classification_evaluation():
    dataframe = pd.DataFrame(
        {
            "feature": list(range(30)),
            "target": [0, 1, 2] * 10,
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    training = train_selected_models(
        dataframe,
        "target",
        {"Logistic": LogisticRegression(random_state=42, max_iter=1000)},
        preprocessor,
        "classification",
        test_size=0.30,
        random_state=42,
    )

    results = evaluate_models(
        training.trained_pipelines,
        training.x_test,
        training.y_test,
        "classification",
    )
    result = results["Logistic"]

    assert result["Status"] == "evaluated"
    assert result["confusion_matrix"].shape == (3, 3)
    assert result["confusion_matrix_labels"] == [0, 1, 2]


def test_regression_evaluation():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "target": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    training = train_selected_models(
        dataframe,
        "target",
        {"Linear": LinearRegression()},
        preprocessor,
        "regression",
        test_size=0.25,
        random_state=42,
    )

    results = evaluate_models(
        training.trained_pipelines,
        training.x_test,
        training.y_test,
        "regression",
    )
    result = results["Linear"]

    assert result["Status"] == "evaluated"
    assert result["MAE"] >= 0.0
    assert result["MSE"] >= 0.0
    assert result["RMSE"] >= 0.0
    assert isinstance(result["R2"], float)


def test_metric_edge_case_with_one_class_and_zero_division():
    x_test = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
    y_test = pd.Series([1, 1, 1])

    pipeline = LogisticRegression(random_state=42).fit(
        pd.DataFrame({"feature": [1.0, 2.0, 3.0, 4.0]}),
        pd.Series([0, 0, 1, 1]),
    )

    from modules.model_evaluator import evaluate_classification_model

    result = evaluate_classification_model(
        "One Class",
        pipeline,
        x_test,
        y_test,
    )

    assert result["Status"] == "evaluated"
    assert result["ROC-AUC"] is None
    assert all(
        np.isfinite(value)
        for value in (
            result["accuracy"],
            result["precision"],
            result["recall"],
            result["f1_score"],
        )
    )


class RaisingPipeline(Pipeline):
    def predict(self, x):
        raise RuntimeError("prediction failed")


def test_failed_model_prediction_is_isolated():
    pipeline = RaisingPipeline([])
    x_test = pd.DataFrame({"feature": [1.0, 2.0]})
    y_test = pd.Series([0, 1])

    results = evaluate_models(
        {"Raising": pipeline},
        x_test,
        y_test,
        "classification",
    )

    assert results["Raising"]["Status"] == "failed"
    assert "prediction failed" in results["Raising"]["error"]


def test_comparison_table_and_best_model():
    classification_results = {
        "A": {
            "Status": "evaluated",
            "f1_score": 0.70,
        },
        "B": {
            "Status": "evaluated",
            "f1_score": 0.90,
        },
        "C": {
            "Status": "failed",
            "f1_score": None,
        },
    }
    table = generate_comparison_table(
        classification_results,
        "classification",
    )

    assert len(table) == 3
    assert get_best_model(classification_results, "classification") == "B"

    regression_results = {
        "A": {"Status": "evaluated", "R2": 0.80},
        "B": {"Status": "evaluated", "R2": 0.95},
    }
    assert get_best_model(regression_results, "regression") == "B"


def test_invalid_problem_type_is_rejected():
    with pytest.raises(ValueError, match="classification.*regression"):
        evaluate_models({}, pd.DataFrame(), pd.Series(dtype=float), "clustering")
