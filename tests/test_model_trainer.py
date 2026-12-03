"""Focused tests for reproducible model training."""

import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, LinearRegression

from modules.model_trainer import split_data, train_selected_models, TrainingConfig
from modules.preprocessor import build_preprocessor


def test_classification_split_is_stratified_and_reproducible():
    dataframe = pd.DataFrame(
        {
            "feature": list(range(20)),
            "target": [0, 1] * 10,
        }
    )
    config = TrainingConfig(
        test_size=0.25,
        random_state=123,
        problem_type="classification",
    )

    first = split_data(dataframe, "target", config)
    second = split_data(dataframe, "target", config)

    x_train, x_test, y_train, y_test = first
    x_train_again, x_test_again, y_train_again, y_test_again = second

    pd.testing.assert_frame_equal(x_train, x_train_again)
    pd.testing.assert_frame_equal(x_test, x_test_again)
    pd.testing.assert_series_equal(y_train, y_train_again)
    pd.testing.assert_series_equal(y_test, y_test_again)
    assert y_test.nunique() == 2


def test_regression_training():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "target": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
        }
    )
    preprocessor, _ = build_preprocessor(
        dataframe,
        target_column="target",
    )

    result = train_selected_models(
        dataframe,
        "target",
        {"Linear": LinearRegression()},
        preprocessor,
        "regression",
        test_size=0.25,
        random_state=42,
    )

    assert "Linear" in result.trained_pipelines
    assert result.statuses["Linear"]["status"] == "trained"
    assert len(result.x_train) == 6
    assert len(result.x_test) == 2


def test_classification_training_with_logistic_regression():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "category": ["A", "B"] * 4,
            "target": [0, 1] * 4,
        }
    )
    preprocessor, _ = build_preprocessor(
        dataframe,
        target_column="target",
    )

    result = train_selected_models(
        dataframe,
        "target",
        {"Logistic": LogisticRegression(random_state=42, max_iter=1000)},
        preprocessor,
        "classification",
        test_size=0.25,
        random_state=42,
    )

    assert "Logistic" in result.trained_pipelines
    assert result.statuses["Logistic"]["status"] == "trained"


def test_preprocessing_is_fitted_only_on_training_split():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0],
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    preprocessor, _ = build_preprocessor(
        dataframe,
        target_column="target",
    )

    result = train_selected_models(
        dataframe,
        "target",
        {"Logistic": LogisticRegression(random_state=42)},
        preprocessor,
        "classification",
        test_size=0.25,
        random_state=42,
    )

    fitted_pipeline = result.trained_pipelines["Logistic"]
    column_transformer = fitted_pipeline.named_steps["preprocessor"]
    numerical_pipeline = column_transformer.named_transformers_["numerical"]
    scaler = numerical_pipeline.named_steps["scaler"]

    assert scaler.mean_[0] == pytest.approx(result.x_train["feature"].mean())
    assert scaler.mean_[0] != pytest.approx(dataframe["feature"].mean())


def test_individual_failure_does_not_stop_other_models():
    class RaisingEstimator(BaseEstimator):
        def fit(self, x, y):
            raise RuntimeError("intentional failure")

    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    preprocessor, _ = build_preprocessor(
        dataframe,
        target_column="target",
    )

    result = train_selected_models(
        dataframe,
        "target",
        {
            "Failing": RaisingEstimator(),
            "Linear": LinearRegression(),
        },
        preprocessor,
        "regression",
        test_size=0.25,
        random_state=42,
    )

    assert result.statuses["Failing"]["status"] == "failed"
    assert "intentional failure" in result.statuses["Failing"]["error"]
    assert "Linear" in result.trained_pipelines
    assert result.statuses["Linear"]["status"] == "trained"


def test_missing_target_is_removed_for_training_only():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0],
            "target": [1.0, 2.0, None, 4.0],
        }
    )
    original = dataframe.copy(deep=True)

    x_train, x_test, y_train, y_test = split_data(
        dataframe,
        "target",
        TrainingConfig(test_size=0.25, random_state=42, problem_type="regression"),
    )

    pd.testing.assert_frame_equal(dataframe, original)
    assert len(x_train) + len(x_test) == 3
    assert y_train.isna().sum() == 0
    assert y_test.isna().sum() == 0


def test_invalid_split_configuration():
    dataframe = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})

    with pytest.raises(ValueError, match="test_size"):
        split_data(
            dataframe,
            "target",
            TrainingConfig(test_size=1.0),
        )
