import pandas as pd
import pytest
from sklearn.base import BaseEstimator

import modules.model_selector as model_selector
from modules.model_selector import (
    describe_model_selection,
    get_available_model_names,
    get_model_registry,
    get_unavailable_models,
    select_models,
)
from modules.preprocessor import build_model_pipeline, build_preprocessor, fit_preprocessor


def test_classification_model_selection():
    selected = select_models("classification")

    assert "Logistic Regression" in selected
    assert "Decision Tree Classifier" in selected
    assert "Random Forest Classifier" in selected
    assert "KNN Classifier" in selected
    assert "Gaussian Naive Bayes" in selected
    assert "SVM" in selected
    assert all(isinstance(estimator, BaseEstimator) for estimator in selected.values())


def test_regression_model_selection():
    selected = select_models("regression")

    assert "Linear Regression" in selected
    assert "Ridge" in selected
    assert "Lasso" in selected
    assert "Decision Tree Regressor" in selected
    assert "Random Forest Regressor" in selected
    assert "KNN Regressor" in selected
    assert "SVR" in selected
    assert all(isinstance(estimator, BaseEstimator) for estimator in selected.values())


def test_specific_model_selection():
    selected = select_models(
        "classification",
        ["Logistic Regression", "Gaussian Naive Bayes"],
        random_state=123,
    )

    assert set(selected) == {"Logistic Regression", "Gaussian Naive Bayes"}
    assert selected["Logistic Regression"].random_state == 123


def test_invalid_problem_type():
    with pytest.raises(ValueError, match="classification.*regression"):
        get_model_registry("clustering")
    with pytest.raises(ValueError, match="classification.*regression"):
        select_models("invalid")


def test_incompatible_model_name_is_rejected():
    with pytest.raises(ValueError, match="Incompatible or unavailable"):
        select_models("classification", ["Linear Regression"])


def test_optional_xgboost_dependency(monkeypatch):
    monkeypatch.setattr(model_selector, "XGBOOST_AVAILABLE", False)

    classification_unavailable = get_unavailable_models("classification")
    regression_unavailable = get_unavailable_models("regression")

    assert "XGBoost Classifier" in classification_unavailable
    assert "XGBoost Regressor" in regression_unavailable
    assert "optional XGBoost" in classification_unavailable["XGBoost Classifier"]


def test_selected_estimators_fit_with_existing_preprocessor():
    dataframe = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 50.0],
            "city": ["A", "B", "A", "C"],
            "target": [0, 1, 0, 1],
        }
    )
    preprocessor, _ = build_preprocessor(
        dataframe,
        target_column="target",
    )
    estimator = select_models(
        "classification",
        ["Logistic Regression"],
    )["Logistic Regression"]

    pipeline = build_model_pipeline(preprocessor, estimator)
    fitted = pipeline.fit(
        dataframe.drop(columns=["target"]),
        dataframe["target"],
    )

    assert "preprocessor" in fitted.named_steps
    assert "model" in fitted.named_steps


def test_describe_model_selection_and_random_state():
    classification = describe_model_selection("classification", random_state=123)
    regression = describe_model_selection("regression", random_state=123)

    assert classification["problem_type"] == "classification"
    assert regression["problem_type"] == "regression"
    assert get_available_model_names("classification")
    assert get_available_model_names("regression")
