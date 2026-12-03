"""Focused tests for automated problem-type detection."""

import pandas as pd
import pytest

from modules.problem_detector import (
    analyze_target,
    apply_problem_type_override,
    detect_problem_type,
)


def test_binary_categorical_classification():
    dataframe = pd.DataFrame({"outcome": ["yes", "no", "yes", "no", "yes"]})

    result = detect_problem_type(dataframe, "outcome")

    assert result["problem_type"] == "classification"
    assert result["classification_subtype"] == "binary"
    assert result["is_ambiguous"] is False


def test_multiclass_categorical_classification():
    dataframe = pd.DataFrame(
        {"category": ["red", "blue", "green", "red", "blue"]}
    )

    result = analyze_target(dataframe, "category")

    assert result["problem_type"] == "classification"
    assert result["classification_subtype"] == "multiclass"


def test_continuous_float_target_regression():
    dataframe = pd.DataFrame(
        {"price": [10.5, 11.2, 13.8, 18.1, 22.7, 29.4, 35.0, 41.2]}
    )

    result = analyze_target(dataframe, "price")

    assert result["problem_type"] == "regression"
    assert result["classification_subtype"] is None
    assert result["confidence"] >= 0.7


def test_integer_target_with_few_values_is_ambiguous():
    dataframe = pd.DataFrame(
        {"rating": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]}
    )

    result = analyze_target(dataframe, "rating")

    assert result["problem_type"] == "classification"
    assert result["classification_subtype"] == "binary"
    assert result["is_ambiguous"] is True
    assert any("confirm" in warning.lower() for warning in result["warnings"])


def test_high_cardinality_integer_target_regression():
    dataframe = pd.DataFrame(
        {"count": list(range(1, 31))}
    )

    result = analyze_target(dataframe, "count")

    assert result["problem_type"] == "regression"


def test_boolean_target_binary_classification():
    dataframe = pd.DataFrame(
        {"approved": [True, False, True, False]}
    )

    result = analyze_target(dataframe, "approved")

    assert result["problem_type"] == "classification"
    assert result["classification_subtype"] == "binary"


def test_missing_target_values_report_warning():
    dataframe = pd.DataFrame(
        {"target": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0]}
    )

    result = analyze_target(dataframe, "target")

    assert result["missing_count"] == 1
    assert result["valid_sample_count"] == 7
    assert any("missing" in warning.lower() for warning in result["warnings"])


def test_all_missing_target_is_invalid():
    dataframe = pd.DataFrame({"target": [None, None, None]})

    result = analyze_target(dataframe, "target")

    assert result["problem_type"] is None
    assert result["valid_sample_count"] == 0
    assert any("missing" in warning.lower() for warning in result["warnings"])


def test_single_target_value_is_invalid():
    dataframe = pd.DataFrame({"target": ["A", "A", "A"]})

    result = analyze_target(dataframe, "target")

    assert result["problem_type"] is None
    assert result["unique_count"] == 1
    assert any("one unique" in warning.lower() for warning in result["warnings"])


def test_missing_target_column_raises_error():
    dataframe = pd.DataFrame({"other": [1, 2, 3]})

    with pytest.raises(ValueError, match="does not exist"):
        analyze_target(dataframe, "target")


def test_user_override():
    dataframe = pd.DataFrame({"rating": [1, 2, 1, 2, 1, 2]})
    detection = analyze_target(dataframe, "rating")

    overridden = apply_problem_type_override(
        detection,
        "regression",
    )

    assert overridden["problem_type"] == "regression"
    assert overridden["classification_subtype"] is None
    assert overridden["is_ambiguous"] is False
    assert overridden["confidence"] == 1.0
