"""Pytest coverage for read-only dataset profiling."""

import pandas as pd

from modules.data_profiler import (
    detect_duplicate_rows,
    generate_quality_summary,
    get_categorical_statistics,
    get_missing_value_report,
    get_numerical_statistics,
    get_target_profile,
    get_unique_value_counts,
    identify_column_types,
    is_classification_candidate,
)


def test_identify_column_types():
    dataframe = pd.DataFrame(
        {
            "age": [20, 30, None],
            "city": ["A", "B", "A"],
            "active": [True, False, True],
            "joined": pd.to_datetime(["2024-01-01", "2024-01-02", None]),
        }
    )

    type_groups = identify_column_types(dataframe)

    assert type_groups["numerical"] == ["age"]
    assert type_groups["categorical"] == ["city"]
    assert type_groups["boolean"] == ["active"]
    assert type_groups["datetime"] == ["joined"]


def test_missing_report_and_duplicate_rows():
    dataframe = pd.DataFrame(
        {"a": [1, 2, None], "b": ["x", "y", "y"]}
    )

    missing = get_missing_value_report(dataframe)

    assert missing.loc[missing["Column"] == "a", "Missing Count"].iloc[0] == 1
    assert missing.loc[missing["Column"] == "a", "Missing Percentage"].iloc[0] == 100 / 3
    assert detect_duplicate_rows(dataframe) == 0

    with_duplicates = pd.concat([dataframe, dataframe.iloc[[0]]], ignore_index=True)
    assert detect_duplicate_rows(with_duplicates) == 1


def test_unique_values_and_statistics():
    dataframe = pd.DataFrame(
        {
            "value": [1.0, 2.0, 2.0, None],
            "label": ["a", "b", "a", None],
            "flag": [True, False, True, True],
        }
    )

    unique = get_unique_value_counts(dataframe)
    numerical = get_numerical_statistics(dataframe)
    categorical = get_categorical_statistics(dataframe)

    assert unique.loc[unique["Column"] == "value", "Unique Count"].iloc[0] == 2
    assert "value" in list(numerical["Column"])
    assert set(categorical["Column"]) >= {"label", "flag"}


def test_quality_summary_is_read_only():
    dataframe = pd.DataFrame(
        {"number": [1, None, 3], "category": ["a", "b", None]}
    )
    original = dataframe.copy(deep=True)

    summary = generate_quality_summary(dataframe)

    pd.testing.assert_frame_equal(dataframe, original)
    assert summary["row_count"] == 3
    assert summary["column_count"] == 2
    assert summary["missing_values"] == 2
    assert summary["numerical_columns"] == ["number"]
    assert summary["categorical_columns"] == ["category"]


def test_target_profile_for_classification_and_regression():
    classification = pd.DataFrame({"state": ["approved", "rejected", "approved"]})
    target_profile = get_target_profile(classification, "state")

    assert target_profile["classification_candidate"] is True
    assert "distribution" in target_profile

    regression = pd.DataFrame({"price": [100.0, 250.5, 400.0]})
    target_profile = get_target_profile(regression, "price")

    assert target_profile["classification_candidate"] is False
    assert "statistics" in target_profile


def test_empty_column_and_mixed_object_column_are_handled():
    dataframe = pd.DataFrame(
        {
            "empty": [None, None, None],
            "mixed": [1, "one", 3.5],
        }
    )

    summary = generate_quality_summary(dataframe)

    assert summary["empty_columns"] == ["empty"]
    assert summary["inconsistent_object_columns"] == ["mixed"]
    assert is_classification_candidate(dataframe["empty"]) is False
