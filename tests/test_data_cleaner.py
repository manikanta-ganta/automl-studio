"""Focused tests for automated data cleaning operations."""

import numpy as np
import pandas as pd

from modules.data_cleaner import CleaningSettings, clean_dataset


def test_median_numerical_imputation_preserves_original():
    dataframe = pd.DataFrame({"value": [1.0, 3.0, np.nan, 7.0]})
    original = dataframe.copy(deep=True)

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(numerical_strategy="median"),
    )

    assert cleaned["value"].tolist() == [1.0, 3.0, 3.0, 7.0]
    pd.testing.assert_frame_equal(dataframe, original)
    assert report["missing_values_handled"]["value"]["count"] == 1


def test_mean_numerical_imputation():
    dataframe = pd.DataFrame({"value": [1.0, 3.0, np.nan]})

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(numerical_strategy="mean"),
    )

    assert cleaned["value"].tolist() == [1.0, 3.0, 2.0]
    assert report["missing_values_handled"]["value"]["strategy"] == "mean"


def test_most_frequent_categorical_imputation():
    dataframe = pd.DataFrame({"category": ["A", None, "A", "B"]})

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(categorical_strategy="most_frequent"),
    )

    assert cleaned["category"].tolist() == ["A", "A", "A", "B"]
    assert report["missing_values_handled"]["category"]["count"] == 1


def test_constant_categorical_imputation():
    dataframe = pd.DataFrame({"category": ["A", None, None]})

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(
            categorical_strategy="constant",
            categorical_constant="Missing",
        ),
    )

    assert cleaned["category"].tolist() == ["A", "Missing", "Missing"]


def test_duplicate_rows_removed_only_when_enabled():
    dataframe = pd.DataFrame({"id": [1, 1, 2], "name": ["A", "A", "B"]})

    unchanged, unchanged_report = clean_dataset(
        dataframe,
        CleaningSettings(remove_duplicates=False),
    )
    removed, removed_report = clean_dataset(
        dataframe,
        CleaningSettings(remove_duplicates=True),
    )

    assert unchanged.shape == (3, 2)
    assert unchanged_report["duplicate_rows_removed"] == 0
    assert removed.shape == (2, 2)
    assert removed_report["duplicate_rows_removed"] == 1


def test_completely_empty_columns_removed():
    dataframe = pd.DataFrame(
        {"id": [1, 2, 3], "empty": [None, None, None]}
    )

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(remove_empty_columns=True),
    )

    assert list(cleaned.columns) == ["id"]
    assert report["empty_columns_removed"] == ["empty"]
    assert report["before_dimensions"] == {"rows": 3, "columns": 2}
    assert report["after_dimensions"] == {"rows": 3, "columns": 1}


def test_empty_column_target_is_preserved():
    dataframe = pd.DataFrame({"feature": [1, 2, 3], "target": [None, None, None]})

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(
            remove_empty_columns=True,
            excluded_columns=["target"],
        ),
    )

    assert "target" in cleaned.columns
    assert report["empty_columns_removed"] == []


def test_safe_numeric_type_conversion():
    dataframe = pd.DataFrame(
        {"numeric_text": ["10", "20", None], "category": ["A", "B", "A"]}
    )

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(convert_data_types=True),
    )

    assert pd.api.types.is_numeric_dtype(cleaned["numeric_text"].dtype)
    assert len(report["data_type_conversions"]) == 1


def test_mixed_values_are_not_safely_converted():
    dataframe = pd.DataFrame({"mixed": ["1", "two", "3"]})

    cleaned, report = clean_dataset(
        dataframe,
        CleaningSettings(convert_data_types=True),
    )

    assert cleaned["mixed"].dtype == dataframe["mixed"].dtype
    assert report["data_type_conversions"] == []


def test_dataset_without_missing_values_is_unchanged():
    dataframe = pd.DataFrame(
        {"number": [1, 2, 3], "category": ["A", "B", "C"]}
    )
    original = dataframe.copy(deep=True)

    cleaned, report = clean_dataset(dataframe)

    pd.testing.assert_frame_equal(cleaned, original)
    assert report["missing_values_handled"] == {}
    assert report["duplicate_rows_removed"] == 0
