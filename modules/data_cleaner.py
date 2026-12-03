"""Data cleaning utilities that operate on a copy of the uploaded dataset."""

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class CleaningSettings:
    """Configurable options for the data-cleaning phase."""

    numerical_strategy: str = "median"
    categorical_strategy: str = "most_frequent"
    categorical_constant: str = "Unknown"
    remove_duplicates: bool = False
    remove_empty_columns: bool = True
    convert_data_types: bool = True
    excluded_columns: Iterable[str] = field(default_factory=list)


def _excluded_column_names(settings: CleaningSettings) -> set[str]:
    return {str(column) for column in settings.excluded_columns}


def detect_empty_columns(dataframe: pd.DataFrame) -> list[str]:
    """Return columns containing no values."""
    if len(dataframe) == 0:
        return []
    return [
        str(column)
        for column in dataframe.columns
        if dataframe[column].isna().all()
    ]


def convert_column_types(
    dataframe: pd.DataFrame,
    excluded_columns: Iterable[str] = (),
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Safely convert object/string columns to numeric or boolean types."""
    cleaned = dataframe.copy(deep=True)
    excluded = {str(column) for column in excluded_columns}
    conversions: list[dict[str, str]] = []

    for column in cleaned.columns:
        column_name = str(column)
        if column_name in excluded:
            continue

        dtype = cleaned[column].dtype
        if not (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
        ):
            continue

        non_missing = cleaned[column].dropna()
        if non_missing.empty:
            continue

        normalized = non_missing.astype(str).str.strip().str.lower()
        boolean_values = {"true", "false", "yes", "no", "0", "1"}
        if len(normalized.unique()) > 0 and set(normalized.unique()).issubset(boolean_values):
            # Do not convert ordinary numeric 0/1 columns or mixed categorical values
            # unless every non-empty value is an explicit boolean word.
            explicit_boolean_values = {"true", "false", "yes", "no"}
            if set(normalized.unique()).intersection(explicit_boolean_values):
                boolean_mapping = {
                    "true": True,
                    "yes": True,
                    "1": True,
                    "false": False,
                    "no": False,
                    "0": False,
                }
                cleaned[column] = cleaned[column].map(
                    lambda value: boolean_mapping.get(str(value).strip().lower())
                    if pd.notna(value)
                    else np.nan
                )
                cleaned[column] = cleaned[column].astype("boolean")
                conversions.append(
                    {"Column": column_name, "Before": str(dtype), "After": "bool"}
                )
                continue

        converted_numeric = pd.to_numeric(cleaned[column], errors="coerce")
        failed_values = converted_numeric.isna() & cleaned[column].notna()
        if not failed_values.any():
            cleaned[column] = converted_numeric
            conversions.append(
                {
                    "Column": column_name,
                    "Before": str(dtype),
                    "After": str(cleaned[column].dtype),
                }
            )

    return cleaned, conversions


def clean_dataset(
    dataframe: pd.DataFrame,
    settings: CleaningSettings | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Create and return a cleaned copy plus a complete cleaning report."""
    if dataframe is None:
        raise ValueError("A dataset is required for cleaning.")
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The dataset must be a Pandas DataFrame.")
    if dataframe.shape[1] == 0:
        raise ValueError("The dataset has no columns.")

    settings = settings or CleaningSettings()
    strategy = settings.numerical_strategy.lower()
    if strategy not in {"median", "mean"}:
        raise ValueError("Numerical strategy must be 'median' or 'mean'.")
    categorical_strategy = settings.categorical_strategy.lower()
    if categorical_strategy not in {"most_frequent", "constant"}:
        raise ValueError(
            "Categorical strategy must be 'most_frequent' or 'constant'."
        )

    before_dimensions = {
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
    }
    cleaned = dataframe.copy(deep=True)
    excluded = _excluded_column_names(settings)
    report: dict = {
        "missing_values_handled": {},
        "duplicate_rows_removed": 0,
        "empty_columns_removed": [],
        "data_type_conversions": [],
        "before_dimensions": before_dimensions,
        "after_dimensions": {"rows": 0, "columns": 0},
    }

    if settings.remove_empty_columns:
        empty_columns = [
            column
            for column in detect_empty_columns(cleaned)
            if column not in excluded
        ]
        if empty_columns:
            cleaned = cleaned.drop(columns=empty_columns)
            report["empty_columns_removed"] = empty_columns

    if settings.convert_data_types:
        cleaned, conversions = convert_column_types(cleaned, excluded)
        report["data_type_conversions"] = conversions

    for column in cleaned.columns:
        if str(column) in excluded:
            continue

        missing_before = int(cleaned[column].isna().sum())
        if missing_before == 0:
            continue

        if pd.api.types.is_numeric_dtype(cleaned[column].dtype):
            numeric_series = cleaned[column].replace([np.inf, -np.inf], np.nan)
            infinite_or_missing = int(numeric_series.isna().sum()) - missing_before
            if strategy == "median":
                fill_value = numeric_series.median()
            else:
                fill_value = numeric_series.mean()

            if pd.notna(fill_value):
                cleaned[column] = numeric_series.fillna(fill_value)
                report["missing_values_handled"][str(column)] = {
                    "strategy": strategy,
                    "count": missing_before + max(infinite_or_missing, 0),
                }
            continue

        if (
            pd.api.types.is_object_dtype(cleaned[column].dtype)
            or isinstance(cleaned[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(cleaned[column].dtype)
            or pd.api.types.is_bool_dtype(cleaned[column].dtype)
            or pd.api.types.is_datetime64_any_dtype(cleaned[column].dtype)
        ):
            if categorical_strategy == "constant":
                fill_value = settings.categorical_constant
            else:
                non_missing = cleaned[column].dropna()
                fill_value = non_missing.mode().iloc[0] if not non_missing.empty else None

            if fill_value is not None:
                if isinstance(cleaned[column].dtype, pd.CategoricalDtype):
                    if fill_value not in cleaned[column].cat.categories:
                        cleaned[column] = cleaned[column].cat.add_categories([fill_value])
                cleaned[column] = cleaned[column].fillna(fill_value)
                report["missing_values_handled"][str(column)] = {
                    "strategy": categorical_strategy,
                    "count": missing_before,
                }

    if settings.remove_duplicates:
        duplicate_count = int(cleaned.duplicated(keep="first").sum())
        if duplicate_count:
            cleaned = cleaned.drop_duplicates(keep="first")
            report["duplicate_rows_removed"] = duplicate_count

    report["after_dimensions"] = {
        "rows": int(cleaned.shape[0]),
        "columns": int(cleaned.shape[1]),
    }
    return cleaned, report
