"""Read-only dataset profiling utilities."""

from typing import Any

import pandas as pd


def identify_column_types(dataframe: pd.DataFrame) -> dict[str, list[str]]:
    """Identify numerical, categorical, boolean, and datetime columns."""
    type_groups = {
        "numerical": [],
        "categorical": [],
        "boolean": [],
        "datetime": [],
    }

    for column in dataframe.columns:
        dtype = dataframe[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            type_groups["boolean"].append(str(column))
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            type_groups["datetime"].append(str(column))
        elif pd.api.types.is_numeric_dtype(dtype):
            type_groups["numerical"].append(str(column))
        elif (
            pd.api.types.is_object_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype)
        ):
            type_groups["categorical"].append(str(column))

    return type_groups


def get_missing_value_report(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Calculate missing counts and percentages for every column."""
    row_count = len(dataframe)
    counts = dataframe.isna().sum()
    percentages = counts * 100.0 / row_count if row_count else counts * 0.0

    return pd.DataFrame(
        {
            "Column": [str(column) for column in dataframe.columns],
            "Missing Count": counts.to_numpy(),
            "Missing Percentage": percentages.to_numpy(),
        }
    )


def detect_duplicate_rows(dataframe: pd.DataFrame) -> int:
    """Return the number of duplicated records, excluding the first occurrence."""
    if dataframe.shape[0] == 0:
        return 0
    return int(dataframe.duplicated(keep="first").sum())


def get_unique_value_counts(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return unique-value counts and percentages for every column."""
    row_count = len(dataframe)
    records = []

    for column in dataframe.columns:
        unique_count = int(dataframe[column].nunique(dropna=True))
        missing_count = int(dataframe[column].isna().sum())
        filled_count = row_count - missing_count
        unique_percentage = unique_count * 100.0 / filled_count if filled_count else 0.0
        records.append(
            {
                "Column": str(column),
                "Unique Count": unique_count,
                "Unique Percentage": unique_percentage,
                "Missing Count": missing_count,
            }
        )

    return pd.DataFrame(records)


def get_numerical_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Calculate descriptive statistics for numerical columns."""
    column_types = identify_column_types(dataframe)
    numerical_columns = column_types["numerical"]

    if not numerical_columns:
        return pd.DataFrame()

    existing_columns = [column for column in numerical_columns if column in dataframe.columns]
    statistics = dataframe[existing_columns].describe().transpose()
    statistics.insert(0, "Column", statistics.index)
    statistics.reset_index(drop=True, inplace=True)
    return statistics


def get_categorical_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Calculate count, unique, top, and frequency values for categorical columns."""
    column_types = identify_column_types(dataframe)
    categorical_columns = (
        column_types["categorical"]
        + column_types["boolean"]
        + column_types["datetime"]
    )
    records = []

    for column in categorical_columns:
        if column not in dataframe.columns:
            continue
        series = dataframe[column]
        top_value: Any = None
        top_frequency = 0
        non_missing = series.dropna()

        if not non_missing.empty:
            try:
                value_counts = non_missing.value_counts(dropna=False)
                top_value = value_counts.index[0]
                top_frequency = int(value_counts.iloc[0])
            except (TypeError, ValueError):
                top_value = None

        records.append(
            {
                "Column": column,
                "Count": int(non_missing.shape[0]),
                "Unique": int(series.nunique(dropna=True)),
                "Top": top_value,
                "Frequency": top_frequency,
            }
        )

    return pd.DataFrame(records)


def generate_quality_summary(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Generate a read-only overall quality summary for a dataset."""
    column_types = identify_column_types(dataframe)
    missing_report = get_missing_value_report(dataframe)

    return {
        "row_count": int(dataframe.shape[0]),
        "column_count": int(dataframe.shape[1]),
        "numerical_columns": column_types["numerical"],
        "categorical_columns": column_types["categorical"],
        "boolean_columns": column_types["boolean"],
        "datetime_columns": column_types["datetime"],
        "missing_values": int(missing_report["Missing Count"].sum()),
        "columns_with_missing_values": int(
            (missing_report["Missing Count"] > 0).sum()
        ),
        "duplicate_rows": detect_duplicate_rows(dataframe),
        "empty_columns": (
            [
                str(column)
                for column in dataframe.columns
                if len(dataframe) > 0
                and int(dataframe[column].isna().sum()) == len(dataframe)
            ]
            if len(dataframe) > 0
            else []
        ),
        "inconsistent_object_columns": identify_inconsistent_object_columns(dataframe),
    }


def identify_inconsistent_object_columns(dataframe: pd.DataFrame) -> list[str]:
    """Identify object or string columns containing multiple broad value types."""
    inconsistent = []

    for column in dataframe.columns:
        if not (
            pd.api.types.is_object_dtype(dataframe[column].dtype)
            or pd.api.types.is_string_dtype(dataframe[column].dtype)
        ):
            continue

        kinds = set()
        for value in dataframe[column].dropna():
            if isinstance(value, bool):
                kinds.add("boolean")
            elif isinstance(value, (int, float)):
                kinds.add("numeric")
            elif isinstance(value, str):
                kinds.add("string")
            else:
                kinds.add(type(value).__name__)

        if len(kinds) > 1:
            inconsistent.append(str(column))

    return inconsistent


def is_classification_candidate(series: pd.Series) -> bool:
    """Make a read-only heuristic classification suggestion."""
    non_missing = series.dropna()
    if non_missing.empty:
        return False

    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
        return True
    if isinstance(series.dtype, pd.CategoricalDtype):
        return True

    unique_count = int(non_missing.nunique())
    row_count = len(non_missing)

    if pd.api.types.is_integer_dtype(series.dtype):
        return unique_count <= 20 and unique_count / row_count <= 0.05
    if pd.api.types.is_float_dtype(series.dtype):
        return unique_count <= 20 and unique_count / row_count <= 0.02
    return False


def get_target_profile(dataframe: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Generate target distribution or numerical summary information."""
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")

    series = dataframe[target_column]
    profile: dict[str, Any] = {
        "column": target_column,
        "missing_count": int(series.isna().sum()),
        "unique_count": int(series.nunique(dropna=True)),
        "classification_candidate": is_classification_candidate(series),
    }

    if profile["classification_candidate"]:
        profile["distribution"] = (
            series.value_counts(dropna=False)
            .rename_axis("Value")
            .reset_index(name="Count")
        )
    elif pd.api.types.is_numeric_dtype(series.dtype):
        profile["statistics"] = series.describe().to_frame(name="Value")
    else:
        profile["statistics"] = (
            series.dropna()
            .value_counts()
            .rename_axis("Value")
            .reset_index(name="Count")
        )

    return profile
