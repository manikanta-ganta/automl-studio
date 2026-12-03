"""Reusable automated problem-type detection for target columns."""

from typing import Any

import pandas as pd


def analyze_target(
    dataframe: pd.DataFrame,
    target_column: str,
) -> dict[str, Any]:
    """Analyze a target and return classification/regression detection details."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The dataset must be a Pandas DataFrame.")
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")

    target = dataframe[target_column]
    missing_count = int(target.isna().sum())
    valid_target = target.dropna()
    valid_sample_count = int(valid_target.shape[0])
    unique_count = int(valid_target.nunique(dropna=True))
    target_dtype = str(target.dtype)
    missing_percentage = (
        missing_count * 100.0 / len(target) if len(target) else 0.0
    )

    result: dict[str, Any] = {
        "target_column": str(target_column),
        "problem_type": None,
        "classification_subtype": None,
        "confidence": 0.0,
        "reason": "",
        "warnings": [],
        "target_dtype": target_dtype,
        "unique_count": unique_count,
        "missing_count": missing_count,
        "missing_percentage": missing_percentage,
        "valid_sample_count": valid_sample_count,
        "is_ambiguous": False,
    }

    if len(target) == 0:
        result["warnings"].append("The dataset contains no target rows.")
        result["reason"] = "Insufficient target data."
        return result
    if valid_sample_count == 0:
        result["warnings"].append("The target column contains only missing values.")
        result["reason"] = "The target has no usable values."
        return result
    if valid_sample_count < 2:
        result["warnings"].append(
            "At least two non-missing target values are required for detection."
        )
        result["reason"] = "Insufficient valid samples."
        return result

    if missing_count:
        result["warnings"].append(
            f"The target contains {missing_count} missing value(s) "
            f"({missing_percentage:.2f}%); resolve or clean them before training."
        )

    if unique_count == 1:
        result["warnings"].append(
            "The target has only one unique value, so model training is not meaningful."
        )
        result["reason"] = "Only one target value is present."
        return result

    dtype = target.dtype
    if pd.api.types.is_bool_dtype(dtype):
        result["problem_type"] = "classification"
        result["classification_subtype"] = "binary"
        result["confidence"] = 0.99
        result["reason"] = "Boolean target values indicate binary classification."
        return result

    if (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    ):
        subtype = "binary" if unique_count == 2 else "multiclass"
        result["problem_type"] = "classification"
        result["classification_subtype"] = subtype
        result["confidence"] = 0.95
        result["reason"] = (
            f"Non-numerical target with {unique_count} unique values "
            f"indicates {subtype} classification."
        )
        return result

    if pd.api.types.is_numeric_dtype(dtype):
        cardinality_ratio = unique_count / valid_sample_count

        if pd.api.types.is_float_dtype(dtype):
            if unique_count > 20 or cardinality_ratio >= 0.50:
                result["problem_type"] = "regression"
                result["classification_subtype"] = None
                result["confidence"] = 0.95
                result["reason"] = (
                    "A continuous floating-point target with high cardinality "
                    "indicates regression."
                )
            elif unique_count <= 20:
                result["problem_type"] = "classification"
                result["classification_subtype"] = (
                    "binary" if unique_count == 2 else "multiclass"
                )
                result["confidence"] = 0.60
                result["is_ambiguous"] = True
                result["reason"] = (
                    f"Floating-point target has only {unique_count} unique values "
                    "and may represent classification or regression."
                )
                result["warnings"].append(
                    "Low-cardinality numerical target: user confirmation is recommended."
                )
            else:
                result["problem_type"] = "regression"
                result["confidence"] = 0.70
                result["reason"] = (
                    "Numerical target has high cardinality but an intermediate "
                    "distribution pattern; review is recommended."
                )
                result["is_ambiguous"] = True
                result["warnings"].append(
                    "Regression is suggested, but target distribution is ambiguous."
                )
            return result

        if pd.api.types.is_integer_dtype(dtype):
            low_cardinality = unique_count <= 20
            if low_cardinality:
                result["problem_type"] = "classification"
                result["classification_subtype"] = (
                    "binary" if unique_count == 2 else "multiclass"
                )
                result["confidence"] = 0.65
                result["is_ambiguous"] = True
                result["reason"] = (
                    f"Integer target has {unique_count} unique values "
                    "and is potentially a classification label."
                )
                result["warnings"].append(
                    "Numerical integer target with few unique values: "
                    "do not assume classification or regression; confirm the task."
                )
            elif unique_count > 20 and cardinality_ratio >= 0.20:
                result["problem_type"] = "regression"
                result["classification_subtype"] = None
                result["confidence"] = 0.85
                result["reason"] = (
                    "High-cardinality integer target indicates possible regression."
                )
            else:
                result["problem_type"] = "regression"
                result["classification_subtype"] = None
                result["confidence"] = 0.55
                result["is_ambiguous"] = True
                result["reason"] = (
                    "Integer target cardinality is neither clearly categorical "
                    "nor clearly continuous."
                )
                result["warnings"].append(
                    "Integer target is ambiguous; user confirmation is required."
                )
            return result

    result["warnings"].append(
        "Target type is unsupported or could not be classified safely."
    )
    result["reason"] = "Unsupported target data type."
    return result


def detect_problem_type(
    dataframe: pd.DataFrame,
    target_column: str,
) -> dict[str, Any]:
    """Return a structured problem-type detection result."""
    return analyze_target(dataframe, target_column)


def apply_problem_type_override(
    detection_result: dict[str, Any],
    problem_type: str,
    classification_subtype: str | None = None,
) -> dict[str, Any]:
    """Apply a user-selected problem type to a detection result."""
    normalized = problem_type.lower()
    if normalized not in {"classification", "regression"}:
        raise ValueError("Problem type must be 'classification' or 'regression'.")

    overridden = dict(detection_result)
    overridden["problem_type"] = normalized
    overridden["is_ambiguous"] = False
    overridden["confidence"] = 1.0

    if normalized == "classification":
        if classification_subtype not in {"binary", "multiclass"}:
            raise ValueError(
                "Classification subtype must be 'binary' or 'multiclass'."
            )
        overridden["classification_subtype"] = classification_subtype
        overridden["reason"] = (
            f"User confirmed {classification_subtype} classification."
        )
    else:
        overridden["classification_subtype"] = None
        overridden["reason"] = "User confirmed regression."

    return overridden
