"""Schema-aware prediction utilities for fitted complete pipelines."""

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass
class PredictionResult:
    """Validated prediction output and compatibility details."""

    dataframe: pd.DataFrame
    predictions: np.ndarray
    probabilities: pd.DataFrame | None
    warnings: list[str]


def get_pipeline_feature_names(pipeline: Pipeline) -> list[str]:
    """Get training feature names from a fitted complete pipeline."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("The pipeline must be a sklearn Pipeline.")

    feature_names = getattr(pipeline, "feature_names_in_", None)
    if feature_names is not None:
        return [str(name) for name in feature_names]

    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        feature_names = getattr(preprocessor, "feature_names_in_", None)
        if feature_names is not None:
            return [str(name) for name in feature_names]
    except (AttributeError, KeyError):
        pass

    raise ValueError(
        "The fitted pipeline does not expose a training feature schema."
    )


def validate_prediction_input(
    unseen_dataframe: pd.DataFrame,
    expected_features: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate missing and extra columns and reorder compatible features."""
    if not isinstance(unseen_dataframe, pd.DataFrame):
        raise TypeError("Unseen data must be a Pandas DataFrame.")
    if not expected_features:
        raise ValueError("Expected feature names are empty.")

    unseen_columns = [str(column) for column in unseen_dataframe.columns]
    missing = [name for name in expected_features if name not in unseen_columns]
    extra = [name for name in unseen_columns if name not in expected_features]

    if missing:
        raise ValueError(
            "Missing required feature columns: " + ", ".join(missing)
        )

    compatible = unseen_dataframe.loc[:, expected_features].copy(deep=True)
    warnings = []
    if extra:
        warnings.append(
            "Extra columns will be ignored: " + ", ".join(extra)
        )

    return compatible, missing, extra


def load_prediction_dataset(
    file_source: Any,
    filename: str,
) -> pd.DataFrame:
    """Load a CSV or XLSX unseen dataset."""
    lower_name = filename.lower()
    try:
        if isinstance(file_source, (bytes, bytearray)):
            file_source = BytesIO(file_source)
        if lower_name.endswith(".csv"):
            dataframe = pd.read_csv(file_source)
        elif lower_name.endswith(".xlsx"):
            dataframe = pd.read_excel(file_source, engine="openpyxl")
        else:
            raise ValueError("Prediction data must be a CSV or XLSX file.")
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded prediction file is empty.") from exc
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Could not read prediction data: {exc}") from exc

    if dataframe.shape[0] == 0:
        raise ValueError("The prediction dataset has no rows.")
    if dataframe.shape[1] == 0:
        raise ValueError("The prediction dataset has no columns.")
    return dataframe


def predict_unseen(
    fitted_pipeline: Pipeline,
    unseen_dataframe: pd.DataFrame,
    problem_type: str,
) -> PredictionResult:
    """Generate predictions using an already-fitted complete pipeline."""
    if not isinstance(fitted_pipeline, Pipeline):
        raise TypeError("The prediction pipeline must be a fitted sklearn Pipeline.")
    if problem_type.lower() not in {"classification", "regression"}:
        raise ValueError("Problem type must be 'classification' or 'regression'.")

    expected_features = get_pipeline_feature_names(fitted_pipeline)
    compatible, missing, extra = validate_prediction_input(
        unseen_dataframe,
        expected_features,
    )

    try:
        predictions = np.asarray(fitted_pipeline.predict(compatible))
    except Exception as exc:
        raise RuntimeError(f"Prediction failed: {exc}") from exc

    warnings = []
    if extra:
        warnings.append("Extra columns were ignored: " + ", ".join(extra))
    if missing:
        warnings.append("Missing columns: " + ", ".join(missing))

    probability_frame = None
    if problem_type.lower() == "classification":
        try:
            probabilities = fitted_pipeline.predict_proba(compatible)
            classes = getattr(fitted_pipeline, "classes_", None)
            if classes is None:
                model = fitted_pipeline.named_steps.get("model")
                classes = getattr(model, "classes_", None)
            if classes is not None:
                probability_frame = pd.DataFrame(
                    probabilities,
                    columns=[
                        f"probability_{str(class_name)}"
                        for class_name in classes
                    ],
                )
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            probability_frame = None

    output = unseen_dataframe.copy(deep=True)
    output["prediction"] = predictions
    if probability_frame is not None:
        for column in probability_frame.columns:
            output[column] = probability_frame[column].to_numpy()

    return PredictionResult(
        dataframe=output,
        predictions=predictions,
        probabilities=probability_frame,
        warnings=warnings,
    )
