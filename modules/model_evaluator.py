"""Isolated evaluation and comparison of trained machine-learning models."""

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def _get_probability_scores(pipeline: Pipeline, x_test: pd.DataFrame) -> np.ndarray | None:
    """Return class probabilities or a decision score when available."""
    try:
        return np.asarray(pipeline.predict_proba(x_test))
    except Exception:
        pass

    try:
        scores = pipeline.decision_function(x_test)
        return np.asarray(scores)
    except Exception:
        return None


def calculate_roc_auc(
    y_true: pd.Series,
    pipeline: Pipeline,
    x_test: pd.DataFrame,
) -> float | None:
    """Calculate binary or multiclass ROC-AUC where supported."""
    scores = _get_probability_scores(pipeline, x_test)
    if scores is None:
        return None

    unique_labels = list(pd.unique(y_true.dropna()))
    if len(unique_labels) < 2:
        return None

    try:
        if len(unique_labels) == 2:
            if scores.ndim == 2:
                if scores.shape[1] < 2:
                    return None

                pipeline_classes = getattr(pipeline, "classes_", None)
                positive_column = 1
                if pipeline_classes is not None and len(pipeline_classes) == scores.shape[1]:
                    positive_label = unique_labels[-1]
                    try:
                        positive_column = list(pipeline_classes).index(positive_label)
                    except (ValueError, TypeError):
                        positive_column = 1
                return float(
                    roc_auc_score(y_true, scores[:, positive_column])
                )

            return float(roc_auc_score(y_true, scores))

        if scores.ndim == 1:
            return None
        return float(
            roc_auc_score(
                y_true,
                scores,
                multi_class="ovr",
                average="macro",
            )
        )
    except (TypeError, ValueError):
        return None


def evaluate_classification_model(
    model_name: str,
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate one trained classification pipeline."""
    try:
        predictions = pipeline.predict(x_test)
        combined_labels = pd.concat(
            [pd.Series(y_test).reset_index(drop=True),
             pd.Series(predictions).reset_index(drop=True)],
            ignore_index=True,
        ).dropna()
        labels = list(pd.unique(combined_labels))
        pipeline_classes = getattr(pipeline, "classes_", None)
        if pipeline_classes is not None:
            labels = list(pipeline_classes)
        try:
            labels = sorted(labels)
        except (TypeError, ValueError):
            labels = list(pd.unique(combined_labels))

        result: dict[str, Any] = {
            "Model": model_name,
            "Status": "evaluated",
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_score": float(
                f1_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "ROC-AUC": calculate_roc_auc(y_test, pipeline, x_test),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels),
            "confusion_matrix_labels": labels,
            "error": None,
        }
        return result
    except Exception as exc:
        return {
            "Model": model_name,
            "Status": "failed",
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "ROC-AUC": None,
            "confusion_matrix": None,
            "confusion_matrix_labels": [],
            "error": str(exc),
        }


def evaluate_regression_model(
    model_name: str,
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate one trained regression pipeline."""
    try:
        predictions = pipeline.predict(x_test)
        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = float(np.sqrt(mse))

        return {
            "Model": model_name,
            "Status": "evaluated",
            "MAE": float(mae),
            "MSE": float(mse),
            "RMSE": rmse,
            "R2": float(r2_score(y_test, predictions)),
            "error": None,
        }
    except Exception as exc:
        return {
            "Model": model_name,
            "Status": "failed",
            "MAE": None,
            "MSE": None,
            "RMSE": None,
            "R2": None,
            "error": str(exc),
        }


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    problem_type: str,
) -> dict[str, Any]:
    """Evaluate one model according to the selected problem type."""
    normalized = problem_type.lower()
    if normalized == "classification":
        return evaluate_classification_model(model_name, pipeline, x_test, y_test)
    if normalized == "regression":
        return evaluate_regression_model(model_name, pipeline, x_test, y_test)
    raise ValueError("Problem type must be 'classification' or 'regression'.")


def evaluate_models(
    trained_pipelines: Mapping[str, Pipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    problem_type: str,
) -> dict[str, dict[str, Any]]:
    """Evaluate every successfully trained pipeline independently."""
    normalized = problem_type.lower()
    if normalized not in {"classification", "regression"}:
        raise ValueError("Problem type must be 'classification' or 'regression'.")

    results: dict[str, dict[str, Any]] = {}
    for model_name, pipeline in trained_pipelines.items():
        results[model_name] = evaluate_model(
            model_name,
            pipeline,
            x_test,
            y_test,
            normalized,
        )
    return results


def generate_comparison_table(
    evaluation_results: Mapping[str, dict[str, Any]],
    problem_type: str,
) -> pd.DataFrame:
    """Generate a comparable results table."""
    normalized = problem_type.lower()
    if normalized not in {"classification", "regression"}:
        raise ValueError("Problem type must be 'classification' or 'regression'.")

    return pd.DataFrame(list(evaluation_results.values()))


def get_best_model(
    evaluation_results: Mapping[str, dict[str, Any]],
    problem_type: str,
) -> str | None:
    """Return the best model using F1 for classification or R² for regression."""
    normalized = problem_type.lower()
    primary_metric = "f1_score" if normalized == "classification" else "R2"

    candidates = [
        (name, result)
        for name, result in evaluation_results.items()
        if result.get("Status") == "evaluated"
        and result.get(primary_metric) is not None
    ]
    if not candidates:
        return None

    best_name, _ = max(
        candidates,
        key=lambda item: float(item[1][primary_metric]),
    )
    return best_name
