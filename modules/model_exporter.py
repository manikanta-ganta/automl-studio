"""Joblib export, reload, and metadata utilities for complete model pipelines."""

from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline


SUPPORTED_ARTIFACT_VERSION = "1.0"


def _json_safe(value: Any) -> Any:
    """Convert common NumPy and metric values to Joblib/JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int):
        return int(value)
    return value


def build_model_metadata(
    problem_type: str,
    selected_algorithm: str,
    target_column: str,
    feature_names: list[str],
    evaluation_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build metadata without embedding training or test datasets."""
    normalized = problem_type.lower()
    if normalized not in {"classification", "regression"}:
        raise ValueError("Problem type must be 'classification' or 'regression'.")
    if not selected_algorithm:
        raise ValueError("Selected algorithm is required.")
    if not target_column:
        raise ValueError("Target column is required.")
    if not feature_names:
        raise ValueError("Feature names are required.")

    return _json_safe(
        {
            "artifact_version": SUPPORTED_ARTIFACT_VERSION,
            "problem_type": normalized,
            "selected_algorithm": selected_algorithm,
            "target_column": target_column,
            "feature_names": list(feature_names),
            "evaluation_metrics": evaluation_metrics or {},
        }
    )


def export_model(
    pipeline: Pipeline,
    metadata: dict[str, Any],
) -> bytes:
    """Serialize a complete pipeline and metadata to Joblib bytes."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("The model must be an sklearn Pipeline.")
    if not isinstance(metadata, dict):
        raise TypeError("Metadata must be a dictionary.")
    if "feature_names" not in metadata:
        raise ValueError("Metadata must contain feature names.")

    artifact = {
        "pipeline": pipeline,
        "metadata": _json_safe(metadata),
    }
    buffer = BytesIO()
    try:
        joblib.dump(artifact, buffer)
        return buffer.getvalue()
    except Exception as exc:
        raise RuntimeError(f"Could not export the model: {exc}") from exc


def export_model_to_file(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    file_path: str | PathLike[str],
) -> str:
    """Export an artifact to a filesystem path and return the path."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("The model must be an sklearn Pipeline.")

    path = Path(file_path)
    artifact = {
        "pipeline": pipeline,
        "metadata": _json_safe(metadata),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, path)
        return str(path)
    except Exception as exc:
        raise RuntimeError(f"Could not export the model: {exc}") from exc


def load_exported_model(
    source: bytes | bytearray | BytesIO | str | PathLike[str],
) -> dict[str, Any]:
    """Load and validate an exported Joblib artifact."""
    if isinstance(source, (bytes, bytearray)):
        source = BytesIO(source)

    try:
        artifact = joblib.load(source)
    except Exception as exc:
        raise ValueError(f"Could not load the exported model: {exc}") from exc

    if not isinstance(artifact, dict):
        raise ValueError("Exported artifact is not a valid model dictionary.")
    if "pipeline" not in artifact or "metadata" not in artifact:
        raise ValueError("Exported artifact is missing pipeline or metadata.")
    if not isinstance(artifact["pipeline"], Pipeline):
        raise ValueError("Exported pipeline is not an sklearn Pipeline.")
    if not isinstance(artifact["metadata"], dict):
        raise ValueError("Exported metadata is invalid.")

    metadata = artifact["metadata"]
    if "feature_names" not in metadata or "problem_type" not in metadata:
        raise ValueError("Exported metadata is incomplete.")
    if not isinstance(metadata["feature_names"], list):
        raise ValueError("Exported feature names are invalid.")

    return artifact


def get_exported_pipeline(
    artifact: dict[str, Any],
) -> Pipeline:
    """Return the complete pipeline from a validated artifact."""
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("A valid exported model artifact is required.")
    pipeline = artifact["pipeline"]
    if not isinstance(pipeline, Pipeline):
        raise ValueError("The exported pipeline is invalid.")
    return pipeline
