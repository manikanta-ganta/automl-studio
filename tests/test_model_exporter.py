"""Focused tests for Joblib model export and reload."""

from io import BytesIO

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from modules.model_exporter import (
    build_model_metadata,
    export_model,
    export_model_to_file,
    get_exported_pipeline,
    load_exported_model,
)
from modules.preprocessor import build_preprocessor


def test_export_reload_and_classification_prediction_consistency(tmp_path):
    dataframe = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            "city": ["A", "B", "A", "C", "B", "C"],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor.named_steps["preprocessor"]),
            ("model", LogisticRegression(random_state=42)),
        ]
    )
    features = dataframe.drop(columns=["target"])
    pipeline.fit(features, dataframe["target"])
    before = pipeline.predict(features)

    metadata = build_model_metadata(
        "classification",
        "Logistic Regression",
        "target",
        list(features.columns),
        {"accuracy": 1.0, "f1_score": 1.0},
    )
    exported = export_model(pipeline, metadata)
    artifact = load_exported_model(exported)
    reloaded = get_exported_pipeline(artifact)
    after = reloaded.predict(features)

    assert isinstance(reloaded, Pipeline)
    assert artifact["metadata"]["target_column"] == "target"
    assert artifact["metadata"]["feature_names"] == ["age", "city"]
    assert (before == after).all()


def test_regression_export_reload():
    dataframe = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "target": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor.named_steps["preprocessor"]),
            ("model", LinearRegression()),
        ]
    )
    features = dataframe.drop(columns=["target"])
    pipeline.fit(features, dataframe["target"])

    metadata = build_model_metadata(
        "regression",
        "Linear Regression",
        "target",
        ["feature"],
        {"MAE": 0.0, "R2": 1.0},
    )
    artifact = load_exported_model(export_model(pipeline, metadata))
    reloaded = get_exported_pipeline(artifact)

    assert (reloaded.predict(features) == pipeline.predict(features)).all()
    assert artifact["metadata"]["problem_type"] == "regression"


def test_export_to_file_and_reload(tmp_path):
    dataframe = pd.DataFrame(
        {"feature": [1.0, 2.0, 3.0], "target": [1.0, 2.0, 3.0]}
    )
    preprocessor, _ = build_preprocessor(dataframe, target_column="target")
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor.named_steps["preprocessor"]),
            ("model", LinearRegression()),
        ]
    )
    pipeline.fit(dataframe[["feature"]], dataframe["target"])
    metadata = build_model_metadata(
        "regression",
        "Linear Regression",
        "target",
        ["feature"],
    )
    path = tmp_path / "model.joblib"

    saved_path = export_model_to_file(pipeline, metadata, path)
    artifact = load_exported_model(saved_path)

    assert saved_path.endswith("model.joblib")
    assert get_exported_pipeline(artifact).predict(
        pd.DataFrame({"feature": [4.0]})
    ).shape == (1,)


def test_metadata_error_handling():
    with pytest.raises(ValueError, match="[Pp]roblem type"):
        build_model_metadata(
            "clustering",
            "Unknown",
            "target",
            ["feature"],
        )
    with pytest.raises(ValueError, match="[Ff]eature names"):
        build_model_metadata(
            "classification",
            "Logistic",
            "target",
            [],
        )


def test_invalid_export_errors():
    with pytest.raises(TypeError, match="sklearn Pipeline"):
        export_model(object(), {})

    with pytest.raises(ValueError, match="Could not load"):
        load_exported_model(b"not a joblib file")

    artifact = {"metadata": {"feature_names": ["x"]}}
    with pytest.raises(ValueError, match="missing pipeline or metadata"):
        load_exported_model(export_model_from_dict(artifact))


def export_model_from_dict(artifact):
    import joblib

    buffer = BytesIO()
    joblib.dump(artifact, buffer)
    return buffer.getvalue()
