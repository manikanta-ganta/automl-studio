"""Focused tests for unseen-data prediction and schema validation."""

from io import BytesIO

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from modules.predictor import (
    load_prediction_dataset,
    predict_unseen,
    validate_prediction_input,
)
from modules.preprocessor import build_preprocessor, build_model_pipeline


def test_classification_prediction_and_probabilities():
    training = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            "city": ["A", "B", "A", "C", "B", "C"],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    preprocessor, _ = build_preprocessor(training, target_column="target")
    pipeline = build_model_pipeline(
        preprocessor,
        LogisticRegression(random_state=42),
    )
    pipeline.fit(training.drop(columns=["target"]), training["target"])
    unseen = pd.DataFrame(
        {
            "age": [25.0, 55.0],
            "city": ["A", "NEW"],
        }
    )

    result = predict_unseen(pipeline, unseen, "classification")

    assert len(result.predictions) == 2
    assert "prediction" in result.dataframe.columns
    assert result.probabilities is not None
    assert result.probabilities.shape == (2, 2)


def test_regression_prediction():
    training = pd.DataFrame(
        {
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "target": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        }
    )
    preprocessor, _ = build_preprocessor(training, target_column="target")
    pipeline = build_model_pipeline(preprocessor, LinearRegression())
    pipeline.fit(training.drop(columns=["target"]), training["target"])
    unseen = pd.DataFrame({"feature": [7.0, 8.0]})

    result = predict_unseen(pipeline, unseen, "regression")

    assert len(result.predictions) == 2
    assert "prediction" in result.dataframe.columns
    assert result.probabilities is None


def test_missing_prediction_columns_are_rejected():
    unseen = pd.DataFrame({"age": [25.0]})

    with pytest.raises(ValueError, match="Missing required feature"):
        validate_prediction_input(unseen, ["age", "city"])


def test_extra_columns_are_ignored_safely():
    unseen = pd.DataFrame(
        {
            "city": ["A", "B"],
            "age": [25.0, 45.0],
            "extra": [999, 1000],
        }
    )

    compatible, missing, extra = validate_prediction_input(
        unseen,
        ["age", "city"],
    )

    assert list(compatible.columns) == ["age", "city"]
    assert missing == []
    assert extra == ["extra"]


def test_reordered_columns_are_restored_to_training_order():
    unseen = pd.DataFrame(
        {
            "city": ["A", "B"],
            "age": [25.0, 45.0],
        }
    )

    compatible, missing, extra = validate_prediction_input(
        unseen,
        ["age", "city"],
    )

    assert list(compatible.columns) == ["age", "city"]
    assert missing == []
    assert extra == []


def test_load_csv_and_xlsx_prediction_data():
    csv_data = load_prediction_dataset(
        b"age,city\n25,A\n45,B\n",
        "unseen.csv",
    )
    assert csv_data.shape == (2, 2)

    excel_buffer = BytesIO()
    pd.DataFrame({"age": [25, 45], "city": ["A", "B"]}).to_excel(
        excel_buffer,
        index=False,
        engine="openpyxl",
    )
    excel_buffer.seek(0)
    excel_data = load_prediction_dataset(excel_buffer, "unseen.xlsx")
    assert excel_data.shape == (2, 2)


def test_load_unsupported_prediction_file():
    with pytest.raises(ValueError, match="CSV or XLSX"):
        load_prediction_dataset(b"a,b", "unseen.json")


def test_empty_prediction_dataset():
    with pytest.raises(ValueError, match="no rows"):
        load_prediction_dataset(
            b"age,city\n",
            "empty.csv",
        )


def test_prediction_failure_is_reported():
    class RaisingPipeline:
        def predict(self, dataframe):
            raise RuntimeError("incompatible values")

    with pytest.raises(TypeError, match="sklearn Pipeline"):
        predict_unseen(RaisingPipeline(), pd.DataFrame({"x": [1]}), "regression")
