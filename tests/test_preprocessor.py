"""Focused tests for the dynamic preprocessing engine."""

import pandas as pd
import pytest

from modules.preprocessor import (
    PreprocessingSettings,
    build_model_pipeline,
    build_preprocessor,
    fit_preprocessor,
    get_transformed_feature_names,
    identify_feature_columns,
    transform_features,
)


def test_mixed_feature_identification_excludes_target():
    dataframe = pd.DataFrame(
        {
            "age": [20, 30, 40],
            "city": ["A", "B", "C"],
            "active": [True, False, True],
            "target": ["x", "y", "x"],
        }
    )

    features = identify_feature_columns(dataframe, "target")

    assert features["numerical"] == ["age"]
    assert features["categorical"] == ["city", "active"]


def test_mixed_preprocessor_is_unfitted_and_reusable():
    dataframe = pd.DataFrame(
        {
            "age": [20.0, None, 40.0, 50.0],
            "city": ["A", "B", None, "A"],
            "target": [0, 1, 0, 1],
        }
    )

    preprocessor, features = build_preprocessor(
        dataframe,
        target_column="target",
    )
    assert features["numerical"] == ["age"]
    assert features["categorical"] == ["city"]
    assert preprocessor.named_steps
    assert not hasattr(preprocessor.named_steps["preprocessor"], "transformers_")


def test_only_numerical_features():
    dataframe = pd.DataFrame(
        {"age": [20.0, None, 40.0], "score": [1.0, 2.0, None]}
    )

    preprocessor, features = build_preprocessor(dataframe)

    assert features["numerical"] == ["age", "score"]
    assert features["categorical"] == []
    assert len(preprocessor.named_steps["preprocessor"].transformers) == 1

    fitted = fit_preprocessor(preprocessor, dataframe)
    transformed = transform_features(fitted, dataframe)
    assert transformed.shape[0] == 3


def test_only_categorical_features_and_unknown_category():
    dataframe = pd.DataFrame(
        {"city": ["A", "B", None], "color": ["red", "blue", "red"]}
    )
    train = dataframe.iloc[:2]
    unseen = pd.DataFrame(
        {"city": ["NEW", "NEW"], "color": ["green", "green"]}
    )

    preprocessor, features = build_preprocessor(dataframe)
    fitted = fit_preprocessor(preprocessor, train)

    assert features["categorical"] == ["city", "color"]
    assert features["numerical"] == []
    transformed = transform_features(fitted, unseen)
    assert transformed.shape[0] == 2


def test_scaling_can_be_disabled():
    dataframe = pd.DataFrame({"value": [1.0, 2.0, 3.0]})

    scaled, _ = build_preprocessor(
        dataframe,
        settings=PreprocessingSettings(scale_numerical=True),
    )
    unscaled, _ = build_preprocessor(
        dataframe,
        settings=PreprocessingSettings(scale_numerical=False),
    )

    scaled_fitted = fit_preprocessor(scaled, dataframe)
    unscaled_fitted = fit_preprocessor(unscaled, dataframe)
    scaled_output = scaled_fitted.transform(dataframe)
    unscaled_output = unscaled_fitted.transform(dataframe)

    assert scaled_output[:, 0].mean() == pytest.approx(0.0)
    assert unscaled_output[:, 0].tolist() == [1.0, 2.0, 3.0]


def test_preprocessor_is_fitted_only_on_training_data():
    train = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
    full_data = pd.DataFrame({"value": [1.0, 2.0, 3.0, 100.0]})

    preprocessor, _ = build_preprocessor(train)
    fitted = fit_preprocessor(preprocessor, train)
    scaler = fitted.named_steps["preprocessor"].named_transformers_["numerical"].named_steps["scaler"]

    assert scaler.mean_[0] == pytest.approx(train["value"].mean())
    assert scaler.mean_[0] != pytest.approx(full_data["value"].mean())


def test_feature_names_and_model_pipeline():
    dataframe = pd.DataFrame(
        {
            "number": [1.0, 2.0, 3.0],
            "category": ["A", "B", "A"],
        }
    )
    preprocessor, _ = build_preprocessor(dataframe)
    fitted = fit_preprocessor(preprocessor, dataframe)

    names = get_transformed_feature_names(fitted)
    assert len(names) > 0
    assert any("number" in name for name in names)
    assert any("category" in name for name in names)

    class DummyModel:
        pass

    model_pipeline = build_model_pipeline(fitted, DummyModel())
    assert list(model_pipeline.named_steps) == ["preprocessor", "model"]


def test_no_feature_columns_raises_error():
    dataframe = pd.DataFrame({"target": [0, 1, 0]})

    with pytest.raises(ValueError, match="No feature columns"):
        build_preprocessor(dataframe, target_column="target")
