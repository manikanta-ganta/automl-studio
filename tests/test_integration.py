"""End-to-end integration coverage for the AutoML workflow."""

from io import BytesIO

import pandas as pd

from modules.data_loader import load_dataset
from modules.data_cleaner import CleaningSettings, clean_dataset
from modules.preprocessor import PreprocessingSettings, build_preprocessor
from modules.problem_detector import analyze_target, apply_problem_type_override
from modules.model_selector import select_models
from modules.model_trainer import train_selected_models
from modules.model_evaluator import evaluate_models, get_best_model
from modules.model_optimizer import OptimizationConfig, optimize_selected_models
from modules.predictor import predict_unseen
from modules.model_exporter import (
    build_model_metadata,
    export_model,
    load_exported_model,
)


def test_complete_classification_workflow_csv(tmp_path):
    csv_path = tmp_path / "classification.csv"
    pd.DataFrame(
        {
            "age": [20.0, None, 35.0, 42.0, 28.0, 55.0, 61.0, 33.0,
                     45.0, 29.0, 52.0, 38.0, 48.0, 25.0, 58.0, 44.0],
            "city": ["A", "B", "A", None, "C", "B", "A", "C",
                     "B", "A", "C", "B", "A", "C", "B", "A"],
            "target": [0, 1, 0, 1, 0, 1, 0, 1,
                       0, 1, 0, 1, 0, 1, 0, 1],
        }
    ).to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path)
    original = loaded.copy(deep=True)
    cleaned, report = clean_dataset(
        loaded,
        CleaningSettings(
            numerical_strategy="median",
            categorical_strategy="most_frequent",
            excluded_columns=["target"],
        ),
    )
    pd.testing.assert_frame_equal(loaded, original)
    assert report["missing_values_handled"]

    detection = analyze_target(cleaned, "target")
    assert detection["problem_type"] == "classification"

    preprocessor, _ = build_preprocessor(
        cleaned,
        target_column="target",
        settings=PreprocessingSettings(scale_numerical=True),
    )
    estimators = select_models(
        "classification",
        ["Logistic Regression", "Decision Tree Classifier"],
        random_state=42,
    )
    training = train_selected_models(
        cleaned,
        "target",
        estimators,
        preprocessor,
        "classification",
        test_size=0.25,
        random_state=42,
    )
    assert len(training.trained_pipelines) == 2

    evaluation = evaluate_models(
        training.trained_pipelines,
        training.x_test,
        training.y_test,
        "classification",
    )
    best = get_best_model(evaluation, "classification")
    assert best is not None

    unseen = pd.DataFrame(
        {"age": [31.0, 65.0], "city": ["A", "UNSEEN"]}
    )
    prediction = predict_unseen(
        training.trained_pipelines[best],
        unseen,
        "classification",
    )
    assert len(prediction.predictions) == 2

    features = ["age", "city"]
    metadata = build_model_metadata(
        "classification",
        best,
        "target",
        features,
        evaluation[best],
    )
    exported = export_model(training.trained_pipelines[best], metadata)
    artifact = load_exported_model(exported)
    assert artifact["pipeline"].predict(unseen).shape == (2,)


def test_complete_regression_workflow_xlsx(tmp_path):
    workbook = tmp_path / "regression.xlsx"
    dataframe = pd.DataFrame(
        {
            "size": [100.0, 120.0, 150.0, None, 210.0, 230.0,
                     260.0, 300.0, 340.0, 380.0, 420.0, 460.0],
            "district": ["A", "B", "A", "C", "B", "A", "C", "B",
                         "A", "C", "B", "A"],
            "target": [200.0, 240.0, 300.0, 350.0, 420.0, 460.0,
                       520.0, 600.0, 680.0, 760.0, 840.0, 920.0],
        }
    )
    dataframe.to_excel(workbook, index=False, engine="openpyxl")

    loaded = load_dataset(workbook)
    cleaned, _ = clean_dataset(
        loaded,
        CleaningSettings(
            numerical_strategy="median",
            categorical_strategy="most_frequent",
            excluded_columns=["target"],
        ),
    )
    detection = analyze_target(cleaned, "target")
    assert detection["is_ambiguous"] is True
    detection = apply_problem_type_override(
        detection,
        "regression",
    )
    assert detection["problem_type"] == "regression"

    preprocessor, _ = build_preprocessor(
        cleaned,
        target_column="target",
    )
    estimators = select_models(
        "regression",
        ["Linear Regression", "Ridge"],
    )
    training = train_selected_models(
        cleaned,
        "target",
        estimators,
        preprocessor,
        "regression",
        test_size=0.25,
        random_state=42,
    )

    optimization = optimize_selected_models(
        training.trained_pipelines,
        training.x_train,
        training.y_train,
        "regression",
        selected_names=["Ridge"],
        config=OptimizationConfig(n_iter=1, cv=2, random_state=42),
    )
    optimized_pipelines = optimization.optimized_pipelines
    evaluation = evaluate_models(
        optimized_pipelines,
        training.x_test,
        training.y_test,
        "regression",
    )
    best = get_best_model(evaluation, "regression")
    assert best == "Ridge"

    unseen = pd.DataFrame(
        {"size": [500.0, 550.0], "district": ["A", "NEW"]}
    )
    prediction = predict_unseen(
        optimized_pipelines[best],
        unseen,
        "regression",
    )
    assert len(prediction.predictions) == 2
    assert prediction.probabilities is None


def test_small_imbalanced_and_invalid_edge_cases():
    imbalanced = pd.DataFrame(
        {
            "feature": list(range(12)),
            "target": [0] * 10 + [1, 1],
        }
    )
    preprocessor, _ = build_preprocessor(
        imbalanced,
        target_column="target",
    )
    training = train_selected_models(
        imbalanced,
        "target",
        select_models(
            "classification",
            ["Gaussian Naive Bayes"],
        ),
        preprocessor,
        "classification",
        test_size=0.25,
        random_state=42,
    )
    evaluation = evaluate_models(
        training.trained_pipelines,
        training.x_test,
        training.y_test,
        "classification",
    )
    assert "Gaussian Naive Bayes" in evaluation

    small = pd.DataFrame({"feature": [1.0], "target": [0]})
    try:
        from modules.model_trainer import split_data, TrainingConfig

        split_data(
            small,
            "target",
            TrainingConfig(test_size=0.25, problem_type="classification"),
        )
    except ValueError as exc:
        assert "At least two" in str(exc)
    else:
        raise AssertionError("Single-row datasets must be rejected")
