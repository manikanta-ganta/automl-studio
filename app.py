"""Streamlit interface for the Automated Machine Learning Platform."""

import json

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from modules.data_loader import get_column_types, load_dataset
from modules.data_profiler import (
    generate_quality_summary,
    get_categorical_statistics,
    get_missing_value_report,
    get_numerical_statistics,
    get_target_profile,
    get_unique_value_counts,
)
from modules.data_cleaner import CleaningSettings, clean_dataset
from modules.preprocessor import (
    PreprocessingSettings,
    build_preprocessor,
    fit_preprocessor,
    get_transformed_feature_names,
)
from modules.problem_detector import analyze_target, apply_problem_type_override
from modules.model_selector import describe_model_selection, select_models
from modules.model_trainer import train_selected_models
from modules.model_evaluator import (
    evaluate_models,
    generate_comparison_table,
    get_best_model,
)
from modules.model_optimizer import OptimizationConfig, optimize_selected_models
from modules.predictor import load_prediction_dataset, predict_unseen
from modules.model_exporter import build_model_metadata, export_model


st.set_page_config(
    page_title="Automated Machine Learning Platform",
    page_icon="ML",
    layout="wide",
)

WORKFLOW = [
    ("Upload", "1"),
    ("Profile", "2"),
    ("Clean", "3"),
    ("Configure", "4"),
    ("Train", "5"),
    ("Evaluate", "6"),
    ("Optimize", "7"),
    ("Predict", "8"),
    ("Export", "9"),
]


def reset_downstream_steps(clear_upload=False, clear_target=False):
    """Clear state that depends on uploaded data or a prior workflow choice."""
    keys = [
        "cleaned_dataframe",
        "cleaning_report",
        "problem_detection",
        "selected_models",
        "training_result",
        "optimization_result",
        "optimized_training_pipelines",
        "evaluation_results",
        "evaluation_problem",
        "prediction_result",
        "exported_model_bytes",
        "exported_model_metadata",
    ]
    if clear_upload:
        keys.append("loaded_file_name")
    if clear_target:
        keys.append("selected_target")
    keys.extend([
        "preprocessing_ready",
        "preprocessing_settings",
        "problem_override",
        "classification_subtype",
    ])
    for key in keys:
        st.session_state.pop(key, None)


def section_header(number, title, description):
    st.markdown(
        f"### {number}. {title}",
    )
    st.caption(description)


def get_training_source(dataframe):
    return st.session_state.get("cleaned_dataframe", dataframe)


def show_progress(uploaded, dataframe=None):
    completed = {
        "Upload": uploaded,
        "Profile": uploaded and bool(st.session_state.get("problem_detection")),
        "Clean": "cleaned_dataframe" in st.session_state,
        "Configure": "preprocessing_ready" in st.session_state
        and "selected_models" in st.session_state,
        "Train": "training_result" in st.session_state,
        "Evaluate": "evaluation_results" in st.session_state,
        "Optimize": "optimization_result" in st.session_state,
        "Predict": "prediction_result" in st.session_state,
        "Export": "exported_model_bytes" in st.session_state,
    }
    labels = []
    for name, number in WORKFLOW:
        labels.append(f"{'✓' if completed[name] else '○'} {number}. {name}")
    st.sidebar.caption("Workflow progress")
    st.sidebar.write("  \n".join(labels))


st.markdown(
    "# Automated Machine Learning Platform",
)
st.caption("Dataset-independent classification and regression workflow")

with st.sidebar:
    st.header("Workflow")
    uploaded_file = st.file_uploader(
        "Upload training dataset",
        type=["csv", "xlsx"],
        key="training_upload",
    )

    dataframe = None
    if uploaded_file is not None:
        try:
            dataframe = load_dataset(uploaded_file, filename=uploaded_file.name)
            upload_identity = f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"
            if st.session_state.get("loaded_file_name") != upload_identity:
                st.session_state.loaded_file_name = upload_identity
                reset_downstream_steps(clear_upload=False, clear_target=True)
        except Exception as exc:
            st.error(str(exc))
            dataframe = None

    show_progress(dataframe is not None)

    section = st.radio(
        "Go to",
        [name for name, _ in WORKFLOW],
        label_visibility="collapsed",
    )

if dataframe is None:
    st.info("Upload a CSV or XLSX training dataset to begin.")
    st.stop()


if section == "Upload":
    section_header("1", "Upload", "Review the loaded training dataset.")
    st.success("Dataset loaded successfully.")
    row_count, column_count = dataframe.shape
    metric1, metric2 = st.columns(2)
    metric1.metric("Rows", row_count)
    metric2.metric("Columns", column_count)

    col_types, preview = st.columns([1, 2])
    with col_types:
        st.subheader("Column data types")
        st.dataframe(
            [
                {"Column": column, "Data Type": data_type}
                for column, data_type in get_column_types(dataframe).items()
            ],
            use_container_width=True,
            hide_index=True,
        )
    with preview:
        st.subheader("First five rows")
        st.dataframe(dataframe.head(5), use_container_width=True)


elif section == "Profile":
    section_header("2", "Profile", "Review data quality and select a target.")
    quality = generate_quality_summary(dataframe)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Numerical", len(quality["numerical_columns"]))
    c2.metric("Categorical", len(quality["categorical_columns"]))
    c3.metric("Missing values", quality["missing_values"])
    c4.metric("Duplicate rows", quality["duplicate_rows"])

    if quality["empty_columns"]:
        st.warning("Completely empty columns: " + ", ".join(quality["empty_columns"]))
    if quality["inconsistent_object_columns"]:
        st.warning(
            "Mixed-type object columns: "
            + ", ".join(quality["inconsistent_object_columns"])
        )

    tabs = st.tabs(["Missing", "Unique", "Numerical", "Categorical"])
    with tabs[0]:
        st.dataframe(get_missing_value_report(dataframe), use_container_width=True)
    with tabs[1]:
        st.dataframe(get_unique_value_counts(dataframe), use_container_width=True)
    with tabs[2]:
        numerical = get_numerical_statistics(dataframe)
        st.dataframe(numerical, use_container_width=True) if not numerical.empty else st.info("No numerical columns detected.")
    with tabs[3]:
        categorical = get_categorical_statistics(dataframe)
        st.dataframe(categorical, use_container_width=True) if not categorical.empty else st.info("No categorical columns detected.")

    previous_target = st.session_state.get("selected_target")
    target_column = st.selectbox(
        "Target column",
        options=[""] + [str(column) for column in dataframe.columns],
        index=(
            [""] + [str(column) for column in dataframe.columns]
        ).index(previous_target)
        if previous_target in [str(column) for column in dataframe.columns]
        else 0,
        key="profile_target",
    )
    if target_column and target_column != previous_target:
        st.session_state.selected_target = target_column
        reset_downstream_steps()

    if target_column:
        profile = get_target_profile(dataframe, target_column)
        st.write(
            f"Unique values: {profile['unique_count']}  |  "
            f"Missing values: {profile['missing_count']}  |  "
            f"Classification candidate: {'Yes' if profile['classification_candidate'] else 'No'}"
        )
        if profile["classification_candidate"]:
            st.dataframe(profile["distribution"], use_container_width=True)
        elif "statistics" in profile:
            st.dataframe(profile["statistics"], use_container_width=True)

        st.subheader("Problem type")
        detection_source = get_training_source(dataframe)
        if target_column not in detection_source.columns:
            st.error("The target is unavailable after cleaning.")
        else:
            detection = analyze_target(detection_source, target_column)
            result_column, reason_column = st.columns([1, 2])
            with result_column:
                st.metric("Detected problem", detection["problem_type"] or "Undetermined")
                st.caption(f"Confidence: {detection['confidence']:.0%}")
            with reason_column:
                st.info(detection["reason"])
            for warning in detection["warnings"]:
                st.warning(warning)

            override = st.radio(
                "Confirm or override",
                ["Automatic", "Classification", "Regression"],
                horizontal=True,
                key="problem_override",
            )
            if override == "Classification":
                subtype = st.selectbox(
                    "Classification subtype",
                    ["binary", "multiclass"],
                    key="classification_subtype",
                )
                st.session_state.problem_detection = apply_problem_type_override(
                    detection,
                    "classification",
                    subtype,
                )
            elif override == "Regression":
                st.session_state.problem_detection = apply_problem_type_override(
                    detection,
                    "regression",
                )
            else:
                st.session_state.problem_detection = detection


elif section == "Clean":
    section_header("3", "Clean", "Review settings and create a cleaned copy.")
    target_column = st.session_state.get("selected_target")
    if not target_column:
        st.warning("Select a target in Profile first.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    with c1:
        numerical_strategy = st.selectbox("Numerical missing values", ["median", "mean"])
    with c2:
        categorical_strategy = st.selectbox(
            "Categorical missing values",
            ["most_frequent", "constant"],
        )
    with c3:
        categorical_constant = st.text_input(
            "Constant value",
            value="Unknown",
            disabled=categorical_strategy != "constant",
        )

    remove_duplicates = st.checkbox("Remove duplicate rows", value=False)
    remove_empty = st.checkbox("Remove completely empty columns", value=True)
    convert_types = st.checkbox("Convert safe numeric/boolean values", value=True)

    if st.button("Apply cleaning", type="primary"):
        settings = CleaningSettings(
            numerical_strategy=numerical_strategy,
            categorical_strategy=categorical_strategy,
            categorical_constant=categorical_constant,
            remove_duplicates=remove_duplicates,
            remove_empty_columns=remove_empty,
            convert_data_types=convert_types,
            excluded_columns=[target_column],
        )
        try:
            cleaned, report = clean_dataset(dataframe, settings)
            st.session_state.cleaned_dataframe = cleaned
            st.session_state.cleaning_report = report
            st.session_state.pop("problem_detection", None)
            st.session_state.pop("selected_models", None)
            st.session_state.pop("training_result", None)
            st.session_state.pop("evaluation_results", None)
            st.session_state.pop("optimization_result", None)
            st.session_state.pop("optimized_training_pipelines", None)
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("exported_model_bytes", None)
        except (TypeError, ValueError) as exc:
            st.error(str(exc))

    if "cleaning_report" in st.session_state:
        report = st.session_state.cleaning_report
        before = report["before_dimensions"]
        after = report["after_dimensions"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Before", f"{before['rows']} × {before['columns']}")
        c2.metric("After", f"{after['rows']} × {after['columns']}")
        c3.metric("Duplicates removed", report["duplicate_rows_removed"])
        st.dataframe(
            [
                {"Operation": "Missing values handled", "Details": report["missing_values_handled"] or "None"},
                {"Operation": "Empty columns removed", "Details": report["empty_columns_removed"] or "None"},
                {"Operation": "Data type conversions", "Details": report["data_type_conversions"] or "None"},
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(
            st.session_state.cleaned_dataframe.head(5),
            use_container_width=True,
        )


elif section == "Configure":
    section_header("4", "Configure", "Set preprocessing and choose estimators.")
    target_column = st.session_state.get("selected_target")
    if not target_column:
        st.warning("Select a target in Profile first.")
        st.stop()

    source = get_training_source(dataframe)
    if target_column not in source.columns:
        st.error("The selected target is unavailable.")
        st.stop()

    c1, c2 = st.columns(2)
    with c1:
        scale = st.checkbox("Scale numerical features", value=True)
    with c2:
        imputation = st.selectbox("Numerical imputation", ["median", "mean"])
    settings = PreprocessingSettings(
        scale_numerical=scale,
        numerical_strategy=imputation,
    )

    try:
        pipeline, feature_types = build_preprocessor(
            source,
            target_column=target_column,
            settings=settings,
        )
        m1, m2 = st.columns(2)
        m1.metric("Numerical features", len(feature_types["numerical"]))
        m2.metric("Categorical features", len(feature_types["categorical"]))
        st.session_state.preprocessing_ready = True
        st.session_state.preprocessing_settings = settings
    except (TypeError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    if st.button("Preview preprocessing"):
        x = source.drop(columns=[target_column])
        y = source[target_column]
        if len(x) < 2:
            st.error("At least two rows are required.")
        else:
            x_train, x_preview, _, _ = train_test_split(
                x,
                y,
                test_size=0.25,
                random_state=42,
            )
            fitted = fit_preprocessor(pipeline, x_train)
            transformed = fitted.transform(x_preview)
            names = get_transformed_feature_names(fitted)
            preview = pd.DataFrame(
                transformed,
                columns=names if len(names) == transformed.shape[1] else None,
            )
            st.success("Preview fitted only on the training split.")
            st.dataframe(preview.head(5), use_container_width=True)

    problem = st.session_state.get("problem_detection")
    if not problem or problem.get("problem_type") not in {"classification", "regression"}:
        st.warning("Confirm a valid problem type in Profile.")
        st.stop()

    problem_type = problem["problem_type"]
    description = describe_model_selection(problem_type)
    available_names = [model["name"] for model in description["available"]]
    selected_names = st.multiselect(
        "Compatible models",
        available_names,
        default=available_names,
    )
    for name, reason in description["unavailable"].items():
        st.info(f"{name}: {reason}")

    if st.button("Confirm model selection", type="primary", disabled=not selected_names):
        try:
            st.session_state.selected_models = select_models(
                problem_type,
                selected_names,
                random_state=42,
            )
            st.session_state.pop("training_result", None)
            st.session_state.pop("optimization_result", None)
            st.session_state.pop("optimized_training_pipelines", None)
            st.session_state.pop("evaluation_results", None)
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("exported_model_bytes", None)
        except (TypeError, ValueError) as exc:
            st.error(str(exc))

    if "selected_models" in st.session_state:
        st.dataframe(
            [
                {"Model": name, "Estimator": type(estimator).__name__}
                for name, estimator in st.session_state.selected_models.items()
            ],
            use_container_width=True,
            hide_index=True,
        )


elif section == "Train":
    section_header("5", "Train", "Create a reproducible split and fit selected models.")
    if "selected_models" not in st.session_state:
        st.warning("Complete Configure before training.")
        st.stop()
    target_column = st.session_state.get("selected_target")
    source = get_training_source(dataframe)

    c1, c2 = st.columns(2)
    test_size = c1.slider("Test size", 0.10, 0.40, 0.20, 0.05)
    random_state = c2.number_input("Random state", 0, 10000, 42, 1)

    if st.button("Start training", type="primary"):
        try:
            preprocessor, _ = build_preprocessor(
                source,
                target_column=target_column,
                settings=st.session_state.get(
                    "preprocessing_settings",
                    PreprocessingSettings(),
                ),
            )
            problem_type = st.session_state.problem_detection["problem_type"]
            result = train_selected_models(
                dataframe=source,
                target_column=target_column,
                selected_estimators=st.session_state.selected_models,
                preprocessor=preprocessor,
                problem_type=problem_type,
                test_size=float(test_size),
                random_state=int(random_state),
            )
            st.session_state.training_result = result
            st.session_state.pop("optimization_result", None)
            st.session_state.pop("optimized_training_pipelines", None)
            st.session_state.pop("evaluation_results", None)
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("exported_model_bytes", None)
        except (TypeError, ValueError) as exc:
            st.error(f"Training could not start: {exc}")

    if "training_result" in st.session_state:
        result = st.session_state.training_result
        c1, c2 = st.columns(2)
        c1.metric("Training rows", len(result.x_train))
        c2.metric("Testing rows", len(result.x_test))
        st.dataframe(
            [
                {
                    "Model": name,
                    "Status": status["status"],
                    "Estimator": status["estimator"],
                    "Error": status["error"] or "",
                }
                for name, status in result.statuses.items()
            ],
            use_container_width=True,
            hide_index=True,
        )


elif section == "Optimize":
    section_header("7", "Optimize", "Optionally tune selected pipelines using training data only.")
    if "training_result" not in st.session_state:
        st.warning("Complete Train before optimization.")
        st.stop()
    result = st.session_state.training_result
    if not result.trained_pipelines:
        st.warning("No trained pipelines are available.")
        st.stop()

    c1, c2 = st.columns(2)
    n_iter = c1.slider("Parameter samples", 1, 10, 3)
    cv = c2.slider("Cross-validation folds", 2, 5, 3)

    if st.button("Run randomized search", type="primary"):
        optimization = optimize_selected_models(
            trained_pipelines=result.trained_pipelines,
            x_train=result.x_train,
            y_train=result.y_train,
            problem_type=st.session_state.problem_detection["problem_type"],
            config=OptimizationConfig(
                n_iter=int(n_iter),
                cv=int(cv),
                random_state=42,
            ),
        )
        st.session_state.optimization_result = optimization
        st.session_state.optimized_training_pipelines = optimization.optimized_pipelines
        st.session_state.pop("evaluation_results", None)
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("exported_model_bytes", None)

    if "optimization_result" in st.session_state:
        optimization = st.session_state.optimization_result
        st.dataframe(
            [
                {
                    "Model": name,
                    "Status": status["status"],
                    "Best score": status["best_score"],
                    "Reason": status["reason"],
                }
                for name, status in optimization.statuses.items()
            ],
            use_container_width=True,
            hide_index=True,
        )


elif section == "Evaluate":
    section_header("6", "Evaluate", "Compare task-specific metrics on held-out test data.")
    if "training_result" not in st.session_state:
        st.warning("Complete Train before evaluation.")
        st.stop()
    training = st.session_state.training_result
    if not training.trained_pipelines:
        st.warning("No trained pipelines are available.")
        st.stop()

    pipelines = st.session_state.get(
        "optimized_training_pipelines",
        training.trained_pipelines,
    )
    problem_type = st.session_state.problem_detection["problem_type"]

    if st.button("Evaluate models", type="primary"):
        st.session_state.evaluation_results = evaluate_models(
            pipelines,
            training.x_test,
            training.y_test,
            problem_type,
        )
        st.session_state.evaluation_problem = problem_type
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("exported_model_bytes", None)

    if "evaluation_results" in st.session_state:
        results = st.session_state.evaluation_results
        table = generate_comparison_table(results, problem_type)
        st.dataframe(table, use_container_width=True, hide_index=True)
        best = get_best_model(results, problem_type)
        if best:
            metric_name = "F1-score" if problem_type == "classification" else "R²"
            st.success(f"Best model: {best}  |  Primary metric: {metric_name}")

        if problem_type == "classification":
            for name, result in results.items():
                if result["Status"] != "evaluated":
                    st.warning(f"{name}: {result['error']}")
                    continue
                matrix = result["confusion_matrix"]
                if matrix is not None:
                    labels = result["confusion_matrix_labels"]
                    st.markdown(f"**Confusion matrix: {name}**")
                    st.dataframe(
                        pd.DataFrame(
                            matrix,
                            index=[f"Actual {value}" for value in labels],
                            columns=[f"Predicted {value}" for value in labels],
                        ),
                        use_container_width=True,
                    )


elif section == "Predict":
    section_header("8", "Predict", "Upload compatible unseen data and download predictions.")
    if "evaluation_results" not in st.session_state:
        st.warning("Complete Evaluate before prediction.")
        st.stop()

    training = st.session_state.get("training_result")
    pipelines = st.session_state.get(
        "optimized_training_pipelines",
        (
            training.trained_pipelines
            if training is not None
            else {}
        ),
    )
    best = get_best_model(
        st.session_state.evaluation_results,
        st.session_state.evaluation_problem,
    )
    if not pipelines or best not in pipelines:
        st.warning("No evaluated pipeline is available.")
        st.stop()

    names = list(pipelines.keys())
    selected_name = st.selectbox(
        "Prediction pipeline",
        names,
        index=names.index(best),
    )
    unseen_file = st.file_uploader(
        "Unseen CSV or XLSX",
        type=["csv", "xlsx"],
        key="prediction_upload",
    )
    if unseen_file is not None:
        try:
            unseen = load_prediction_dataset(unseen_file, unseen_file.name)
            prediction = predict_unseen(
                pipelines[selected_name],
                unseen,
                st.session_state.evaluation_problem,
            )
            st.session_state.prediction_result = prediction
        except (TypeError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
        else:
            st.success(f"Generated {len(prediction.predictions)} prediction(s).")
            for warning in prediction.warnings:
                st.warning(warning)
            st.dataframe(prediction.dataframe.head(100), use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                prediction.dataframe.to_csv(index=False),
                file_name="predictions.csv",
                mime="text/csv",
            )


elif section == "Export":
    section_header("9", "Export", "Download the best complete pipeline and metadata.")
    if "evaluation_results" not in st.session_state:
        st.warning("Complete Evaluate before export.")
        st.stop()

    training = st.session_state.get("training_result")
    pipelines = st.session_state.get(
        "optimized_training_pipelines",
        (
            training.trained_pipelines
            if training is not None
            else {}
        ),
    )
    best = get_best_model(
        st.session_state.evaluation_results,
        st.session_state.evaluation_problem,
    )
    if not best or best not in pipelines:
        st.warning("No evaluated pipeline is available.")
        st.stop()

    if st.button("Prepare model download", type="primary"):
        try:
            pipeline = pipelines[best]
            if hasattr(pipeline, "feature_names_in_"):
                features = list(pipeline.feature_names_in_)
            else:
                features = list(
                    pipeline.named_steps["preprocessor"].feature_names_in_
                )
            metadata = build_model_metadata(
                st.session_state.evaluation_problem,
                best,
                st.session_state.selected_target,
                [str(name) for name in features],
                st.session_state.evaluation_results[best],
            )
            st.session_state.exported_model_bytes = export_model(pipeline, metadata)
            st.session_state.exported_model_metadata = metadata
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            st.error(f"Model export failed: {exc}")

    if "exported_model_bytes" in st.session_state:
        metadata = st.session_state.exported_model_metadata
        st.success(f"Ready: {metadata['selected_algorithm']}")
        st.dataframe(
            [
                {"Metadata": key, "Value": value}
                for key, value in metadata.items()
                if key != "evaluation_metrics"
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download trained model (.joblib)",
            st.session_state.exported_model_bytes,
            file_name=f"{best.lower().replace(' ', '_')}.joblib",
            mime="application/octet-stream",
        )
        st.download_button(
            "Download model metadata (.json)",
            json.dumps(metadata, indent=2, default=str),
            file_name="model_metadata.json",
            mime="application/json",
        )
