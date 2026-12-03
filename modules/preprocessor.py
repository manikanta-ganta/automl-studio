"""Dynamic preprocessing pipelines for tabular datasets."""

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class PreprocessingSettings:
    """Configuration for numerical and categorical preprocessing."""

    scale_numerical: bool = True
    numerical_strategy: str = "median"
    categorical_strategy: str = "most_frequent"


def identify_feature_columns(
    dataframe: pd.DataFrame,
    target_column: str | None = None,
) -> dict[str, list[str]]:
    """Identify numerical and categorical feature columns dynamically."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("The dataset must be a Pandas DataFrame.")

    numerical: list[str] = []
    categorical: list[str] = []

    for column in dataframe.columns:
        column_name = str(column)
        if target_column is not None and column_name == str(target_column):
            continue

        dtype = dataframe[column].dtype
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            numerical.append(column_name)
        else:
            categorical.append(column_name)

    return {"numerical": numerical, "categorical": categorical}


def build_numerical_pipeline(settings: PreprocessingSettings) -> Pipeline:
    """Build a numerical imputation and optional scaling pipeline."""
    strategy = settings.numerical_strategy.lower()
    if strategy not in {"mean", "median", "most_frequent", "constant"}:
        raise ValueError(
            "Numerical imputation strategy must be mean, median, "
            "most_frequent, or constant."
        )

    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy=strategy)),
    ]
    if settings.scale_numerical:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_categorical_pipeline(settings: PreprocessingSettings) -> Pipeline:
    """Build a categorical imputation and one-hot encoding pipeline."""
    strategy = settings.categorical_strategy.lower()
    if strategy not in {"most_frequent", "constant"}:
        raise ValueError(
            "Categorical imputation strategy must be most_frequent or constant."
        )

    imputer_kwargs = {"strategy": strategy}
    if strategy == "constant":
        imputer_kwargs["fill_value"] = "Unknown"

    encoder_kwargs = {"handle_unknown": "ignore"}
    try:
        encoder = OneHotEncoder(**encoder_kwargs, sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(**encoder_kwargs, sparse=False)

    return Pipeline(
        [
            ("imputer", SimpleImputer(**imputer_kwargs)),
            ("encoder", encoder),
        ]
    )


def build_preprocessor(
    dataframe: pd.DataFrame,
    target_column: str | None = None,
    settings: PreprocessingSettings | None = None,
) -> tuple[Pipeline, dict[str, list[str]]]:
    """Build an unfitted reusable preprocessing pipeline."""
    settings = settings or PreprocessingSettings()
    feature_types = identify_feature_columns(dataframe, target_column)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if feature_types["numerical"]:
        transformers.append(
            (
                "numerical",
                build_numerical_pipeline(settings),
                feature_types["numerical"],
            )
        )
    if feature_types["categorical"]:
        transformers.append(
            (
                "categorical",
                build_categorical_pipeline(settings),
                feature_types["categorical"],
            )
        )

    if not transformers:
        raise ValueError("No feature columns are available for preprocessing.")

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
    pipeline = Pipeline([("preprocessor", column_transformer)])
    return pipeline, feature_types


def fit_preprocessor(
    preprocessor: Pipeline,
    x_train: pd.DataFrame,
) -> Pipeline:
    """Fit the preprocessing pipeline only on training features."""
    if not isinstance(x_train, pd.DataFrame):
        raise TypeError("Training features must be a Pandas DataFrame.")
    if x_train.shape[0] == 0:
        raise ValueError("Training features contain no rows.")
    if x_train.shape[1] == 0:
        raise ValueError("Training features contain no columns.")
    return preprocessor.fit(x_train)


def transform_features(
    preprocessor: Pipeline,
    dataframe: pd.DataFrame,
) -> object:
    """Transform features using an already-fitted preprocessing pipeline."""
    return preprocessor.transform(dataframe)


def get_transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    """Return transformed output names when supported by the pipeline."""
    try:
        column_transformer = preprocessor.named_steps["preprocessor"]
        return list(column_transformer.get_feature_names_out())
    except (AttributeError, KeyError):
        return []


def build_model_pipeline(
    preprocessor: Pipeline,
    model: object,
) -> Pipeline:
    """Combine preprocessing and a supplied sklearn estimator."""
    if model is None:
        raise ValueError("A model is required.")
    return Pipeline(
        [
            ("preprocessor", preprocessor.named_steps["preprocessor"]),
            ("model", model),
        ]
    )
