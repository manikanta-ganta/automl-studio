"""Reusable model registry and selection utilities."""

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.base import BaseEstimator
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


try:
    from xgboost import XGBClassifier, XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBRegressor = None
    XGBOOST_AVAILABLE = False


@dataclass(frozen=True)
class ModelRegistration:
    """Description and estimator factory for a registered model."""

    name: str
    problem_type: str
    factory: Callable[[], BaseEstimator]
    description: str = ""


def _classification_registry(random_state: int) -> dict[str, ModelRegistration]:
    registrations: dict[str, ModelRegistration] = {
        "Logistic Regression": ModelRegistration(
            "Logistic Regression",
            "classification",
            lambda: LogisticRegression(
                max_iter=1000,
                random_state=random_state,
            ),
        ),
        "Decision Tree Classifier": ModelRegistration(
            "Decision Tree Classifier",
            "classification",
            lambda: DecisionTreeClassifier(random_state=random_state),
        ),
        "Random Forest Classifier": ModelRegistration(
            "Random Forest Classifier",
            "classification",
            lambda: RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "KNN Classifier": ModelRegistration(
            "KNN Classifier",
            "classification",
            lambda: KNeighborsClassifier(),
        ),
        "Gaussian Naive Bayes": ModelRegistration(
            "Gaussian Naive Bayes",
            "classification",
            lambda: GaussianNB(),
        ),
        "SVM": ModelRegistration(
            "SVM",
            "classification",
            lambda: SVC(
                probability=True,
                random_state=random_state,
            ),
        ),
    }

    if XGBOOST_AVAILABLE:
        registrations["XGBoost Classifier"] = ModelRegistration(
            "XGBoost Classifier",
            "classification",
            lambda: XGBClassifier(
                random_state=random_state,
                n_estimators=100,
                eval_metric="logloss",
            ),
            "XGBoost classification estimator.",
        )

    return registrations


def _regression_registry(random_state: int) -> dict[str, ModelRegistration]:
    registrations: dict[str, ModelRegistration] = {
        "Linear Regression": ModelRegistration(
            "Linear Regression",
            "regression",
            lambda: LinearRegression(),
        ),
        "Ridge": ModelRegistration(
            "Ridge",
            "regression",
            lambda: Ridge(random_state=random_state),
        ),
        "Lasso": ModelRegistration(
            "Lasso",
            "regression",
            lambda: Lasso(random_state=random_state, max_iter=10000),
        ),
        "Decision Tree Regressor": ModelRegistration(
            "Decision Tree Regressor",
            "regression",
            lambda: DecisionTreeRegressor(random_state=random_state),
        ),
        "Random Forest Regressor": ModelRegistration(
            "Random Forest Regressor",
            "regression",
            lambda: RandomForestRegressor(
                n_estimators=100,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "KNN Regressor": ModelRegistration(
            "KNN Regressor",
            "regression",
            lambda: KNeighborsRegressor(),
        ),
        "SVR": ModelRegistration(
            "SVR",
            "regression",
            lambda: SVR(),
        ),
    }

    if XGBOOST_AVAILABLE:
        registrations["XGBoost Regressor"] = ModelRegistration(
            "XGBoost Regressor",
            "regression",
            lambda: XGBRegressor(
                random_state=random_state,
                n_estimators=100,
                eval_metric="rmse",
            ),
            "XGBoost regression estimator.",
        )

    return registrations


def get_model_registry(
    problem_type: str,
    random_state: int = 42,
) -> dict[str, ModelRegistration]:
    """Return compatible registered models for a problem type."""
    normalized = problem_type.lower()
    if normalized == "classification":
        return _classification_registry(random_state)
    if normalized == "regression":
        return _regression_registry(random_state)
    raise ValueError(
        "Problem type must be 'classification' or 'regression'."
    )


def get_available_model_names(
    problem_type: str,
    random_state: int = 42,
) -> list[str]:
    """Return names of models available for the problem type."""
    return list(get_model_registry(problem_type, random_state).keys())


def get_unavailable_models(problem_type: str) -> dict[str, str]:
    """Return unavailable algorithms and clear installation reasons."""
    normalized = problem_type.lower()
    unavailable: dict[str, str] = {}

    if normalized not in {"classification", "regression"}:
        raise ValueError(
            "Problem type must be 'classification' or 'regression'."
        )

    if not XGBOOST_AVAILABLE:
        name = (
            "XGBoost Classifier"
            if normalized == "classification"
            else "XGBoost Regressor"
        )
        unavailable[name] = (
            "The optional XGBoost dependency is not installed."
        )

    return unavailable


def select_models(
    problem_type: str,
    selected_names: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, BaseEstimator]:
    """Instantiate all or specifically selected compatible estimators."""
    registry = get_model_registry(problem_type, random_state)

    if selected_names is None:
        names = list(registry)
    else:
        names = list(selected_names)

    selected: dict[str, BaseEstimator] = {}
    incompatible: list[str] = []

    for name in names:
        registration = registry.get(name)
        if registration is None:
            incompatible.append(name)
            continue
        selected[name] = registration.factory()

    if incompatible:
        unavailable = ", ".join(incompatible)
        raise ValueError(
            f"Incompatible or unavailable model(s) for {problem_type}: "
            f"{unavailable}"
        )

    if not selected:
        raise ValueError("At least one compatible model must be selected.")

    return selected


def describe_model_selection(
    problem_type: str,
    random_state: int = 42,
) -> dict[str, Any]:
    """Return available and unavailable model selection information."""
    registry = get_model_registry(problem_type, random_state)
    unavailable = get_unavailable_models(problem_type)
    return {
        "problem_type": problem_type.lower(),
        "available": [
            {
                "name": registration.name,
                "description": registration.description,
            }
            for registration in registry.values()
        ],
        "unavailable": unavailable,
    }
