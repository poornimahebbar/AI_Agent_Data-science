"""Feature definitions and preprocessing pipelines."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


REGRESSION_TARGET = "ActualHours"
CLASSIFICATION_TARGET = "OverCapacity"
NUMERIC_FEATURES = ["TasksCompleted", "CostPerHour", "WeekNumber"]
CATEGORICAL_FEATURES = ["Region", "Project", "Role", "WorkType", "Status"]


def make_preprocessor(scale: bool = False, polynomial_degree: int | None = None) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if polynomial_degree is not None:
        numeric_steps.append(("polynomial", PolynomialFeatures(degree=polynomial_degree, include_bias=False)))
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def feature_frame(frame):
    """Return model inputs without identifiers or target-derived workload fields."""
    return frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
