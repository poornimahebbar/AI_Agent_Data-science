"""Candidate estimators for regression and binomial classification."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from .features import make_preprocessor


def regression_models() -> dict[str, Pipeline]:
    return {
        "Linear Regression": Pipeline([("prep", make_preprocessor()), ("model", LinearRegression())]),
        "Polynomial Regression": Pipeline([("prep", make_preprocessor(scale=True, polynomial_degree=2)), ("model", LinearRegression())]),
        "Decision Tree": Pipeline([("prep", make_preprocessor()), ("model", DecisionTreeRegressor(max_depth=4, random_state=42))]),
        "Random Forest": Pipeline([("prep", make_preprocessor()), ("model", RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42, n_jobs=-1))]),
        "Gradient Descent": Pipeline([("prep", make_preprocessor(scale=True)), ("model", SGDRegressor(max_iter=3000, tol=1e-4, random_state=42, penalty="l2"))]),
    }


def classification_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("prep", make_preprocessor(scale=True)),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]),
    }
