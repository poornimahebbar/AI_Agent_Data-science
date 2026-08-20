import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from model_selection.evaluate import evaluate_regression


def test_regression_metrics_have_expected_columns():
    class ConstantModel(BaseEstimator, RegressorMixin):
        def fit(self, X, y):
            self.value = y.mean()
            return self

        def predict(self, X):
            return [self.value] * len(X)

    X = pd.DataFrame({"feature": range(10)})
    y = pd.Series(range(10), dtype=float)
    groups = pd.Series([f"employee_{i}" for i in range(10)])
    summary, predictions = evaluate_regression({"constant": ConstantModel()}, X, y, groups)
    assert {"MAE_mean", "MSE_mean", "RMSE_mean", "R2_mean"}.issubset(summary.columns)
    assert len(predictions) == len(X)
