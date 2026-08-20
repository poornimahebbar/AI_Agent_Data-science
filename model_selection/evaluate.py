"""Cross-validated model evaluation."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold


def evaluate_regression(models, X, y, groups) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupKFold(n_splits=min(5, groups.nunique()))
    rows = []
    predictions = []
    for name, estimator in models.items():
        fold_metrics = []
        for fold, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
            model = clone(estimator)
            model.fit(X.iloc[train], y.iloc[train])
            predicted = model.predict(X.iloc[test])
            fold_metrics.append({
                "model": name, "fold": fold,
                "MAE": mean_absolute_error(y.iloc[test], predicted),
                "MSE": mean_squared_error(y.iloc[test], predicted),
                "RMSE": np.sqrt(mean_squared_error(y.iloc[test], predicted)),
                "R2": r2_score(y.iloc[test], predicted),
            })
            predictions.extend(pd.DataFrame({"model": name, "row_index": X.iloc[test].index, "actual": y.iloc[test], "predicted": predicted}).to_dict("records"))
        rows.extend(fold_metrics)
    folds = pd.DataFrame(rows)
    summary = folds.groupby("model", as_index=False).agg({"MAE": ["mean", "std"], "MSE": ["mean", "std"], "RMSE": ["mean", "std"], "R2": ["mean", "std"]})
    summary.columns = ["model", "MAE_mean", "MAE_std", "MSE_mean", "MSE_std", "RMSE_mean", "RMSE_std", "R2_mean", "R2_std"]
    summary = summary.sort_values(["RMSE_mean", "MAE_mean"]).reset_index(drop=True)
    return summary, pd.DataFrame(predictions)


def evaluate_classification(models, X, y, groups) -> pd.DataFrame:
    splitter = GroupKFold(n_splits=min(5, groups.nunique()))
    rows = []
    for name, estimator in models.items():
        for fold, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
            model = clone(estimator)
            model.fit(X.iloc[train], y.iloc[train])
            predicted = model.predict(X.iloc[test])
            probability = model.predict_proba(X.iloc[test])[:, 1] if hasattr(model, "predict_proba") else predicted
            row = {"model": name, "fold": fold, "accuracy": accuracy_score(y.iloc[test], predicted), "precision": precision_score(y.iloc[test], predicted, zero_division=0), "recall": recall_score(y.iloc[test], predicted, zero_division=0), "f1": f1_score(y.iloc[test], predicted, zero_division=0)}
            row["roc_auc"] = roc_auc_score(y.iloc[test], probability) if y.iloc[test].nunique() > 1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows).groupby("model", as_index=False).agg({"accuracy": "mean", "precision": "mean", "recall": "mean", "f1": "mean", "roc_auc": "mean"})
