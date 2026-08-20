"""Data loading, validation, and missing-value treatment for workload data."""

from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "EmployeeID", "Name", "Region", "Project", "Role", "WorkType", "Week",
    "CapacityHours", "ActualHours", "TasksCompleted", "Status", "CostPerHour",
]
NUMERIC_COLUMNS = ["CapacityHours", "ActualHours", "TasksCompleted", "CostPerHour"]


def load_workload_data(path: str | Path) -> pd.DataFrame:
    """Load the CSV and enforce the expected schema and numeric types."""
    frame = pd.read_csv(path)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    frame = frame[EXPECTED_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.empty:
        raise ValueError("The workload CSV contains no rows.")
    return frame


def prepare_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply the requested 40% missingness and skewness-based imputation policy."""
    result = frame.copy()
    dropped_columns: list[str] = []
    imputation: dict[str, str] = {}
    threshold = len(result) * 0.40

    for column in list(result.columns):
        missing_count = int(result[column].isna().sum())
        if missing_count > threshold:
            dropped_columns.append(column)
            result = result.drop(columns=column)
            continue
        if missing_count and pd.api.types.is_numeric_dtype(result[column]):
            skewness = float(result[column].skew())
            method = "median" if abs(skewness) > 1.0 else "mean"
            replacement = result[column].median() if method == "median" else result[column].mean()
            result[column] = result[column].fillna(replacement)
            imputation[column] = method
        elif missing_count:
            result[column] = result[column].fillna(result[column].mode(dropna=True).iloc[0])
            imputation[column] = "mode"

    result["WeekNumber"] = result["Week"].str.extract(r"(\d+)", expand=False).astype(int)
    result["HoursVariance"] = result["ActualHours"] - result["CapacityHours"]
    result["Utilization"] = np.where(
        result["CapacityHours"].ne(0), result["ActualHours"] / result["CapacityHours"], np.nan
    )
    result["OverCapacity"] = (result["ActualHours"] > result["CapacityHours"]).astype(int)
    audit = {
        "rows": len(result),
        "columns": len(result.columns),
        "dropped_columns": dropped_columns,
        "imputation": imputation,
        "null_count_after_cleaning": int(result.isna().sum().sum()),
        "duplicate_rows": int(result.duplicated().sum()),
    }
    return result, audit
