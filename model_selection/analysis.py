"""Business analysis and chart generation for workload results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def business_summaries(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    employee = frame.groupby(["Name", "WorkType"], as_index=False).agg(
        AvgActualHours=("ActualHours", "mean"),
        AvgCapacityHours=("CapacityHours", "mean"),
        AvgCostPerHour=("CostPerHour", "mean"),
        TotalHours=("ActualHours", "sum"),
        OverCapacityRate=("OverCapacity", "mean"),
    )
    work_type = frame.groupby("WorkType", as_index=False).agg(
        AvgActualHours=("ActualHours", "mean"),
        AvgCapacityHours=("CapacityHours", "mean"),
        AvgVariance=("HoursVariance", "mean"),
        OverCapacityRate=("OverCapacity", "mean"),
        Records=("EmployeeID", "size"),
    )
    highest_paid = frame.loc[frame["CostPerHour"].idxmax(), ["Name", "WorkType", "CostPerHour"]].to_frame().T
    highest_paid_name = str(highest_paid.iloc[0]["Name"])
    highest_paid_hours = employee[employee["Name"] == highest_paid_name]
    below_capacity = frame[frame["ActualHours"] < frame["CapacityHours"]].copy()
    return {
        "employee_summary": employee,
        "work_type_summary": work_type,
        "highest_paid": highest_paid,
        "highest_paid_hours": highest_paid_hours,
        "below_capacity": below_capacity,
    }


def create_charts(frame: pd.DataFrame, predictions: pd.DataFrame, chart_dir: str | Path) -> None:
    chart_path = Path(chart_dir)
    chart_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=frame, x="CostPerHour", y="ActualHours", hue="WorkType", style="Role")
    plt.title("Pay Rate versus Actual Workload")
    plt.tight_layout()
    plt.savefig(chart_path / "pay_vs_actual_hours.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.barplot(data=frame, x="WorkType", y="ActualHours", errorbar=None)
    sns.stripplot(data=frame, x="WorkType", y="ActualHours", color="black", alpha=0.45)
    plt.title("Actual Hours by Work Type")
    plt.tight_layout()
    plt.savefig(chart_path / "workload_by_work_type.png", dpi=160)
    plt.close()

    employee_hours = frame.groupby("Name", as_index=False)["ActualHours"].mean().sort_values("ActualHours")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=employee_hours, x="ActualHours", y="Name", hue="Name", legend=False, palette="viridis")
    plt.title("Average Actual Hours by Employee")
    plt.tight_layout()
    plt.savefig(chart_path / "average_hours_by_employee.png", dpi=160)
    plt.close()

    best_model = predictions["model"].iloc[0] if not predictions.empty else None
    selected = predictions[predictions["model"] == best_model] if best_model else predictions
    if not selected.empty:
        selected = selected.sort_values("row_index")
        selected["residual"] = selected["actual"] - selected["predicted"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.scatterplot(data=selected, x="actual", y="predicted", ax=axes[0])
        axes[0].set_title(f"Actual versus Predicted: {best_model}")
        sns.scatterplot(data=selected, x="predicted", y="residual", ax=axes[1])
        axes[1].axhline(0, color="black", linewidth=1)
        axes[1].set_title("Residual Diagnostic")
        plt.tight_layout()
        plt.savefig(chart_path / "actual_vs_predicted_and_residuals.png", dpi=160)
        plt.close()
