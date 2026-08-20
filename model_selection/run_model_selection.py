"""Run the complete workload model-selection analysis."""

from pathlib import Path

import pandas as pd

from .analysis import business_summaries, create_charts
from .data_prep import load_workload_data, prepare_data
from .evaluate import evaluate_classification, evaluate_regression
from .features import feature_frame
from .models import classification_models, regression_models


ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "Data" / "Workload_Data.csv"
OUTPUT_PATH = ROOT / "Output"


def write_summary(audit, regression, classification, summaries, output_path: Path) -> None:
    best = regression.iloc[0]
    highest_paid = summaries["highest_paid"].iloc[0]
    work_type = summaries["work_type_summary"].sort_values("AvgActualHours", ascending=False).iloc[0]
    report = f"""# Workload Model Selection Results

## Data quality

- Input: `Data/Workload_Data.csv`
- Rows analyzed: {audit['rows']}
- Null values after cleaning: {audit['null_count_after_cleaning']}
- Duplicate rows: {audit['duplicate_rows']}
- Columns dropped above the 40% missingness threshold: {audit['dropped_columns'] or 'None'}
- Validation: five-fold grouped cross-validation by employee name.

## Regression model selection

The primary target is `ActualHours`. `EmployeeID` and target-derived fields are excluded from model features. Models are ranked by mean validation RMSE, with MAE and R² also considered.

{regression.to_markdown(index=False, floatfmt='.4f')}

### Selected model

**{best['model']}** was selected because it produced the lowest mean validation RMSE ({best['RMSE_mean']:.4f}) and a mean MAE of {best['MAE_mean']:.4f}. The metrics are cross-validated estimates, not training-set scores.

## Binomial classification

`OverCapacity` is defined as `ActualHours > CapacityHours`. This is a binary classification problem, so classification metrics are reported separately from regression metrics.

{classification.to_markdown(index=False, floatfmt='.4f')}

## Business findings

- Highest paid employee in the data: **{highest_paid['Name']}**, at {highest_paid['CostPerHour']:.2f} per hour. Their average actual hours are {summaries['highest_paid_hours']['AvgActualHours'].mean():.2f}.
- Work type with the highest average actual hours: **{work_type['WorkType']}**, at {work_type['AvgActualHours']:.2f} hours versus {work_type['AvgCapacityHours']:.2f} capacity hours.
- Records below expected capacity: **{len(summaries['below_capacity'])}** of {audit['rows']}.

## Caveats

The dataset contains only 50 employee-week records and repeats employees across weeks. Grouped validation reduces employee leakage, but the small sample makes model rankings directional. These results describe associations and should not be interpreted as causal evidence.
"""
    (output_path / "model_selection_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    output_path = OUTPUT_PATH
    output_path.mkdir(exist_ok=True)
    (output_path / "charts").mkdir(exist_ok=True)

    raw = load_workload_data(INPUT_PATH)
    cleaned, audit = prepare_data(raw)
    cleaned.to_csv(output_path / "cleaned_workload_data.csv", index=False)

    X = feature_frame(cleaned)
    y = cleaned["ActualHours"]
    groups = cleaned["Name"]
    regression, predictions = evaluate_regression(regression_models(), X, y, groups)
    classification = evaluate_classification(classification_models(), X, cleaned["OverCapacity"], groups)
    regression.to_csv(output_path / "regression_model_metrics.csv", index=False)
    classification.to_csv(output_path / "classification_metrics.csv", index=False)
    predictions.to_csv(output_path / "regression_predictions.csv", index=False)

    summaries = business_summaries(cleaned)
    for name, summary in summaries.items():
        summary.to_csv(output_path / f"{name}.csv", index=False)
    create_charts(cleaned, predictions, output_path / "charts")
    write_summary(audit, regression, classification, summaries, output_path)
    print(f"Analysis complete. Results written to {output_path}")


if __name__ == "__main__":
    main()
