# Workload Model Selection

This project analyzes `Data/Workload_Data.csv` locally. It compares regression models for `ActualHours` and separately evaluates logistic/binomial classification for `OverCapacity`.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Run

From the workspace root:

```powershell
python -m model_selection.run_model_selection
```

Outputs are written to `Output/`, with charts in `Output/charts/`.

## Validation

```powershell
python -m pytest model_selection/tests
```

The regression evaluation uses grouped cross-validation by employee name to reduce leakage between employee-week records.
