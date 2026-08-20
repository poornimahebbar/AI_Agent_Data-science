# Workload Model Selection Results

## Data quality

- Input: `Data/Workload_Data.csv`
- Rows analyzed: 50
- Null values after cleaning: 0
- Duplicate rows: 0
- Columns dropped above the 40% missingness threshold: None
- Validation: five-fold grouped cross-validation by employee name.

## Regression model selection

The primary target is `ActualHours`. `EmployeeID` and target-derived fields are excluded from model features. Models are ranked by mean validation RMSE, with MAE and R² also considered.

| model                 |   MAE_mean |   MAE_std |   MSE_mean |   MSE_std |   RMSE_mean |   RMSE_std |   R2_mean |   R2_std |
|:----------------------|-----------:|----------:|-----------:|----------:|------------:|-----------:|----------:|---------:|
| Decision Tree         |     1.1187 |    0.3293 |     2.3794 |    1.1949 |      1.4934 |     0.4319 |    0.9109 |   0.0637 |
| Random Forest         |     1.4059 |    0.3911 |     3.3204 |    1.9897 |      1.7548 |     0.5490 |    0.8642 |   0.1363 |
| Linear Regression     |     1.5515 |    0.5426 |     3.4046 |    2.2165 |      1.7569 |     0.6303 |    0.8426 |   0.1332 |
| Polynomial Regression |     2.2549 |    1.2296 |     8.2070 |    7.7327 |      2.5777 |     1.3976 |    0.6451 |   0.3534 |
| Gradient Descent      |     3.5544 |    1.5759 |    16.1238 |   13.1253 |      3.7670 |     1.5545 |    0.4591 |   0.3311 |

### Selected model

**Decision Tree** was selected because it produced the lowest mean validation RMSE (1.4934) and a mean MAE of 1.1187. The metrics are cross-validated estimates, not training-set scores.

## Binomial classification

`OverCapacity` is defined as `ActualHours > CapacityHours`. This is a binary classification problem, so classification metrics are reported separately from regression metrics.

| model               |   accuracy |   precision |   recall |     f1 |   roc_auc |
|:--------------------|-----------:|------------:|---------:|-------:|----------:|
| Logistic Regression |     0.7000 |      0.6000 |   0.8000 | 0.6667 |    0.9280 |

## Business findings

- Highest paid employee in the data: **Arjun**, at 28.00 per hour. Their average actual hours are 50.40.
- Work type with the highest average actual hours: **Contractor**, at 43.88 hours versus 40.00 capacity hours.
- Records below expected capacity: **25** of 50.

## Caveats

The dataset contains only 50 employee-week records and repeats employees across weeks. Grouped validation reduces employee leakage, but the small sample makes model rankings directional. These results describe associations and should not be interpreted as causal evidence.
