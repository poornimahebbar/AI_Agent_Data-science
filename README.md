# AI Agent Data Science: Workload Model Selection

This project analyzes employee workload using the local dataset at `Data/Workload_Data.csv`. It compares multiple regression models for predicting `ActualHours` and separately evaluates binary classification for employees working above capacity.

## Project structure

```text
Data/
  Workload_Data.csv
model_selection/
  analysis.py
  data_prep.py
  evaluate.py
  features.py
  models.py
  run_model_selection.py
  tests/
Output/
  model_selection_summary.md
  regression_model_metrics.csv
  classification_metrics.csv
  regression_predictions.csv
  cleaned_workload_data.csv
  charts/
```

## Setup

Use Python 3.10 or later, then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the analysis

From the repository root:

```powershell
python -m model_selection.run_model_selection
```

The pipeline reads the CSV, validates and cleans the data, evaluates the models, writes business summaries, and creates charts under `Output/charts/`.

## Models and validation

The regression target is `ActualHours`. The following candidates are compared using grouped five-fold cross-validation by employee name:

- Linear Regression
- Polynomial Regression
- Decision Tree
- Random Forest
- Gradient Descent using `SGDRegressor`

Regression performance is reported with MAE, MSE, RMSE, and R2. Employee identifiers and fields derived from `ActualHours` are excluded from predictive features to reduce leakage.

`OverCapacity` is derived as `ActualHours > CapacityHours` and is evaluated separately with Logistic Regression using accuracy, precision, recall, F1, and ROC-AUC.

Missing-value handling follows the project requirement: columns with more than 40% missingness are dropped; lower-missingness numeric columns are filled using the median when materially skewed and the mean otherwise.

## Results

The current run analyzed 50 rows with no missing values and no duplicate rows.

- Selected regression model: **Decision Tree**
- Mean validation RMSE: **1.4934 hours**
- Mean validation MAE: **1.1187 hours**
- Mean validation R2: **0.9109**
- Highest-paid employee: **Arjun**, at 28.00 per hour, averaging 50.40 actual hours
- Higher-workload work type: **Contractor**, averaging 43.88 hours versus 40.00 capacity hours
- Records below capacity: **25 of 50**
- Logistic classification ROC-AUC: **0.9280**

See [Output/model_selection_summary.md](Output/model_selection_summary.md) for the full metric tables, findings, and limitations.

## Tests

Run the focused test suite with:

```powershell
python -m pytest model_selection/tests
```

The dataset is small and contains repeated employee-week observations, so model rankings should be treated as directional rather than as causal evidence.