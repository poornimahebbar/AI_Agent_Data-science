import pandas as pd

from model_selection.data_prep import load_workload_data, prepare_data


def test_csv_load_and_workload_derivations():
    frame = load_workload_data("Data/Workload_Data.csv")
    cleaned, audit = prepare_data(frame)
    assert len(cleaned) == 50
    assert audit["null_count_after_cleaning"] == 0
    assert {"WeekNumber", "HoursVariance", "Utilization", "OverCapacity"}.issubset(cleaned.columns)
    assert cleaned["OverCapacity"].isin([0, 1]).all()


def test_missingness_policy_drops_heavily_missing_columns_and_imputes():
    frame = pd.DataFrame({"value": [1.0, 2.0, None, 4.0, 5.0], "drop_me": [None] * 5})
    cleaned, audit = prepare_data(frame.assign(
        Week=["W1"] * 5,
        ActualHours=[1, 2, 3, 4, 5],
        CapacityHours=[5] * 5,
    ))
    assert "drop_me" in audit["dropped_columns"]
    assert cleaned["value"].isna().sum() == 0
