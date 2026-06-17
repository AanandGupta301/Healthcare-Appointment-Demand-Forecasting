import pytest
import pandas as pd
import numpy as np
from datetime import datetime, date, time
from src.eda import calculate_clinic_wait_time, get_season
from src.forecasting import engineer_features

def test_get_season():
    # Winter months: 12, 1, 2
    assert get_season(datetime(2023, 1, 15)) == "Winter"
    assert get_season(datetime(2023, 12, 25)) == "Winter"
    
    # Spring months: 3, 4, 5
    assert get_season(datetime(2024, 4, 10)) == "Spring"
    
    # Summer months: 6, 7, 8
    assert get_season(datetime(2025, 7, 4)) == "Summer"
    
    # Fall months: 9, 10, 11
    assert get_season(datetime(2025, 10, 31)) == "Fall"


def test_calculate_clinic_wait_time():
    # Valid Completed appointment with wait time
    row_valid = {
        "status": "Completed",
        "appointment_time": "09:00:00",
        "visit_start_time": "09:25:00"
    }
    assert calculate_clinic_wait_time(row_valid) == 25.0
    
    # Non-completed status should return NaN
    row_cancelled = {
        "status": "Cancelled",
        "appointment_time": "09:00:00",
        "visit_start_time": "09:25:00"
    }
    assert np.isnan(calculate_clinic_wait_time(row_cancelled))
    
    # Null times should return NaN
    row_null = {
        "status": "Completed",
        "appointment_time": None,
        "visit_start_time": "09:25:00"
    }
    assert np.isnan(calculate_clinic_wait_time(row_null))


def test_engineer_features():
    # Construct a small timeseries dataframe
    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    volumes = [10, 12, 15, 8, 20, 22, 18, 9, 11, 14, 13, 17, 21, 19, 15, 12, 10, 8, 14, 16]
    df = pd.DataFrame({"date": dates, "volume": volumes})
    
    engineered = engineer_features(df)
    
    # Test column existence
    assert "dayofweek" in engineered.columns
    assert "month" in engineered.columns
    assert "is_holiday" in engineered.columns
    assert "lag_1" in engineered.columns
    assert "rolling_mean_7" in engineered.columns
    
    # Test values
    # Jan 1st 2023 is a Sunday (dayofweek = 6)
    assert engineered.loc[0, "dayofweek"] == 6
    # Jan 1st is also a holiday (New Year's Day)
    assert engineered.loc[0, "is_holiday"] == 1
    
    # Jan 2nd 2023 is a Monday (dayofweek = 0)
    assert engineered.loc[1, "dayofweek"] == 0
    # Jan 2nd lag_1 should equal Jan 1st volume (10)
    assert engineered.loc[1, "lag_1"] == 10
    
    # Row index 7 (Jan 8th) lag_7 should equal Jan 1st volume (10)
    assert engineered.loc[7, "lag_7"] == 10
    
    # Check that rolling mean uses shift(1) to avoid lookahead bias
    # For Jan 8 (index 7), rolling_mean_7 should average indices 0 to 6
    expected_mean_7 = np.mean(volumes[0:7])
    assert engineered.loc[7, "rolling_mean_7"] == pytest.approx(expected_mean_7)


def test_staffing_calculations():
    # Test staffing recommendations calculations
    from src.staffing import calculate_staffing_recommendations
    
    # We construct a mock forecast dataframe
    dates = pd.date_range("2026-01-01", periods=1, freq="D")
    forecast_df = pd.DataFrame({"date": dates, "volume_predicted": [100.0]})
    
    # Run calculator
    recs_df = calculate_staffing_recommendations(forecast_df)
    
    # There are 10 departments, so we expect 10 recommendations for 1 day
    assert len(recs_df) == 10
    assert "required_doctors" in recs_df.columns
    assert "required_nurses" in recs_df.columns
    assert "doctor_shortage_surplus" in recs_df.columns
    
    # Let's inspect a department row
    dept_row = recs_df.iloc[0]
    
    # Let's verify that required doctors and nurses are computed via ceil
    pred_vol = dept_row["predicted_patients"]
    req_docs = dept_row["required_doctors"]
    req_nurses = dept_row["required_nurses"]
    
    from src.config import STAFFING_PATIENTS_PER_DOCTOR, STAFFING_PATIENTS_PER_NURSE
    assert req_docs == int(np.ceil(pred_vol / STAFFING_PATIENTS_PER_DOCTOR))
    assert req_nurses == int(np.ceil(pred_vol / STAFFING_PATIENTS_PER_NURSE))
    
    # Check shortage logic: current - required
    assert dept_row["doctor_shortage_surplus"] == dept_row["current_doctors"] - dept_row["required_doctors"]


def test_patient_age_grouping():
    # Test age binning logic: Under 18: Child, 18-64: Adult, 65+: Senior
    dates = pd.to_datetime(["2026-06-17", "2026-06-17", "2026-06-17"])
    dobs = pd.to_datetime(["2010-06-17", "1980-06-17", "1950-06-17"])
    df = pd.DataFrame({"appointment_date": dates, "date_of_birth": dobs})
    
    df["age"] = (df["appointment_date"] - df["date_of_birth"]).dt.days // 365
    
    # Verify age values
    assert df.loc[0, "age"] == 16
    assert df.loc[1, "age"] == 46
    assert df.loc[2, "age"] == 76
    
    df["age_group"] = df["age"].apply(
        lambda age: "Child (<18)" if age < 18 else ("Adult (18-64)" if age < 65 else "Senior (65+)")
    )
    
    assert df.loc[0, "age_group"] == "Child (<18)"
    assert df.loc[1, "age_group"] == "Adult (18-64)"
    assert df.loc[2, "age_group"] == "Senior (65+)"
