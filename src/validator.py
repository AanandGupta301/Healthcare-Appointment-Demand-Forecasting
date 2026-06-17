import os
import pandas as pd
import numpy as np
from datetime import datetime
from src.config import RAW_DATA_PATH, VALIDATED_DATA_PATH

def validate_departments() -> pd.DataFrame:
    file_path = os.path.join(RAW_DATA_PATH, "departments.csv")
    df = pd.read_csv(file_path)
    
    print(f"Validating departments.csv: {len(df)} rows")
    
    # Required columns
    required_cols = ["id", "name"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Departments data missing critical columns: {missing_cols}")
        
    # Drop rows with nulls in required columns
    initial_len = len(df)
    df = df.dropna(subset=required_cols)
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"  [Warning] Dropped {dropped} department rows due to nulls in required fields.")
        
    # Ensure IDs are unique
    if not df["id"].is_unique:
        print("  [Warning] Department IDs are not unique! Keeping first occurrences.")
        df = df.drop_duplicates(subset=["id"], keep="first")
        
    return df

def validate_doctors(depts_df: pd.DataFrame) -> pd.DataFrame:
    file_path = os.path.join(RAW_DATA_PATH, "doctors.csv")
    df = pd.read_csv(file_path)
    
    print(f"Validating doctors.csv: {len(df)} rows")
    
    required_cols = ["id", "first_name", "last_name", "department_id", "email"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Doctors data missing column: {col}")
            
    initial_len = len(df)
    # 1. Null check
    df = df.dropna(subset=required_cols)
    # 2. Foreign Key Check
    valid_dept_ids = depts_df["id"].tolist()
    df = df[df["department_id"].isin(valid_dept_ids)]
    
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"  [Warning] Dropped {dropped} doctor rows due to null values or invalid department IDs.")
        
    # Unique check
    df = df.drop_duplicates(subset=["id"], keep="first")
    df = df.drop_duplicates(subset=["email"], keep="first")
    
    return df

def validate_diseases() -> pd.DataFrame:
    file_path = os.path.join(RAW_DATA_PATH, "diseases.csv")
    df = pd.read_csv(file_path)
    
    print(f"Validating diseases.csv: {len(df)} rows")
    
    required_cols = ["id", "icd_code", "name"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Diseases data missing column: {col}")
            
    initial_len = len(df)
    df = df.dropna(subset=required_cols)
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"  [Warning] Dropped {dropped} disease rows due to nulls.")
        
    df = df.drop_duplicates(subset=["id"], keep="first")
    df = df.drop_duplicates(subset=["icd_code"], keep="first")
    
    return df

def validate_patients() -> pd.DataFrame:
    file_path = os.path.join(RAW_DATA_PATH, "patients.csv")
    df = pd.read_csv(file_path)
    
    print(f"Validating patients.csv: {len(df)} rows")
    
    required_cols = ["id", "first_name", "last_name", "date_of_birth", "gender", "email"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Patients data missing column: {col}")
            
    initial_len = len(df)
    
    # 1. Check for missing values in required fields
    df = df.dropna(subset=required_cols)
    
    # 2. Gender validation
    valid_genders = ["Male", "Female", "Non-binary"]
    df = df[df["gender"].isin(valid_genders)]
    
    # 3. Date of birth validation
    # Coerce to datetime; rows with invalid dates will become NaT
    parsed_dob = pd.to_datetime(df["date_of_birth"], format="%Y-%m-%d", errors="coerce")
    df = df[parsed_dob.notna()]
    
    # Check that birth date is in the past
    parsed_dob = pd.to_datetime(df["date_of_birth"], format="%Y-%m-%d")
    df = df[parsed_dob <= datetime.now()]
    
    # Check that patient age is reasonable (e.g. < 120 years)
    df = df[parsed_dob >= datetime(1900, 1, 1)]
    
    # 4. Remove duplicate IDs and emails
    df = df.drop_duplicates(subset=["id"], keep="first")
    df = df.drop_duplicates(subset=["email"], keep="first")
    
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"  [Warning] Dropped {dropped} patient rows due to nulls, invalid genders, or malformed/future DOBs.")
        
    return df

def validate_appointments(patients_df: pd.DataFrame, doctors_df: pd.DataFrame, diseases_df: pd.DataFrame) -> pd.DataFrame:
    file_path = os.path.join(RAW_DATA_PATH, "appointments.csv")
    df = pd.read_csv(file_path)
    
    print(f"Validating appointments.csv: {len(df)} rows")
    
    required_cols = ["id", "patient_id", "doctor_id", "booking_date", "appointment_date", "appointment_time", "status"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Appointments data missing column: {col}")
            
    initial_len = len(df)
    
    # 1. Drop rows with null values in required columns
    df = df.dropna(subset=required_cols)
    
    # 2. Validate Foreign Keys
    valid_patient_ids = set(patients_df["id"].astype(int))
    valid_doctor_ids = set(doctors_df["id"].astype(int))
    # Disease is nullable, but if present, must be valid
    valid_disease_ids = set(diseases_df["id"].astype(int))
    
    df = df[df["patient_id"].astype(int).isin(valid_patient_ids)]
    df = df[df["doctor_id"].astype(int).isin(valid_doctor_ids)]
    
    # Clean disease IDs: if present, must be in disease table. Otherwise set to null
    def clean_disease_id(val):
        if pd.isna(val):
            return np.nan
        try:
            int_val = int(float(val))
            return int_val if int_val in valid_disease_ids else np.nan
        except (ValueError, TypeError):
            return np.nan
            
    df["disease_id"] = df["disease_id"].apply(clean_disease_id)
    
    # 3. Validate Date formats
    appt_dates = pd.to_datetime(df["appointment_date"], format="%Y-%m-%d", errors="coerce")
    book_dates = pd.to_datetime(df["booking_date"], format="%Y-%m-%d", errors="coerce")
    
    df = df[appt_dates.notna() & book_dates.notna()]
    
    # Re-extract clean dates after dropping NaTs
    appt_dates = pd.to_datetime(df["appointment_date"], format="%Y-%m-%d")
    book_dates = pd.to_datetime(df["booking_date"], format="%Y-%m-%d")
    
    # 4. Check business logic: booking_date <= appointment_date
    df = df[book_dates <= appt_dates]
    
    # 5. Check business logic: appointment_date >= patient date_of_birth
    # Join with patients to get DOB
    merged = df.merge(patients_df[["id", "date_of_birth"]], left_on="patient_id", right_on="id", suffixes=("", "_pat"))
    merged["date_of_birth"] = pd.to_datetime(merged["date_of_birth"], format="%Y-%m-%d")
    merged["appointment_date_dt"] = pd.to_datetime(merged["appointment_date"], format="%Y-%m-%d")
    
    valid_dob_mask = merged["appointment_date_dt"] >= merged["date_of_birth"]
    valid_ids = merged.loc[valid_dob_mask, "id"].tolist()
    
    df = df[df["id"].isin(valid_ids)]
    
    # 6. Validate status category
    valid_statuses = ["Completed", "Cancelled", "No-show"]
    df = df[df["status"].isin(valid_statuses)]
    
    # 7. Check Time format for appointment_time and visit_start_time
    # We won't crash on bad visit times, but we coerce invalid visit times to null
    df["appointment_time"] = pd.to_datetime(df["appointment_time"], format="%H:%M:%S", errors="coerce").dt.time
    # Drop rows if appointment_time couldn't be parsed
    df = df[df["appointment_time"].notna()]
    
    # Convert visit_start_time and handle failures gracefully
    parsed_visit = pd.to_datetime(df["visit_start_time"], format="%H:%M:%S", errors="coerce").dt.time
    df["visit_start_time"] = parsed_visit.where(parsed_visit.notna(), None)
    
    # Clean up types
    df["patient_id"] = df["patient_id"].astype(int)
    df["doctor_id"] = df["doctor_id"].astype(int)
    
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"  [Warning] Dropped {dropped} appointment rows due to invalid dates, foreign keys, or status values.")
        
    return df

def main():
    print("Starting data validation pipeline...")
    
    # Check if raw files exist
    required_files = ["departments.csv", "doctors.csv", "diseases.csv", "patients.csv", "appointments.csv"]
    for file in required_files:
        if not os.path.exists(os.path.join(RAW_DATA_PATH, file)):
            raise FileNotFoundError(f"Raw data file {file} not found in {RAW_DATA_PATH}. Run generator first!")
            
    # Validate each
    depts_clean = validate_departments()
    doctors_clean = validate_doctors(depts_clean)
    diseases_clean = validate_diseases()
    patients_clean = validate_patients()
    appointments_clean = validate_appointments(patients_clean, doctors_clean, diseases_clean)
    
    # Save to validated folder
    os.makedirs(VALIDATED_DATA_PATH, exist_ok=True)
    
    depts_clean.to_csv(os.path.join(VALIDATED_DATA_PATH, "departments.csv"), index=False)
    doctors_clean.to_csv(os.path.join(VALIDATED_DATA_PATH, "doctors.csv"), index=False)
    diseases_clean.to_csv(os.path.join(VALIDATED_DATA_PATH, "diseases.csv"), index=False)
    patients_clean.to_csv(os.path.join(VALIDATED_DATA_PATH, "patients.csv"), index=False)
    appointments_clean.to_csv(os.path.join(VALIDATED_DATA_PATH, "appointments.csv"), index=False)
    
    print("\nData validation checks completed successfully!")
    print(f"All validated data saved to: {VALIDATED_DATA_PATH}")

if __name__ == "__main__":
    main()
