import os
import pandas as pd
from datetime import datetime, date, time
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.config import DATABASE_URL, VALIDATED_DATA_PATH
from src.models import Base, Department, Doctor, Disease, Patient, Appointment

def get_engine():
    # Set echo=False for clean console output during execution
    return create_engine(DATABASE_URL, echo=False)

def recreate_database(engine):
    print(f"[ETL] Dropping existing tables and creating new tables...")
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    print(f"[ETL] Database schema successfully created.")

def load_departments(session) -> int:
    file_path = os.path.join(VALIDATED_DATA_PATH, "departments.csv")
    df = pd.read_csv(file_path)
    
    # Convert to list of dicts for bulk insert
    records = df.to_dict(orient="records")
    session.bulk_insert_mappings(Department, records)
    return len(records)

def load_doctors(session) -> int:
    file_path = os.path.join(VALIDATED_DATA_PATH, "doctors.csv")
    df = pd.read_csv(file_path)
    
    # Replace nan with None
    df = df.where(pd.notnull(df), None)
    records = df.to_dict(orient="records")
    session.bulk_insert_mappings(Doctor, records)
    return len(records)

def load_diseases(session) -> int:
    file_path = os.path.join(VALIDATED_DATA_PATH, "diseases.csv")
    df = pd.read_csv(file_path)
    
    df = df.where(pd.notnull(df), None)
    records = df.to_dict(orient="records")
    session.bulk_insert_mappings(Disease, records)
    return len(records)

def load_patients(session) -> int:
    file_path = os.path.join(VALIDATED_DATA_PATH, "patients.csv")
    df = pd.read_csv(file_path)
    
    df = df.where(pd.notnull(df), None)
    records = []
    for _, row in df.iterrows():
        # Parse date_of_birth
        dob = datetime.strptime(str(row["date_of_birth"]), "%Y-%m-%d").date()
        records.append({
            "id": int(row["id"]),
            "first_name": row["first_name"],
            "last_name": row["last_name"],
            "date_of_birth": dob,
            "gender": row["gender"],
            "email": row["email"],
            "phone": row["phone"],
            "address": row["address"]
        })
    session.bulk_insert_mappings(Patient, records)
    return len(records)

def load_appointments(session) -> int:
    file_path = os.path.join(VALIDATED_DATA_PATH, "appointments.csv")
    df = pd.read_csv(file_path)
    
    df = df.where(pd.notnull(df), None)
    records = []
    
    for _, row in df.iterrows():
        # Parse dates
        b_date = datetime.strptime(str(row["booking_date"]), "%Y-%m-%d").date()
        a_date = datetime.strptime(str(row["appointment_date"]), "%Y-%m-%d").date()
        
        # Parse times
        # format: HH:MM:SS
        a_time_str = str(row["appointment_time"])
        a_time = datetime.strptime(a_time_str, "%H:%M:%S").time()
        
        v_time = None
        v_start = row["visit_start_time"]
        if v_start is not None and pd.notna(v_start) and str(v_start).strip().lower() not in ["none", "nan", ""]:
            v_time = datetime.strptime(str(v_start), "%H:%M:%S").time()
            
        disease_id = None
        d_id = row["disease_id"]
        if d_id is not None and pd.notna(d_id) and str(d_id).strip().lower() not in ["none", "nan", ""]:
            disease_id = int(float(d_id))
            
        records.append({
            "id": int(row["id"]),
            "patient_id": int(row["patient_id"]),
            "doctor_id": int(row["doctor_id"]),
            "disease_id": disease_id,
            "booking_date": b_date,
            "appointment_date": a_date,
            "appointment_time": a_time,
            "visit_start_time": v_time,
            "status": row["status"],
            "notes": row["notes"]
        })
        
    # Chunk bulk inserts to stay efficient
    chunk_size = 5000
    for i in range(0, len(records), chunk_size):
        chunk = records[i:i + chunk_size]
        session.bulk_insert_mappings(Appointment, chunk)
        
    return len(records)

def main():
    print("Starting ETL Database Ingestion...")
    engine = get_engine()
    recreate_database(engine)
    
    Session = sessionmaker(bind=engine)
    session = Session()
    
    try:
        print("[ETL] Ingesting Departments...")
        n_depts = load_departments(session)
        print(f"  Loaded {n_depts} departments.")
        
        print("[ETL] Ingesting Doctors...")
        n_docs = load_doctors(session)
        print(f"  Loaded {n_docs} doctors.")
        
        print("[ETL] Ingesting Diseases...")
        n_dis = load_diseases(session)
        print(f"  Loaded {n_dis} diseases.")
        
        print("[ETL] Ingesting Patients...")
        n_pat = load_patients(session)
        print(f"  Loaded {n_pat} patients.")
        
        print("[ETL] Ingesting Appointments...")
        n_app = load_appointments(session)
        print(f"  Loaded {n_app} appointments.")
        
        session.commit()
        print("\nETL Database Ingestion completed successfully!")
        
    except Exception as e:
        session.rollback()
        print(f"\n[Error] ETL Pipeline failed. Transaction rolled back.")
        raise e
    finally:
        session.close()

if __name__ == "__main__":
    main()
