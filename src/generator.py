import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, date, time
from src.config import RAW_DATA_PATH

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

def generate_departments() -> pd.DataFrame:
    depts = [
        {"id": 1, "name": "Cardiology", "description": "Diagnosis and treatment of heart and vascular disorders."},
        {"id": 2, "name": "Pediatrics", "description": "Medical care for infants, children, and adolescents."},
        {"id": 3, "name": "General Medicine", "description": "Primary healthcare and comprehensive adult medical treatment."},
        {"id": 4, "name": "Orthopedics", "description": "Musculoskeletal system treatments including bones and joints."},
        {"id": 5, "name": "Neurology", "description": "Diagnosis and management of brain and nervous system disorders."},
        {"id": 6, "name": "Dermatology", "description": "Diagnosis and treatment of skin, hair, and nail conditions."},
        {"id": 7, "name": "Oncology", "description": "Cancer research, diagnosis, and treatment."},
        {"id": 8, "name": "Gynecology", "description": "Women's reproductive health and maternal care."},
        {"id": 9, "name": "Ophthalmology", "description": "Eye care, vision services, and eye surgery."},
        {"id": 10, "name": "Psychiatry", "description": "Diagnosis, prevention, and treatment of mental disorders."}
    ]
    return pd.DataFrame(depts)

def generate_doctors(depts_df: pd.DataFrame) -> pd.DataFrame:
    first_names = [
        "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", "William", "Elizabeth",
        "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah", "Charles", "Karen",
        "Christopher", "Nancy", "Daniel", "Lisa", "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra",
        "Donald", "Ashley", "Steven", "Dorothy", "Paul", "Kimberly", "Andrew", "Emily", "Joshua", "Donna",
        "Kenneth", "Michelle", "Kevin", "Carol", "Brian", "Amanda", "George", "Dorothy", "Edward", "Melissa"
    ]
    last_names = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
        "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
        "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson",
        "Walker", "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores",
        "Green", "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell", "Carter", "Roberts"
    ]
    
    specializations = {
        "Cardiology": ["Interventional Cardiology", "Cardiovascular Disease", "Electrophysiology"],
        "Pediatrics": ["General Pediatrics", "Pediatric Cardiology", "Neonatology"],
        "General Medicine": ["Internal Medicine", "Family Practice", "Geriatrics"],
        "Orthopedics": ["Orthopedic Surgery", "Sports Medicine", "Spine Surgery"],
        "Neurology": ["General Neurology", "Neurophysiology", "Stroke Medicine"],
        "Dermatology": ["Clinical Dermatology", "Dermatopathology", "Pediatric Dermatology"],
        "Oncology": ["Medical Oncology", "Hematology", "Radiation Oncology"],
        "Gynecology": ["Obstetrics & Gynecology", "Reproductive Endocrinology", "Gynecologic Oncology"],
        "Ophthalmology": ["Ophthalmic Surgery", "Cornea & External Disease", "Glaucoma Care"],
        "Psychiatry": ["Adult Psychiatry", "Child Psychiatry", "Addiction Psychiatry"]
    }
    
    doctors = []
    doc_id = 1
    
    # Generate 5 doctors for each department to reach exactly 50 doctors
    for _, dept in depts_df.iterrows():
        dept_id = dept["id"]
        dept_name = dept["name"]
        
        for i in range(5):
            fn = random.choice(first_names)
            ln = random.choice(last_names)
            email = f"dr.{fn.lower()}.{ln.lower()}{random.randint(10,99)}@hospital.com"
            phone = f"555-{random.randint(100,999):03d}-{random.randint(1000,9999):04d}"
            spec = random.choice(specializations[dept_name])
            
            doctors.append({
                "id": doc_id,
                "first_name": fn,
                "last_name": ln,
                "department_id": dept_id,
                "email": email,
                "phone": phone,
                "specialization": spec
            })
            doc_id += 1
            
    return pd.DataFrame(doctors)

def generate_diseases() -> pd.DataFrame:
    # 3 diseases per department, total 30 diseases
    diseases = [
        # Cardiology (dept_id: 1)
        {"id": 1, "icd_code": "I10", "name": "Essential hypertension", "category": "Cardiology"},
        {"id": 2, "icd_code": "I21", "name": "Acute myocardial infarction", "category": "Cardiology"},
        {"id": 3, "icd_code": "I50", "name": "Heart failure", "category": "Cardiology"},
        # Pediatrics (dept_id: 2)
        {"id": 4, "icd_code": "J02", "name": "Acute pharyngitis", "category": "Pediatrics"},
        {"id": 5, "icd_code": "H66", "name": "Otitis media", "category": "Pediatrics"},
        {"id": 6, "icd_code": "J06", "name": "Acute upper respiratory infection", "category": "Pediatrics"},
        # General Medicine (dept_id: 3)
        {"id": 7, "icd_code": "E11", "name": "Type 2 diabetes mellitus", "category": "General Medicine"},
        {"id": 8, "icd_code": "J09", "name": "Influenza", "category": "General Medicine"},
        {"id": 9, "icd_code": "K21", "name": "Gastro-esophageal reflux disease", "category": "General Medicine"},
        # Orthopedics (dept_id: 4)
        {"id": 10, "icd_code": "M54", "name": "Dorsalgia (Back pain)", "category": "Orthopedics"},
        {"id": 11, "icd_code": "M17", "name": "Osteoarthritis of knee", "category": "Orthopedics"},
        {"id": 12, "icd_code": "S82", "name": "Fracture of lower leg", "category": "Orthopedics"},
        # Neurology (dept_id: 5)
        {"id": 13, "icd_code": "G43", "name": "Migraine", "category": "Neurology"},
        {"id": 14, "icd_code": "G30", "name": "Alzheimer's disease", "category": "Neurology"},
        {"id": 15, "icd_code": "G40", "name": "Epilepsy", "category": "Neurology"},
        # Dermatology (dept_id: 6)
        {"id": 16, "icd_code": "L20", "name": "Atopic dermatitis", "category": "Dermatology"},
        {"id": 17, "icd_code": "L70", "name": "Acne", "category": "Dermatology"},
        {"id": 18, "icd_code": "L40", "name": "Psoriasis", "category": "Dermatology"},
        # Oncology (dept_id: 7)
        {"id": 19, "icd_code": "C34", "name": "Malignant neoplasm of lung", "category": "Oncology"},
        {"id": 20, "icd_code": "C50", "name": "Malignant neoplasm of breast", "category": "Oncology"},
        {"id": 21, "icd_code": "C61", "name": "Malignant neoplasm of prostate", "category": "Oncology"},
        # Gynecology (dept_id: 8)
        {"id": 22, "icd_code": "N80", "name": "Endometriosis", "category": "Gynecology"},
        {"id": 23, "icd_code": "N91", "name": "Amenorrhea", "category": "Gynecology"},
        {"id": 24, "icd_code": "O20", "name": "Hemorrhage in early pregnancy", "category": "Gynecology"},
        # Ophthalmology (dept_id: 9)
        {"id": 25, "icd_code": "H52", "name": "Disorder of refraction", "category": "Ophthalmology"},
        {"id": 26, "icd_code": "H25", "name": "Senile cataract", "category": "Ophthalmology"},
        {"id": 27, "icd_code": "H40", "name": "Glaucoma", "category": "Ophthalmology"},
        # Psychiatry (dept_id: 10)
        {"id": 28, "icd_code": "F32", "name": "Depressive episode", "category": "Psychiatry"},
        {"id": 29, "icd_code": "F41", "name": "Generalized anxiety disorder", "category": "Psychiatry"},
        {"id": 30, "icd_code": "F90", "name": "ADHD", "category": "Psychiatry"}
    ]
    return pd.DataFrame(diseases)

def generate_patients(n_patients: int = 1500) -> pd.DataFrame:
    first_names_m = ["James", "John", "Robert", "Michael", "William", "David", "Richard", "Joseph", "Thomas", "Charles"]
    first_names_f = ["Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan", "Jessica", "Sarah", "Karen"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez"]
    
    genders = ["Male", "Female", "Non-binary"]
    
    patients = []
    
    # Let's generate a list of birth dates ranging from 1940 to 2020
    start_dob = datetime(1940, 1, 1)
    dob_range_days = (datetime(2020, 12, 31) - start_dob).days
    
    for i in range(1, n_patients + 1):
        gender = np.random.choice(genders, p=[0.48, 0.48, 0.04])
        if gender == "Male":
            fn = random.choice(first_names_m)
        elif gender == "Female":
            fn = random.choice(first_names_f)
        else:
            fn = random.choice(first_names_m + first_names_f)
            
        ln = random.choice(last_names)
        
        dob = start_dob + timedelta(days=int(np.random.randint(0, dob_range_days)))
        
        email = f"{fn.lower()}.{ln.lower()}{random.randint(100, 9999)}@example.com"
        phone = f"{random.randint(200, 999)}-555-{random.randint(1000, 9999):04d}"
        address = f"{random.randint(100, 9999)} {random.choice(['Main St', 'Oak Rd', 'Maple Ave', 'Pine Lane', 'Cedar Blvd'])}, Cityville"
        
        patients.append({
            "id": i,
            "first_name": fn,
            "last_name": ln,
            "date_of_birth": dob.strftime("%Y-%m-%d"),
            "gender": gender,
            "email": email,
            "phone": phone,
            "address": address
        })
        
    patients_df = pd.DataFrame(patients)
    
    # Introduce 5 "dirty data" records for patient dates/emails to test validation
    # 1. Email null
    patients_df.loc[10, "email"] = np.nan
    # 2. Date of birth in the future
    patients_df.loc[20, "date_of_birth"] = (datetime.now() + timedelta(days=365)).strftime("%Y-%m-%d")
    # 3. Invalid date string format
    patients_df.loc[30, "date_of_birth"] = "1985-02-31"  # Invalid day
    # 4. Gender null
    patients_df.loc[40, "gender"] = np.nan
    # 5. Null first name
    patients_df.loc[50, "first_name"] = np.nan
    
    return patients_df

def generate_appointments(patients_df: pd.DataFrame, doctors_df: pd.DataFrame, diseases_df: pd.DataFrame) -> pd.DataFrame:
    # 3-year range: Jan 1, 2023 to Dec 31, 2025
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2025, 12, 31)
    delta_days = (end_date - start_date).days
    
    appointments = []
    appointment_id = 1
    
    # Disease mapping by department category
    dept_diseases = {}
    for _, dis in diseases_df.dropna().iterrows():
        cat = dis["category"]
        if cat not in dept_diseases:
            dept_diseases[cat] = []
        dept_diseases[cat].append(dis["id"])
        
    # Mapping dept_id to category name
    dept_id_to_name = {
        1: "Cardiology", 2: "Pediatrics", 3: "General Medicine", 4: "Orthopedics",
        5: "Neurology", 6: "Dermatology", 7: "Oncology", 8: "Gynecology",
        9: "Ophthalmology", 10: "Psychiatry"
    }
    
    # We will generate daily data. For each day, determine volume based on:
    # - Weekday multiplier: Mon (1.3), Tue (1.2), Wed (1.1), Thu (1.1), Fri (1.0), Sat (0.2), Sun (0.05)
    # - Seasonality multiplier: winter peak (Dec-Feb: 1.25), summer dip (Jun-Aug: 0.85), others (1.0)
    # - Growth trend: YoY ~ 5% increase (e.g. multiplier 1.0 in 2023, 1.05 in 2024, 1.1 in 2025)
    # - Base average daily volume: 25 completed appointments hospital-wide
    
    date_list = [start_date + timedelta(days=d) for d in range(delta_days + 1)]
    
    for current_date in date_list:
        year = current_date.year
        month = current_date.month
        day_of_week = current_date.weekday() # 0 = Monday, 6 = Sunday
        
        # Calculate multipliers
        # Trend
        trend_mult = 1.0 + (year - 2023) * 0.06
        
        # Weekday
        weekday_mults = [1.3, 1.2, 1.15, 1.1, 0.95, 0.15, 0.02]
        weekday_mult = weekday_mults[day_of_week]
        
        # Seasonality
        if month in [12, 1, 2]: # Winter
            season_mult = 1.25
        elif month in [6, 7, 8]: # Summer
            season_mult = 0.80
        elif month in [3, 4]: # Spring allergy
            season_mult = 1.10
        else:
            season_mult = 0.95
            
        # Daily expected volume
        daily_mean = 35 * trend_mult * weekday_mult * season_mult
        
        # Sample actual appointments count
        num_apps = max(0, int(np.random.poisson(daily_mean)))
        
        # Generate individual appointments
        for _ in range(num_apps):
            # Select random patient (excluding dirty records with null values)
            valid_patients = patients_df[patients_df["first_name"].notna() & patients_df["date_of_birth"].notna()]
            patient_row = valid_patients.sample(1).iloc[0]
            patient_id = int(patient_row["id"])
            
            # Select random doctor and matching department
            doc_row = doctors_df.sample(1).iloc[0]
            doctor_id = int(doc_row["id"])
            dept_id = int(doc_row["department_id"])
            dept_name = dept_id_to_name[dept_id]
            
            # Assign disease appropriate for department
            disease_id = None
            if dept_name in dept_diseases and len(dept_diseases[dept_name]) > 0:
                disease_id = int(random.choice(dept_diseases[dept_name]))
            
            # Status distribution: 85% Completed, 10% Cancelled, 5% No-show
            status = np.random.choice(["Completed", "Cancelled", "No-show"], p=[0.85, 0.10, 0.05])
            
            # Booking Lag: exponential distribution (mean ~ 6 days)
            booking_lag = max(0, int(np.random.exponential(scale=6)))
            booking_date = current_date - timedelta(days=booking_lag)
            
            # Ensure booking_date >= patient's DOB
            try:
                dob_dt = datetime.strptime(patient_row["date_of_birth"], "%Y-%m-%d")
                if booking_date < dob_dt:
                    booking_date = dob_dt + timedelta(days=365) # shift to 1 yr after birth
            except ValueError:
                pass # Skip date of birth issues for dirty testing records
                
            # Scheduled time: choose hour between 8 and 16 (8am to 4pm)
            hour = random.randint(8, 16)
            minute = random.choice([0, 15, 30, 45])
            appt_time = time(hour, minute)
            
            # Clinic Waiting Time (only for Completed visits)
            visit_start = None
            if status == "Completed":
                # Average wait time: General Medicine (25m), Pediatrics (28m), Cardiology (18m), Orthopedics (20m), others (15m)
                dept_wait_means = {
                    "General Medicine": 25, "Pediatrics": 28, "Cardiology": 18, "Orthopedics": 20
                }
                mean_wait = dept_wait_means.get(dept_name, 14)
                wait_minutes = max(0, int(np.random.normal(loc=mean_wait, scale=8)))
                
                # Convert time to datetime to add wait time, then format back
                dummy_dt = datetime.combine(date.today(), appt_time)
                visit_dt = dummy_dt + timedelta(minutes=wait_minutes)
                visit_start = visit_dt.time().strftime("%H:%M:%S")
            
            notes_options = [
                "Regular checkup", "Follow-up visit", "Consultation", 
                "Experiencing mild symptoms", "Referred by GP", 
                "Chronic condition management", "Routine evaluation"
            ]
            notes = random.choice(notes_options) if random.random() > 0.3 else ""
            
            appointments.append({
                "id": appointment_id,
                "patient_id": patient_id,
                "doctor_id": doctor_id,
                "disease_id": disease_id,
                "booking_date": booking_date.strftime("%Y-%m-%d"),
                "appointment_date": current_date.strftime("%Y-%m-%d"),
                "appointment_time": appt_time.strftime("%H:%M:%S"),
                "visit_start_time": visit_start,
                "status": status,
                "notes": notes
            })
            appointment_id += 1
            
    appointments_df = pd.DataFrame(appointments)
    
    # Introduce 10 dirty records to test validation on appointments table
    # 1. Null appointment_date
    appointments_df.loc[10, "appointment_date"] = np.nan
    # 2. Null patient_id
    appointments_df.loc[20, "patient_id"] = np.nan
    # 3. Null doctor_id
    appointments_df.loc[30, "doctor_id"] = np.nan
    # 4. Booking date after appointment date (violates scheduling logic)
    appointments_df.loc[40, "booking_date"] = "2026-01-01"
    appointments_df.loc[40, "appointment_date"] = "2025-12-01"
    # 5. Invalid date string
    appointments_df.loc[50, "appointment_date"] = "2024-06-32"
    # 6. Invalid status
    appointments_df.loc[60, "status"] = "UnknownStatus"
    
    return appointments_df

def main():
    print("Generating synthetic healthcare data...")
    
    depts_df = generate_departments()
    docs_df = generate_doctors(depts_df)
    diseases_df = generate_diseases()
    patients_df = generate_patients(1500)
    
    print(f"Generated {len(depts_df)} departments.")
    print(f"Generated {len(docs_df)} doctors.")
    print(f"Generated {len(diseases_df)} diseases.")
    print(f"Generated {len(patients_df)} patients (including validation targets).")
    
    apps_df = generate_appointments(patients_df, docs_df, diseases_df)
    print(f"Generated {len(apps_df)} appointments (including validation targets) spanning 3 years.")
    
    # Write to CSV
    os.makedirs(RAW_DATA_PATH, exist_ok=True)
    
    depts_df.to_csv(os.path.join(RAW_DATA_PATH, "departments.csv"), index=False)
    docs_df.to_csv(os.path.join(RAW_DATA_PATH, "doctors.csv"), index=False)
    diseases_df.to_csv(os.path.join(RAW_DATA_PATH, "diseases.csv"), index=False)
    patients_df.to_csv(os.path.join(RAW_DATA_PATH, "patients.csv"), index=False)
    apps_df.to_csv(os.path.join(RAW_DATA_PATH, "appointments.csv"), index=False)
    
    print(f"All raw CSV data successfully saved to: {RAW_DATA_PATH}")

if __name__ == "__main__":
    main()
