from sqlalchemy import create_engine
import pandas as pd
from src.config import DATABASE_URL

# Raw PostgreSQL query constants (for SQL review/direct DB execution)
SQL_DEPT_COUNTS = """
SELECT 
    d.name AS department_name, 
    COUNT(a.id) AS appointment_count
FROM appointments a
JOIN doctors doc ON a.doctor_id = doc.id
JOIN departments d ON doc.department_id = d.id
GROUP BY d.name
ORDER BY appointment_count DESC;
"""

SQL_MONTHLY_TRENDS = """
SELECT 
    DATE_TRUNC('month', appointment_date) AS month, 
    COUNT(*) AS appointment_count
FROM appointments
WHERE status = 'Completed'
GROUP BY month
ORDER BY month;
"""

SQL_WEEKDAY_PEAKS = """
SELECT 
    EXTRACT(ISODOW FROM appointment_date) AS day_of_week, 
    TO_CHAR(appointment_date, 'Day') AS day_name, 
    COUNT(*) AS appointment_count
FROM appointments
WHERE status = 'Completed'
GROUP BY day_of_week, day_name
ORDER BY day_of_week;
"""

SQL_SEASONAL_DISEASES = """
SELECT 
    d.category AS disease_category,
    d.name AS disease_name,
    CASE 
        WHEN EXTRACT(MONTH FROM a.appointment_date) IN (12, 1, 2) THEN 'Winter'
        WHEN EXTRACT(MONTH FROM a.appointment_date) IN (3, 4, 5) THEN 'Spring'
        WHEN EXTRACT(MONTH FROM a.appointment_date) IN (6, 7, 8) THEN 'Summer'
        ELSE 'Fall'
    END AS season,
    COUNT(a.id) AS appointment_count
FROM appointments a
JOIN diseases d ON a.disease_id = d.id
WHERE a.status = 'Completed'
GROUP BY disease_category, disease_name, season
ORDER BY disease_category, appointment_count DESC;
"""

SQL_WAIT_TIMES = """
SELECT 
    dept.name AS department_name,
    ROUND(AVG(a.appointment_date - a.booking_date), 1) AS avg_booking_lag_days,
    ROUND(AVG(EXTRACT(EPOCH FROM (a.visit_start_time - a.appointment_time))/60)::numeric, 1) AS avg_clinic_wait_minutes
FROM appointments a
JOIN doctors doc ON a.doctor_id = doc.id
JOIN departments dept ON doc.department_id = dept.id
WHERE a.status = 'Completed'
GROUP BY dept.name;
"""


def get_connection():
    return create_engine(DATABASE_URL).connect()


def fetch_appointments_flat() -> pd.DataFrame:
    """
    Fetches flat appointments joined with doctors, departments, diseases, and patients.
    Using pandas to read from SQLAlchemy connection ensures dialect-independent operations.
    """
    engine = create_engine(DATABASE_URL)
    
    # We fetch only the columns we need to save memory
    query = """
    SELECT 
        a.id AS appointment_id,
        a.booking_date,
        a.appointment_date,
        a.appointment_time,
        a.visit_start_time,
        a.status,
        d.id AS doctor_id,
        d.first_name || ' ' || d.last_name AS doctor_name,
        dept.id AS department_id,
        dept.name AS department_name,
        dis.id AS disease_id,
        dis.name AS disease_name,
        dis.category AS disease_category,
        p.id AS patient_id,
        p.date_of_birth,
        p.gender
    FROM appointments a
    JOIN doctors d ON a.doctor_id = d.id
    JOIN departments dept ON d.department_id = dept.id
    LEFT JOIN diseases dis ON a.disease_id = dis.id
    JOIN patients p ON a.patient_id = p.id
    """
    
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
        
    # Standardize types and parsing dates/times in Pandas
    df["booking_date"] = pd.to_datetime(df["booking_date"])
    df["appointment_date"] = pd.to_datetime(df["appointment_date"])
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"])
    
    return df


def fetch_daily_timeseries(department_name: str = None) -> pd.DataFrame:
    """
    Fetches daily appointment counts of Completed visits for forecasting.
    If department_name is provided, filters to that department.
    """
    engine = create_engine(DATABASE_URL)
    
    if department_name:
        query = """
        SELECT 
            a.appointment_date,
            COUNT(a.id) AS appointment_count
        FROM appointments a
        JOIN doctors doc ON a.doctor_id = doc.id
        JOIN departments d ON doc.department_id = d.id
        WHERE a.status = 'Completed' AND d.name = :dept
        GROUP BY a.appointment_date
        ORDER BY a.appointment_date
        """
        with engine.connect() as conn:
            from sqlalchemy import text
            df = pd.read_sql(text(query), conn, params={"dept": department_name})
    else:
        query = """
        SELECT 
            appointment_date,
            COUNT(id) AS appointment_count
        FROM appointments
        WHERE status = 'Completed'
        GROUP BY appointment_date
        ORDER BY appointment_date
        """
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
            
    df["appointment_date"] = pd.to_datetime(df["appointment_date"])
    df = df.rename(columns={"appointment_date": "date", "appointment_count": "volume"})
    
    return df

def fetch_department_staff_baselines() -> pd.DataFrame:
    """
    Fetches the number of doctors assigned to each department.
    """
    engine = create_engine(DATABASE_URL)
    query = """
    SELECT 
        d.name AS department_name, 
        COUNT(doc.id) AS current_doctors
    FROM departments d
    LEFT JOIN doctors doc ON d.id = doc.department_id
    GROUP BY d.name
    """
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    return df


def fetch_historical_department_ratios() -> pd.DataFrame:
    """
    Fetches the historical count of completed appointments per department,
    from which we compute volume distribution ratios.
    """
    engine = create_engine(DATABASE_URL)
    query = """
    SELECT 
        d.name AS department_name,
        COUNT(a.id) AS completed_count
    FROM appointments a
    JOIN doctors doc ON a.doctor_id = doc.id
    JOIN departments d ON doc.department_id = d.id
    WHERE a.status = 'Completed'
    GROUP BY d.name
    """
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
        
    total_completed = df["completed_count"].sum()
    if total_completed > 0:
        df["ratio"] = df["completed_count"] / total_completed
    else:
        df["ratio"] = 0.0
        
    return df

if __name__ == "__main__":
    # Test connection and print sample SQL strings
    print("Sample SQL for department counts:")
    print(SQL_DEPT_COUNTS)
