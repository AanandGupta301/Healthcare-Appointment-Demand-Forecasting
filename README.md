# Healthcare Appointment Demand Forecasting System

This project implements the data ingestion, storage, exploratory analysis, and machine learning forecasting components of a healthcare capacity management system.

## Features
1. **Synthetic Data Generator**: Spans 3 years of clinical data representing 10 departments and 50 doctors, capturing seasonal patterns, weekly rhythms, booking lead times, and clinic waiting times.
2. **Data Validator**: Evaluates formats, catches missing values, verifies referential integrity, and enforces logical constraints (e.g. appointment date must succeed patient birth date).
3. **ETL DB Loader**: Recreates the schema and loads validated CSV tables into PostgreSQL or a local fallback SQLite file via SQLAlchemy bulk operations.
4. **EDA Module**: Generates visual trend charts and generates a detailed markdown report (`reports/eda_report.md`).
5. **Machine Learning Predictor**: Extracts completed visit timeseries and trains/evaluates **Prophet** and **XGBoost Regressor** models to forecast future 30-day patient inflow.

---

## Database Schema Design
The tables are normalized to ensure storage efficiency and data integrity:

```text
  ┌─────────────────┐             ┌───────────────┐
  │   DEPARTMENTS   │             │   DISEASES    │
  ├─────────────────┤             ├───────────────┤
  │ id (PK)         │             │ id (PK)       │
  │ name (Unique)   │             │ icd_code      │
  │ description     │             │ name          │
  └────────┬────────┘             │ category      │
           │                      └───────┬───────┘
           │ 1                            │ 1
           │                              │
           │ 1..*                         │ 0..*
  ┌────────▼────────┐             ┌───────▼───────┐
  │     DOCTORS     │             │ APPOINTMENTS  │
  ├─────────────────┤             ├───────────────┤
  │ id (PK)         │             │ id (PK)       │
  │ first_name      │ 1           │ patient_id    │◄───┐
  │ last_name       │────────────►│ doctor_id     │    │
  │ department_id   │ 1..*        │ disease_id    │    │ 1..*
  │ email (Unique)  │             │ booking_date  │    │
  │ phone           │             │ appt_date     │    │
  │ specialization  │             │ appt_time     │    │ 1
  └─────────────────┘             │ visit_start   │ ┌──┴────────────┐
                                  │ status        │ │   PATIENTS    │
                                  │ notes         │ ├───────────────┤
                                  └───────────────┘ │ id (PK)       │
                                                    │ first_name    │
                                                    │ last_name     │
                                                    │ date_of_birth │
                                                    │ gender        │
                                                    │ email (Unique)│
                                                    │ phone         │
                                                    │ address       │
                                                    └───────────────┘
```

---

## Directory Structure
```text
healthcare_demand_forecast/
│
├── data/
│   ├── raw/                 # Generated raw CSV files (including dirty data)
│   └── validated/           # Cleaned CSV files ready for database load
│
├── models/                  # Saved machine learning models (.pkl, .json)
│
├── reports/                 # Analytical output
│   ├── figures/             # Charts saved as PNG images
│   ├── eda_report.md        # Summarized Exploratory Data Analysis report
│   └── forecast_report.md   # ML predictions and metric evaluations report
│
├── src/
│   ├── __init__.py
│   ├── config.py            # Loads configuration settings and environment variables
│   ├── models.py            # SQLAlchemy database tables mapping
│   ├── generator.py         # Synthetic data generation logic
│   ├── validator.py         # Data validation constraints and clean-up
│   ├── etl.py               # ETL load script (CSV -> PostgreSQL via SQLAlchemy)
│   ├── queries.py           # SQL templates and pandas DB extractors
│   ├── eda.py               # Generates EDA plots and outputs report
│   └── forecasting.py       # ML feature engineering and training models
│
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py     # Unit tests for wait times, seasons, and feature engineering
│
├── requirements.txt         # Project dependencies
├── .env.example             # Template for PostgreSQL credentials
├── README.md                # This instruction file
└── run_pipeline.py          # Master orchestrator running the entire system
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.8 to 3.11 installed.
- (Optional) A running instance of PostgreSQL.

### 2. Virtual Environment Setup
In your terminal, clone or download this workspace and navigate to the project directory:

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Database Configuration
By default, if no PostgreSQL connection is defined, **the system automatically falls back to a local SQLite database (`healthcare_db.db`) inside the root directory**. This allows you to run and inspect the entire pipeline immediately without manual DB installs.

To connect to a **PostgreSQL** instance:
1. Copy `.env.example` to a new file named `.env`:
   ```powershell
   copy .env.example .env
   ```
2. Open `.env` and update the connection details matching your PostgreSQL credentials:
   ```env
   DATABASE_URL=postgresql://<username>:<password>@<host>:<port>/<database_name>
   ```

---

## Running the Pipeline
To run the entire pipeline end-to-end (generation, validation, database loading, exploratory analysis, and forecasting model fitting), execute the orchestrator script:

```powershell
python run_pipeline.py
```

### Running Tests
To run the unit tests and ensure calculations are working properly:
```powershell
pytest tests/
```

---

## Sample SQL Queries (PostgreSQL)

You can run these directly on your PostgreSQL instance after loading the data:

### 1. Department-wise Appointment Volume
Retrieves total appointment counts booked per department:
```sql
SELECT 
    d.name AS department_name, 
    COUNT(a.id) AS appointment_count
FROM appointments a
JOIN doctors doc ON a.doctor_id = doc.id
JOIN departments d ON doc.department_id = d.id
GROUP BY d.name
ORDER BY appointment_count DESC;
```

### 2. Average Wait Times and Booking Lag
Calculates average scheduling lag (days in advance an appointment is booked) and actual in-clinic waiting room times (minutes between scheduled appointment time and doctor visit start time):
```sql
SELECT 
    dept.name AS department_name,
    ROUND(AVG(a.appointment_date - a.booking_date), 1) AS avg_booking_lag_days,
    ROUND(AVG(EXTRACT(EPOCH FROM (a.visit_start_time - a.appointment_time))/60)::numeric, 1) AS avg_clinic_wait_minutes
FROM appointments a
JOIN doctors doc ON a.doctor_id = doc.id
JOIN departments dept ON doc.department_id = dept.id
WHERE a.status = 'Completed'
GROUP BY dept.name
ORDER BY avg_clinic_wait_minutes DESC;
```

### 3. Weekly Volume Trends
Identifies peak days of the week for completed appointments:
```sql
SELECT 
    EXTRACT(ISODOW FROM appointment_date) AS day_of_week, 
    TO_CHAR(appointment_date, 'Day') AS day_name, 
    COUNT(*) AS appointment_count
FROM appointments
WHERE status = 'Completed'
GROUP BY day_of_week, day_name
ORDER BY day_of_week;
```

---

## Streamlit Dashboard

The project includes a professional multi-page web dashboard built with Streamlit.

### Pages:
| Page | Description |
| :--- | :--- |
| **🏠 Overview Dashboard** | KPI metrics, monthly trends, department distribution, status breakdown |
| **📊 Historical Analytics** | Department-filtered peak days, wait times, monthly volume charts |
| **🔮 Patient Forecasting** | Select department & horizon (7/14/30 days), generate XGBoost predictions |
| **👥 Staffing Recommendations** | Interactive staffing sliders, required vs available staff charts, CSV export |
| **🦠 Seasonal Disease Insights** | Seasonal disease distributions, demographic breakdowns |

### Running Locally
```powershell
# Ensure the pipeline has been run at least once to populate the database
python run_pipeline.py

# Launch the Streamlit dashboard
.\venv\Scripts\streamlit run app.py
```
The dashboard will open at `http://localhost:8501`.

---

## Docker Deployment

### Build & Run
```bash
# Build the Docker image
docker build -t healthcare-forecast .

# Run the container (with environment variables from .env)
docker run -p 8501:8501 --env-file .env healthcare-forecast
```
Access the dashboard at `http://localhost:8501`.

### With Docker Compose (optional)
```yaml
version: "3.8"
services:
  app:
    build: .
    ports:
      - "8501:8501"
    env_file:
      - .env
    volumes:
      - ./data:/app/data
      - ./models:/app/models
      - ./reports:/app/reports
```

---

## Streamlit Community Cloud Deployment

To deploy this application on [Streamlit Community Cloud](https://share.streamlit.io/):

### Step 1: Push to GitHub
Push this project to a public or private GitHub repository.

### Step 2: Create Account & Connect
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **"New app"**.
3. Select your repository, branch (`main`), and set the main file path to `app.py`.

### Step 3: Configure Secrets
In the Streamlit Cloud app settings, navigate to **Secrets** and add your environment variables:
```toml
DATABASE_URL = "postgresql://username:password@host:port/database_name"
STAFFING_PATIENTS_PER_DOCTOR = "15"
STAFFING_PATIENTS_PER_NURSE = "5"
STAFFING_NURSE_TO_DOCTOR_RATIO = "2.0"
```

### Step 4: Deploy
Click **"Deploy"**. Streamlit Cloud will automatically install dependencies from `requirements.txt` and launch your app.

> **Note**: For Streamlit Cloud, ensure your PostgreSQL database is publicly accessible (e.g., hosted on Supabase, Neon, or AWS RDS with proper security groups). The SQLite fallback will not persist data across Cloud redeploys.

