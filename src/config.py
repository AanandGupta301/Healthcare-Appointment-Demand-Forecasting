import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
VALIDATED_DATA_DIR = DATA_DIR / "validated"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

# Ensure directories exist
for directory in [RAW_DATA_DIR, VALIDATED_DATA_DIR, REPORTS_DIR, FIGURES_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Database configuration
# If DATABASE_URL is not set, we default to a local SQLite database for easy setup/testing.
# To use PostgreSQL, set DATABASE_URL in a .env file or environment variables.
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    f"sqlite:///{BASE_DIR / 'healthcare_db.db'}"
)

# Export paths as strings for simple imports
RAW_DATA_PATH = str(RAW_DATA_DIR)
VALIDATED_DATA_PATH = str(VALIDATED_DATA_DIR)
REPORTS_PATH = str(REPORTS_DIR)
FIGURES_PATH = str(FIGURES_DIR)
MODELS_PATH = str(MODELS_DIR)

# Staffing recommendation parameters
STAFFING_PATIENTS_PER_DOCTOR = int(os.getenv("STAFFING_PATIENTS_PER_DOCTOR", 15))
STAFFING_PATIENTS_PER_NURSE = int(os.getenv("STAFFING_PATIENTS_PER_NURSE", 5))
# Baseline nurse count per department relative to doctor count
STAFFING_NURSE_TO_DOCTOR_RATIO = float(os.getenv("STAFFING_NURSE_TO_DOCTOR_RATIO", 2.0))

print(f"[Config] Base Directory: {BASE_DIR}")
if "sqlite" in DATABASE_URL:
    print(f"[Config] DATABASE_URL not specified or pointing to SQLite. Using local fallback: {DATABASE_URL}")
else:
    print(f"[Config] Using configured database engine: {DATABASE_URL.split('@')[-1]}")  # hide password
