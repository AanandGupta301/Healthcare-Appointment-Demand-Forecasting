import sys
import time
from src.generator import main as run_generator
from src.validator import main as run_validator
from src.etl import main as run_etl
from src.eda import run_eda_pipeline
from src.forecasting import run_forecasting_pipeline
from src.staffing import run_staffing_engine


def main():
    print("=" * 60)
    print("HEALTHCARE APPOINTMENT FORECASTING - PIPELINE RUNNER")
    print("=" * 60)
    
    start_time = time.time()
    
    # Step 1: Generate Data
    print("\n--- STEP 1/5: Synthetic Data Generation ---")
    try:
        run_generator()
    except Exception as e:
        print(f"[ERROR] Data generation failed: {e}")
        sys.exit(1)
        
    # Step 2: Validate Data
    print("\n--- STEP 2/5: Data Validation ---")
    try:
        run_validator()
    except Exception as e:
        print(f"[ERROR] Data validation failed: {e}")
        sys.exit(1)
        
    # Step 3: ETL Database Ingestion
    print("\n--- STEP 3/5: ETL Ingestion into Database ---")
    try:
        run_etl()
    except Exception as e:
        print(f"[ERROR] ETL Ingestion failed: {e}")
        sys.exit(1)
        
    # Step 4: Exploratory Data Analysis (EDA)
    print("\n--- STEP 4/5: Exploratory Data Analysis & Visualizations ---")
    try:
        run_eda_pipeline()
    except Exception as e:
        print(f"[ERROR] EDA pipeline failed: {e}")
        sys.exit(1)
        
    # Step 5: Machine Learning Forecasting
    print("\n--- STEP 5/6: ML Inflow Forecasting & Model Training ---")
    try:
        xgb_forecast_df = run_forecasting_pipeline()
    except Exception as e:
        print(f"[ERROR] Forecasting pipeline failed: {e}")
        sys.exit(1)
        
    # Step 6: Staffing Recommendations
    print("\n--- STEP 6/6: Staffing Recommendation Engine ---")
    try:
        run_staffing_engine(xgb_forecast_df)
    except Exception as e:
        print(f"[ERROR] Staffing engine failed: {e}")
        sys.exit(1)
        
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "=" * 60)
    print(f"PIPELINE EXECUTED SUCCESSFULLY IN {duration:.1f} SECONDS!")
    print("=" * 60)
    print("Key Artifacts Generated:")
    print("  - Raw CSVs: data/raw/")
    print("  - Clean Validated CSVs: data/validated/")
    print("  - EDA Report & Charts: reports/eda_report.md & reports/figures/")
    print("  - Forecasting Report & Charts: reports/forecast_report.md & reports/figures/")
    print("  - Staffing Recommendations CSV: reports/staffing_recommendations.csv")
    print("  - Staffing Charts: reports/figures/staffing_requirements.png & staffing_risks.png")
    print("  - Serialized Models: models/")
    print("=" * 60)

if __name__ == "__main__":
    main()
