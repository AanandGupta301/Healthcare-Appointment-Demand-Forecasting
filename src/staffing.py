import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from src.config import (
    REPORTS_PATH, 
    FIGURES_PATH, 
    STAFFING_PATIENTS_PER_DOCTOR, 
    STAFFING_PATIENTS_PER_NURSE, 
    STAFFING_NURSE_TO_DOCTOR_RATIO
)
from src.queries import fetch_department_staff_baselines, fetch_historical_department_ratios

# Styling Matplotlib plots
plt.style.use("ggplot")
plt.rcParams.update({"font.size": 11, "figure.figsize": (10, 6)})

def calculate_staffing_recommendations(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes daily staffing recommendations for each department based on forecasted patient demand.
    """
    print("[Staffing] Loading baseline doctor staffing from database...")
    baselines_df = fetch_department_staff_baselines()
    # Convert to dict for fast lookup: {dept_name: current_doctors}
    doctors_baseline = dict(zip(baselines_df["department_name"], baselines_df["current_doctors"]))
    
    print("[Staffing] Calculating historical department volume ratios...")
    ratios_df = fetch_historical_department_ratios()
    
    recommendations = []
    
    for _, f_row in forecast_df.iterrows():
        f_date = f_row["date"]
        total_volume = f_row["volume_predicted"]
        
        for _, r_row in ratios_df.iterrows():
            dept_name = r_row["department_name"]
            ratio = r_row["ratio"]
            
            # Forecasted volume for this specific department
            dept_forecast_volume = total_volume * ratio
            
            # Staffing rules (using math.ceil as you cannot have fractional staff)
            req_doctors = int(math.ceil(dept_forecast_volume / STAFFING_PATIENTS_PER_DOCTOR))
            req_nurses = int(math.ceil(dept_forecast_volume / STAFFING_PATIENTS_PER_NURSE))
            
            # Current staffing thresholds
            curr_doctors = doctors_baseline.get(dept_name, 0)
            curr_nurses = int(math.ceil(curr_doctors * STAFFING_NURSE_TO_DOCTOR_RATIO))
            
            # Shortage/Surplus (positive means surplus, negative means shortage)
            doc_balance = curr_doctors - req_doctors
            nurse_balance = curr_nurses - req_nurses
            
            # Risk categorization
            doc_risk = "Understaffed" if doc_balance < 0 else ("Overstaffed" if doc_balance > 0 else "Optimal")
            nurse_risk = "Understaffed" if nurse_balance < 0 else ("Overstaffed" if nurse_balance > 0 else "Optimal")
            
            recommendations.append({
                "date": f_date.strftime("%Y-%m-%d"),
                "department": dept_name,
                "predicted_patients": round(dept_forecast_volume, 2),
                "required_doctors": req_doctors,
                "current_doctors": curr_doctors,
                "doctor_shortage_surplus": doc_balance,
                "doctor_status": doc_risk,
                "required_nurses": req_nurses,
                "current_nurses": curr_nurses,
                "nurse_shortage_surplus": nurse_balance,
                "nurse_status": nurse_risk
            })
            
    recs_df = pd.DataFrame(recommendations)
    
    # Save report to CSV
    csv_file = os.path.join(REPORTS_PATH, "staffing_recommendations.csv")
    recs_df.to_csv(csv_file, index=False)
    print(f"[Staffing] Detailed staffing recommendations saved to CSV: {csv_file}")
    
    return recs_df

def generate_staffing_plots(recs_df: pd.DataFrame):
    """
    Generates visualizations comparing required vs available staff and department risk levels.
    """
    print("[Staffing] Generating staffing visualizations...")
    os.makedirs(FIGURES_PATH, exist_ok=True)
    
    # 1. Staffing Requirements (Hospital-wide Daily Aggregates)
    # Parse date column back to datetime for chronological plotting
    df = recs_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    daily_agg = df.groupby("date").agg({
        "required_doctors": "sum",
        "current_doctors": "sum",
        "required_nurses": "sum",
        "current_nurses": "sum"
    })
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # Doctor subplot
    ax1.plot(daily_agg.index, daily_agg["required_doctors"], label="Required Doctors", color="#d62728", marker='o', linewidth=2)
    ax1.plot(daily_agg.index, daily_agg["current_doctors"], label="Baseline Available Doctors", color="#2c3e50", linestyle="--", linewidth=2)
    ax1.set_title("Daily Doctor Requirements vs Available Base (Hospital-Wide)")
    ax1.set_ylabel("Doctor Count")
    ax1.legend()
    
    # Nurse subplot
    ax2.plot(daily_agg.index, daily_agg["required_nurses"], label="Required Nurses", color="#ff7f0e", marker='x', linewidth=2)
    ax2.plot(daily_agg.index, daily_agg["current_nurses"], label="Baseline Available Nurses", color="#2c3e50", linestyle="--", linewidth=2)
    ax2.set_title("Daily Nurse Requirements vs Available Base (Hospital-Wide)")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Nurse Count")
    ax2.legend()
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    reqs_img = os.path.join(FIGURES_PATH, "staffing_requirements.png")
    plt.savefig(reqs_img, dpi=150)
    plt.close()
    
    # 2. Staffing Risks (% of Understaffed Days by Department)
    # Calculate percentage of days where balance < 0
    df["doc_shortage"] = (df["doctor_shortage_surplus"] < 0).astype(int)
    df["nurse_shortage"] = (df["nurse_shortage_surplus"] < 0).astype(int)
    
    risk_stats = df.groupby("department").agg({
        "doc_shortage": "mean",
        "nurse_shortage": "mean"
    }) * 100 # convert to percentage
    risk_stats = risk_stats.sort_values("doc_shortage", ascending=True)
    
    plt.figure(figsize=(12, 7))
    risk_stats.plot(kind="barh", color=["#e377c2", "#9467bd"], edgecolor="black", width=0.75, ax=plt.gca())
    plt.title("Forecasted Understaffing Risk Frequency by Department (Next 30 Days)")
    plt.xlabel("Percentage of Days Understaffed (%)")
    plt.ylabel("Department")
    plt.legend(["Doctor Shortage Risk", "Nurse Shortage Risk"])
    plt.tight_layout()
    risks_img = os.path.join(FIGURES_PATH, "staffing_risks.png")
    plt.savefig(risks_img, dpi=150)
    plt.close()
    
    print(f"[Staffing] Saved staffing plots under: {FIGURES_PATH}")

def run_staffing_engine(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """
    Main execution wrapper for the Staffing Recommendation Engine.
    """
    print("[Staffing] Running Staffing Recommendation Engine...")
    recs_df = calculate_staffing_recommendations(forecast_df)
    generate_staffing_plots(recs_df)
    
    # Print brief summary to console
    total_days = forecast_df["date"].nunique()
    total_recs = len(recs_df)
    print(f"[Staffing] Engine complete! Compiled {total_recs} daily recommendation records across {total_days} days.")
    return recs_df

if __name__ == "__main__":
    # Test stub
    dates = pd.date_range(datetime.now(), periods=5)
    test_forecast = pd.DataFrame({"date": dates, "volume_predicted": [30, 45, 60, 25, 40]})
    run_staffing_engine(test_forecast)
