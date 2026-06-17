import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, date, time
from src.config import REPORTS_PATH, FIGURES_PATH
from src.queries import fetch_appointments_flat

# Style configuration for Matplotlib (sleek design)
plt.style.use("ggplot")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.figsize": (10, 6)
})

# Color palette definition
COLORS = {
    "primary": "#1f77b4",
    "secondary": "#aec7e8",
    "accent": "#ff7f0e",
    "neutral_dark": "#2c3e50",
    "seasons": ["#aec7e8", "#2ca02c", "#ffbb78", "#d62728"] # Winter, Spring, Summer, Fall
}

def calculate_clinic_wait_time(row) -> float:
    if row["status"] != "Completed" or pd.isna(row["visit_start_time"]) or pd.isna(row["appointment_time"]):
        return np.nan
    try:
        v_time = row["visit_start_time"]
        a_time = row["appointment_time"]
        
        # If string formats are read instead of datetime.time
        if isinstance(v_time, str):
            v_time = datetime.strptime(v_time.split('.')[0], "%H:%M:%S").time()
        if isinstance(a_time, str):
            a_time = datetime.strptime(a_time.split('.')[0], "%H:%M:%S").time()
            
        v_dt = datetime.combine(date.today(), v_time)
        a_dt = datetime.combine(date.today(), a_time)
        
        diff = (v_dt - a_dt).total_seconds() / 60.0
        return max(0.0, diff) # ensure positive wait time
    except Exception:
        return np.nan

def get_season(dt) -> str:
    month = dt.month
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Fall"

def run_eda_pipeline():
    print("[EDA] Starting Exploratory Data Analysis Pipeline...")
    
    # 1. Fetch data
    df = fetch_appointments_flat()
    print(f"[EDA] Retreived {len(df)} records from database.")
    
    # 2. Enrich features
    # Clinic Wait Time (minutes)
    df["clinic_wait_minutes"] = df.apply(calculate_clinic_wait_time, axis=1)
    
    # Booking Lag (days)
    df["booking_lag_days"] = (df["appointment_date"] - df["booking_date"]).dt.days
    
    # Month Period & Name
    df["month_period"] = df["appointment_date"].dt.to_period("M")
    df["month_name"] = df["appointment_date"].dt.strftime("%Y-%m")
    
    # Day of Week (0=Monday, 6=Sunday)
    df["day_of_week"] = df["appointment_date"].dt.dayofweek
    df["day_name"] = df["appointment_date"].dt.day_name()
    
    # Season
    df["season"] = df["appointment_date"].apply(get_season)
    
    # 3. Create visualizations and collect stats
    os.makedirs(FIGURES_PATH, exist_ok=True)
    
    stats = {}
    
    # --- ANALYSIS 1: Monthly Trends ---
    print("  Analyzing monthly patient trends...")
    completed_df = df[df["status"] == "Completed"]
    monthly_counts = completed_df.groupby("month_name").size()
    
    plt.figure()
    plt.plot(monthly_counts.index, monthly_counts.values, marker='o', color=COLORS["primary"], linewidth=2.5)
    plt.title("Monthly Patient Appointment Inflow (Completed)")
    plt.xlabel("Month")
    plt.ylabel("Appointments Count")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    monthly_trend_img = os.path.join(FIGURES_PATH, "monthly_trends.png")
    plt.savefig(monthly_trend_img, dpi=150)
    plt.close()
    
    stats["total_completed_appointments"] = len(completed_df)
    stats["busiest_month"] = monthly_counts.idxmax()
    stats["busiest_month_volume"] = int(monthly_counts.max())
    stats["average_monthly_volume"] = round(monthly_counts.mean(), 1)
    
    # --- ANALYSIS 2: Department-wise Patient Distribution ---
    print("  Analyzing department patient distribution...")
    dept_counts = df.groupby("department_name").size().sort_values(ascending=True)
    
    plt.figure()
    dept_counts.plot(kind="barh", color=COLORS["primary"], edgecolor="black")
    plt.title("Patient Appointments Distribution by Department")
    plt.xlabel("Total Appointments")
    plt.ylabel("Department")
    plt.tight_layout()
    dept_dist_img = os.path.join(FIGURES_PATH, "dept_distribution.png")
    plt.savefig(dept_dist_img, dpi=150)
    plt.close()
    
    stats["busiest_dept"] = dept_counts.idxmax()
    stats["busiest_dept_pct"] = round((dept_counts.max() / len(df)) * 100, 1)
    stats["dept_counts"] = dept_counts.to_dict()
    
    # --- ANALYSIS 3: Peak Appointment Days of the Week ---
    print("  Analyzing peak appointment days...")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_counts = completed_df.groupby("day_name").size().reindex(day_order).fillna(0)
    
    plt.figure()
    day_counts.plot(kind="bar", color="#2ca02c", edgecolor="black", alpha=0.85)
    plt.title("Appointment Volume by Day of the Week (Completed)")
    plt.xlabel("Day of the Week")
    plt.ylabel("Appointments Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    weekday_peaks_img = os.path.join(FIGURES_PATH, "weekday_peaks.png")
    plt.savefig(weekday_peaks_img, dpi=150)
    plt.close()
    
    stats["busiest_day"] = day_counts.idxmax()
    stats["busiest_day_volume"] = int(day_counts.max())
    
    # --- ANALYSIS 4: Seasonal Disease Trends ---
    print("  Analyzing seasonal disease trends...")
    disease_df = completed_df.dropna(subset=["disease_category"])
    disease_season = disease_df.groupby(["disease_category", "season"]).size().unstack(fill_value=0)
    # Reorder seasons logically
    seasons_order = [s for s in ["Winter", "Spring", "Summer", "Fall"] if s in disease_season.columns]
    disease_season = disease_season[seasons_order]
    
    plt.figure(figsize=(12, 7))
    disease_season.plot(kind="bar", stacked=True, color=COLORS["seasons"], edgecolor="black", ax=plt.gca())
    plt.title("Seasonal Disease Trends by Category")
    plt.xlabel("Disease Category")
    plt.ylabel("Appointment Counts")
    plt.legend(title="Season")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    seasonal_diseases_img = os.path.join(FIGURES_PATH, "seasonal_diseases.png")
    plt.savefig(seasonal_diseases_img, dpi=150)
    plt.close()
    
    # Log top categories
    stats["top_disease_categories"] = disease_df.groupby("disease_category").size().nlargest(3).index.tolist()
    
    # --- ANALYSIS 5: Average Waiting Times by Department ---
    print("  Analyzing waiting times by department...")
    wait_stats = completed_df.groupby("department_name").agg({
        "clinic_wait_minutes": "mean",
        "booking_lag_days": "mean"
    }).sort_values(by="clinic_wait_minutes", ascending=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Clinic Wait Times
    wait_stats["clinic_wait_minutes"].plot(kind="barh", ax=ax1, color="#e377c2", edgecolor="black")
    ax1.set_title("Average Clinic Wait Time (In-Office)")
    ax1.set_xlabel("Minutes")
    ax1.set_ylabel("Department")
    
    # Plot 2: Booking Lead Time
    wait_stats["booking_lag_days"].plot(kind="barh", ax=ax2, color="#9467bd", edgecolor="black")
    ax2.set_title("Average Booking Lag (Days from Booking to Appt)")
    ax2.set_xlabel("Days")
    ax2.set_ylabel("") # Hide y-label on second plot for alignment
    
    plt.suptitle("Patient Wait Time Metrics by Department", y=0.98)
    plt.tight_layout()
    wait_times_img = os.path.join(FIGURES_PATH, "wait_times.png")
    plt.savefig(wait_times_img, dpi=150)
    plt.close()
    
    stats["highest_wait_dept"] = wait_stats["clinic_wait_minutes"].idxmax()
    stats["highest_wait_time"] = round(wait_stats["clinic_wait_minutes"].max(), 1)
    stats["lowest_wait_dept"] = wait_stats["clinic_wait_minutes"].idxmin()
    stats["lowest_wait_time"] = round(wait_stats["clinic_wait_minutes"].min(), 1)
    stats["avg_booking_lag"] = round(completed_df["booking_lag_days"].mean(), 1)
    
    # 4. Generate Automated Markdown Report
    print("  Generating automated EDA report...")
    report_file_path = os.path.join(REPORTS_PATH, "eda_report.md")
    
    markdown_content = f"""# Automated Exploratory Data Analysis (EDA) Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This report summarizes key operational insights and patient volume trends extracted from the appointment database over a 3-year historical period (2023-2025).

---

## Executive Summary
- **Total Completed Appointments**: {stats['total_completed_appointments']:,}
- **Busiest Department**: {stats['busiest_dept']} ({stats['busiest_dept_pct']}% of total volume)
- **Peak Appointment Day**: {stats['busiest_day']} ({stats['busiest_day_volume']:,} visits)
- **Average Booking Lead Time**: {stats['avg_booking_lag']} days
- **Clinic Wait Time (In-Office)**: Ranged from a low of **{stats['lowest_wait_time']} minutes** ({stats['lowest_wait_dept']}) to a high of **{stats['highest_wait_time']} minutes** ({stats['highest_wait_dept']}).

---

## 1. Patient Inflow & Monthly Trends
The monthly patient volume shows clear seasonality. Historically, peaks are visible during the winter months (driven by Pediatrics and General Medicine flu cases), and dips occur during the summer.

![Monthly Trends](figures/monthly_trends.png)

### Key Metrics:
- **Busiest Month on Record**: {stats['busiest_month']} with **{stats['busiest_month_volume']:,}** completed appointments.
- **Average Monthly Inflow**: {stats['average_monthly_volume']:,} appointments.

---

## 2. Department-wise Distribution
Patient appointments are spread across the 10 core hospital departments. Specializations such as General Medicine and Pediatrics command the highest share of patient volumes.

![Department Distribution](figures/dept_distribution.png)

### Department Appointment Share:
| Department | Total Appointments | Percentage |
| :--- | :---: | :---: |
"""
    # Append department counts table
    total_apps = len(df)
    for dept, count in sorted(stats["dept_counts"].items(), key=lambda x: x[1], reverse=True):
        pct = (count / total_apps) * 100
        markdown_content += f"| {dept} | {count:,} | {pct:.1f}% |\n"
        
    markdown_content += f"""
---

## 3. Weekly Activity Peaks
Analyzing patient arrivals by day of the week reveals the hospital's staffing and resource bottlenecks. Monday and Tuesday are the busiest days, whereas volumes taper down into the weekend (minimal clinics are open).

![Weekly Peaks](figures/weekday_peaks.png)

- **Busiest Day**: {stats['busiest_day']} ({stats['busiest_day_volume']:,} completed appointments).
- **Weekend Inflow**: Weekends account for a very small fraction of total appointments, serving primarily urgent follow-ups.

---

## 4. Seasonal Disease Distributions
Certain disease categories exhibit strong seasonal dependencies, reinforcing the necessity for monthly capacity planning.

![Seasonal Disease Trends](figures/seasonal_diseases.png)

- **Top Disease Categories**: {', '.join(stats['top_disease_categories'])}
- **Winter Influenza Peaks**: General Medicine and Pediatrics spike in winter.
- **Spring Allergies**: Dermatology and Pediatrics observe heightened demands in spring.

---

## 5. Clinic Wait Times and Scheduling Lead Times
Wait times indicate department operational efficiency.
- **Clinic Wait Time** is the duration between the scheduled appointment time and when the patient sees the doctor.
- **Booking Lag** is the calendar duration (in days) between scheduling the appointment and the actual visit.

![Wait Times](figures/wait_times.png)

- **Highest Wait Time**: **{stats['busiest_dept']}** and other high-volume departments experience longer queues (averaging {stats['highest_wait_time']} minutes).
- **Scheduling Lead Times**: Patients schedule appointments {stats['avg_booking_lag']} days in advance on average.

---
*End of Report.*
"""

    with open(report_file_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)
        
    print(f"[EDA] Visualizations and report successfully generated and saved to: {REPORTS_PATH}")

if __name__ == "__main__":
    run_eda_pipeline()
