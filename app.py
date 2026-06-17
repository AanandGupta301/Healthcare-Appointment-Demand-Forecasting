"""
Healthcare Appointment Demand Forecasting - Streamlit Dashboard
================================================================
A professional multi-page web application for hospital capacity planning,
patient demand forecasting, and staffing recommendations.
Project: Healthcare Appointment Demand Forecasting
"""

import os
import sys
import math
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Streamlit
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, date, time
import streamlit as st
from sqlalchemy import create_engine, text
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{os.path.join(os.path.dirname(os.path.abspath(__file__)), 'healthcare_db.db')}"
)
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# ---------------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Healthcare Appointment Demand Forecasting",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main background and text */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    }
    
    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.35), rgba(59, 130, 246, 0.15));
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 16px 20px;
        backdrop-filter: blur(10px);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.85rem;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-weight: 700;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%) !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #e2e8f0 !important;
    }
    
    /* Headers */
    .main h1 { color: #f1f5f9; }
    .main h2 { color: #cbd5e1; }
    .main h3 { color: #94a3b8; }
    
    /* Dividers */
    hr { border-color: rgba(99, 102, 241, 0.3); }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Database Helpers (cached)
# ---------------------------------------------------------------------------

@st.cache_resource
def get_engine():
    """Create and cache a SQLAlchemy engine."""
    return create_engine(DATABASE_URL, echo=False)


@st.cache_data(ttl=300)
def fetch_appointments_flat() -> pd.DataFrame:
    """Fetch flat appointments joined with departments, doctors, diseases, patients."""
    engine = get_engine()
    query = """
    SELECT 
        a.id AS appointment_id,
        a.booking_date,
        a.appointment_date,
        a.appointment_time,
        a.visit_start_time,
        a.status,
        d.first_name || ' ' || d.last_name AS doctor_name,
        dept.name AS department_name,
        dis.name AS disease_name,
        dis.category AS disease_category,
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
    df["booking_date"] = pd.to_datetime(df["booking_date"])
    df["appointment_date"] = pd.to_datetime(df["appointment_date"])
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"])
    return df


@st.cache_data(ttl=300)
def fetch_daily_timeseries(department_name: str = None) -> pd.DataFrame:
    """Fetch daily completed appointment volumes."""
    engine = get_engine()
    if department_name and department_name != "All Departments":
        query = text("""
        SELECT a.appointment_date, COUNT(a.id) AS appointment_count
        FROM appointments a
        JOIN doctors doc ON a.doctor_id = doc.id
        JOIN departments d ON doc.department_id = d.id
        WHERE a.status = 'Completed' AND d.name = :dept
        GROUP BY a.appointment_date
        ORDER BY a.appointment_date
        """)
        with engine.connect() as conn:
            df = pd.read_sql(query, conn, params={"dept": department_name})
    else:
        query = """
        SELECT appointment_date, COUNT(id) AS appointment_count
        FROM appointments WHERE status = 'Completed'
        GROUP BY appointment_date ORDER BY appointment_date
        """
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
    df["appointment_date"] = pd.to_datetime(df["appointment_date"])
    df = df.rename(columns={"appointment_date": "date", "appointment_count": "volume"})
    return df


@st.cache_data(ttl=300)
def fetch_department_list() -> list:
    """Fetch unique department names."""
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql("SELECT DISTINCT name FROM departments ORDER BY name", conn)
    return df["name"].tolist()


@st.cache_data(ttl=300)
def fetch_department_staff_baselines() -> pd.DataFrame:
    """Fetch doctor counts per department."""
    engine = get_engine()
    query = """
    SELECT d.name AS department_name, COUNT(doc.id) AS current_doctors
    FROM departments d
    LEFT JOIN doctors doc ON d.id = doc.department_id
    GROUP BY d.name
    """
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    return df


@st.cache_data(ttl=300)
def fetch_historical_department_ratios() -> pd.DataFrame:
    """Fetch historical volume proportions per department."""
    engine = get_engine()
    query = """
    SELECT d.name AS department_name, COUNT(a.id) AS completed_count
    FROM appointments a
    JOIN doctors doc ON a.doctor_id = doc.id
    JOIN departments d ON doc.department_id = d.id
    WHERE a.status = 'Completed'
    GROUP BY d.name
    """
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    total = df["completed_count"].sum()
    df["ratio"] = df["completed_count"] / total if total > 0 else 0.0
    return df


# ---------------------------------------------------------------------------
# Model Loading Helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def load_xgboost_model():
    """Load the pre-trained XGBoost model."""
    from xgboost import XGBRegressor
    model_path = os.path.join(MODELS_DIR, "xgboost_model.json")
    if not os.path.exists(model_path):
        return None
    model = XGBRegressor()
    model.load_model(model_path)
    return model


@st.cache_resource
def load_prophet_model():
    """Load the pre-trained Prophet model."""
    model_path = os.path.join(MODELS_DIR, "prophet_model.pkl")
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


# ---------------------------------------------------------------------------
# Feature Engineering (mirroring src/forecasting.py)
# ---------------------------------------------------------------------------

def engineer_features(df_input: pd.DataFrame) -> pd.DataFrame:
    """Create temporal, holiday, lag, and rolling features for XGBoost."""
    import holidays as hol_lib
    df = df_input.copy().sort_values("date").reset_index(drop=True)
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    us_holidays = hol_lib.US(years=df["date"].dt.year.unique().tolist())
    df["is_holiday"] = df["date"].apply(lambda x: 1 if x in us_holidays else 0)
    df["lag_1"] = df["volume"].shift(1)
    df["lag_2"] = df["volume"].shift(2)
    df["lag_7"] = df["volume"].shift(7)
    df["lag_14"] = df["volume"].shift(14)
    df["rolling_mean_7"] = df["volume"].shift(1).rolling(window=7).mean()
    df["rolling_mean_14"] = df["volume"].shift(1).rolling(window=14).mean()
    df["rolling_std_7"] = df["volume"].shift(1).rolling(window=7).std()
    return df


def recursive_xgboost_forecast(model, history_df, forecast_days, feature_cols):
    """Run recursive multi-step XGBoost forecasting."""
    working_df = history_df.copy().sort_values("date")
    last_date = working_df["date"].max()
    future_rows = []
    for i in range(1, forecast_days + 1):
        next_date = last_date + timedelta(days=i)
        next_row = pd.DataFrame({"date": [next_date], "volume": [np.nan]})
        working_df = pd.concat([working_df, next_row], ignore_index=True)
        engineered = engineer_features(working_df)
        target_row = engineered[engineered["date"] == next_date]
        X_next = target_row[feature_cols]
        pred_val = max(0.0, float(model.predict(X_next)[0]))
        working_df.loc[working_df["date"] == next_date, "volume"] = pred_val
        future_rows.append({"date": next_date, "volume_predicted": pred_val})
    return pd.DataFrame(future_rows)


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------

def get_season(dt) -> str:
    month = dt.month
    if month in [12, 1, 2]: return "Winter"
    elif month in [3, 4, 5]: return "Spring"
    elif month in [6, 7, 8]: return "Summer"
    else: return "Fall"


def calculate_clinic_wait_minutes(row) -> float:
    """Calculate clinic waiting time in minutes."""
    if row["status"] != "Completed" or pd.isna(row["visit_start_time"]) or pd.isna(row["appointment_time"]):
        return np.nan
    try:
        v, a = row["visit_start_time"], row["appointment_time"]
        if isinstance(v, str): v = datetime.strptime(v.split('.')[0], "%H:%M:%S").time()
        if isinstance(a, str): a = datetime.strptime(a.split('.')[0], "%H:%M:%S").time()
        diff = (datetime.combine(date.today(), v) - datetime.combine(date.today(), a)).total_seconds() / 60.0
        return max(0.0, diff)
    except Exception:
        return np.nan


def create_styled_figure(figsize=(10, 5)):
    """Create a Matplotlib figure with a dark, modern aesthetic."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")
    ax.tick_params(colors="#94a3b8")
    ax.xaxis.label.set_color("#94a3b8")
    ax.yaxis.label.set_color("#94a3b8")
    ax.title.set_color("#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, alpha=0.15, color="#64748b")
    return fig, ax


# ===========================================================================
# PAGE: Overview Dashboard
# ===========================================================================

def page_overview():
    st.title("🏥 Healthcare Demand Forecasting Dashboard")
    st.markdown("Real-time operational insights and capacity planning intelligence.")
    st.divider()

    try:
        with st.spinner("Loading data from database..."):
            df = fetch_appointments_flat()
    except Exception as e:
        st.error(f"Could not connect to the database. Ensure the pipeline has been run. Error: {e}")
        return

    completed = df[df["status"] == "Completed"]

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Appointments", f"{len(df):,}")
    col2.metric("Completed Visits", f"{len(completed):,}")
    col3.metric("Active Departments", f"{df['department_name'].nunique()}")

    # Compute average wait time
    completed_copy = completed.copy()
    completed_copy["wait"] = completed_copy.apply(calculate_clinic_wait_minutes, axis=1)
    avg_wait = completed_copy["wait"].mean()
    col4.metric("Avg Wait Time", f"{avg_wait:.1f} min" if not np.isnan(avg_wait) else "N/A")

    st.divider()

    # Charts Row
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("📈 Monthly Patient Volume")
        monthly = completed.copy()
        monthly["month"] = monthly["appointment_date"].dt.to_period("M").astype(str)
        monthly_counts = monthly.groupby("month").size()

        fig, ax = create_styled_figure()
        ax.plot(monthly_counts.index, monthly_counts.values, marker="o", color="#6366f1", linewidth=2)
        ax.set_xlabel("Month")
        ax.set_ylabel("Appointments")
        ax.set_title("Monthly Patient Inflow")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        st.subheader("🏢 Department Distribution")
        dept_counts = df.groupby("department_name").size().sort_values(ascending=True)

        fig, ax = create_styled_figure()
        bars = ax.barh(dept_counts.index, dept_counts.values, color="#818cf8", edgecolor="#4f46e5")
        ax.set_xlabel("Total Appointments")
        ax.set_title("Appointments by Department")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Status breakdown
    st.divider()
    st.subheader("📊 Appointment Status Breakdown")
    status_counts = df["status"].value_counts()

    fig, ax = create_styled_figure(figsize=(6, 4))
    colors = ["#22c55e", "#ef4444", "#f59e0b"]
    ax.pie(status_counts.values, labels=status_counts.index, autopct="%1.1f%%",
           colors=colors[:len(status_counts)], textprops={"color": "#e2e8f0"})
    ax.set_title("Appointment Status Distribution")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ===========================================================================
# PAGE: Historical Analytics
# ===========================================================================

def page_historical():
    st.title("📊 Historical Analytics")
    st.markdown("Explore historical appointment data by department, day, and time period.")
    st.divider()

    try:
        with st.spinner("Loading historical data..."):
            df = fetch_appointments_flat()
            departments = fetch_department_list()
    except Exception as e:
        st.error(f"Database error: {e}")
        return

    selected_dept = st.selectbox("Select Department", ["All Departments"] + departments)

    filtered = df if selected_dept == "All Departments" else df[df["department_name"] == selected_dept]
    completed = filtered[filtered["status"] == "Completed"]

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("📅 Peak Appointment Days")
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        completed_copy = completed.copy()
        completed_copy["day_name"] = completed_copy["appointment_date"].dt.day_name()
        day_counts = completed_copy.groupby("day_name").size().reindex(day_order).fillna(0)

        fig, ax = create_styled_figure()
        colors_bar = ["#6366f1" if d in ["Monday", "Tuesday"] else "#818cf8" for d in day_order]
        ax.bar(day_counts.index, day_counts.values, color=colors_bar, edgecolor="#4f46e5")
        ax.set_ylabel("Appointments")
        ax.set_title(f"Weekly Volume — {selected_dept}")
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        st.subheader("⏱️ Average Wait Times")
        completed_copy = completed.copy()
        completed_copy["wait"] = completed_copy.apply(calculate_clinic_wait_minutes, axis=1)
        completed_copy["booking_lag"] = (completed_copy["appointment_date"] - completed_copy["booking_date"]).dt.days

        if selected_dept == "All Departments":
            wait_stats = completed_copy.groupby("department_name").agg(
                avg_wait=("wait", "mean"),
                avg_lag=("booking_lag", "mean")
            ).sort_values("avg_wait", ascending=True)

            fig, ax = create_styled_figure()
            ax.barh(wait_stats.index, wait_stats["avg_wait"], color="#a78bfa", edgecolor="#7c3aed")
            ax.set_xlabel("Minutes")
            ax.set_title("Avg Clinic Wait by Department")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            avg_w = completed_copy["wait"].mean()
            avg_l = completed_copy["booking_lag"].mean()
            st.metric("Avg Clinic Wait", f"{avg_w:.1f} min" if not np.isnan(avg_w) else "N/A")
            st.metric("Avg Booking Lead", f"{avg_l:.1f} days" if not np.isnan(avg_l) else "N/A")

    # Monthly trend for selected department
    st.divider()
    st.subheader("📈 Monthly Trend")
    monthly = completed.copy()
    monthly["month"] = monthly["appointment_date"].dt.to_period("M").astype(str)
    monthly_counts = monthly.groupby("month").size()

    fig, ax = create_styled_figure(figsize=(12, 5))
    ax.plot(monthly_counts.index, monthly_counts.values, marker="o", color="#6366f1", linewidth=2.5)
    ax.fill_between(range(len(monthly_counts)), monthly_counts.values, alpha=0.15, color="#6366f1")
    ax.set_xlabel("Month")
    ax.set_ylabel("Completed Appointments")
    ax.set_title(f"Monthly Volume — {selected_dept}")
    ax.set_xticks(range(len(monthly_counts)))
    ax.set_xticklabels(monthly_counts.index, rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ===========================================================================
# PAGE: Patient Forecasting
# ===========================================================================

def page_forecasting():
    st.title("🔮 Patient Demand Forecasting")
    st.markdown("Generate future patient inflow predictions using pre-trained ML models.")
    st.divider()

    departments = fetch_department_list()
    c1, c2, c3 = st.columns(3)
    with c1:
        selected_dept = st.selectbox("Department", ["All Departments"] + departments, key="fc_dept")
    with c2:
        horizon = st.selectbox("Forecast Horizon (days)", [7, 14, 30], index=2, key="fc_horizon")
    with c3:
        model_type = st.selectbox("Forecasting Model", ["XGBoost Regressor", "Prophet", "Compare Both"], index=0, key="fc_model")

    if st.button("🚀 Generate Forecast", use_container_width=True):
        xgb_model = load_xgboost_model()
        prophet_model = load_prophet_model()
        
        if model_type in ["XGBoost Regressor", "Compare Both"] and xgb_model is None:
            st.error("XGBoost model not found. Please run the pipeline first (`python run_pipeline.py`).")
            return
        if model_type in ["Prophet", "Compare Both"] and prophet_model is None:
            st.error("Prophet model not found. Please run the pipeline first (`python run_pipeline.py`).")
            return

        with st.spinner(f"Generating {horizon}-day forecast..."):
            dept_filter = None if selected_dept == "All Departments" else selected_dept
            ts_df = fetch_daily_timeseries(dept_filter)

            if len(ts_df) < 30:
                st.warning("Insufficient historical data to generate a forecast.")
                return

            future_df_xgb = None
            future_df_prophet = None

            # --- XGBoost forecasting path ---
            if model_type in ["XGBoost Regressor", "Compare Both"]:
                feature_cols = [
                    "dayofweek", "month", "quarter", "is_weekend", "is_holiday",
                    "lag_1", "lag_2", "lag_7", "lag_14",
                    "rolling_mean_7", "rolling_mean_14", "rolling_std_7"
                ]
                
                if selected_dept == "All Departments":
                    # Use pre-trained base model
                    future_df_xgb = recursive_xgboost_forecast(xgb_model, ts_df, horizon, feature_cols)
                else:
                    # Retrain XGBoost on department-specific data
                    engineered = engineer_features(ts_df)
                    clean = engineered.dropna()
                    if len(clean) >= 30:
                        from xgboost import XGBRegressor
                        dept_model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42)
                        dept_model.fit(clean[feature_cols], clean["volume"])
                        future_df_xgb = recursive_xgboost_forecast(dept_model, ts_df, horizon, feature_cols)
                    else:
                        st.warning("Not enough department data to run XGBoost. Defaulting to All Departments.")
                        return

            # --- Prophet forecasting path ---
            if model_type in ["Prophet", "Compare Both"]:
                if selected_dept == "All Departments":
                    # Use pre-trained base model
                    future_dates = prophet_model.make_future_dataframe(periods=horizon, freq="D")
                    future_preds = prophet_model.predict(future_dates)
                    future_start = ts_df["date"].max() + timedelta(days=1)
                    future_preds = future_preds[future_preds["ds"] >= future_start]
                    future_df_prophet = future_preds[["ds", "yhat"]].rename(columns={"ds": "date", "yhat": "volume_predicted"})
                else:
                    # Retrain Prophet on department-specific data
                    from prophet import Prophet
                    dept_prophet = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
                    dept_prophet.add_country_holidays(country_name="US")
                    prophet_train = ts_df[["date", "volume"]].rename(columns={"date": "ds", "volume": "y"})
                    dept_prophet.fit(prophet_train)
                    future_dates = dept_prophet.make_future_dataframe(periods=horizon, freq="D")
                    future_preds = dept_prophet.predict(future_dates)
                    future_start = ts_df["date"].max() + timedelta(days=1)
                    future_preds = future_preds[future_preds["ds"] >= future_start]
                    future_df_prophet = future_preds[["ds", "yhat"]].rename(columns={"ds": "date", "yhat": "volume_predicted"})
                
                future_df_prophet["volume_predicted"] = future_df_prophet["volume_predicted"].clip(lower=0.0)

        st.success(f"✅ {horizon}-day forecast generated for **{selected_dept}**!")

        # Session state logic to persist predictions
        if model_type == "XGBoost Regressor":
            st.session_state["last_forecast"] = future_df_xgb
            st.session_state["last_forecast_model"] = "XGBoost Regressor"
        elif model_type == "Prophet":
            st.session_state["last_forecast"] = future_df_prophet
            st.session_state["last_forecast_model"] = "Prophet"
        else:
            # For Compare Both, default to XGBoost initially, but store both in state
            st.session_state["last_forecast_xgb"] = future_df_xgb
            st.session_state["last_forecast_prophet"] = future_df_prophet
            st.session_state["last_forecast"] = future_df_xgb
            st.session_state["last_forecast_model"] = "XGBoost (from Comparison)"

        st.session_state["last_forecast_dept"] = selected_dept

        # Visualization
        fig, ax = create_styled_figure(figsize=(12, 5))
        history_tail = ts_df.tail(30)
        ax.plot(history_tail["date"], history_tail["volume"], label="Historical", color="#6366f1", linewidth=2)
        
        if model_type in ["XGBoost Regressor", "Compare Both"]:
            ax.plot(future_df_xgb["date"], future_df_xgb["volume_predicted"], label="XGBoost Forecast",
                    color="#f59e0b", marker="o", linewidth=2, linestyle="--")
        if model_type in ["Prophet", "Compare Both"]:
            ax.plot(future_df_prophet["date"], future_df_prophet["volume_predicted"], label="Prophet Forecast",
                    color="#10b981", marker="s", linewidth=2, linestyle=":")
            
        ax.set_xlabel("Date")
        ax.set_ylabel("Patient Volume")
        ax.set_title(f"{horizon}-Day Patient Inflow Forecast — {selected_dept}")
        ax.legend(facecolor="#1a1a2e", edgecolor="#334155", labelcolor="#e2e8f0")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Data table
        st.subheader("📋 Forecast Data")
        if model_type == "Compare Both":
            display_df = pd.merge(future_df_xgb, future_df_prophet, on="date", suffixes=("_xgb", "_prophet"))
            display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
            display_df["volume_predicted_xgb"] = display_df["volume_predicted_xgb"].round(1)
            display_df["volume_predicted_prophet"] = display_df["volume_predicted_prophet"].round(1)
            display_df["variance"] = (display_df["volume_predicted_xgb"] - display_df["volume_predicted_prophet"]).round(1)
            display_df.columns = ["Date", "XGBoost Patients", "Prophet Patients", "Variance (X - P)"]
        else:
            df_target = future_df_xgb if model_type == "XGBoost Regressor" else future_df_prophet
            display_df = df_target.copy()
            display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
            display_df["volume_predicted"] = display_df["volume_predicted"].round(1)
            display_df.columns = ["Date", "Predicted Patients"]
            
        st.dataframe(display_df, use_container_width=True)

    # If both models were compared, give the user the option to change which model is sent to staffing
    if "last_forecast_xgb" in st.session_state and "last_forecast_prophet" in st.session_state and selected_dept == st.session_state.get("last_forecast_dept"):
        st.divider()
        st.subheader("⚙️ Staffing Inflow Model Selector")
        current_sel = "XGBoost Regressor" if "XGBoost" in st.session_state.get("last_forecast_model", "") else "Prophet"
        export_choice = st.radio(
            "Select which forecast model's data should be used for the Staffing Recommendations page:",
            ["XGBoost Regressor", "Prophet"],
            index=0 if current_sel == "XGBoost Regressor" else 1,
            horizontal=True,
            key="export_staffing_choice"
        )
        if export_choice == "XGBoost Regressor":
            st.session_state["last_forecast"] = st.session_state["last_forecast_xgb"]
            st.session_state["last_forecast_model"] = "XGBoost (from Comparison)"
        else:
            st.session_state["last_forecast"] = st.session_state["last_forecast_prophet"]
            st.session_state["last_forecast_model"] = "Prophet (from Comparison)"


# ===========================================================================
# PAGE: Staffing Recommendations
# ===========================================================================

def page_staffing():
    st.title("👥 Staffing Recommendations")
    st.markdown("Evaluate staffing adequacy against forecasted patient demand.")
    st.divider()

    # Configurable staffing parameters in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Staffing Rules")
    patients_per_doc = st.sidebar.slider("Patients per Doctor / Day", 5, 30, 15, key="ppd")
    patients_per_nurse = st.sidebar.slider("Patients per Nurse / Day", 2, 15, 5, key="ppn")
    nurse_ratio = st.sidebar.slider("Nurse-to-Doctor Ratio", 1.0, 4.0, 2.0, 0.5, key="ndr")

    # Get or generate forecast
    if "last_forecast" not in st.session_state:
        st.info("💡 Generate a forecast first on the **Patient Forecasting** page, or click below to auto-generate a 30-day hospital-wide forecast.")
        if st.button("⚡ Auto-Generate 30-Day Forecast"):
            with st.spinner("Training and forecasting..."):
                ts_df = fetch_daily_timeseries()
                xgb_model = load_xgboost_model()
                if xgb_model is None:
                    st.error("XGBoost model not found. Run the pipeline first.")
                    return
                feature_cols = [
                    "dayofweek", "month", "quarter", "is_weekend", "is_holiday",
                    "lag_1", "lag_2", "lag_7", "lag_14",
                    "rolling_mean_7", "rolling_mean_14", "rolling_std_7"
                ]
                future_df = recursive_xgboost_forecast(xgb_model, ts_df, 30, feature_cols)
                st.session_state["last_forecast"] = future_df
                st.session_state["last_forecast_dept"] = "All Departments"
                st.rerun()
        return

    forecast_df = st.session_state["last_forecast"]
    model_name = st.session_state.get("last_forecast_model", "XGBoost Regressor")
    st.success(f"Using forecast: {len(forecast_df)} days ({model_name}) for **{st.session_state.get('last_forecast_dept', 'All Departments')}**")

    with st.spinner("Computing staffing recommendations..."):
        baselines = fetch_department_staff_baselines()
        ratios = fetch_historical_department_ratios()
        doctors_map = dict(zip(baselines["department_name"], baselines["current_doctors"]))

        recs = []
        for _, f_row in forecast_df.iterrows():
            for _, r_row in ratios.iterrows():
                dept = r_row["department_name"]
                vol = f_row["volume_predicted"] * r_row["ratio"]
                req_doc = int(math.ceil(vol / patients_per_doc))
                req_nurse = int(math.ceil(vol / patients_per_nurse))
                curr_doc = doctors_map.get(dept, 0)
                curr_nurse = int(math.ceil(curr_doc * nurse_ratio))
                doc_bal = curr_doc - req_doc
                nurse_bal = curr_nurse - req_nurse

                recs.append({
                    "Date": f_row["date"].strftime("%Y-%m-%d"),
                    "Department": dept,
                    "Predicted Patients": round(vol, 1),
                    "Req Doctors": req_doc, "Avail Doctors": curr_doc, "Doctor ±": doc_bal,
                    "Doctor Status": "🔴 Under" if doc_bal < 0 else ("🟢 OK" if doc_bal == 0 else "🟡 Over"),
                    "Req Nurses": req_nurse, "Avail Nurses": curr_nurse, "Nurse ±": nurse_bal,
                    "Nurse Status": "🔴 Under" if nurse_bal < 0 else ("🟢 OK" if nurse_bal == 0 else "🟡 Over"),
                })

        recs_df = pd.DataFrame(recs)

    # Visualization: Hospital-wide daily aggregates
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("🩺 Doctor Requirements")
        daily = recs_df.copy()
        daily["Date"] = pd.to_datetime(daily["Date"])
        daily_agg = daily.groupby("Date").agg({"Req Doctors": "sum", "Avail Doctors": "sum"})

        fig, ax = create_styled_figure()
        ax.plot(daily_agg.index, daily_agg["Req Doctors"], label="Required", color="#ef4444", marker="o", linewidth=2)
        ax.plot(daily_agg.index, daily_agg["Avail Doctors"], label="Available", color="#22c55e", linestyle="--", linewidth=2)
        ax.set_title("Daily Doctor Requirements vs Available")
        ax.set_ylabel("Doctor Count")
        ax.legend(facecolor="#1a1a2e", edgecolor="#334155", labelcolor="#e2e8f0")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with c2:
        st.subheader("👩‍⚕️ Nurse Requirements")
        daily_agg_n = daily.groupby("Date").agg({"Req Nurses": "sum", "Avail Nurses": "sum"})

        fig, ax = create_styled_figure()
        ax.plot(daily_agg_n.index, daily_agg_n["Req Nurses"], label="Required", color="#f59e0b", marker="x", linewidth=2)
        ax.plot(daily_agg_n.index, daily_agg_n["Avail Nurses"], label="Available", color="#22c55e", linestyle="--", linewidth=2)
        ax.set_title("Daily Nurse Requirements vs Available")
        ax.set_ylabel("Nurse Count")
        ax.legend(facecolor="#1a1a2e", edgecolor="#334155", labelcolor="#e2e8f0")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Risk frequency chart
    st.divider()
    st.subheader("⚠️ Understaffing Risk by Department")
    risk = recs_df.copy()
    risk["doc_short"] = (risk["Doctor ±"] < 0).astype(int)
    risk["nurse_short"] = (risk["Nurse ±"] < 0).astype(int)
    risk_pct = risk.groupby("Department").agg({"doc_short": "mean", "nurse_short": "mean"}) * 100
    risk_pct = risk_pct.sort_values("doc_short", ascending=True)

    fig, ax = create_styled_figure(figsize=(10, 6))
    y_pos = range(len(risk_pct))
    ax.barh([i - 0.15 for i in y_pos], risk_pct["doc_short"], height=0.3, color="#ef4444", label="Doctor Shortage %", alpha=0.85)
    ax.barh([i + 0.15 for i in y_pos], risk_pct["nurse_short"], height=0.3, color="#f59e0b", label="Nurse Shortage %", alpha=0.85)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(risk_pct.index)
    ax.set_xlabel("% of Forecast Days Understaffed")
    ax.set_title("Understaffing Risk Frequency")
    ax.legend(facecolor="#1a1a2e", edgecolor="#334155", labelcolor="#e2e8f0")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Data table with download
    st.divider()
    st.subheader("📋 Detailed Recommendations")
    st.dataframe(recs_df, use_container_width=True, height=400)

    csv = recs_df.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download CSV", csv, "staffing_recommendations.csv", "text/csv", use_container_width=True)


# ===========================================================================
# PAGE: Seasonal Disease Insights
# ===========================================================================

def page_seasonal():
    st.title("🦠 Seasonal Disease Insights")
    st.markdown("Analyze how disease categories fluctuate across seasons.")
    st.divider()

    try:
        with st.spinner("Loading disease data..."):
            df = fetch_appointments_flat()
    except Exception as e:
        st.error(f"Database error: {e}")
        return

    completed = df[(df["status"] == "Completed") & (df["disease_category"].notna())]
    completed = completed.copy()
    completed["season"] = completed["appointment_date"].apply(get_season)

    # Stacked bar chart
    st.subheader("📊 Disease Category by Season")
    pivot = completed.groupby(["disease_category", "season"]).size().unstack(fill_value=0)
    season_order = [s for s in ["Winter", "Spring", "Summer", "Fall"] if s in pivot.columns]
    pivot = pivot[season_order]

    fig, ax = create_styled_figure(figsize=(12, 7))
    season_colors = ["#60a5fa", "#34d399", "#fbbf24", "#f87171"]
    pivot.plot(kind="bar", stacked=True, ax=ax, color=season_colors[:len(season_order)], edgecolor="#1e1b4b")
    ax.set_ylabel("Appointment Count")
    ax.set_title("Seasonal Disease Distribution")
    ax.legend(title="Season", facecolor="#1a1a2e", edgecolor="#334155", labelcolor="#e2e8f0")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Season selector for detail breakdown
    st.divider()
    selected_season = st.selectbox("Select Season for Detail", season_order)
    season_data = completed[completed["season"] == selected_season]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"🔝 Top Diseases — {selected_season}")
        top_diseases = season_data.groupby("disease_name").size().nlargest(10).reset_index(name="Count")
        st.dataframe(top_diseases, use_container_width=True)

    with c2:
        st.subheader(f"🏢 Department Load — {selected_season}")
        dept_load = season_data.groupby("department_name").size().sort_values(ascending=True)

        fig, ax = create_styled_figure()
        ax.barh(dept_load.index, dept_load.values, color="#a78bfa", edgecolor="#7c3aed")
        ax.set_xlabel("Appointments")
        ax.set_title(f"Department Volume in {selected_season}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Gender & Age breakdowns
    st.divider()
    st.subheader(f"👤 Patient Demographics — {selected_season}")
    
    c1, c2 = st.columns(2)
    with c1:
        st.write("#### Gender Distribution")
        gender_counts = season_data["gender"].value_counts()
        fig, ax = create_styled_figure(figsize=(6, 4))
        ax.pie(gender_counts.values, labels=gender_counts.index, autopct="%1.1f%%",
               colors=["#6366f1", "#ec4899", "#8b5cf6"], textprops={"color": "#e2e8f0"})
        ax.set_title(f"Gender Distribution — {selected_season}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
    with c2:
        st.write("#### Age Group Distribution")
        # Compute age and group
        season_data_copy = season_data.copy()
        season_data_copy["age"] = (season_data_copy["appointment_date"] - season_data_copy["date_of_birth"]).dt.days // 365
        season_data_copy["age_group"] = season_data_copy["age"].apply(
            lambda age: "Child (<18)" if age < 18 else ("Adult (18-64)" if age < 65 else "Senior (65+)")
        )
        age_counts = season_data_copy["age_group"].value_counts().reindex(["Child (<18)", "Adult (18-64)", "Senior (65+)"]).fillna(0)
        
        fig, ax = create_styled_figure(figsize=(6, 4))
        ax.bar(age_counts.index, age_counts.values, color=["#34d399", "#fbbf24", "#60a5fa"], edgecolor="#1e1b4b")
        ax.set_ylabel("Patient Count")
        ax.set_title(f"Age Distribution — {selected_season}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ===========================================================================
# Sidebar Navigation
# ===========================================================================

PAGES = {
    "🏠 Overview Dashboard": page_overview,
    "📊 Historical Analytics": page_historical,
    "🔮 Patient Forecasting": page_forecasting,
    "👥 Staffing Recommendations": page_staffing,
    "🦠 Seasonal Disease Insights": page_seasonal,
}

st.sidebar.title("🏥 Navigation")
st.sidebar.markdown("---")
selection = st.sidebar.radio("Go to", list(PAGES.keys()), label_visibility="collapsed")

# Render selected page
PAGES[selection]()

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Healthcare Demand Forecasting v1.0")
st.sidebar.caption(f"Database: {'PostgreSQL' if 'postgresql' in DATABASE_URL else 'SQLite (Local)'}")
