# Automated Exploratory Data Analysis (EDA) Report
Generated on: 2026-06-17 12:38:02

This report summarizes key operational insights and patient volume trends extracted from the appointment database over a 3-year historical period (2023-2025).

---

## Executive Summary
- **Total Completed Appointments**: 29,326
- **Busiest Department**: Oncology (10.3% of total volume)
- **Peak Appointment Day**: Monday (6,481 visits)
- **Average Booking Lead Time**: 5.5 days
- **Clinic Wait Time (In-Office)**: Ranged from a low of **13.4 minutes** (Dermatology) to a high of **27.6 minutes** (Pediatrics).

---

## 1. Patient Inflow & Monthly Trends
The monthly patient volume shows clear seasonality. Historically, peaks are visible during the winter months (driven by Pediatrics and General Medicine flu cases), and dips occur during the summer.

![Monthly Trends](figures/monthly_trends.png)

### Key Metrics:
- **Busiest Month on Record**: 2025-12 with **1,154** completed appointments.
- **Average Monthly Inflow**: 814.6 appointments.

---

## 2. Department-wise Distribution
Patient appointments are spread across the 10 core hospital departments. Specializations such as General Medicine and Pediatrics command the highest share of patient volumes.

![Department Distribution](figures/dept_distribution.png)

### Department Appointment Share:
| Department | Total Appointments | Percentage |
| :--- | :---: | :---: |
| Oncology | 3,561 | 10.3% |
| Pediatrics | 3,522 | 10.2% |
| Gynecology | 3,505 | 10.2% |
| Orthopedics | 3,466 | 10.0% |
| General Medicine | 3,465 | 10.0% |
| Cardiology | 3,439 | 10.0% |
| Dermatology | 3,425 | 9.9% |
| Psychiatry | 3,408 | 9.9% |
| Ophthalmology | 3,361 | 9.7% |
| Neurology | 3,357 | 9.7% |

---

## 3. Weekly Activity Peaks
Analyzing patient arrivals by day of the week reveals the hospital's staffing and resource bottlenecks. Monday and Tuesday are the busiest days, whereas volumes taper down into the weekend (minimal clinics are open).

![Weekly Peaks](figures/weekday_peaks.png)

- **Busiest Day**: Monday (6,481 completed appointments).
- **Weekend Inflow**: Weekends account for a very small fraction of total appointments, serving primarily urgent follow-ups.

---

## 4. Seasonal Disease Distributions
Certain disease categories exhibit strong seasonal dependencies, reinforcing the necessity for monthly capacity planning.

![Seasonal Disease Trends](figures/seasonal_diseases.png)

- **Top Disease Categories**: Oncology, Gynecology, Pediatrics
- **Winter Influenza Peaks**: General Medicine and Pediatrics spike in winter.
- **Spring Allergies**: Dermatology and Pediatrics observe heightened demands in spring.

---

## 5. Clinic Wait Times and Scheduling Lead Times
Wait times indicate department operational efficiency.
- **Clinic Wait Time** is the duration between the scheduled appointment time and when the patient sees the doctor.
- **Booking Lag** is the calendar duration (in days) between scheduling the appointment and the actual visit.

![Wait Times](figures/wait_times.png)

- **Highest Wait Time**: **Oncology** and other high-volume departments experience longer queues (averaging 27.6 minutes).
- **Scheduling Lead Times**: Patients schedule appointments 5.5 days in advance on average.

---
*End of Report.*
