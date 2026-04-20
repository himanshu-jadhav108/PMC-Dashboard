"""
Script to generate realistic sample data for PMC Dashboard.
Run this once to create complaints_data.csv
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

# --- Config ---
NUM_RECORDS = 1200
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 12, 31)

DEPARTMENTS = ["Electricity", "Water", "Roads", "Garbage"]

AREAS = [
    "Shivajinagar", "Kothrud", "Hadapsar", "Baner", "Wakad",
    "Aundh", "Pimpri", "Chinchwad", "Viman Nagar", "Koregaon Park",
    "Magarpatta", "Kondhwa", "Yerawada", "Katraj", "Sinhagad Road"
]

ISSUE_TYPES = {
    "Electricity": ["Power Outage", "Faulty Streetlight", "Transformer Issue", "Voltage Fluctuation", "Illegal Connection"],
    "Water": ["No Water Supply", "Pipe Leakage", "Contaminated Water", "Low Pressure", "Sewage Overflow"],
    "Roads": ["Pothole", "Road Damage", "Broken Footpath", "Encroachment", "Road Flooding"],
    "Garbage": ["Garbage Not Collected", "Illegal Dumping", "Overflowing Bin", "No Bin Installed", "Waste Burning"],
}

STATUSES = ["Resolved", "Pending"]
SEVERITIES = ["Low", "Medium", "High"]

# Weighted distributions per department (more realistic)
AREA_WEIGHTS = [0.12, 0.10, 0.11, 0.09, 0.08, 0.07, 0.08, 0.07, 0.06, 0.05, 0.05, 0.05, 0.04, 0.02, 0.01]
STATUS_WEIGHTS = [0.62, 0.38]  # More resolved than pending
SEVERITY_WEIGHTS = [0.45, 0.35, 0.20]  # More low/medium than high

# Department weights — roads and garbage more complaints
DEPT_WEIGHTS = [0.20, 0.22, 0.30, 0.28]

records = []
for i in range(1, NUM_RECORDS + 1):
    dept = random.choices(DEPARTMENTS, weights=DEPT_WEIGHTS, k=1)[0]
    area = random.choices(AREAS, weights=AREA_WEIGHTS, k=1)[0]
    issue = random.choice(ISSUE_TYPES[dept])
    days_offset = random.randint(0, (END_DATE - START_DATE).days)
    date = START_DATE + timedelta(days=days_offset)
    status = random.choices(STATUSES, weights=STATUS_WEIGHTS, k=1)[0]
    severity = random.choices(SEVERITIES, weights=SEVERITY_WEIGHTS, k=1)[0]

    # High severity issues less likely to be resolved quickly
    if severity == "High" and random.random() < 0.4:
        status = "Pending"

    records.append({
        "complaint_id": f"PMC-{str(i).zfill(5)}",
        "department": dept,
        "area": area,
        "issue_type": issue,
        "date": date.strftime("%Y-%m-%d"),
        "status": status,
        "severity": severity,
    })

df = pd.DataFrame(records)
df.to_csv("data/complaints_data.csv", index=False)
print(f"Generated {len(df)} records → data/complaints_data.csv")
print(df.head())
