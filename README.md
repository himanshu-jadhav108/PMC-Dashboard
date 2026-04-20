# 🏙️ City Department Problem Analysis and Visualization System (PMC)

### _Empowering Urban Governance through Intelligent Data Analytics and Decision Support_

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-2.1+-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)

---

## 📖 Overview

In rapidly growing urban centers like Pune, city administrations (PMC) face a "Tabular Data Crisis." Thousands of citizen complaints are filed monthly across multiple departments—Water, Electricity, Roads, and Garbage—but they often remain locked in static spreadsheets. This lack of visibility leads to delayed responses, misallocation of resources, and a failure to identify critical problem hotspots.

**The Solution:** The PMC City Department Problem Analysis System transforms raw, fragmented data into an **Intelligent Decision Support System (DSS)**. By combining geo-spatial intelligence, machine learning forecasting, and a proprietary priority scoring engine, this platform enables city administrators to move from _reactive_ complaint management to _proactive_ urban optimization.

---

## ✨ Key Features

- **🚨 Intelligent Priority Scoring**: A vectorized engine that dynamically calculates urgency scores based on severity, status, area density, and temporal recency.
- **🗺️ Geo-Intelligence Dashboard**: Full-scale interactive Mapbox visualizations and area-weekday heatmaps to pinpoint city bottlenecks.
- **🏢 Departmental Efficiency Audit**: Comparative analysis of resolution rates and average response times across all civic departments.
- **📈 ML-Powered Volume Forecasting**: Time-series forecasting using Linear Regression to predict next month's complaint volumes.
- **🎯 Smart Decision Panel**: AI-generated actionable recommendations, providing specific triggers for resource deployment.
- **📑 Emergency Alert System**: Real-time filtering and highlighting of high-severity pending cases requiring immediate intervention.

---

## 🧠 How It Works

The system follows a high-performance linear pipeline designed for scalability:

1.  **Data Ingestion**: Standardized CSV ingestion supporting both legacy sample data and real-time production uploads.
2.  **Vectorized Processing**: Efficient data cleaning and column standardization using high-performance NumPy/Pandas broadcasting.
3.  **Intelligent Simulation**: Automatic detection of missing geo-coordinates and response metrics, filled with context-aware simulated data.
4.  **Analytical Layer**: Execution of the Priority Scoring formula and Scikit-Learn regression models for trend prediction.
5.  **Reactive Visualization**: Dynamic Plotly renders that update instantly with sidebar filters.

---

## 🏗️ System Architecture

The project adheres to a clean, **Modular Monolith Architecture** with a clear separation between analytical logic and presentation.

```mermaid
graph TD
    A[Raw CSV Data / User Uploads] --> B[Data Ingestion Layer]
    B --> C[Preprocessing & Cleaning]
    C --> D[Vectorized Analytics Engine]
    D --> E[Priority Scoring Logic]
    D --> F[ML Predictive Modeling]
    E --> G[Interactive Visualizations]
    F --> G
    G --> H[City Decision-Support Dashboard]
    H --> I[City Administrators]

    style D fill:#1e293b,stroke:#6366f1,stroke-width:2px,color:#f1f5f9
    style H fill:#0f172a,stroke:#22c55e,stroke-width:2px,color:#f1f5f9
```

- **Logic Layer (`utils.py`)**: A pure-logic engine containing all vectorized data processing, metric computations, and Plotly chart generators.
- **Presentation Layer (`app.py`)**: A Streamlit-based UI layer handling the reactive state, layout organization, and premium CSS styling.
- **Data Layer (`data/`)**: Secure storage for complaint manifests and utility scripts for population-testing.

---

## ⚙️ Installation & Setup

Ensure you have **Python 3.9+** installed on your system.

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/pmc_dashboard.git
cd pmc_dashboard
```

### 2. Set Up Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```bash
pmc_dashboard/
├── app.py              # Main Entry Point & Layout Logic
├── utils.py            # Analytics & Visualization Engine (Hardened)
├── requirements.txt    # Project Dependencies
├── data/
│   ├── complaints_data.csv   # Active dataset
│   └── generate_data.py      # Population script for testing
└── README.md           # Documentation
```

---

## 🧪 Sample Data Info

The system is built to ingest standard PMC complaint manifests. The standard schema includes:

- `complaint_id`: Unique identifier (e.g., PMC-00001)
- `department`: Electricity, Water, Roads, Garbage
- `area`: Locality name (Pimpri, Aundh, Kothrud, etc.)
- `date`: YYYY-MM-DD
- `status`: Pending, Resolved
- `severity`: Low, Medium, High

_Note: The platform is designed to be **highly resilient**. If optional columns like `lat`, `lon`, or `response_time` are missing, the internal engine simulates them intelligently based on Pune locality mapping._

---

## 📈 Future Improvements

- [ ] **Real-time API Integration**: Connecting directly to PMC's central grievance portal.
- [ ] **Advanced ML Models**: Implementing LSTM or Prophet for better seasonal forecasting.
- [ ] **Mobile Officer App**: A companion app for field officers to update status via geo-fencing.
- [ ] **Database Migration**: Moving from CSV-based storage to a robust PostgreSQL/PostGIS backend.

---

## 🤝 Contribution Guidelines

We welcome contributions from urban planners and developers!

1.  **Keep it Modular**: Ensure logic remains separated from UI.
2.  **Follow Naming Conventions**: Use clear, descriptive variable names.
3.  **Vectorize**: Avoid `iterrows()` or `.apply(axis=1)` for heavy calculations.

---

## 📜 License

This project is licensed under the **MIT License** - see the LICENSE file for details.

---

## 👨‍💻 Author

**Himanshu Jadhav**  
Second-Year Engineering Student — AI & Data Science | Savitribai Phule Pune University

[![GitHub](https://img.shields.io/badge/GitHub-himanshu--jadhav108-black?logo=github)](https://github.com/himanshu-jadhav108)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Himanshu%20Jadhav-blue?logo=linkedin)](https://www.linkedin.com/in/himanshu-jadhav-328082339)
[![Instagram](https://img.shields.io/badge/Instagram-himanshu__jadhav__108-E4405F?logo=instagram&logoColor=white)](https://www.instagram.com/himanshu_jadhav_108?igsh=MWYxamppcTBlY3Rl)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-blueviolet?logo=vercel)](https://himanshu-jadhav-portfolio.vercel.app/)

---

<div align="center">

**If you found this helpful, please consider giving it a ⭐!**

</div>
