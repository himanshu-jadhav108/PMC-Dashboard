"""
utils.py — Data processing and visualization utilities for PMC Dashboard.
All heavy logic lives here; app.py only handles layout and UI calls.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import datetime
from sklearn.linear_model import LinearRegression


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_default_data(path: str = "data/complaints_data.csv") -> pd.DataFrame:
    """Load the bundled sample dataset."""
    return pd.read_csv(path)


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    """Load a user-uploaded CSV file via Streamlit's file_uploader."""
    return pd.read_csv(uploaded_file)


# ─────────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize the raw dataframe:
      - Drop full duplicates
      - Fill / drop key missing values
      - Parse date column
      - Standardize categorical text (title-case)
    Returns a clean copy.
    """
    df = df.copy()

    # Required columns for basic functionality
    REQUIRED_COLS = ["complaint_id", "department", "area", "date", "status", "severity"]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        # In a real app, you might raise an error. Here we'll just log/notify and try to handle.
        import streamlit as st
        st.error(f"Missing critical columns in uploaded data: {', '.join(missing)}")
        return pd.DataFrame() # Return empty to trigger guard in app.py

    # Drop full-row duplicates
    df.drop_duplicates(inplace=True)

    # Standardize text columns
    for col in ["department", "area", "issue_type", "status", "severity"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    # Known valid categories — coerce anything else to NaN then drop
    valid_dept = {"Electricity", "Water", "Roads", "Garbage"}
    valid_status = {"Resolved", "Pending"}
    valid_severity = {"Low", "Medium", "High"}

    df.loc[~df["department"].isin(valid_dept), "department"] = np.nan
    df.loc[~df["status"].isin(valid_status), "status"] = np.nan
    df.loc[~df["severity"].isin(valid_severity), "severity"] = np.nan

    # Drop rows missing critical values (after coercion)
    df.dropna(subset=REQUIRED_COLS, inplace=True)

    # Parse date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["date"], inplace=True)

    # Simulation for Advanced Analytics (Fill missing only)
    df = simulate_extra_fields(df)
    df = apply_priority_scoring(df)

    # Derived columns
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["month_dt"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["year_month_label"] = df["date"].dt.strftime("%b %Y")
    df["week"] = df["date"].dt.to_period("W").astype(str)

    df.reset_index(drop=True, inplace=True)
    return df


PUNE_COORDINATES = {
    "Shivajinagar": [18.5306, 73.8474],
    "Kondhwa": [18.4771, 73.8907],
    "Aundh": [18.5626, 73.8087],
    "Hadapsar": [18.4995, 73.9256],
    "Chinchwad": [18.6444, 73.7936],
    "Kothrud": [18.5074, 73.8076],
    "Magarpatta": [18.5158, 73.9272],
    "Baner": [18.5597, 73.7799],
    "Koregaon Park": [18.5362, 73.8940],
    "Wakad": [18.5993, 73.7625],
    "Pimpri": [18.6133, 73.8028],
    "Viman Nagar": [18.5665, 73.9122],
    "Katraj": [18.4451, 73.8690],
    "Sinhagad Road": [18.4831, 73.8274],
    "Yerawada": [18.5587, 73.8955],
}


def simulate_extra_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized simulation of lat, long, and response time (only if missing)."""
    np.random.seed(42)

    # 1. Map Coordinates (Conditional)
    if "lat" not in df.columns or "lon" not in df.columns:
        # Default Pune Center
        pune_center = [18.5204, 73.8567]
        df["lat"] = df["area"].map(lambda x: PUNE_COORDINATES.get(x, pune_center)[0])
        df["lon"] = df["area"].map(lambda x: PUNE_COORDINATES.get(x, pune_center)[1])
        
        # Add jitter vectorized
        df["lat"] += np.random.uniform(-0.005, 0.005, size=len(df))
        df["lon"] += np.random.uniform(-0.005, 0.005, size=len(df))

    # 2. Response Time (Conditional + Vectorized)
    if "response_time" not in df.columns:
        today = pd.Timestamp.now()
        # Days old calculation vectorized
        days_old = (today - df["date"]).dt.days
        
        # Random resolution time for Resolved ones
        random_resolved = np.random.randint(1, 15, size=len(df))
        
        # Combine vectorized
        df["response_time"] = np.where(
            df["status"] == "Resolved",
            random_resolved,
            np.maximum(days_old, 0)
        )
        
    return df


def apply_priority_scoring(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate a priority score for each complaint using vectorized operations.
    formula = (Severity*0.4) + (Status*0.3) + (Density*0.2) + (Recency*0.1)
    """
    if df.empty:
        return df

    # Map weights vectorized
    sev_map = {"High": 10.0, "Medium": 5.0, "Low": 2.0}
    status_map = {"Pending": 10.0, "Resolved": 0.0}
    
    s_weights = df["severity"].map(sev_map).fillna(0)
    st_weights = df["status"].map(status_map).fillna(0)
    
    # Area density vectorized
    area_counts = df["area"].value_counts()
    max_area_count = area_counts.max() if not area_counts.empty else 1
    area_weights = (df["area"].map(area_counts).fillna(0) / max_area_count) * 10.0
    
    # Recency vectorized (relative to dataset max)
    min_date = df["date"].min()
    max_date = df["date"].max()
    max_range = (max_date - min_date).days or 1
    
    recency_weights = ((df["date"] - min_date).dt.days / max_range) * 10.0
    
    # Calculate final score vectorized
    df["priority_score"] = (
        (s_weights * 0.4) + 
        (st_weights * 0.3) + 
        (area_weights * 0.2) + 
        (recency_weights * 0.1)
    ).round(2).clip(lower=0.1)
    
    return df


def apply_filters(
    df: pd.DataFrame,
    departments: list,
    areas: list,
    date_range: tuple,
) -> pd.DataFrame:
    """Apply sidebar filters and return a filtered slice."""
    mask = pd.Series(True, index=df.index)

    if departments:
        mask &= df["department"].isin(departments)
    if areas:
        mask &= df["area"].isin(areas)
    if date_range:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask &= (df["date"] >= start) & (df["date"] <= end)

    return df[mask].copy()


# ─────────────────────────────────────────────
# 3. SUMMARY METRICS
# ─────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame) -> dict:
    """Return key headline numbers as a dict."""
    total = len(df)
    pending = int((df["status"] == "Pending").sum())
    resolved = int((df["status"] == "Resolved").sum())
    resolution_rate = round(resolved / total * 100, 1) if total else 0

    most_affected_dept = (
        df["department"].value_counts().idxmax() if total else "N/A"
    )
    most_affected_area = (
        df["area"].value_counts().idxmax() if total else "N/A"
    )
    high_severity = int((df["severity"] == "High").sum())

    return {
        "total": total,
        "pending": pending,
        "resolved": resolved,
        "resolution_rate": resolution_rate,
        "most_affected_dept": most_affected_dept,
        "most_affected_area": most_affected_area,
        "high_severity": high_severity,
    }


# ─────────────────────────────────────────────
# 4. INSIGHT STRINGS
# ─────────────────────────────────────────────

def generate_insights(df: pd.DataFrame) -> list[str]:
    """Return a short list of plain-English trend insights."""
    insights = []
    if df.empty:
        return ["No data available for the selected filters."]

    # Top complaint area
    top_area = df["area"].value_counts().idxmax()
    top_area_count = df["area"].value_counts().max()
    insights.append(f"🔴 **{top_area}** has the highest complaints ({top_area_count} cases).")

    # Department with lowest resolution
    dept_res = df.groupby("department")["status"].apply(
        lambda s: (s == "Resolved").sum() / len(s) * 100
    )
    worst_dept = dept_res.idxmin()
    insights.append(
        f"⚠️ **{worst_dept}** has the lowest resolution rate ({dept_res[worst_dept]:.1f}%)."
    )

    # Month with most complaints
    monthly = df.groupby("month_dt").size()
    if not monthly.empty:
        peak_month = monthly.idxmax().strftime("%B %Y")
        insights.append(f"📅 Complaints peaked in **{peak_month}** ({monthly.max()} complaints).")

    # High severity share
    high_pct = (df["severity"] == "High").mean() * 100
    if high_pct > 15:
        insights.append(f"🚨 {high_pct:.1f}% of complaints are **High Severity** — needs attention.")

    # Average Response Time
    avg_res = df[df["status"]=="Resolved"]["response_time"].mean()
    if not np.isnan(avg_res):
        insights.append(f"⏱️ Average resolution time across all departments is **{avg_res:.1f} days.**")

    return insights


def generate_recommendations(df: pd.DataFrame) -> list[dict]:
    """Generates actionable recommendations based on data."""
    recommendations = []
    
    # 1. High Volume Area
    top_area = df["area"].value_counts().idxmax()
    recommendations.append({
        "title": f"Resource Optimization: {top_area}",
        "action": f"Increase field staff deployment in {top_area} due to high complaint density.",
        "level": "High"
    })
    
    # 2. Slow resolution dept
    dept_res = df[df["status"]=="Resolved"].groupby("department")["response_time"].mean()
    if not dept_res.empty:
        slowest_dept = dept_res.idxmax()
        recommendations.append({
            "title": f"Process Audit: {slowest_dept}",
            "action": f"Analyze bottleneck in {slowest_dept} department; average resolution is {dept_res[slowest_dept]:.1f} days.",
            "level": "Medium"
        })
        
    # 3. High severity pending
    high_pending = df[(df["severity"]=="High") & (df["status"]=="Pending")]
    if len(high_pending) > 5:
        recommendations.append({
            "title": "Emergency Response Trigger",
            "action": f"Immediate attention required for {len(high_pending)} high-severity pending cases.",
            "level": "Critical"
        })
        
    return recommendations


def predict_next_month_trend(df: pd.DataFrame):
    """Simple linear regression to predict next month's volume."""
    monthly = df.groupby("month_dt").size().reset_index(name="count")
    if len(monthly) < 2:
        return None, None
        
    # Prepare X, y
    monthly['ordinal'] = monthly['month_dt'].apply(lambda x: x.toordinal())
    X = monthly[['ordinal']].values
    y = monthly['count'].values
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict next month
    last_month = monthly['month_dt'].max()
    next_month = last_month + pd.DateOffset(months=1)
    prediction = model.predict([[next_month.toordinal()]])[0]
    
    return monthly, (next_month, max(round(prediction), 0))


# ─────────────────────────────────────────────
# 5. VISUALIZATIONS
# ─────────────────────────────────────────────

DEPT_COLORS = {
    "Electricity": "#F59E0B",
    "Water": "#3B82F6",
    "Roads": "#6B7280",
    "Garbage": "#10B981",
}

SEVERITY_COLORS = {
    "Low": "#22C55E",
    "Medium": "#F59E0B",
    "High": "#EF4444",
}

CHART_FONT = dict(family="'IBM Plex Sans', sans-serif", size=13, color="#E2E8F0")
CHART_BG = "rgba(15,23,42,0)"
PAPER_BG = "rgba(15,23,42,0)"
GRID_COLOR = "rgba(148,163,184,0.12)"

BASE_LAYOUT = dict(
    font=CHART_FONT,
    plot_bgcolor=CHART_BG,
    paper_bgcolor=PAPER_BG,
    margin=dict(l=16, r=16, t=48, b=16),
    legend=dict(
        font=dict(color="#CBD5E1"),
        bgcolor="rgba(0,0,0,0)",
        bordercolor="rgba(148,163,184,0.15)",
        borderwidth=1,
    ),
)


def _apply_base(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=15, color="#F1F5F9")), **BASE_LAYOUT)
    fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False, tickfont=dict(color="#94A3B8"))
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, tickfont=dict(color="#94A3B8"))
    return fig


# --- 5a. Area-wise bar chart ---
def chart_area_complaints(df: pd.DataFrame) -> go.Figure:
    counts = df["area"].value_counts().reset_index()
    counts.columns = ["area", "complaints"]
    counts = counts.sort_values("complaints", ascending=True)

    # Mark top 5
    top5 = counts.nlargest(5, "complaints")["area"].tolist()
    counts["color"] = counts["area"].apply(
        lambda a: "#F43F5E" if a in top5 else "#334155"
    )
    counts["label"] = counts["area"].apply(
        lambda a: f"<b>{a}</b>" if a in top5 else a
    )

    fig = go.Figure(go.Bar(
        x=counts["complaints"],
        y=counts["label"],
        orientation="h",
        marker=dict(color=counts["color"], line=dict(width=0)),
        text=counts["complaints"],
        textposition="outside",
        textfont=dict(color="#CBD5E1", size=11),
        hovertemplate="<b>%{y}</b><br>Complaints: %{x}<extra></extra>",
    ))
    _apply_base(fig, "Complaints by Area  🔴 Top 5 highlighted")
    fig.update_layout(height=460)
    return fig


# --- 5b. Department pie chart ---
def chart_dept_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["department"].value_counts().reset_index()
    counts.columns = ["department", "count"]
    colors = [DEPT_COLORS.get(d, "#64748B") for d in counts["department"]]

    fig = go.Figure(go.Pie(
        labels=counts["department"],
        values=counts["count"],
        hole=0.52,
        marker=dict(colors=colors, line=dict(color="#0F172A", width=2)),
        textinfo="label+percent",
        textfont=dict(color="#F1F5F9", size=12),
        hovertemplate="<b>%{label}</b><br>%{value} complaints (%{percent})<extra></extra>",
    ))
    _apply_base(fig, "Department-wise Share")
    fig.update_layout(height=360)
    return fig


# --- 5c. Monthly trend line chart ---
def chart_monthly_trend(df: pd.DataFrame) -> go.Figure:
    monthly = (
        df.groupby(["month_dt", "status"])
        .size()
        .reset_index(name="count")
        .sort_values("month_dt")
    )

    fig = go.Figure()
    # Explicit status and color mapping for clarity
    status_configs = [
        {"status": "Pending", "color": "#F43F5E", "fill": "rgba(244, 63, 94, 0.1)"},
        {"status": "Resolved", "color": "#22C55E", "fill": "rgba(34, 197, 94, 0.1)"}
    ]
    
    for cfg in status_configs:
        subset = monthly[monthly["status"] == cfg["status"]]
        fig.add_trace(go.Scatter(
            x=subset["month_dt"],
            y=subset["count"],
            name=cfg["status"],
            mode="lines+markers",
            line=dict(color=cfg["color"], width=2.5),
            marker=dict(size=7, color=cfg["color"]),
            fill="tozeroy",
            fillcolor=cfg["fill"],
            hovertemplate=f"<b>{cfg['status']}</b><br>%{{x|%b %Y}}: %{{y}}<extra></extra>",
        ))

    _apply_base(fig, "Monthly Complaint Trend")
    fig.update_layout(height=340, hovermode="x unified")
    fig.update_xaxes(tickformat="%b %Y")
    return fig


# --- 5d. Severity breakdown stacked bar ---
def chart_severity_by_dept(df: pd.DataFrame) -> go.Figure:
    pivot = (
        df.groupby(["department", "severity"])
        .size()
        .reset_index(name="count")
    )

    fig = go.Figure()
    for sev in ["Low", "Medium", "High"]:
        sub = pivot[pivot["severity"] == sev]
        fig.add_trace(go.Bar(
            name=sev,
            x=sub["department"],
            y=sub["count"],
            marker_color=SEVERITY_COLORS[sev],
            hovertemplate=f"<b>{sev}</b><br>%{{x}}: %{{y}}<extra></extra>",
        ))

    _apply_base(fig, "Severity Distribution by Department")
    fig.update_layout(barmode="stack", height=340)
    return fig


# --- 5e. Status donut ---
def chart_status_donut(df: pd.DataFrame) -> go.Figure:
    counts = df["status"].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.60,
        marker=dict(
            colors=["#22C55E" if l == "Resolved" else "#F43F5E" for l in counts.index],
            line=dict(color="#0F172A", width=2),
        ),
        textinfo="label+percent",
        textfont=dict(color="#F1F5F9", size=13),
        hovertemplate="<b>%{label}</b><br>%{value} (%{percent})<extra></extra>",
    ))
    _apply_base(fig, "Resolution Status")
    fig.update_layout(height=300)
    return fig


# --- 5f. Weekly heatmap (area × weekday) ---
def chart_heatmap(df: pd.DataFrame) -> go.Figure:
    df2 = df.copy()
    df2["weekday"] = df2["date"].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    top_areas = df2["area"].value_counts().head(10).index.tolist()
    pivot = (
        df2[df2["area"].isin(top_areas)]
        .groupby(["area", "weekday"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=order, fill_value=0)
    )

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="YlOrRd",
        hovertemplate="<b>%{y}</b><br>%{x}: %{z} complaints<extra></extra>",
        showscale=True,
        colorbar=dict(tickfont=dict(color="#94A3B8")),
    ))
    _apply_base(fig, "Complaints by Area × Day of Week (Top 10 Areas)")
    fig.update_layout(height=380)
    return fig


# --- 5g. Map Visualization ---
def chart_map(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter_mapbox(
        df,
        lat="lat",
        lon="lon",
        color="department",
        size="priority_score",
        hover_name="complaint_id",
        hover_data=["area", "severity", "status"],
        color_discrete_map=DEPT_COLORS,
        size_max=15,
        zoom=11,
        mapbox_style="carto-darkmatter",
    )
    # Merge custom values with BASE_LAYOUT to avoid duplicate keys
    layout_update = BASE_LAYOUT.copy()
    layout_update.update(dict(
        margin=dict(l=0, r=0, t=40, b=0),
        height=600,
        title=dict(text="Interactive Complaint Map (Bubble size = Priority Score)", font=dict(size=15, color="#F1F5F9"))
    ))
    fig.update_layout(**layout_update)
    return fig


# --- 5h. Department Performance Radar/Comparison ---
def chart_dept_comparison(df: pd.DataFrame) -> go.Figure:
    metrics = df.groupby("department").agg(
        total=("complaint_id", "count"),
        resolved_rate=("status", lambda x: (x == "Resolved").mean() * 100),
        avg_response=("response_time", "mean"),
    ).reset_index()

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "bar"}, {"type": "bar"}]])

    fig.add_trace(
        go.Bar(name="Resolution Rate (%)", x=metrics["department"], y=metrics["resolved_rate"], marker_color="#22C55E"),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(name="Avg Response Time (Days)", x=metrics["department"], y=metrics["avg_response"], marker_color="#EF4444"),
        row=1, col=2
    )

    _apply_base(fig, "Department Performance Comparison")
    fig.update_layout(height=400, showlegend=True)
    return fig


# --- 5i. Prediction Chart ---
def chart_prediction(monthly_df, prediction_tuple) -> go.Figure:
    next_date, pred_val = prediction_tuple
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_df["month_dt"], y=monthly_df["count"],
        mode="lines+markers", name="Actual", line=dict(color="#3B82F6", width=3)
    ))
    
    # Add prediction point
    fig.add_trace(go.Scatter(
        x=[monthly_df["month_dt"].iloc[-1], next_date],
        y=[monthly_df["count"].iloc[-1], pred_val],
        mode="lines+markers", name="Forecast",
        line=dict(color="#F59E0B", width=3, dash="dash"),
        marker=dict(size=10, symbol="star")
    ))
    
    _apply_base(fig, "Complaint Volume Forecasting")
    fig.update_layout(height=400)
    return fig


# ─────────────────────────────────────────────
# 6. EMERGENCY ALERTS TABLE
# ─────────────────────────────────────────────

def get_emergency_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """Return high-severity pending complaints sorted by date (oldest first)."""
    alerts = df[(df["severity"] == "High") & (df["status"] == "Pending")].copy()
    alerts = alerts.sort_values("date")
    display_cols = ["complaint_id", "department", "area", "issue_type", "date", "severity", "status"]
    return alerts[[c for c in display_cols if c in alerts.columns]]


# ─────────────────────────────────────────────
# 7. DOWNLOAD HELPER
# ─────────────────────────────────────────────

def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert dataframe to UTF-8 CSV bytes for st.download_button."""
    buffer = io.BytesIO()
    df.to_csv(buffer, index=False, encoding="utf-8")
    return buffer.getvalue()
