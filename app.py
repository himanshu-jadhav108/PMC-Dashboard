"""
app.py — PMC City Department Problem Analysis Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import date

from utils import (
    load_default_data,
    load_uploaded_data,
    preprocess,
    apply_filters,
    compute_metrics,
    generate_insights,
    generate_recommendations,
    predict_next_month_trend,
    get_emergency_alerts,
    df_to_csv_bytes,
    # charts
    chart_area_complaints,
    chart_dept_distribution,
    chart_monthly_trend,
    chart_severity_by_dept,
    chart_status_donut,
    chart_heatmap,
    chart_map,
    chart_dept_comparison,
    chart_prediction,
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PMC Dashboard",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL CSS — dark, polished civic theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

/* ── Root & Body ── */
html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif !important;
    background-color: #0A0F1E !important;
    color: #CBD5E1 !important;
}
.main .block-container {
    padding: 1.5rem 2.5rem 3rem 2.5rem;
    max-width: 1440px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1829 0%, #0A1020 100%) !important;
    border-right: 1px solid rgba(148,163,184,0.1);
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

/* ── Metric Cards ── */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(30,41,59,0.9) 0%, rgba(15,23,42,0.9) 100%);
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    transition: border-color 0.2s;
}
div[data-testid="metric-container"]:hover {
    border-color: rgba(148,163,184,0.28);
}
div[data-testid="metric-container"] label {
    color: #64748B !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #F1F5F9 !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.82rem !important;
}

/* ── Section Headers ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #F1F5F9;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin: 1.8rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(99,102,241,0.4);
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Alert card ── */
.alert-card {
    background: linear-gradient(135deg, rgba(239,68,68,0.12) 0%, rgba(127,29,29,0.08) 100%);
    border: 1px solid rgba(239,68,68,0.35);
    border-left: 4px solid #EF4444;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.6rem;
    font-size: 0.875rem;
    color: #FCA5A5;
}
.alert-card strong { color: #FECACA; }

/* ── Insight card ── */
.insight-card {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.22);
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.5rem;
    font-size: 0.9rem;
    color: #C7D2FE;
}

/* ── Charts: transparent containers ── */
div[data-testid="stPlotlyChart"] {
    background: linear-gradient(135deg, rgba(30,41,59,0.7) 0%, rgba(15,23,42,0.7) 100%);
    border: 1px solid rgba(148,163,184,0.1);
    border-radius: 14px;
    padding: 0.5rem;
    margin-bottom: 0.5rem;
}

/* ── Filters sidebar ── */
[data-testid="stSidebar"] .stMultiSelect > div > div {
    background: rgba(30,41,59,0.8) !important;
    border-color: rgba(148,163,184,0.2) !important;
    color: #CBD5E1 !important;
}
[data-testid="stSidebar"] label { color: #94A3B8 !important; font-size: 0.8rem; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: 10px !important;
    border: 1px solid rgba(148,163,184,0.12) !important;
}

/* ── Divider ── */
hr { border-color: rgba(148,163,184,0.1) !important; }

/* ── Download button ── */
.stDownloadButton button {
    background: rgba(99,102,241,0.15) !important;
    color: #A5B4FC !important;
    border: 1px solid rgba(99,102,241,0.35) !important;
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em;
}
.stDownloadButton button:hover {
    background: rgba(99,102,241,0.28) !important;
    border-color: rgba(99,102,241,0.6) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: transparent !important;
}
.stTabs [data-baseweb="tab"] {
    background-color: rgba(30,41,59,0.5) !important;
    border: 1px solid rgba(148,163,184,0.1) !important;
    border-radius: 8px 8px 0 0 !important;
    color: #94A3B8 !important;
    padding: 10px 20px !important;
}
.stTabs [aria-selected="true"] {
    background-color: rgba(99,102,241,0.15) !important;
    border-color: rgba(99,102,241,0.4) !important;
    color: #F1F5F9 !important;
}

/* ── Priority Issue Card ── */
.priority-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.8) 0%, rgba(15,23,42,0.8) 100%);
    border: 1px solid rgba(148,163,184,0.15);
    border-left: 5px solid #6366F1;
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 0.75rem;
}
.priority-high { border-left-color: #EF4444; }
.priority-med { border-left-color: #F59E0B; }

.recommendation-card {
    background: rgba(16,185,129,0.05);
    border: 1px dashed rgba(16,185,129,0.3);
    border-radius: 10px;
    padding: 1rem;
    margin-top: 1rem;
}

/* ── Header banner ── */
.header-banner {
    background: linear-gradient(135deg, #0D1829 0%, #0F2040 50%, #0A1020 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.8rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
}
.header-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #F1F5F9;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.header-subtitle {
    font-size: 0.9rem;
    color: #64748B;
    margin-top: 0.3rem;
    letter-spacing: 0.03em;
}
.badge {
    display: inline-block;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.35);
    color: #A5B4FC;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR — Data source + Filters
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🏙️ PMC Dashboard")
    st.markdown("<hr style='margin:0.5rem 0 1rem'>", unsafe_allow_html=True)

    # --- Data source ---
    st.markdown("**📂 Data Source**")
    data_source = st.radio(
        label="",
        options=["Use Sample Dataset", "Upload CSV"],
        index=0,
        label_visibility="collapsed",
    )

    raw_df: pd.DataFrame | None = None

    if data_source == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload complaints CSV",
            type=["csv"],
            help="Required columns: complaint_id, department, area, issue_type, date, status, severity",
        )
        if uploaded:
            raw_df = load_uploaded_data(uploaded)
            st.success(f"Loaded {len(raw_df):,} rows")
        else:
            st.info("Awaiting CSV upload — showing sample data.")
            raw_df = load_default_data()
    else:
        raw_df = load_default_data()

    # Preprocess
    df_clean = preprocess(raw_df)

    st.markdown("<hr style='margin:1rem 0'>", unsafe_allow_html=True)

    # --- Filters ---
    st.markdown("**🔍 Filters**")

    all_depts = sorted(df_clean["department"].unique().tolist())
    sel_depts = st.multiselect("Department", all_depts, default=all_depts, key="dept_filter")

    all_areas = sorted(df_clean["area"].unique().tolist())
    sel_areas = st.multiselect("Area", all_areas, default=all_areas, key="area_filter")

    min_date = df_clean["date"].min().date()
    max_date = df_clean["date"].max().date()
    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    # Normalize — handle single-value state during drag
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        dr = date_range
    else:
        dr = (min_date, max_date)

    st.markdown("<hr style='margin:1rem 0'>", unsafe_allow_html=True)
    
    # Sidebar quick stats
    st.markdown("**📁 Dataset Stats**")
    st.caption(f"Rows Processed: {len(df_clean):,}")
    st.caption(f"Refreshed: {pd.Timestamp.now().strftime('%H:%M:%S')}")

    st.markdown("<hr style='margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown(
        "<span style='font-size:0.72rem;color:#475569;'>Pune Municipal Corporation<br>Problem Analysis System v1.0</span>",
        unsafe_allow_html=True,
    )

# Apply filters
df = apply_filters(df_clean, sel_depts, sel_areas, dr)

# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────

# --- Header Banner ---
st.markdown("""
<div class="header-banner">
  <div style="font-size:3rem;">🏙️</div>
  <div>
    <div class="header-title">City Problem Analysis Dashboard</div>
    <div class="header-subtitle">Pune Municipal Corporation · Real-time Complaint Monitoring & Analytics</div>
    <div class="badge">PMC · 2024</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Empty state guard
if df.empty:
    st.warning("⚠️ No data matches the current filters. Please adjust your selections.")
    st.stop()

# Compute metrics
m = compute_metrics(df)

# ─────────────────────────────────────────────
# TABS INTERFACE
# ─────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📂 Overview", 
    "🗺️ Geo-Intelligence", 
    "🏢 Dept Performance", 
    "📈 Future Trends", 
    "🚨 Alerts & Decisions"
])

# ─────────────────────────────────────────────
# TAB 1: OVERVIEW
# ─────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">📊 Strategic Overview</div>', unsafe_allow_html=True)
    
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Complaints", f"{m['total']:,}")
    c2.metric("Resolution Rate", f"{m['resolution_rate']}%", help="Percentage of total complaints marked as 'Resolved'.")
    c3.metric("Critical Pending", df[(df["status"]=="Pending") & (df["severity"]=="High")].shape[0], help="Issues with 'High' severity that are still 'Pending'.")
    
    avg_res = df[df['status']=='Resolved']['response_time'].mean()
    res_val = f"{avg_res:.1f} Days" if not np.isnan(avg_res) else "N/A"
    c4.metric("Avg Resolution", res_val, help="Average days taken to resolve complaints (simulated/calculated).")
    
    c5.metric("Top Area", m["most_affected_area"])

    st.markdown("---")
    
    col_l, col_r = st.columns([2, 1])
    
    with col_l:
        st.markdown('<div class="section-header">🔥 Top 10 Critical Issues</div>', unsafe_allow_html=True)
        top_issues = df.sort_values("priority_score", ascending=False).head(10)
        for _, row in top_issues.iterrows():
            p_class = "priority-high" if row["severity"] == "High" else "priority-med"
            st.markdown(f"""
            <div class="priority-card {p_class}">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-weight:700; color:#F1F5F9;">{row['complaint_id']} — {row['issue_type']}</span>
                    <span class="badge" style="margin:0;" title="Priority = Severity(40%) + Status(30%) + Density(20%) + Recency(10%)">Score: {row['priority_score']}</span>
                </div>
                <div style="font-size:0.85rem; color:#64748B; margin-top:0.4rem;">
                    📍 {row['area']} | 🏢 {row['department']} | 📅 {pd.Timestamp(row['date']).strftime('%d %b %Y')}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
    with col_r:
        st.markdown('<div class="section-header">💡 Quick Insights</div>', unsafe_allow_html=True)
        insights = generate_insights(df)
        for ins in insights:
            st.markdown(f'<div class="insight-card">{ins}</div>', unsafe_allow_html=True)
        
        st.plotly_chart(chart_status_donut(df), use_container_width=True, theme=None)

# ─────────────────────────────────────────────
# TAB 2: GEO-INTELLIGENCE
# ─────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">🗺️ City-wide Issue Distribution</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_map(df), use_container_width=True, theme=None)
    
    st.markdown('<div class="section-header">📍 Problem Intensity Heatmap</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_heatmap(df), use_container_width=True, theme=None)

# ─────────────────────────────────────────────
# TAB 3: DEPT PERFORMANCE
# ─────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">🏢 Departmental Efficiency Audit</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_dept_comparison(df), use_container_width=True, theme=None)
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_dept_distribution(df), use_container_width=True, theme=None)
    with col2:
        st.plotly_chart(chart_severity_by_dept(df), use_container_width=True, theme=None)

# ─────────────────────────────────────────────
# TAB 4: FUTURE TRENDS
# ─────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">📈 Volume Forecasting</div>', unsafe_allow_html=True)
    
    monthly_df, prediction = predict_next_month_trend(df)
    if prediction:
        st.markdown(f"""
        <div class="insight-card" style="border-left: 4px solid #F59E0B;">
            🚀 <b>Predictive Insight:</b> Forecasted complaints for <b>{prediction[0].strftime('%B %Y')}</b> is <b>{prediction[1]} cases</b>.
        </div>
        """, unsafe_allow_html=True)
        st.plotly_chart(chart_prediction(monthly_df, prediction), use_container_width=True, theme=None)
    else:
        st.info("Insufficient data for time-series forecasting.")

    st.markdown('<div class="section-header">📅 Historical Trend</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_monthly_trend(df), use_container_width=True, theme=None)

# ─────────────────────────────────────────────
# TAB 5: ALERTS & DECISIONS
# ─────────────────────────────────────────────
with tab5:
    col_alert, col_dec = st.columns([1, 1])
    
    with col_alert:
        st.markdown('<div class="section-header">🚨 System Alerts</div>', unsafe_allow_html=True)
        alerts_df = get_emergency_alerts(df)
        if alerts_df.empty:
            st.success("No active emergency alerts.")
        else:
            for _, row in alerts_df.head(10).iterrows():
                st.markdown(f"""
                <div class="alert-card">
                    <b>{row['complaint_id']}</b>: {row['issue_type']} in {row['area']}<br>
                    <small>High Severity Pending since {pd.Timestamp(row['date']).strftime('%d %b')}</small>
                </div>
                """, unsafe_allow_html=True)
                
    with col_dec:
        st.markdown('<div class="section-header">🎯 Recommended Actions</div>', unsafe_allow_html=True)
        recs = generate_recommendations(df)
        for r in recs:
            border_color = "#EF4444" if r['level'] == "Critical" else ("#F59E0B" if r['level'] == "High" else "#6366F1")
            st.markdown(f"""
            <div class="recommendation-card" style="border-left: 4px solid {border_color};">
                <b style="color:{border_color}">{r['title']}</b><br>
                {r['action']}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    
    cexp1, cexp2 = st.columns([3, 1])
    with cexp1:
        st.markdown('<div class="section-header">🔎 Raw Data Explorer</div>', unsafe_allow_html=True)
    with cexp2:
        st.markdown('<div style="margin-top:1.8rem;"></div>', unsafe_allow_html=True)
        st.download_button(
            label="💾 Export Filtered Data",
            data=df_to_csv_bytes(df),
            file_name=f"pmc_filtered_data_{date.today()}.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.dataframe(df, use_container_width=True, hide_index=True)
    
    st.markdown("""
        <div style="text-align: center; color: #475569; font-size: 0.8rem; margin-top: 3rem; padding: 2rem; border-top: 1px solid rgba(148,163,184,0.1);">
            <b>Pune Municipal Corporation · Advanced Decision Support System</b><br>
            Developed for City Administration & Performance Monitoring<br>
            © 2024 PMC IT Department 
        </div>
    """, unsafe_allow_html=True)
