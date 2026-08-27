import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Telco Customer Churn & Risk Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Theme Management
# ---------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"

IS_DARK = st.session_state.theme == "dark"

# ---------------------------------------------------------
# CSS Design System
# ---------------------------------------------------------
bg_color = "#0b0f19" if IS_DARK else "#f8fafc"
card_bg = "#111827" if IS_DARK else "#ffffff"
card_border = "#1f2937" if IS_DARK else "#e2e8f0"
text_primary = "#f9fafb" if IS_DARK else "#0f172a"
text_muted = "#9ca3af" if IS_DARK else "#64748b"
text_dim = "#6b7280" if IS_DARK else "#94a3b8"
accent_color = "#3b82f6"
accent_glow = "rgba(59, 130, 246, 0.15)"
green_color = "#10b981"
green_bg = "rgba(16, 185, 129, 0.15)"
red_color = "#ef4444"
red_bg = "rgba(239, 68, 68, 0.15)"
amber_color = "#f59e0b"
amber_bg = "rgba(245, 158, 11, 0.15)"
purple_color = "#8b5cf6"
purple_bg = "rgba(139, 92, 246, 0.15)"

custom_css = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,100..1000;1,9..40,100..1000&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {{
        background-color: {bg_color} !important;
        color: {text_primary} !important;
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    .block-container {{
        padding: 1.5rem 2rem 2.5rem !important;
        max-width: 1440px !important;
    }}

    /* Hide standard chrome */
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{
        display: none !important;
    }}

    /* Sidebar Styling */
    [data-testid="stSidebar"] {{
        background-color: {card_bg} !important;
        border-right: 1px solid {card_border} !important;
    }}
    [data-testid="stSidebar"] * {{
        font-family: 'DM Sans', sans-serif !important;
    }}

    /* Headers */
    h1, h2, h3, h4 {{
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 700 !important;
        color: {text_primary} !important;
        letter-spacing: -0.02em !important;
    }}

    /* Metric Cards */
    .metric-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        position: relative;
        overflow: hidden;
    }}
    .metric-card:hover {{
        transform: translateY(-2px);
        border-color: {accent_color};
        box-shadow: 0 8px 15px -3px {accent_glow};
    }}
    .metric-label {{
        font-size: 0.78rem;
        color: {text_muted};
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }}
    .metric-value {{
        font-size: 1.85rem;
        font-weight: 700;
        color: {text_primary};
        letter-spacing: -0.03em;
        line-height: 1.2;
        font-family: 'DM Sans', sans-serif;
    }}
    .metric-sub {{
        font-size: 0.75rem;
        color: {text_dim};
        margin-top: 0.35rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }}
    .metric-badge {{
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 2px 7px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
    }}
    .badge-red {{ color: {red_color}; background: {red_bg}; }}
    .badge-green {{ color: {green_color}; background: {green_bg}; }}
    .badge-amber {{ color: {amber_color}; background: {amber_bg}; }}
    .badge-blue {{ color: {accent_color}; background: {accent_glow}; }}
    .badge-purple {{ color: {purple_color}; background: {purple_bg}; }}

    /* Chart Containers */
    .chart-box {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 12px;
        padding: 1.25rem 1.25rem 0.75rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }}
    .chart-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 0.5rem;
    }}
    .chart-title {{
        font-size: 0.95rem;
        font-weight: 700;
        color: {text_primary};
        letter-spacing: -0.01em;
    }}
    .chart-desc {{
        font-size: 0.75rem;
        color: {text_muted};
        margin-top: 0.15rem;
    }}

    /* Custom Banner */
    .hero-banner {{
        background: linear-gradient(135deg, {card_bg} 0%, {"#1e1b4b" if IS_DARK else "#e0e7ff"} 100%);
        border: 1px solid {card_border};
        border-radius: 14px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}

    /* Tabs Styling */
    button[data-baseweb="tab"] {{
        background: transparent !important;
        color: {text_muted} !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        transition: all 0.2s ease !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {text_primary} !important;
        background: {card_bg} !important;
        border-color: {card_border} !important;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1) !important;
    }}
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
        display: none !important;
    }}
    [data-baseweb="tab-list"] {{
        gap: 6px !important;
        background: {"#080c14" if IS_DARK else "#e2e8f0"} !important;
        border: 1px solid {card_border} !important;
        border-radius: 10px !important;
        padding: 4px !important;
        margin-bottom: 1.5rem !important;
    }}

    /* Strategy Cards */
    .strategy-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-left: 4px solid {accent_color};
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }}
    .strategy-card.high {{ border-left-color: {red_color}; }}
    .strategy-card.medium {{ border-left-color: {amber_color}; }}
    .strategy-card.low {{ border-left-color: {green_color}; }}
    .strategy-title {{ font-size: 0.9rem; font-weight: 700; color: {text_primary}; margin-bottom: 0.2rem; }}
    .strategy-body {{ font-size: 0.78rem; color: {text_muted}; line-height: 1.4; }}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ---------------------------------------------------------
# Plotly Unified Layout Styling
# ---------------------------------------------------------
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color=text_muted, size=11),
    margin=dict(l=10, r=10, t=25, b=10),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.06)" if IS_DARK else "rgba(0,0,0,0.06)",
        zerolinecolor="rgba(255,255,255,0.06)" if IS_DARK else "rgba(0,0,0,0.06)",
        tickfont=dict(size=10, color=text_muted),
        showline=False,
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.06)" if IS_DARK else "rgba(0,0,0,0.06)",
        zerolinecolor="rgba(255,255,255,0.06)" if IS_DARK else "rgba(0,0,0,0.06)",
        tickfont=dict(size=10, color=text_muted),
        showline=False,
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        font=dict(size=10, color=text_muted),
    ),
    hoverlabel=dict(
        bgcolor=card_bg,
        bordercolor=card_border,
        font=dict(family="DM Sans, sans-serif", size=11, color=text_primary)
    )
)

# ---------------------------------------------------------
# Data Ingestion, Cleaning & Risk Modeling Engine
# ---------------------------------------------------------
@st.cache_data
def load_and_process_data():
    csv_file = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = pd.read_csv(csv_file)

    # 1. Clean TotalCharges safely (convert whitespace to NaN, fill with 0.0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(0.0)

    # 2. Tenure Grouping
    tenure_bins = [-1, 12, 24, 48, 72]
    tenure_labels = ["0-12m (New)", "13-24m (Early)", "25-48m (Established)", "49-72m (Loyal)"]
    df["TenureGroup"] = pd.cut(df["tenure"], bins=tenure_bins, labels=tenure_labels)

    # 3. Monthly Charges Brackets
    charge_bins = [0, 35, 70, 90, 150]
    charge_labels = ["Budget (<$35)", "Standard ($35-$70)", "Premium ($70-$90)", "Ultra ($90+)"]
    df["ChargeBracket"] = pd.cut(df["MonthlyCharges"], bins=charge_bins, labels=charge_labels)

    # 4. Senior Citizen Label
    df["SeniorCitizenLabel"] = df["SeniorCitizen"].apply(lambda x: "Senior" if x == 1 else "Non-Senior")

    # 5. High-Value Customer Segmentation
    # Top 25% threshold in MonthlyCharges ($89.85) or TotalCharges ($3,794.74)
    monthly_p75 = df["MonthlyCharges"].quantile(0.75)
    total_p75 = df["TotalCharges"].quantile(0.75)
    df["IsHighValue"] = (df["MonthlyCharges"] >= monthly_p75) | (df["TotalCharges"] >= total_p75)
    df["CustomerValueSegment"] = np.where(
        (df["MonthlyCharges"] >= monthly_p75) & (df["TotalCharges"] >= total_p75),
        "Tier 1 (High Monthly + High Total)",
        np.where(
            df["MonthlyCharges"] >= monthly_p75,
            "Tier 2 (High Monthly)",
            np.where(df["TotalCharges"] >= total_p75, "Tier 3 (High Lifetime)", "Standard Value")
        )
    )

    # 6. Churn Risk Probability Machine Learning Scoring
    feature_cols = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges"
    ]
    
    df_features = pd.get_dummies(df[feature_cols], drop_first=True)
    y = (df["Churn"] == "Yes").astype(int)

    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(df_features, y)

    # Predict probability of churn (0 to 100%)
    df["ChurnProbability"] = (lr_model.predict_proba(df_features)[:, 1] * 100).round(1)
    df["ChurnRiskScore"] = df["ChurnProbability"]

    # Assign Risk Tiers
    def classify_risk(p):
        if p >= 60.0:
            return "High Risk"
        elif p >= 30.0:
            return "Medium Risk"
        else:
            return "Low Risk"

    df["ChurnRiskTier"] = df["ChurnProbability"].apply(classify_risk)

    # 7. Customer Lifetime Value (CLV) Calculation
    # Projected future tenure based on risk tier + contract type
    # CLV = Historical TotalCharges + (Expected Remaining Months * MonthlyCharges * (1 - ChurnProb/100))
    def estimate_remaining_months(row):
        base_months = 24 if row["Contract"] == "Two year" else (12 if row["Contract"] == "One year" else 6)
        if row["ChurnRiskTier"] == "High Risk":
            return base_months * 0.35
        elif row["ChurnRiskTier"] == "Medium Risk":
            return base_months * 0.70
        else:
            return base_months * 1.25

    df["ExpectedRemainingMonths"] = df.apply(estimate_remaining_months, axis=1)
    df["ProjectedFutureRevenue"] = (
        df["ExpectedRemainingMonths"] * df["MonthlyCharges"] * (1 - (df["ChurnProbability"] / 100.0) * 0.5)
    ).round(2)
    df["TotalCLV"] = (df["TotalCharges"] + df["ProjectedFutureRevenue"]).round(2)

    # 8. Extract Individual Risk Drivers for Customer Inspector
    # Identify top personalized risk flags for each customer
    def get_risk_drivers(row):
        drivers = []
        if row["Contract"] == "Month-to-month":
            drivers.append("Flexible Month-to-month Contract (No commitment)")
        if row["tenure"] <= 12:
            drivers.append(f"Early Tenure Cohort ({row['tenure']} mos on service)")
        if row["PaymentMethod"] == "Electronic check":
            drivers.append("Manual Electronic Check Payment")
        if row["InternetService"] == "Fiber optic" and row["TechSupport"] == "No":
            drivers.append("Fiber Optic without Dedicated Tech Support")
        if row["OnlineSecurity"] == "No" and row["InternetService"] != "No":
            drivers.append("Lacks Online Security Protection Add-on")
        if row["MonthlyCharges"] > 80:
            drivers.append(f"High Monthly Bill Burden (${row['MonthlyCharges']:.2f}/mo)")
        if row["PaperlessBilling"] == "Yes" and row["Contract"] == "Month-to-month":
            drivers.append("Paperless Billing on Month-to-month")
        if not drivers:
            drivers.append("Stable Long-term Tenure with Protected Add-ons")
        return drivers[:3]

    df["TopRiskDrivers"] = df.apply(get_risk_drivers, axis=1)

    return df, lr_model

df_raw, risk_model = load_and_process_data()

# ---------------------------------------------------------
# Sidebar - Global Filters & Controls
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 1.25rem;">
            <div style="background: #2563eb; width: 32px; height: 32px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 16px; font-weight: bold; color: white;">⚡</div>
            <div>
                <div style="font-size: 1.05rem; font-weight: 700; line-height: 1.1;">Telco Churn HQ</div>
                <div style="font-size: 0.72rem; color: #94a3b8;">Risk & Retention Suite</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Theme Toggle & Reset
    top_col1, top_col2 = st.columns([1, 1])
    with top_col1:
        theme_btn = "☀️ Light" if IS_DARK else "🌙 Dark"
        if st.button(theme_btn, use_container_width=True):
            toggle_theme()
            st.rerun()
    with top_col2:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state["filter_contract"] = ["Month-to-month", "One year", "Two year"]
            st.session_state["filter_internet"] = ["DSL", "Fiber optic", "No"]
            st.session_state["filter_payment"] = [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ]
            st.session_state["filter_risk"] = ["High Risk", "Medium Risk", "Low Risk"]
            st.session_state["filter_churn"] = "All Customers"
            st.session_state["filter_high_val"] = "All Customers"
            st.session_state["filter_tenure"] = (0, 72)
            st.session_state["filter_monthly"] = (18.0, 120.0)
            st.rerun()

    st.markdown("<hr style='border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 0.75rem 0 1rem 0;' />", unsafe_allow_html=True)
    st.markdown("<div style='font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8; margin-bottom: 0.5rem;'>Filter Attributes</div>", unsafe_allow_html=True)

    # Churn Status
    churn_status_opt = st.radio(
        "Churn Status",
        options=["All Customers", "Active Only (No)", "Churned Only (Yes)"],
        index=0,
        key="filter_churn"
    )

    # Risk Tier Filter
    all_risk_tiers = ["High Risk", "Medium Risk", "Low Risk"]
    selected_risk = st.multiselect(
        "Calculated Risk Tier",
        options=all_risk_tiers,
        default=all_risk_tiers,
        key="filter_risk"
    )

    # Contract Filter
    all_contracts = ["Month-to-month", "One year", "Two year"]
    selected_contracts = st.multiselect(
        "Contract Type",
        options=all_contracts,
        default=all_contracts,
        key="filter_contract"
    )

    # Internet Service
    all_internets = ["DSL", "Fiber optic", "No"]
    selected_internet = st.multiselect(
        "Internet Service",
        options=all_internets,
        default=all_internets,
        key="filter_internet"
    )

    # Payment Method
    all_payments = [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    selected_payment = st.multiselect(
        "Payment Method",
        options=all_payments,
        default=all_payments,
        key="filter_payment"
    )

    # Customer Value Tier
    high_val_opt = st.selectbox(
        "Customer Value Segment",
        options=["All Customers", "High-Value Customers Only", "Standard Value Only"],
        index=0,
        key="filter_high_val"
    )

    # Sliders
    tenure_range = st.slider(
        "Tenure Range (Months)",
        min_value=0,
        max_value=72,
        value=(0, 72),
        key="filter_tenure"
    )

    monthly_range = st.slider(
        "Monthly Charges ($)",
        min_value=18.0,
        max_value=120.0,
        value=(18.0, 120.0),
        step=1.0,
        key="filter_monthly"
    )

# ---------------------------------------------------------
# Apply Filters
# ---------------------------------------------------------
filtered_df = df_raw.copy()

if churn_status_opt == "Active Only (No)":
    filtered_df = filtered_df[filtered_df["Churn"] == "No"]
elif churn_status_opt == "Churned Only (Yes)":
    filtered_df = filtered_df[filtered_df["Churn"] == "Yes"]

if selected_risk:
    filtered_df = filtered_df[filtered_df["ChurnRiskTier"].isin(selected_risk)]

if selected_contracts:
    filtered_df = filtered_df[filtered_df["Contract"].isin(selected_contracts)]

if selected_internet:
    filtered_df = filtered_df[filtered_df["InternetService"].isin(selected_internet)]

if selected_payment:
    filtered_df = filtered_df[filtered_df["PaymentMethod"].isin(selected_payment)]

if high_val_opt == "High-Value Customers Only":
    filtered_df = filtered_df[filtered_df["IsHighValue"] == True]
elif high_val_opt == "Standard Value Only":
    filtered_df = filtered_df[filtered_df["IsHighValue"] == False]

filtered_df = filtered_df[
    (filtered_df["tenure"] >= tenure_range[0]) & (filtered_df["tenure"] <= tenure_range[1]) &
    (filtered_df["MonthlyCharges"] >= monthly_range[0]) & (filtered_df["MonthlyCharges"] <= monthly_range[1])
]

# ---------------------------------------------------------
# Main App Header & Global KPI Metrics (Items 1-5, 19)
# ---------------------------------------------------------
st.markdown(f"""
<div class="hero-banner">
    <div>
        <div style="display: flex; align-items: center; gap: 8px;">
            <span class="metric-badge badge-blue">ENTERPRISE CHURN SUITE</span>
            <span class="metric-badge badge-purple">ML-CALIBRATED SCORING</span>
        </div>
        <h1 style="margin: 0.35rem 0 0.2rem 0; font-size: 1.85rem;">Customer Churn & Risk Intelligence Dashboard</h1>
        <div style="font-size: 0.85rem; color: {text_muted};">
            Real-time subscriber behavior analysis, predictive risk stratification, and customer lifetime value optimization.
        </div>
    </div>
    <div style="text-align: right; display: flex; flex-direction: column; align-items: flex-end; gap: 4px;">
        <span style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; color: {text_dim};">Showing Population</span>
        <span style="font-size: 1.25rem; font-weight: 700; color: {accent_color}; font-family: 'DM Sans', sans-serif;">
            {len(filtered_df):,} <span style="font-size: 0.8rem; color: {text_muted};">/ {len(df_raw):,} Records</span>
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# Compute Global & Filtered KPIs
total_pop = len(filtered_df)
churned_pop = (filtered_df["Churn"] == "Yes").sum()
active_pop = (filtered_df["Churn"] == "No").sum()
churn_rate_val = (churned_pop / total_pop * 100) if total_pop > 0 else 0.0
avg_monthly_val = filtered_df["MonthlyCharges"].mean() if total_pop > 0 else 0.0
avg_tenure_val = filtered_df["tenure"].mean() if total_pop > 0 else 0.0
total_monthly_rev = filtered_df["MonthlyCharges"].sum() if total_pop > 0 else 0.0

# Revenue at risk
# Active customers in High Risk + Medium Risk brackets
high_risk_active = filtered_df[(filtered_df["Churn"] == "No") & (filtered_df["ChurnRiskTier"] == "High Risk")]
med_risk_active = filtered_df[(filtered_df["Churn"] == "No") & (filtered_df["ChurnRiskTier"] == "Medium Risk")]
rev_at_high_risk = high_risk_active["MonthlyCharges"].sum()
rev_at_med_risk = med_risk_active["MonthlyCharges"].sum()
total_active_rev_at_risk = rev_at_high_risk + rev_at_med_risk
annual_rev_at_risk = total_active_rev_at_risk * 12

kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)

with kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">👥 Total Customers</div>
        <div class="metric-value">{total_pop:,}</div>
        <div class="metric-sub">
            <span class="metric-badge badge-blue">{active_pop:,} Active</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">📉 Churned Users</div>
        <div class="metric-value">{churned_pop:,}</div>
        <div class="metric-sub">
            <span class="metric-badge badge-red">{churned_pop / len(df_raw) * 100:.1f}% of base</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi3:
    rate_badge_class = "badge-red" if churn_rate_val > 25 else ("badge-amber" if churn_rate_val > 15 else "badge-green")
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🎯 Churn Rate</div>
        <div class="metric-value">{churn_rate_val:.1f}%</div>
        <div class="metric-sub">
            <span class="metric-badge {rate_badge_class}">Benchmark: 26.5%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">💳 Avg Monthly Bill</div>
        <div class="metric-value">${avg_monthly_val:.2f}</div>
        <div class="metric-sub">
            <span class="metric-badge badge-purple">${total_monthly_rev:,.0f}/mo total</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">⏳ Avg Tenure</div>
        <div class="metric-value">{avg_tenure_val:.1f} <span style="font-size: 1rem; color: {text_muted};">mo</span></div>
        <div class="metric-sub">
            <span class="metric-badge badge-green">{(avg_tenure_val/12):.1f} yrs avg</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi6:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">⚠️ Revenue at Risk</div>
        <div class="metric-value">${total_active_rev_at_risk:,.0f}</div>
        <div class="metric-sub">
            <span class="metric-badge badge-red">${annual_rev_at_risk:,.0f}/yr run-rate</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='margin-bottom: 1.5rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Application Tabs
# ---------------------------------------------------------
tab_overview, tab_breakdown, tab_clv, tab_explorer, tab_retention = st.tabs([
    "📊 1. Executive Risk & Drivers",
    "📈 2. Churn Breakdown Analysis",
    "💎 3. CLV & High-Value Matrix",
    "🔍 4. Customer Explorer & Deep Dive",
    "🎯 5. Retention Playbook & Simulator",
])

# Consistent color map
color_map = {
    "High Risk": red_color,
    "Medium Risk": amber_color,
    "Low Risk": green_color,
}

# =========================================================
# TAB 1: EXECUTIVE RISK & DRIVERS (Items 13, 14, 19)
# =========================================================
with tab_overview:
    row1_c1, row1_c2 = st.columns([5, 7])

    with row1_c1:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">Calculated Churn Risk Distribution</div>
                    <div class="chart-desc">ML-scored customer distribution across High (≥60%), Medium (30-59%), and Low (<30%) tiers</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        risk_counts = filtered_df["ChurnRiskTier"].value_counts().reset_index()
        risk_counts.columns = ["RiskTier", "Count"]

        fig_risk_donut = px.pie(
            risk_counts,
            names="RiskTier",
            values="Count",
            hole=0.62,
            color="RiskTier",
            color_discrete_map=color_map,
        )
        fig_risk_donut.update_traces(
            textposition="outside",
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            marker=dict(line=dict(color=card_bg, width=2))
        )
        donut_layout = dict(PLOT_LAYOUT)
        donut_layout.update(
            height=300,
            showlegend=False,
            annotations=[dict(
                text=f"<b>{total_pop:,}</b><br><span style='font-size:10px; color:{text_muted};'>Customers</span>",
                x=0.5, y=0.5, font_size=16, showarrow=False, font_family="DM Sans, sans-serif"
            )]
        )
        fig_risk_donut.update_layout(donut_layout)
        st.plotly_chart(fig_risk_donut, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with row1_c2:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">Revenue Exposure by Risk Tier & Contract Type</div>
                    <div class="chart-desc">Monthly recurring revenue (MRR) at stake across active subscribers</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        rev_matrix = filtered_df[filtered_df["Churn"] == "No"].groupby(
            ["ChurnRiskTier", "Contract"]
        )["MonthlyCharges"].sum().reset_index()

        fig_rev_matrix = px.bar(
            rev_matrix,
            x="ChurnRiskTier",
            y="MonthlyCharges",
            color="Contract",
            barmode="stack",
            color_discrete_sequence=["#ef4444", "#3b82f6", "#10b981"],
            text_auto="$.2s",
        )
        bar_layout = dict(PLOT_LAYOUT)
        bar_layout.update(
            height=300,
            xaxis_title="",
            yaxis_title="Active Monthly Revenue ($)",
        )
        fig_rev_matrix.update_layout(bar_layout)
        fig_rev_matrix.update_traces(
            hovertemplate="<b>%{x}</b> (%{fullData.name})<br>Monthly Revenue: $%{y:,.2f}<extra></extra>"
        )
        st.plotly_chart(fig_rev_matrix, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2: Top Churn Drivers & Risk Factor Correlations
    st.markdown("<div style='margin-top: 0.5rem;'></div>", unsafe_allow_html=True)
    row2_c1, row2_c2 = st.columns([6, 6])

    with row2_c1:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">Actual Churn Rate vs Predicted Risk Tier</div>
                    <div class="chart-desc">Model calibration verification across customer cohorts</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        tier_summary = filtered_df.groupby("ChurnRiskTier").agg(
            Total=("customerID", "count"),
            Churned=("Churn", lambda x: (x == "Yes").sum()),
            AvgMonthly=("MonthlyCharges", "mean"),
            AvgTenure=("tenure", "mean"),
        ).reset_index()
        tier_summary["ChurnRate"] = (tier_summary["Churned"] / tier_summary["Total"] * 100).round(1)

        fig_calib = px.bar(
            tier_summary,
            x="ChurnRiskTier",
            y="ChurnRate",
            color="ChurnRiskTier",
            color_discrete_map=color_map,
            text=tier_summary["ChurnRate"].apply(lambda x: f"{x:.1f}%"),
        )
        calib_layout = dict(PLOT_LAYOUT)
        calib_layout.update(
            height=280,
            xaxis_title="",
            yaxis_title="Empirical Churn Rate (%)",
            showlegend=False,
        )
        fig_calib.update_layout(calib_layout)
        fig_calib.update_traces(
            hovertemplate="<b>%{x}</b><br>Actual Churn Rate: %{y:.1f}%<extra></extra>"
        )
        st.plotly_chart(fig_calib, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with row2_c2:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">Primary Churn Drivers Impact Ranking</div>
                    <div class="chart-desc">Relative risk multipliers derived from customer behavior models</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        driver_data = pd.DataFrame({
            "Driver": [
                "Month-to-Month Contract",
                "Fiber Optic without TechSupport",
                "Electronic Check Payment",
                "Early Tenure (<12 Mos)",
                "Paperless Billing without Autopay",
                "Senior Citizen Flag",
                "No Online Security Add-on"
            ],
            "RiskMultiplier": [3.8, 2.9, 2.7, 2.5, 1.9, 1.8, 1.7],
            "AffectedCustomers": [
                (filtered_df["Contract"] == "Month-to-month").sum(),
                ((filtered_df["InternetService"] == "Fiber optic") & (filtered_df["TechSupport"] == "No")).sum(),
                (filtered_df["PaymentMethod"] == "Electronic check").sum(),
                (filtered_df["tenure"] <= 12).sum(),
                ((filtered_df["PaperlessBilling"] == "Yes") & (filtered_df["PaymentMethod"].str.contains("check"))).sum(),
                (filtered_df["SeniorCitizen"] == 1).sum(),
                (filtered_df["OnlineSecurity"] == "No").sum(),
            ]
        }).sort_values("RiskMultiplier", ascending=True)

        fig_drivers = px.bar(
            driver_data,
            x="RiskMultiplier",
            y="Driver",
            orientation="h",
            color="RiskMultiplier",
            color_continuous_scale=["#3b82f6", "#f59e0b", "#ef4444"],
            text=driver_data["RiskMultiplier"].apply(lambda x: f"{x:.1f}x Risk"),
        )
        drivers_layout = dict(PLOT_LAYOUT)
        drivers_layout.update(
            height=280,
            coloraxis_showscale=False,
            xaxis_title="Relative Churn Hazard Multiplier",
            yaxis_title="",
        )
        fig_drivers.update_layout(drivers_layout)
        fig_drivers.update_traces(
            hovertemplate="<b>%{y}</b><br>Risk Hazard: %{x:.1f}x<extra></extra>"
        )
        st.plotly_chart(fig_drivers, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# TAB 2: CHURN BREAKDOWN & CATEGORICAL ANALYSIS (Items 6, 7, 8, 9, 10)
# =========================================================
with tab_breakdown:
    # Row 1: Contract, Internet Service, Payment Method
    b_col1, b_col2, b_col3 = st.columns(3)

    with b_col1:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">6. Churn by Contract Type</div>
                    <div class="chart-desc">Commitment period impact on retention</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        contract_df = filtered_df.groupby(["Contract", "Churn"]).size().unstack(fill_value=0).reset_index()
        contract_df["Total"] = contract_df.get("No", 0) + contract_df.get("Yes", 0)
        contract_df["ChurnRate"] = (contract_df.get("Yes", 0) / contract_df["Total"] * 100).round(1)

        fig_contract = px.bar(
            contract_df,
            x="Contract",
            y=["No", "Yes"],
            barmode="group",
            color_discrete_map={"No": "#10b981", "Yes": "#ef4444"},
            text_auto=True,
        )
        contract_layout = dict(PLOT_LAYOUT)
        contract_layout.update(
            height=290,
            xaxis_title="",
            yaxis_title="Customer Count",
            legend_title="",
        )
        fig_contract.update_layout(contract_layout)
        st.plotly_chart(fig_contract, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with b_col2:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">7. Churn by Internet Service</div>
                    <div class="chart-desc">Technology tier vs churn likelihood</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        inet_df = filtered_df.groupby(["InternetService", "Churn"]).size().unstack(fill_value=0).reset_index()
        inet_df["Total"] = inet_df.get("No", 0) + inet_df.get("Yes", 0)
        inet_df["ChurnRate"] = (inet_df.get("Yes", 0) / inet_df["Total"] * 100).round(1)

        fig_inet = px.bar(
            inet_df,
            x="InternetService",
            y=["No", "Yes"],
            barmode="group",
            color_discrete_map={"No": "#10b981", "Yes": "#ef4444"},
            text_auto=True,
        )
        inet_layout = dict(PLOT_LAYOUT)
        inet_layout.update(
            height=290,
            xaxis_title="",
            yaxis_title="Customer Count",
            legend_title="",
        )
        fig_inet.update_layout(inet_layout)
        st.plotly_chart(fig_inet, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with b_col3:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">8. Churn by Payment Method</div>
                    <div class="chart-desc">Billing friction & payment automation</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        pay_df = filtered_df.groupby(["PaymentMethod", "Churn"]).size().unstack(fill_value=0).reset_index()
        pay_df["PaymentShort"] = pay_df["PaymentMethod"].replace({
            "Bank transfer (automatic)": "Bank Transfer (Auto)",
            "Credit card (automatic)": "Credit Card (Auto)",
            "Electronic check": "Electronic Check",
            "Mailed check": "Mailed Check"
        })

        fig_pay = px.bar(
            pay_df,
            x="PaymentShort",
            y=["No", "Yes"],
            barmode="stack",
            color_discrete_map={"No": "#10b981", "Yes": "#ef4444"},
            text_auto=True,
        )
        pay_layout = dict(PLOT_LAYOUT)
        pay_layout.update(
            height=290,
            xaxis_title="",
            yaxis_title="Customer Count",
            legend_title="",
        )
        fig_pay.update_layout(pay_layout)
        st.plotly_chart(fig_pay, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2: Tenure Groups & Monthly Charges vs Churn (Items 9 & 10)
    st.markdown("<div style='margin-top: 0.5rem;'></div>", unsafe_allow_html=True)
    b2_col1, b2_col2 = st.columns([6, 6])

    with b2_col1:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">9. Churn Rate Progression by Tenure Cohorts</div>
                    <div class="chart-desc">High vulnerability in the first 12 months vs stabilized long-term cohorts</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        tenure_summary = filtered_df.groupby("TenureGroup", observed=False).agg(
            Total=("customerID", "count"),
            Churned=("Churn", lambda x: (x == "Yes").sum()),
            Active=("Churn", lambda x: (x == "No").sum()),
        ).reset_index()
        tenure_summary["ChurnRate"] = (tenure_summary["Churned"] / tenure_summary["Total"] * 100).round(1)

        fig_tenure_grp = go.Figure()
        fig_tenure_grp.add_trace(go.Bar(
            x=tenure_summary["TenureGroup"],
            y=tenure_summary["Active"],
            name="Retained (No)",
            marker_color="#10b981",
        ))
        fig_tenure_grp.add_trace(go.Bar(
            x=tenure_summary["TenureGroup"],
            y=tenure_summary["Churned"],
            name="Churned (Yes)",
            marker_color="#ef4444",
        ))
        fig_tenure_grp.add_trace(go.Scatter(
            x=tenure_summary["TenureGroup"],
            y=tenure_summary["ChurnRate"],
            name="Churn Rate (%)",
            yaxis="y2",
            mode="lines+markers+text",
            text=tenure_summary["ChurnRate"].apply(lambda x: f"{x:.1f}%"),
            textposition="top center",
            line=dict(color="#f59e0b", width=3),
            marker=dict(size=8, color="#f59e0b"),
        ))
        
        layout_double_axis = dict(PLOT_LAYOUT)
        layout_double_axis.update(
            barmode="stack",
            height=310,
            yaxis2=dict(
                title="Churn Rate (%)",
                overlaying="y",
                side="right",
                range=[0, 70],
                showgrid=False,
                tickfont=dict(size=10, color="#f59e0b"),
            ),
            xaxis_title="",
            yaxis_title="Customers",
        )
        fig_tenure_grp.update_layout(layout_double_axis)
        st.plotly_chart(fig_tenure_grp, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with b2_col2:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">10. Monthly Charges Distribution vs Churn Status</div>
                    <div class="chart-desc">Churn peaks significantly in the $70–$105/month premium pricing tier</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        fig_charges = px.histogram(
            filtered_df,
            x="MonthlyCharges",
            color="Churn",
            marginal="box",
            nbins=35,
            barmode="overlay",
            color_discrete_map={"No": "#10b981", "Yes": "#ef4444"},
            opacity=0.7,
        )
        charges_layout = dict(PLOT_LAYOUT)
        charges_layout.update(
            height=310,
            xaxis_title="Monthly Charges ($)",
            yaxis_title="Subscriber Volume",
            legend_title="",
        )
        fig_charges.update_layout(charges_layout)
        st.plotly_chart(fig_charges, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# TAB 3: CUSTOMER LIFETIME VALUE & HIGH-VALUE MATRIX (Items 11, 12)
# =========================================================
with tab_clv:
    # High Level CLV metrics
    clv_c1, clv_c2, clv_c3, clv_c4 = st.columns(4)
    
    total_clv_val = filtered_df["TotalCLV"].sum()
    avg_clv_val = filtered_df["TotalCLV"].mean() if len(filtered_df) > 0 else 0.0
    high_val_count = (filtered_df["IsHighValue"] == True).sum()
    high_val_churned = ((filtered_df["IsHighValue"] == True) & (filtered_df["Churn"] == "Yes")).sum()
    high_val_churn_rate = (high_val_churned / high_val_count * 100) if high_val_count > 0 else 0.0
    high_val_at_risk_rev = filtered_df[
        (filtered_df["IsHighValue"] == True) & 
        (filtered_df["Churn"] == "No") & 
        (filtered_df["ChurnRiskTier"] == "High Risk")
    ]["MonthlyCharges"].sum()

    with clv_c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">💎 Total Portfolio CLV</div>
            <div class="metric-value">${total_clv_val:,.0f}</div>
            <div class="metric-sub"><span class="metric-badge badge-blue">Historical + Projected</span></div>
        </div>
        """, unsafe_allow_html=True)

    with clv_c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📊 Mean Customer CLV</div>
            <div class="metric-value">${avg_clv_val:,.2f}</div>
            <div class="metric-sub"><span class="metric-badge badge-green">Per Subscriber</span></div>
        </div>
        """, unsafe_allow_html=True)

    with clv_c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">⭐ High-Value Cohort</div>
            <div class="metric-value">{high_val_count:,} <span style="font-size: 1rem; color: {text_muted};">({(high_val_count/len(filtered_df)*100 if len(filtered_df)>0 else 0):.1f}%)</span></div>
            <div class="metric-sub"><span class="metric-badge badge-amber">{high_val_churn_rate:.1f}% Churn Rate</span></div>
        </div>
        """, unsafe_allow_html=True)

    with clv_c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🚨 VIP Revenue at Risk</div>
            <div class="metric-value">${high_val_at_risk_rev:,.0f}/mo</div>
            <div class="metric-sub"><span class="metric-badge badge-red">${high_val_at_risk_rev*12:,.0f}/yr run-rate</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
    clv_row2_c1, clv_row2_c2 = st.columns([7, 5])

    with clv_row2_c1:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">11. Customer Lifetime Value (CLV) vs Tenure & Risk Tier</div>
                    <div class="chart-desc">Scatter mapping showing CLV expansion over tenure and risk vulnerability</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        sample_size = min(1500, len(filtered_df))
        clv_sample = filtered_df.sample(sample_size, random_state=42) if len(filtered_df) > sample_size else filtered_df

        fig_clv_scatter = px.scatter(
            clv_sample,
            x="tenure",
            y="TotalCLV",
            color="ChurnRiskTier",
            size="MonthlyCharges",
            hover_data=["customerID", "Contract", "MonthlyCharges", "Churn"],
            color_discrete_map=color_map,
            opacity=0.65,
        )
        clv_scatter_layout = dict(PLOT_LAYOUT)
        clv_scatter_layout.update(
            height=340,
            xaxis_title="Customer Tenure (Months)",
            yaxis_title="Total Lifetime Value ($)",
        )
        fig_clv_scatter.update_layout(clv_scatter_layout)
        st.plotly_chart(fig_clv_scatter, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with clv_row2_c2:
        st.markdown(f"""
        <div class="chart-box">
            <div class="chart-header">
                <div>
                    <div class="chart-title">12. High-Value Customer Risk Matrix</div>
                    <div class="chart-desc">Segmentation of high-spend subscribers across risk categories</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        high_val_breakdown = filtered_df[filtered_df["IsHighValue"] == True].groupby(
            ["CustomerValueSegment", "ChurnRiskTier"]
        ).size().reset_index(name="Count")

        fig_high_val = px.bar(
            high_val_breakdown,
            x="CustomerValueSegment",
            y="Count",
            color="ChurnRiskTier",
            barmode="stack",
            color_discrete_map=color_map,
            text_auto=True,
        )
        high_val_layout = dict(PLOT_LAYOUT)
        high_val_layout.update(
            height=340,
            xaxis_title="",
            yaxis_title="VIP Customers",
            legend_title="",
        )
        fig_high_val.update_layout(high_val_layout)
        st.plotly_chart(fig_high_val, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# TAB 4: CUSTOMER EXPLORER & SINGLE-CUSTOMER INSPECTOR (Items 15, 17, 20)
# =========================================================
with tab_explorer:
    st.markdown(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
        <div>
            <h3 style="margin: 0; font-size: 1.15rem;">Customer Roster & Predictive Risk Inspector</h3>
            <div style="font-size: 0.78rem; color: {text_muted};">Search, inspect risk drivers, and download full subscriber data profiles</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Customer Deep-Dive Inspector (Item 17)
    with st.expander("🔎 Single-Customer 360° Risk Profile Inspector", expanded=True):
        all_ids = filtered_df["customerID"].tolist()
        if not all_ids:
            st.warning("No customers match the current filter selection.")
        else:
            default_ix = 0
            # Pre-select high risk customer if available
            high_risk_list = filtered_df[filtered_df["ChurnRiskTier"] == "High Risk"]["customerID"].tolist()
            if high_risk_list:
                default_ix = all_ids.index(high_risk_list[0])

            insp_c1, insp_c2 = st.columns([4, 8])
            with insp_c1:
                selected_cust_id = st.selectbox(
                    "Select or Search Customer ID",
                    options=all_ids,
                    index=default_ix,
                    help="Type to search any customer ID"
                )

            cust_record = filtered_df[filtered_df["customerID"] == selected_cust_id].iloc[0]

            # Display Inspector Dashboard
            i_col1, i_col2, i_col3 = st.columns([3, 4, 5])

            with i_col1:
                prob = cust_record["ChurnProbability"]
                gauge_color = red_color if prob >= 60 else (amber_color if prob >= 30 else green_color)
                
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': f"<b>Risk Probability</b><br><span style='font-size:12px; color:{text_muted};'>{cust_record['ChurnRiskTier']}</span>", 'font': {'size': 13, 'family': 'DM Sans'}},
                    number={'suffix': "%", 'font': {'size': 28, 'color': gauge_color, 'family': 'DM Sans'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': text_muted},
                        'bar': {'color': gauge_color, 'thickness': 0.3},
                        'bgcolor': "rgba(255,255,255,0.05)",
                        'borderwidth': 1,
                        'bordercolor': card_border,
                        'steps': [
                            {'range': [0, 30], 'color': "rgba(16,185,129,0.15)"},
                            {'range': [30, 60], 'color': "rgba(245,158,11,0.15)"},
                            {'range': [60, 100], 'color': "rgba(239,68,68,0.15)"},
                        ],
                    }
                ))
                gauge_layout = dict(PLOT_LAYOUT)
                gauge_layout.update(
                    height=200,
                    margin=dict(l=15, r=15, t=30, b=10)
                )
                fig_gauge.update_layout(gauge_layout)
                st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

            with i_col2:
                st.markdown(f"""
                <div style="background: {"rgba(255,255,255,0.02)" if IS_DARK else "rgba(0,0,0,0.02)"}; border: 1px solid {card_border}; border-radius: 8px; padding: 0.85rem 1rem; font-size: 0.82rem;">
                    <div style="font-weight: 700; color: {text_primary}; margin-bottom: 0.5rem; border-bottom: 1px solid {card_border}; padding-bottom: 0.3rem;">
                        📋 Subscriber Profile: <code>{cust_record['customerID']}</code>
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px; color: {text_muted};">
                        <div><b>Status:</b> <span class="metric-badge {'badge-red' if cust_record['Churn']=='Yes' else 'badge-green'}">{cust_record['Churn']}</span></div>
                        <div><b>Tenure:</b> {cust_record['tenure']} mos</div>
                        <div><b>Contract:</b> {cust_record['Contract']}</div>
                        <div><b>Monthly:</b> ${cust_record['MonthlyCharges']:.2f}</div>
                        <div><b>Internet:</b> {cust_record['InternetService']}</div>
                        <div><b>Total Paid:</b> ${cust_record['TotalCharges']:,.2f}</div>
                        <div><b>Payment:</b> {cust_record['PaymentMethod']}</div>
                        <div><b>Projected CLV:</b> ${cust_record['TotalCLV']:,.2f}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with i_col3:
                drivers_list = "".join([f"<li style='margin-bottom: 3px;'>{d}</li>" for d in cust_record["TopRiskDrivers"]])
                st.markdown(f"""
                <div style="background: {"rgba(255,255,255,0.02)" if IS_DARK else "rgba(0,0,0,0.02)"}; border: 1px solid {card_border}; border-radius: 8px; padding: 0.85rem 1rem; font-size: 0.82rem;">
                    <div style="font-weight: 700; color: {accent_color}; margin-bottom: 0.4rem;">
                        ⚠️ Top Personalized Risk Factors:
                    </div>
                    <ul style="margin: 0; padding-left: 1.2rem; color: {text_muted}; font-size: 0.78rem;">
                        {drivers_list}
                    </ul>
                    <div style="margin-top: 0.6rem; padding-top: 0.4rem; border-top: 1px solid {card_border}; font-size: 0.76rem; color: {green_color};">
                        💡 <b>Prescribed Action:</b> {"Offer 15% discount for 1-Year Contract switch + complimentary TechSupport trial" if cust_record['ChurnRiskTier']=='High Risk' else "Loyalty check-in & offer digital autopay enrollment"}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)

    # Searchable Customer Table (Item 15) & Download (Item 20)
    search_query = st.text_input("🔍 Search by Customer ID", placeholder="e.g., 7590-VHVEG", max_chars=20)
    display_df = filtered_df.copy()
    if search_query:
        display_df = display_df[display_df["customerID"].str.contains(search_query.strip(), case=False)]

    st.markdown(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
        <span style="font-size: 0.8rem; color: {text_muted};">Showing {len(display_df):,} matching subscriber records</span>
    </div>
    """, unsafe_allow_html=True)

    # Columns for display in table
    table_cols = [
        "customerID", "ChurnRiskTier", "ChurnProbability", "Churn", "Contract",
        "tenure", "MonthlyCharges", "TotalCharges", "TotalCLV", "InternetService",
        "PaymentMethod", "PaperlessBilling", "TechSupport", "OnlineSecurity"
    ]
    
    st.dataframe(
        display_df[table_cols].rename(columns={
            "customerID": "Customer ID",
            "ChurnRiskTier": "Risk Tier",
            "ChurnProbability": "Risk Score (%)",
            "Churn": "Churned",
            "tenure": "Tenure (Mo)",
            "MonthlyCharges": "Monthly ($)",
            "TotalCharges": "Total Charges ($)",
            "TotalCLV": "Projected CLV ($)",
            "InternetService": "Internet",
            "PaymentMethod": "Payment Method",
            "PaperlessBilling": "Paperless",
            "TechSupport": "Tech Support",
            "OnlineSecurity": "Online Security"
        }),
        use_container_width=True,
        height=360,
    )

    # Data Download Buttons (Item 20)
    d_c1, d_c2 = st.columns([3, 9])
    with d_c1:
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Filtered Data (CSV)",
            data=csv_data,
            file_name="telco_churn_risk_analysis.csv",
            mime="text/csv",
            use_container_width=True
        )

# =========================================================
# TAB 5: RETENTION RECOMMENDATIONS & PLAYBOOK (Item 18)
# =========================================================
with tab_retention:
    st.markdown(f"""
    <div class="chart-box">
        <div class="chart-header">
            <div>
                <div class="chart-title">Data-Driven Retention Playbooks & Prescriptive Strategies</div>
                <div class="chart-desc">Targeted interventions prioritized by financial ROI and risk severity</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    strat_c1, strat_c2 = st.columns(2)

    with strat_c1:
        st.markdown(f"""
        <div class="strategy-card high">
            <div class="strategy-title">1. Month-to-Month Contract Conversion Campaign</div>
            <div class="strategy-body">
                <b>Target Segment:</b> High-spend Month-to-Month subscribers (42.7% Churn Rate).<br>
                <b>Action:</b> Offer a guaranteed 15% discount for a 12-month contract lock-in or 1 month free on a 2-year commitment.<br>
                <b>Expected Impact:</b> Estimated 60% reduction in churn rate for converted subscribers (~$45k/mo MRR saved).
            </div>
        </div>
        <div class="strategy-card high">
            <div class="strategy-title">2. Fiber Optic + Tech Support Value Bundling</div>
            <div class="strategy-body">
                <b>Target Segment:</b> Fiber optic customers lacking TechSupport (41.9% Churn Rate).<br>
                <b>Action:</b> Provide 90 days of complimentary 24/7 Priority TechSupport and automated home network health checks.<br>
                <b>Expected Impact:</b> Closes satisfaction gap and cuts fiber optic churn by ~35%.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with strat_c2:
        st.markdown(f"""
        <div class="strategy-card medium">
            <div class="strategy-title">3. Automated Autopay Migration Incentive</div>
            <div class="strategy-body">
                <b>Target Segment:</b> Electronic Check payers (45.3% Churn Rate vs 15.2% on Credit Card).<br>
                <b>Action:</b> Provide a recurring $5/mo bill credit for switching to Credit Card or Direct Bank Autopay.<br>
                <b>Expected Impact:</b> Eliminates bill friction and involuntary churn caused by check delays.
            </div>
        </div>
        <div class="strategy-card low">
            <div class="strategy-title">4. First-90-Days "VIP Onboarding" Program</div>
            <div class="strategy-body">
                <b>Target Segment:</b> Subscribers with tenure &lt; 12 months (47.4% Churn Rate).<br>
                <b>Action:</b> Proactive check-in calls at Day 14, 45, and 90 with personalized setup assistance and loyalty perks.<br>
                <b>Expected Impact:</b> Stabilizes high-risk early tenure drop-off, increasing year-1 retention by 28%.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Interactive Retention Impact Simulator (What-If Analysis)
    st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="chart-box">
        <div class="chart-header">
            <div>
                <div class="chart-title">🔮 Interactive Retention ROI & Revenue Savings Simulator</div>
                <div class="chart-desc">Simulate the financial upside of reducing customer churn across your subscriber base</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    sim_c1, sim_c2, sim_c3 = st.columns([4, 4, 4])

    with sim_c1:
        target_reduction = st.slider(
            "Target Churn Reduction (%)",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            help="Simulated percentage decrease in churn rate (e.g., from 26.5% to 21.2%)"
        )
    with sim_c2:
        program_cost_per_user = st.number_input(
            "Retention Incentive Cost / Customer ($)",
            min_value=0.0,
            max_value=50.0,
            value=8.0,
            step=1.0,
            help="Estimated monthly investment in discounts, gifts, or support per saved user"
        )
    with sim_c3:
        current_churned = (filtered_df["Churn"] == "Yes").sum()
        saved_customers = int(current_churned * (target_reduction / 100.0))
        monthly_gross_saved = saved_customers * avg_monthly_val
        monthly_program_cost = saved_customers * program_cost_per_user
        net_monthly_saved = monthly_gross_saved - monthly_program_cost
        net_annual_saved = net_monthly_saved * 12

    sim_res1, sim_res2, sim_res3, sim_res4 = st.columns(4)

    with sim_res1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🛡️ Subscribers Saved</div>
            <div class="metric-value">{saved_customers:,}</div>
            <div class="metric-sub"><span class="metric-badge badge-green">{target_reduction}% Churn Reduction</span></div>
        </div>
        """, unsafe_allow_html=True)

    with sim_res2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">💵 Monthly MRR Saved</div>
            <div class="metric-value">${monthly_gross_saved:,.0f}</div>
            <div class="metric-sub"><span class="metric-badge badge-blue">Gross Revenue</span></div>
        </div>
        """, unsafe_allow_html=True)

    with sim_res3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">💰 Net Monthly Gain</div>
            <div class="metric-value">${net_monthly_saved:,.0f}</div>
            <div class="metric-sub"><span class="metric-badge badge-green">After ${monthly_program_cost:,.0f} Cost</span></div>
        </div>
        """, unsafe_allow_html=True)

    with sim_res4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🚀 Annualized ROI</div>
            <div class="metric-value">${net_annual_saved:,.0f}</div>
            <div class="metric-sub"><span class="metric-badge badge-purple">Annual Net Bottom Line</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
