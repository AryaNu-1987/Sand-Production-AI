import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Sand & Choke Monitor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CSS: CLEAN EDITORIAL STYLE (SOFT GRADIENT)
# ==========================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
            background-color: #FFFFFF;
            color: #1A1A1A;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }

        /* Hero Banner - Clean Editorial Gradient (Deep Navy -> Slate -> Crimson Tint) */
        .hero-card {
            background: linear-gradient(125deg, #0F2027 0%, #2C3E50 55%, #C72C41 130%);
            border-radius: 16px;
            padding: 2.5rem 2.8rem;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(15, 32, 39, 0.08);
        }
        .hero-eyebrow {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: rgba(255, 255, 255, 0.75);
            margin-bottom: 0.5rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.15;
            margin: 0 0 0.5rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            font-weight: 400;
            color: rgba(255, 255, 255, 0.85);
            margin: 0;
            max-width: 680px;
        }

        /* Metric Cards - Soft Pastel / Neutral Gradients */
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #F8FAFC 0%, #F1F5F9 100%);
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: none;
        }
        div[data-testid="stMetricLabel"] p {
            font-family: 'JetBrains Mono', monospace;
            color: #64748B;
            font-size: 0.7rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        div[data-testid="stMetricValue"] {
            color: #0F2027;
            font-family: 'Inter', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }

        /* Status Pill Bar */
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 8px 16px;
            border-radius: 999px;
            margin: 0.5rem 0 1.2rem 0;
        }
        .pill-green {
            background: #F1F5F9;
            color: #0F2027;
            border: 1px solid #CBD5E1;
        }
        .pill-amber {
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .pill-red {
            background: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FECACA;
        }

        /* Summary Card - Clean Soft Gradient */
        .summary-card {
            background: linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 60%, #F1F5F9 100%);
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.8rem;
        }
        .summary-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.45rem;
        }
        .summary-text {
            font-size: 0.94rem;
            line-height: 1.65;
            color: #334155;
            margin: 0;
        }
        .summary-text b {
            color: #0F2027;
            font-weight: 600;
        }

        /* Tabs Styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            font-family: 'Inter', sans-serif;
            font-size: 0.88rem;
            font-weight: 500;
            color: #64748B;
            border-radius: 999px;
            padding: 6px 16px;
            border: none;
            background-color: transparent;
        }
        .stTabs [aria-selected="true"] {
            background-color: #0F2027 !important;
            color: #FFFFFF !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* Sidebar clean */
        section[data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================
# HERO BANNER
# ==========================================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-eyebrow">Well Integrity &amp; Anomaly Detection &nbsp;·&nbsp; Isolation Forest</div>
        <div class="hero-title">Sand Production &amp; Choke Erosion Monitor</div>
        <p class="hero-subtitle">
            Pantau deviasi tekanan, bukaan choke, dan laju produksi dari berbagai format data sumur secara fleksibel dan otomatis.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# DATA HELPERS
# ==========================================
@st.cache_data
def load_sample_data(seed=42):
    np.random.
