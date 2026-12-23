import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Sand Production Early Warning System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# TEMA VISUAL (HIGH-CONTRAST PROFESSIONAL)
# ==========================================
NAVY = "#0F2027"
CRIMSON = "#C72C41"
SLATE = "#8D99AE"
AMBER = "#D97706"
BG_CARD = "#F4F6F8"

st.markdown(
    f"""
    <style>
        .main {{ background-color: #FFFFFF; }}
        div[data-testid="stMetric"] {{
            background-color: {BG_CARD};
            border-left: 4px solid {NAVY};
            padding: 14px 18px;
            border-radius: 6px;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: #4A5568;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        div[data-testid="stMetricValue"] {{
            color: {NAVY};
            font-size: 1.55rem;
            font-weight: 700;
        }}
        h1 {{
            color: {NAVY};
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.1rem;
        }}
        h2, h3 {{
            color: {NAVY};
            font-weight: 600;
        }}
        .status-banner {{
            padding: 14px 18px;
            border-radius: 6px;
            font-size: 0.92rem;
            margin: 10px 0 18px 0;
            line-height: 1.5;
        }}
        .status-green {{
            background-color: #F0F4F8;
            border-left: 5px solid {NAVY};
            color: {NAVY};
        }}
        .status-amber {{
            background-color: #FFFBEB;
            border-left: 5px solid {AMBER};
            color: #78350F;
        }}
        .status-red {{
            background-color: #FEF2F2;
            border-left: 5px solid {CRIMSON};
            color: #7F1D1D;
        }}
        button[data-baseweb="tab"] p {{
            font-weight: 600;
            font-size: 0.92rem;
        }}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Sand Production & Choke Erosion Early Warning")
st.caption("Platform Monitoring Anomali Operasional Migas | Model Baseline Isolation Forest")
st.markdown("<hr style='margin: 0.4rem 0 1.2rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

# ==========================================
# 1. DATA SIMULASI DEFAULT
# ==========================================
@st.cache_data
def generate_dummy_data(seed=42):
    np.random.seed(seed)
    rng = pd.date_range("2026-10-01 00:00:00", "2026-12-23 12:00:00", freq="1h", tz="UTC")
    n = len(rng)

    whp = np.random.normal(1200, 8, n)
    flp = np.random.normal(400, 6, n)
    df = pd.DataFrame({
        "timestamp": rng,
        "well_id": "WELL-07",
        "dp_choke_psi": whp - flp,
        "q_liq_bpd": np.random.normal(3500, 40, n),
        "vib_rms_band_b": np.random.normal(0.45, 0.04, n),
        "acoustic_sand_raw": np.random.normal(12.0, 1.5, n),
        "regime_state": "STEADY",
        "data_quality_flag": "OK"
    })

    # Injeksi anomali erosi menjelang 20 Des 2026
    t0 = pd.Timestamp("2026-12-20 12:00:00", tz="UTC")
    mask_er = (df["timestamp"] >= t0 - pd.Timedelta(hours=72)) & (df["timestamp"] <= t0)
    ramp = np.linspace(0, 1, mask_er.sum())
    df.loc[mask_er, "dp_choke_psi"] += ramp * 65
    df.loc[mask_er, "vib_rms_band_b"] += ramp * 0.45
    df.loc[mask_er, "acoustic_sand_raw"] += ramp * 18.0

    # Injeksi 1 episode sensor flatline
    mask_bad = (df["timestamp"] >= "2026-12-08 00:00:00+00:00") & (df["timestamp"] <= "2026-12-08 10:00:00+00:00")
    df.loc[mask_bad, "data_quality_flag"] = "FLATLINE"
    return df

# ==========================================
# 2. SIDEBAR: INPUT & KONFIGURASI MODEL
# ==========================================
st.sidebar.subheader("Input Data SCADA")
uploaded_file = st.sidebar.file_uploader("Upload file CSV", type=["csv"])

required_cols = ["timestamp", "dp_choke_psi", "q_liq_bpd", "vib_rms_band_b", "acoustic_sand_raw"]
feature_labels = {
    "dp_choke_psi": "dP Choke (psi)",
    "q_liq_bpd": "Liquid Rate (bpd)",
    "vib_rms_band_b": "Vibrasi RMS (g)",
    "acoustic_sand_raw": "Acoustic Sand (raw)"
}

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        st.error(f"Kolom wajib belum lengkap di CSV: {', '.join(missing)}")
        st.stop()
    df_raw["timestamp"] = pd.to_datetime(df_raw["timestamp"], errors="coerce")
    df_raw = df_raw.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if "data_quality_flag" not in df_raw.columns:
        df_raw["data_quality_flag"] = "OK"
    if "regime_state" not in df_raw.columns:
        df_raw["regime_state"] = "STEADY"
    if "well_id" not in df_raw.columns:
        df_raw["well_id"] = "CUSTOM-WELL"
    st.sidebar.success("Dataset CSV aktif.")
else:
    df_raw = generate_dummy_data()
    st.sidebar.info("Mode simulasi aktif (WELL-07).")

# Filter sumur jika CSV memiliki >1 well_id
wells = sorted(df_raw["well_id"].astype(str).unique().tolist())
selected_well = st.sidebar.selectbox("Pilih Sumur / Aset", wells)
df_well = df_raw[df_raw["well_id"].astype(str) == selected_well].copy().reset_index(drop=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Parameter Deteksi & Alert")
threshold_amber = st.sidebar.slider("Ambang AMBER (Watch)", 0.40, 0.85, 0.65, 0.05)
threshold_red = st.sidebar.slider("Ambang RED (Action)", 0.60, 0.99, 0.80, 0.05)
min_persistence = st.sidebar.slider("Persistence Minimum (jam beruntun)", 1, 12, 4, 1)
days_view = st.sidebar.slider("Rentang Grafik (Hari Terakhir)", 3, 90, 21)

st.sidebar.markdown("---")
with st.sidebar.expander("Parameter Model AI"):
    train_ratio = st.slider("Porsi Baseline Training (%)", 40, 85, 70, 5) / 100.0
    contamination = st.slider("Contamination (Sensitivitas)", 0.01, 0.10, 0.03, 0.01)

# ==========================================
# 3. INFERENCE MODEL & KONTRIBUSI DRIVER
# ==========================================
features = ["dp_choke_psi", "q_liq_bpd", "vib_rms_band_b", "acoustic_sand_raw"]
df_res = df_well.copy()

split_idx = max(int(len(df_res) * train_ratio), 10)
train_clean = df_res.iloc[:split_idx]
train_clean = train_clean[(train_clean["data_quality_flag"] == "OK") & (train_clean["regime_state"] == "STEADY")]
if len(train_clean) < 10:
    train_clean = df_res.iloc[:split_idx]

scaler = StandardScaler()
X_train = scaler.fit_transform(train_clean[features].fillna(0))
X_all = scaler.transform(df_res[features].fillna(0))

model = IsolationForest(contamination=contamination, random_state=42)
model.fit(X_train)

raw_scores = -model.decision_function(X_all)
df_res["risk_index"] = np.round((raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9), 3)
df_res.loc[df_res["data_quality_flag"] != "OK", "risk_index"] = np.nan

# Hitung z-score absolut per fitur untuk estimasi kontribusi driver pada titik terakhir valid
z_all = pd.DataFrame(np.abs(X_all), columns=features, index=df_res.index)

# Deteksi episode alert (persistence rule)
valid_above = (df_res["risk_index"] >= threshold_amber) & (df_res["data_quality_flag"] == "OK")
consec = valid_above.groupby((~valid_above).cumsum()).cumsum()
df_res["alert_flag"] = consec >= min_persistence

episodes = []
if df_res["alert_flag"].any():
    trig_rows = df_res[df_res["alert_flag"]]
    ep_start = trig_rows["timestamp"].iloc[0]
    ep_last = ep_start
    ep_peak = trig_rows["risk_index"].iloc[0]

    for _, row in trig_rows.iloc[1:].iterrows():
        t = row["timestamp"]
        if (t - ep_last) > pd.Timedelta(hours=24):
            episodes.append({
                "Mulai Episode": ep_start,
                "Akhir Episode": ep_last,
                "Durasi (jam)": int((ep_last - ep_start).total_seconds() / 3600) + 1,
                "Puncak Risk Index": round(float(ep_peak), 3),
                "Severity": "RED" if ep_peak >= threshold_red else "AMBER"
            })
            ep_start = t
            ep_peak = row["risk_index"]
        else:
            ep_peak = max(ep_peak, row["risk_index"])
        ep_last = t

    episodes.append({
        "Mulai Episode": ep_start,
        "Akhir Episode": ep_last,
        "Durasi (jam)": int((ep_last - ep_start).total_seconds() / 3600) + 1,
        "Puncak Risk Index": round(float(ep_peak), 3),
        "Severity": "RED" if ep_peak >= threshold_red else "AMBER"
    })
df_episodes = pd.DataFrame(episodes)

# Data view sesuai slider hari
cutoff_ts = df_res["timestamp"].max() - pd.Timedelta(days=days_view)
df_view = df_res[df_res["timestamp"] >= cutoff_ts].copy()

# Metrik kondisi terkini
valid_rows = df_res.dropna(subset=["risk_index"])
latest_idx = valid_rows.index[-1]
latest_row = valid_rows.iloc[-1]
current_risk = float(latest_row["risk_index"])
ok_pct = (df_res["data_quality_flag"] == "OK").mean() * 100

if current_risk >= threshold_red:
    status_label, banner_cls = "RED", "status-red"
    banner_msg = (
        f"<strong>ACTION REQUIRED:</strong> Anomali tingkat tinggi pada <strong>{selected_well}</strong> "
        f"(Risk Index: {current_risk:.2f}). Jadwalkan sand grab sample, inspeksi choke bean, dan siapkan uji step-down drawdown."
    )
elif current_risk >= threshold_amber:
    status_label, banner_cls = "AMBER", "status-amber"
    banner_msg = (
        f"<strong>WATCH:</strong> Deviasi awal terdeteksi pada <strong>{selected_well}</strong> "
        f"(Risk Index: {current_risk:.2f}). Cek kalibrasi acoustic sand detector dan pantau tren dP choke."
    )
else:
    status_label, banner_cls = "GREEN", "status-green"
    banner_msg = (
        f"<strong>NORMAL:</strong> Operasi <strong>{selected_well}</strong> stabil "
        f"(Risk Index: {current_risk:.2f}). Tidak ada indikasi erosi pasir signifikan pada pembacaan terakhir."
    )

# ==========================================
# 4. KPI CARDS & STATUS BANNER
# ==========================================
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sumur / Aset", selected_well)
c2.metric("Risk Index", f"{current_risk:.2f}")
c3.metric("Status", status_label)
c4.metric("Episode Alert", str(len(df_episodes)))
c5.metric("Data Health", f"{ok_pct:.1f}%")

st.markdown(f"<div class='status-banner {banner_cls}'>{banner_msg}</div>", unsafe_allow_html=True)

# ==========================================
# 5. TAB INTERAKTIF UTAMA
# ==========================================
tab1, tab2, tab3 = st.tabs(["Monitoring & Tren", "Analisis Driver & Log Alert", "Data & Ekspor"])

with tab1:
    st.subheader("Tren Risk Index dan Parameter Fisika")
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        subplot_titles=("Risk Index (AI Anomaly Score)", "dP Choke vs Vibrasi RMS")
    )

    # Plot 1: Risk Index
    fig.add_trace(
        go.Scatter(
            x=df_view["timestamp"], y=df_view["risk_index"],
            name="Risk Index", mode="lines",
            line=dict(color=NAVY, width=2),
            hovertemplate="Waktu: %{x}<br>Risk Index: %{y:.3f}<extra></extra>"
        ), row=1, col=1
    )
    fig.add_hline(y=threshold_amber, line_dash="dash", line_color=AMBER, line_width=1.2,
                  annotation_text=f"Amber ({threshold_amber:.2f})", row=1, col=1)
    fig.add_hline(y=threshold_red, line_dash="dash", line_color=CRIMSON, line_width=1.2,
                  annotation_text=f"Red ({threshold_red:.2f})", row=1, col=1)

    # Plot 2: dP Choke & Vibrasi RMS
    fig.add_trace(
        go.Scatter(
            x=df_view["timestamp"], y=df_view["dp_choke_psi"],
            name="dP Choke (psi)", mode="lines",
            line=dict(color=NAVY, width=1.6),
            hovertemplate="dP Choke: %{y:.1f} psi<extra></extra>"
        ), row=2, col=1, secondary_y=False
    )
    fig.add_trace(
        go.Scatter(
            x=df_view["timestamp"], y=df_view["vib_rms_band_b"],
            name="Vibrasi RMS (g)", mode="lines",
            line=dict(color=CRIMSON, width=1.5),
            hovertemplate="Vibrasi RMS: %{y:.3f} g<extra></extra>"
        ), row=2, col=1, secondary_y=True
    )

    fig.update_yaxes(title_text="Risk Index (0–1)", range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="dP Choke (psi)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Vibrasi RMS (g)", row=2, col=1, secondary_y=True)
    fig.update_layout(
        height=580, hovermode="x unified",
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=55, b=30)
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    col_l, col_r = st.columns([1.05, 1.35])

    with col_l:
        st.subheader("Kontribusi Driver Deviasi Terakhir")
        st.caption("Persentase deviasi relatif terhadap baseline operasi normal (Z-score).")
        z_latest = z_all.loc[latest_idx]
        z_pct = (z_latest / (z_latest.sum() + 1e-9)) * 100
        driver_df = pd.DataFrame({
            "Parameter": [feature_labels[f] for f in features],
            "Kontribusi (%)": np.round(z_pct.values, 1)
        }).sort_values("Kontribusi (%)", ascending=True)

        fig_bar = go.Figure(
            go.Bar(
                x=driver_df["Kontribusi (%)"], y=driver_df["Parameter"],
                orientation="h", marker_color=[SLATE, SLATE, NAVY, CRIMSON],
                text=[f"{v:.1f}%" for v in driver_df["Kontribusi (%)"]],
                textposition="outside"
            )
        )
        fig_bar.update_layout(
            height=300, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            xaxis=dict(title="Kontribusi Relatif (%)", range=[0, max(driver_df["Kontribusi (%)"].max() * 1.25, 40)]),
            margin=dict(l=10, r=30, t=10, b=30)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        st.subheader("Log Episode Alert (Persistence Filter)")
        st.caption(f"Hanya mencatat episode yang melewati ambang AMBER minimal {min_persistence} jam beruntun.")
        if df_episodes.empty:
            st.info("Tidak ada episode alert terdeteksi pada pengaturan ambang saat ini.")
        else:
            st.dataframe(df_episodes, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Dataset & Hasil Skor Risiko")
    st.dataframe(df_res.tail(100), use_container_width=True, hide_index=True)

    csv_out = df_res.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Hasil Analisis (CSV)",
        data=csv_out,
        file_name=f"sand_warning_output_{selected_well}.csv",
        mime="text/csv"
    )
