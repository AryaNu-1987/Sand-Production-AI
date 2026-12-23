import streamlit as st
import pandas as pd
import numpy as np
import base64
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Sand & Choke Monitor",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_base64_image(image_path):
    for name in [image_path, image_path.replace(".jpeg", ".jpg"), image_path.replace(".jpg", ".jpeg")]:
        try:
            with open(name, "rb") as img_file:
                return base64.b64encode(img_file.read()).decode()
        except Exception:
            continue
    return ""

bg_img = get_base64_image("banner_rig.jpeg")
if bg_img:
    bg_css = f"linear-gradient(125deg, rgba(15, 32, 39, 0.85) 0%, rgba(44, 62, 80, 0.55) 55%, rgba(199, 44, 65, 0.45) 130%), url('data:image/jpeg;base64,{bg_img}')"
else:
    bg_css = "linear-gradient(125deg, #0F2027 0%, #2C3E50 55%, #C72C41 130%)"

# ==========================================
# CSS: CLEAN EDITORIAL STYLE + OFFSHORE HERO
# ==========================================
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
            background-color: #FFFFFF;
            color: #1A1A1A;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }}

        .hero-card {{
            background-image: {bg_css};
            background-size: cover;
            background-position: center 45%;
            border-radius: 16px;
            padding: 2.8rem 2.8rem;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(15, 32, 39, 0.14);
        }}
        .hero-eyebrow {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: rgba(255, 255, 255, 0.85);
            margin-bottom: 0.55rem;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.4);
        }}
        .hero-title {{
            font-size: 1.95rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            line-height: 1.2;
            text-transform: uppercase;
            margin: 0;
            color: #FFFFFF;
            text-shadow: 0 2px 8px rgba(0, 0, 0, 0.5);
        }}

        div[data-testid="stMetric"] {{
            background: linear-gradient(145deg, #F8FAFC 0%, #F1F5F9 100%);
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: none;
        }}
        div[data-testid="stMetricLabel"] p {{
            font-family: 'JetBrains Mono', monospace;
            color: #64748B;
            font-size: 0.7rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        div[data-testid="stMetricValue"] {{
            color: #0F2027;
            font-family: 'Inter', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }}

        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 8px 18px;
            border-radius: 999px;
            margin: 0.5rem 0 1.2rem 0;
        }}
        .pill-green {{
            background: #F1F5F9;
            color: #0F2027;
            border: 1px solid #CBD5E1;
        }}
        .pill-amber {{
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }}
        .pill-red {{
            background: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FECACA;
        }}

        .summary-card {{
            background: linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 60%, #F1F5F9 100%);
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.8rem;
        }}
        .summary-label {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.45rem;
        }}
        .summary-text {{
            font-size: 0.94rem;
            line-height: 1.65;
            color: #334155;
            margin: 0;
        }}
        .summary-text b {{
            color: #0F2027;
            font-weight: 600;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 10px;
            border-bottom: none;
            padding: 4px 0 10px 0;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: auto !important;
            font-family: 'Inter', sans-serif !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            color: #475569 !important;
            border-radius: 999px !important;
            padding: 8px 20px !important;
            border: 1px solid #CBD5E1 !important;
            background-color: #F8FAFC !important;
            transition: all 0.15s ease;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            border-color: #0F2027 !important;
            color: #0F2027 !important;
        }}
        .stTabs button[aria-selected="true"] {{
            background-color: #0F2027 !important;
            color: #FFFFFF !important;
            border: 1px solid #0F2027 !important;
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none !important;
        }}

        section[data-testid="stSidebar"] {{
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-eyebrow">Well Integrity &amp; Anomaly Detection &nbsp;·&nbsp; Isolation Forest</div>
        <div class="hero-title">SAND PRODUCTION &amp; CHOKE EROSION MONITOR</div>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# DATA HELPERS
# ==========================================
@st.cache_data
def load_sample_data(seed=42):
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
    })
    t0 = pd.Timestamp("2026-12-20 12:00:00", tz="UTC")
    mask_er = (df["timestamp"] >= t0 - pd.Timedelta(hours=72)) & (df["timestamp"] <= t0)
    ramp = np.linspace(0, 1, mask_er.sum())
    df.loc[mask_er, "dp_choke_psi"] += ramp * 65
    df.loc[mask_er, "vib_rms_band_b"] += ramp * 0.45
    df.loc[mask_er, "acoustic_sand_raw"] += ramp * 18.0
    return df

def read_any_tabular(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    elif name.endswith((".tsv", ".txt")):
        return pd.read_csv(file, sep=None, engine="python")
    elif name.endswith(".json"):
        return pd.read_json(file)
    elif name.endswith(".parquet"):
        return pd.read_parquet(file)
    else:
        raise ValueError("Format file tidak didukung.")

def clean_label(col_name):
    return str(col_name).replace("_", " ").strip().title()

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.markdown("**DATA SOURCE**")
uploaded_file = st.sidebar.file_uploader(
    "Upload file (CSV / Excel / JSON / Parquet)",
    type=["csv", "xlsx", "xls", "tsv", "txt", "json", "parquet"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    try:
        df_raw = read_any_tabular(uploaded_file)
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        st.stop()
else:
    df_raw = load_sample_data()
    st.sidebar.caption("Using sample data (WELL-07)")

numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
if not numeric_cols:
    st.error("File tidak memiliki kolom angka untuk dianalisis.")
    st.stop()

all_cols = df_raw.columns.tolist()
time_guess = next((c for c in all_cols if "time" in c.lower() or "date" in c.lower() or "tgl" in c.lower() or "waktu" in c.lower()), None)
time_options = ["(Urutan Baris)"] + all_cols
default_time_idx = time_options.index(time_guess) if time_guess in time_options else 0

selected_time = st.sidebar.selectbox(
    "Kolom Waktu",
    time_options,
    index=default_time_idx,
    format_func=clean_label
)

selected_features = st.sidebar.multiselect(
    "Parameter yang Dianalisis (min. 1)",
    options=numeric_cols,
    default=numeric_cols[:4],
    format_func=clean_label
)
if not selected_features:
    st.warning("Pilih minimal 1 kolom angka di sidebar.")
    st.stop()

well_col = next((c for c in all_cols if "well" in c.lower() or "sumur" in c.lower()), None)
if well_col is not None:
    wells = sorted(df_raw[well_col].astype(str).unique().tolist())
    selected_well = st.sidebar.selectbox("Well / Asset", wells)
    df_res = df_raw[df_raw[well_col].astype(str) == selected_well].copy().reset_index(drop=True)
else:
    selected_well = "UPLOADED-DATA"
    df_res = df_raw.copy().reset_index(drop=True)

if selected_time != "(Urutan Baris)":
    df_res["_x_axis"] = pd.to_datetime(df_res[selected_time], errors="coerce")
    df_res = df_res.dropna(subset=["_x_axis"]).sort_values("_x_axis").reset_index(drop=True)
else:
    df_res["_x_axis"] = np.arange(len(df_res))

# Filter otomatis kondisi shut-in (mengurangi false alarm transien)
stream_col = next((c for c in numeric_cols if "on_stream" in c.lower() or "stream_hrs" in c.lower()), None)
if stream_col is not None:
    filter_shutin = st.sidebar.checkbox(f"Saring data shut-in ({clean_label(stream_col)} = 0)", value=True)
    if filter_shutin:
        df_res = df_res[pd.to_numeric(df_res[stream_col], errors="coerce").fillna(0) > 0].reset_index(drop=True)
        if df_res.empty:
            st.warning("Semua baris tersaring karena nilai On Stream = 0.")
            st.stop()

st.sidebar.markdown("---")
st.sidebar.markdown("**AIoT STREAMING SIMULATION**")
max_rows = len(df_res)
if max_rows > 20:
    stream_pct = st.sidebar.slider("Batas data masuk (%)", 20, 100, 100, 5, help="Mensimulasikan data sensor masuk bertahap (Edge/Cloud stream)")
    cut_idx = max(10, int(max_rows * (stream_pct / 100.0)))
    df_res = df_res.iloc[:cut_idx].copy().reset_index(drop=True)

st.sidebar.markdown("---")
st.sidebar.markdown("**THRESHOLDS**")
threshold_amber = st.sidebar.slider("Amber threshold", 0.40, 0.85, 0.65, 0.05)
threshold_red = st.sidebar.slider("Red threshold", 0.60, 0.99, 0.80, 0.05)
min_persistence = st.sidebar.slider("Persistence (points)", 1, 12, 3, 1)

with st.sidebar.expander("Model config"):
    train_ratio = st.slider("Training baseline (%)", 40, 85, 70, 5) / 100.0
    contamination = st.slider("Contamination", 0.01, 0.15, 0.05, 0.01)

# ==========================================
# MODEL INFERENCE (CALIBRATED RISK INDEX)
# ==========================================
X_df = df_res[selected_features].copy()
for c in selected_features:
    X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
X_df = X_df.ffill().bfill().fillna(0)

split_idx = max(int(len(X_df) * train_ratio), min(10, len(X_df)))
scaler = StandardScaler()
X_train = scaler.fit_transform(X_df.iloc[:split_idx])
X_all = scaler.transform(X_df)

model = IsolationForest(contamination=contamination, random_state=42)
model.fit(X_train)

# Kalibrasi berbasis baseline (mencegah data normal dipaksa bernilai 1.000)
train_scores = -model.decision_function(X_train)
raw_scores = -model.decision_function(X_all)

baseline_med = float(np.median(train_scores))
baseline_std = float(np.std(train_scores)) + 1e-6
z_risk = (raw_scores - baseline_med) / baseline_std

# Fungsi logistik (sigmoid) agar titik normal ada di kisaran 0.1 - 0.45,
# dan anomali ekstrem naik mendekati 0.8 - 1.0
risk_calibrated = 1.0 / (1.0 + np.exp(-(z_risk - 1.8) * 1.15))
df_res["risk_index"] = np.round(np.clip(risk_calibrated, 0.0, 1.0), 3)

z_all = pd.DataFrame(np.abs(X_all), columns=selected_features, index=df_res.index)

above = df_res["risk_index"] >= threshold_amber
consec = above.groupby((~above).cumsum()).cumsum()
df_res["alert_flag"] = consec >= min_persistence

alert_count = int(df_res["alert_flag"].sum())
total_rows = len(df_res)
alert_pct = (alert_count / total_rows * 100) if total_rows > 0 else 0.0
current_risk = float(df_res["risk_index"].iloc[-1])

peak_idx = int(df_res["risk_index"].idxmax())
peak_risk = float(df_res["risk_index"].iloc[peak_idx])
peak_time_val = df_res["_x_axis"].iloc[peak_idx]
peak_time_str = peak_time_val.strftime("%d %b %Y %H:%M") if hasattr(peak_time_val, "strftime") else f"Baris #{peak_time_val}"
z_peak = z_all.iloc[peak_idx]
top_driver_col = z_peak.idxmax()
top_driver_name = clean_label(top_driver_col)
top_driver_share = (z_peak.max() / (z_peak.sum() + 1e-9)) * 100

if current_risk >= threshold_red:
    status_label, pill_cls = "RED", "pill-red"
    status_msg = f"STATUS RED  ·  {selected_well}  ·  Risk {current_risk:.3f}  ·  Anomali tinggi terdeteksi"
    rekomendasi = "Segera lakukan pengecekan operasional di lapangan, evaluasi kondisi fisik choke valve, dan pertimbangkan penyesuaian bukaan choke sementara."
elif current_risk >= threshold_amber:
    status_label, pill_cls = "AMBER", "pill-amber"
    status_msg = f"STATUS AMBER  ·  {selected_well}  ·  Risk {current_risk:.3f}  ·  Deviasi awal terdeteksi"
    rekomendasi = "Lakukan pemantauan ketat terhadap tren parameter dalam 24–72 jam ke depan serta pastikan tidak ada gangguan sensor atau transien operasi normal."
else:
    status_label, pill_cls = "GREEN", "pill-green"
    status_msg = f"STATUS GREEN  ·  {selected_well}  ·  Risk {current_risk:.3f}  ·  Beroperasi dalam batas normal"
    rekomendasi = "Operasi sumur saat ini berada dalam batas baseline yang aman. Lanjutkan pemantauan rutin."

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Asset", selected_well)
c2.metric("Risk Index", f"{current_risk:.3f}")
c3.metric("Status", status_label)
c4.metric("Alert Points", f"{alert_count:,}")
c5.metric("Features", str(len(selected_features)))

st.markdown(f"<div class='status-pill {pill_cls}'>{status_msg}</div>", unsafe_allow_html=True)

if alert_count == 0:
    ringkasan_teks = (
        f"Dari total <b>{total_rows:,}</b> data pengamatan pada aset <b>{selected_well}</b>, "
        f"tidak ditemukan anomali persisten di atas ambang Amber ({threshold_amber:.2f}) selama minimal {min_persistence} titik berurutan. "
        f"Skor risiko tertinggi tercatat sebesar <b>{peak_risk:.3f}</b> pada <b>{peak_time_str}</b> dengan deviasi terbesar dari parameter <b>{top_driver_name}</b> ({top_driver_share:.1f}%). "
        f"<b>Rekomendasi:</b> {rekomendasi}"
    )
else:
    ringkasan_teks = (
        f"Dari total <b>{total_rows:,}</b> data pengamatan pada aset <b>{selected_well}</b>, "
        f"model mendeteksi <b>{alert_count:,} titik anomali ({alert_pct:.1f}%)</b> yang melampaui ambang peringatan. "
        f"Puncak risiko tertinggi mencapai <b>{peak_risk:.3f}</b> pada <b>{peak_time_str}</b> dengan pemicu utama dari parameter <b>{top_driver_name}</b> ({top_driver_share:.1f}%). "
        f"<b>Rekomendasi:</b> {rekomendasi}"
    )

st.markdown(
    f"""
    <div class="summary-card">
        <div class="summary-label">Ringkasan Analisis Data</div>
        <p class="summary-text">{ringkasan_teks}</p>
    </div>
    """,
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs(["Trends", "Drivers & Alerts", "Data Table"])

with tab1:
    plot_param = st.selectbox(
        "Parameter pembanding pada grafik bawah",
        selected_features,
        index=0,
        format_func=clean_label
    )
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=("Risk Index (Calibrated Anomaly Score)", clean_label(plot_param))
    )
    fig.add_trace(
        go.Scatter(x=df_res["_x_axis"], y=df_res["risk_index"], name="Risk Index", mode="lines",
                   line=dict(color="#0F2027", width=2.0)),
        row=1, col=1
    )
    fig.add_hline(y=threshold_amber, line_dash="dot", line_color="#B45309", line_width=1.2, row=1, col=1)
    fig.add_hline(y=threshold_red, line_dash="dot", line_color="#C72C41", line_width=1.2, row=1, col=1)
    fig.add_trace(
        go.Scatter(x=df_res["_x_axis"], y=X_df[plot_param], name=clean_label(plot_param), mode="lines",
                   line=dict(color="#C72C41", width=1.8)),
        row=2, col=1
    )
    fig.update_yaxes(title_text="Score", range=[0, 1.05], showgrid=True, gridcolor="#F1F5F9", row=1, col=1)
    fig.update_yaxes(title_text=clean_label(plot_param), showgrid=True, gridcolor="#F1F5F9", row=2, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
    fig.update_layout(
        height=540, hovermode="x unified",
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=11, color="#334155"),
        margin=dict(l=45, r=30, t=45, b=25),
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    col_l, col_r = st.columns([1, 1.4])
    with col_l:
        st.subheader("Deviation Drivers (Latest)")
        z_latest = z_all.iloc[-1]
        z_pct = (z_latest / (z_latest.sum() + 1e-9)) * 100
        driver_df = pd.DataFrame({
            "Parameter": [clean_label(c) for c in selected_features],
            "Share (%)": np.round(z_pct.values, 1)
        }).sort_values("Share (%)", ascending=True)
        fig_bar = go.Figure(
            go.Bar(
                x=driver_df["Share (%)"], y=driver_df["Parameter"],
                orientation="h",
                marker=dict(color="#0F2027", line=dict(width=0)),
                text=[f"{v:.1f}%" for v in driver_df["Share (%)"]],
                textposition="outside"
            )
        )
        fig_bar.update_layout(
            height=280, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            font=dict(family="Inter, sans-serif", size=11, color="#334155"),
            xaxis=dict(range=[0, max(driver_df["Share (%)"].max() * 1.25, 40)], showgrid=True, gridcolor="#F1F5F9"),
            margin=dict(l=10, r=30, t=10, b=25)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        st.subheader("Alert Rows")
        alerts_df = df_res[df_res["alert_flag"]].drop(columns=["_x_axis"])
        if alerts_df.empty:
            st.caption("Belum ada alert yang terpicu.")
        else:
            st.dataframe(alerts_df.tail(50), use_container_width=True, hide_index=True)

with tab3:
    out_df = df_res.drop(columns=["_x_axis"])
    st.dataframe(out_df.tail(150), use_container_width=True, hide_index=True)
    csv_out = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Output CSV",
        data=csv_out,
        file_name=f"anomaly_output_{selected_well}.csv",
        mime="text/csv"
    )
