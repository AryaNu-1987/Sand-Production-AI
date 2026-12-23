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
# CSS STYLE & HEADER BANNER RIG OFFSHORE
# ==========================================
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 0rem;
            padding-bottom: 1.5rem;
        }
        .header-banner {
            background-image: linear-gradient(to right, rgba(15, 23, 42, 0.85), rgba(15, 23, 42, 0.3)), 
                              url('https://images.unsplash.com/photo-1518709268805-4e9042af9f23?auto=format&fit=crop&w=1600&q=80');
            background-size: cover;
            background-position: center 38%;
            border-radius: 4px;
            padding: 2.2rem 2rem;
            color: #FFFFFF;
            margin-bottom: 1.2rem;
            border-bottom: 3px solid #0969DA;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        }
        .header-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0;
            color: #FFFFFF;
            letter-spacing: -0.01em;
            text-shadow: 0 2px 4px rgba(0,0,0,0.5);
        }
        .header-subtitle {
            font-size: 0.85rem;
            color: #E2E8F0;
            margin: 4px 0 0 0;
            font-weight: 500;
            text-shadow: 0 1px 3px rgba(0,0,0,0.5);
        }
        div[data-testid="stMetric"] {
            background-color: transparent;
            border: 1px solid #D0D7DE;
            border-radius: 2px;
            padding: 10px 14px;
        }
        div[data-testid="stMetricLabel"] p {
            color: #57606A;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div[data-testid="stMetricValue"] {
            color: #1F2328;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1.35rem;
            font-weight: 600;
        }
        h2, h3 {
            font-size: 1.05rem;
            font-weight: 600;
            color: #1F2328;
        }
        .status-line {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82rem;
            padding: 8px 12px;
            border: 1px solid #D0D7DE;
            border-left-width: 4px;
            border-radius: 2px;
            margin: 8px 0 10px 0;
            background-color: #F6F8FA;
            color: #1F2328;
        }
        .st-ok { border-left-color: #1F2328; }
        .st-amber { border-left-color: #B45309; background-color: #FFFBEB; }
        .st-red { border-left-color: #B91C1C; background-color: #FEF2F2; }
        .summary-box {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0969DA;
            border-radius: 4px;
            padding: 14px 16px;
            margin: 8px 0 18px 0;
            color: #1E293B;
            font-size: 0.9rem;
            line-height: 1.55;
        }
        .summary-title {
            font-weight: 700;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #0F172A;
            margin-bottom: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="header-banner">
        <div class="header-title">Sand Production & Choke Erosion Monitor</div>
        <div class="header-subtitle">Real-time Well Integrity & Anomaly Detection System — Isolation Forest AI</div>
    </div>
    """,
    unsafe_allow_html=True
)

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
    text = str(col_name).replace("_", " ").strip()
    return text.title()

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

st.sidebar.markdown("---")
st.sidebar.markdown("**THRESHOLDS**")
threshold_amber = st.sidebar.slider("Amber threshold", 0.40, 0.85, 0.65, 0.05)
threshold_red = st.sidebar.slider("Red threshold", 0.60, 0.99, 0.80, 0.05)
min_persistence = st.sidebar.slider("Persistence (points)", 1, 12, 3, 1)

with st.sidebar.expander("Model config"):
    train_ratio = st.slider("Training baseline (%)", 40, 85, 70, 5) / 100.0
    contamination = st.slider("Contamination", 0.01, 0.15, 0.05, 0.01)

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

raw_scores = -model.decision_function(X_all)
df_res["risk_index"] = np.round((raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9), 3)

z_all = pd.DataFrame(np.abs(X_all), columns=selected_features, index=df_res.index)

above = df_res["risk_index"] >= threshold_amber
consec = above.groupby((~above).cumsum()).cumsum()
df_res["alert_flag"] = consec >= min_persistence

alert_count = int(df_res["alert_flag"].sum())
total_rows = len(df_res)
alert_pct = (alert_count / total_rows * 100) if total_rows > 0 else 0.0
current_risk = float(df_res["risk_index"].iloc[-1])

# Hitung pemicu utama (Top Driver) pada titik risiko tertinggi
peak_idx = int(df_res["risk_index"].idxmax())
peak_risk = float(df_res["risk_index"].iloc[peak_idx])
peak_time_val = df_res["_x_axis"].iloc[peak_idx]
peak_time_str = peak_time_val.strftime("%Y-%m-%d %H:%M") if hasattr(peak_time_val, "strftime") else f"Baris #{peak_time_val}"
z_peak = z_all.iloc[peak_idx]
top_driver_col = z_peak.idxmax()
top_driver_name = clean_label(top_driver_col)
top_driver_share = (z_peak.max() / (z_peak.sum() + 1e-9)) * 100

if current_risk >= threshold_red:
    status_label, st_cls = "RED", "st-red"
    msg = f"[{selected_well}] STATUS=RED | RISK={current_risk:.3f} | High anomaly detected on selected parameters."
    rekomendasi = "Segera lakukan pengecekan operasional di lapangan, evaluasi kondisi fisik choke valve, dan pertimbangkan penyesuaian bukaan choke sementara."
elif current_risk >= threshold_amber:
    status_label, st_cls = "AMBER", "st-amber"
    msg = f"[{selected_well}] STATUS=AMBER | RISK={current_risk:.3f} | Early deviation detected. Monitor trend."
    rekomendasi = "Lakukan pemantauan ketat terhadap tren parameter dalam 24–72 jam ke depan serta pastikan tidak ada gangguan sensor atau transien operasi normal."
else:
    status_label, st_cls = "GREEN", "st-ok"
    msg = f"[{selected_well}] STATUS=GREEN | RISK={current_risk:.3f} | Operation within baseline."
    rekomendasi = "Operasi sumur saat ini berada dalam batas normal (baseline). Lanjutkan pemantauan rutin."

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("ASSET", selected_well)
c2.metric("RISK INDEX", f"{current_risk:.3f}")
c3.metric("STATUS", status_label)
c4.metric("ALERT POINTS", str(alert_count))
c5.metric("FEATURES", str(len(selected_features)))

st.markdown(f"<div class='status-line {st_cls}'>{msg}</div>", unsafe_allow_html=True)

# ==========================================
# KOTAK KESIMPULAN OTOMATIS
# ==========================================
if alert_count == 0:
    ringkasan_teks = (
        f"Dari total <b>{total_rows:,}</b> data pengamatan pada aset <b>{selected_well}</b>, "
        f"tidak ditemukan anomali persisten (di atas ambang Amber {threshold_amber:.2f} selama minimal {min_persistence} titik berurutan). "
        f"Skor risiko tertinggi tercatat sebesar <b>{peak_risk:.3f}</b> pada <b>{peak_time_str}</b> dengan deviasi terbesar berasal dari parameter <b>{top_driver_name}</b> ({top_driver_share:.1f}%). "
        f"<b>Rekomendasi:</b> {rekomendasi}"
    )
else:
    ringkasan_teks = (
        f"Dari total <b>{total_rows:,}</b> data pengamatan pada aset <b>{selected_well}</b>, "
        f"model mendeteksi <b>{alert_count:,} titik anomali ({alert_pct:.1f}%)</b> yang melampaui ambang peringatan. "
        f"Puncak risiko tertinggi mencapai <b>{peak_risk:.3f}</b> pada <b>{peak_time_str}</b>, dengan pemicu penyimpangan utama berasal dari parameter <b>{top_driver_name}</b> (kontribusi <b>{top_driver_share:.1f}%</b>). "
        f"<b>Rekomendasi:</b> {rekomendasi}"
    )

st.markdown(
    f"""
    <div class="summary-box">
        <div class="summary-title">Kesimpulan Analisis Data</div>
        <div>{ringkasan_teks}</div>
    </div>
    """,
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs(["Trends", "Drivers & Alerts", "Data Table"])

with tab1:
    plot_param = st.selectbox(
        "Pilih parameter pembanding di grafik bawah:",
        selected_features,
        index=0,
        format_func=clean_label
    )
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=("Risk Index (Anomaly Score)", clean_label(plot_param))
    )
    fig.add_trace(
        go.Scatter(x=df_res["_x_axis"], y=df_res["risk_index"], name="Risk Index", mode="lines",
                   line=dict(color="#1F2328", width=1.6)),
        row=1, col=1
    )
    fig.add_hline(y=threshold_amber, line_dash="dot", line_color="#B45309", line_width=1.1, row=1, col=1)
    fig.add_hline(y=threshold_red, line_dash="dot", line_color="#B91C1C", line_width=1.1, row=1, col=1)
    fig.add_trace(
        go.Scatter(x=df_res["_x_axis"], y=X_df[plot_param], name=clean_label(plot_param), mode="lines",
                   line=dict(color="#0969DA", width=1.4)),
        row=2, col=1
    )
    fig.update_yaxes(title_text="Score", range=[0, 1.05], showgrid=True, gridcolor="#E5E7EB", row=1, col=1)
    fig.update_yaxes(title_text=clean_label(plot_param), showgrid=True, gridcolor="#E5E7EB", row=2, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="#E5E7EB")
    fig.update_layout(
        height=540, hovermode="x unified",
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        font=dict(family="ui-monospace, SFMono-Regular, Menlo, monospace", size=11, color="#1F2328"),
        margin=dict(l=45, r=45, t=45, b=25)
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
                orientation="h", marker_color="#1F2328",
                text=[f"{v:.1f}%" for v in driver_df["Share (%)"]],
                textposition="outside"
            )
        )
        fig_bar.update_layout(
            height=260, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            font=dict(family="ui-monospace, SFMono-Regular, Menlo, monospace", size=11, color="#1F2328"),
            xaxis=dict(range=[0, max(driver_df["Share (%)"].max() * 1.25, 40)], showgrid=True, gridcolor="#E5E7EB"),
            margin=dict(l=10, r=30, t=10, b=25)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        st.subheader("Alert Rows")
        alerts_df = df_res[df_res["alert_flag"]].drop(columns=["_x_axis"])
        if alerts_df.empty:
            st.caption("No alerts triggered.")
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
