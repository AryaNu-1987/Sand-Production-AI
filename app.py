import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Sand Production Early Warning",
    page_icon="🛢️",
    layout="wide"
)

st.title("🛢️ Sand Production & Choke Erosion Early Warning")
st.caption("Prototype Dashboard AI untuk Deteksi Dini Anomali Operasional Migas (WELL-07)")

# ==========================================
# 1. GENERATOR DATA SIMULASI (SCADA + EVENT)
# ==========================================
@st.cache_data
def generate_dummy_data(seed=42):
    np.random.seed(seed)
    rng = pd.date_range("2026-10-01 00:00:00", "2026-12-23 12:00:00", freq="1h", tz="UTC")
    n = len(rng)

    # Kondisi operasi normal (Steady)
    whp = np.random.normal(1200, 8, n)
    flp = np.random.normal(400, 6, n)
    q_liq = np.random.normal(3500, 40, n)
    vib_rms = np.random.normal(0.45, 0.04, n)
    acoustic = np.random.normal(12.0, 1.5, n)

    df = pd.DataFrame({
        "timestamp": rng,
        "well_id": "WELL-07",
        "choke_size_64": 28.0,
        "whp_psi": whp,
        "flp_psi": flp,
        "q_liq_bpd": q_liq,
        "vib_rms_band_b": vib_rms,
        "acoustic_sand_raw": acoustic,
        "regime_state": "STEADY",
        "data_quality_flag": "OK"
    })
    df["dp_choke_psi"] = df["whp_psi"] - df["flp_psi"]

    # Suntikkan simulasi Erosi Pasir / Choke menjelang 2026-12-20 12:00 UTC (T0)
    t0 = pd.Timestamp("2026-12-20 12:00:00", tz="UTC")
    mask_erosion = (df["timestamp"] >= t0 - pd.Timedelta(hours=72)) & (df["timestamp"] <= t0)
    n_er = mask_erosion.sum()
    ramp = np.linspace(0, 1, n_er)

    # Efek fisika: dP melebar, vibrasi naik, sinyal akustik naik bertahap
    df.loc[mask_erosion, "dp_choke_psi"] += ramp * 65
    df.loc[mask_erosion, "vib_rms_band_b"] += ramp * 0.45
    df.loc[mask_erosion, "acoustic_sand_raw"] += ramp * 18.0

    # Simulasi 1 periode sensor flatline (agar terlihat fitur data hygiene)
    mask_bad = (df["timestamp"] >= "2026-11-15 00:00:00+00:00") & (df["timestamp"] <= "2026-11-15 12:00:00+00:00")
    df.loc[mask_bad, "data_quality_flag"] = "FLATLINE"

    df_events = pd.DataFrame({
        "event_id": ["SND-202612-01"],
        "well_id": ["WELL-07"],
        "event_start_ts": [t0],
        "event_type": ["CHOKE_EROSION"]
    })

    return df, df_events

# ==========================================
# 2. MODEL AI BASELINE (ISOLATION FOREST)
# ==========================================
def run_ai_model(df, contamination=0.03):
    features = ["dp_choke_psi", "q_liq_bpd", "vib_rms_band_b", "acoustic_sand_raw"]
    df_model = df.copy()

    # Hanya latih menggunakan data STEADY & sensor OK dari 70% waktu awal
    split_idx = int(len(df_model) * 0.7)
    train_data = df_model.iloc[:split_idx]
    train_clean = train_data[(train_data["data_quality_flag"] == "OK") & (train_data["regime_state"] == "STEADY")]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_clean[features])
    X_all = scaler.transform(df_model[features])

    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(X_train)

    # Ubah raw decision function menjadi Risk Index (0.00 - 1.00)
    raw_scores = -model.decision_function(X_all)
    s_min, s_max = raw_scores.min(), raw_scores.max()
    risk_index = (raw_scores - s_min) / (s_max - s_min + 1e-9)

    df_model["risk_index"] = np.round(risk_index, 3)

    # Jika sensor bermasalah, paksa risk index jadi NaN (agar tidak memicu false alarm)
    df_model.loc[df_model["data_quality_flag"] != "OK", "risk_index"] = np.nan

    return df_model, split_idx

# ==========================================
# 3. SIDEBAR KONTROL INTERAKTIF
# ==========================================
st.sidebar.header("⚙️ Pengaturan Model & Alert")
threshold_amber = st.sidebar.slider("Ambang Status AMBER (Watch)", 0.40, 0.85, 0.65, 0.05)
threshold_red = st.sidebar.slider("Ambang Status RED (Action)", 0.60, 0.99, 0.80, 0.05)
days_view = st.sidebar.slider("Tampilkan N Hari Terakhir", 7, 60, 21)

# Jalankan pipeline
df_raw, df_events = generate_dummy_data()
df_res, split_idx = run_ai_model(df_raw)

# Filter tampilan waktu
cutoff_ts = df_res["timestamp"].max() - pd.Timedelta(days=days_view)
df_view = df_res[df_res["timestamp"] >= cutoff_ts].copy()

# Ambil status terakhir (saat ini)
latest_row = df_res.dropna(subset=["risk_index"]).iloc[-1]
current_risk = latest_row["risk_index"]

if current_risk >= threshold_red:
    status_label, status_color = "RED - ACTION REQUIRED", "red"
elif current_risk >= threshold_amber:
    status_label, status_color = "AMBER - WATCH", "orange"
else:
    status_label, status_color = "GREEN - NORMAL", "green"

# ==========================================
# 4. METRIK UTAMA (KPI CARDS)
# ==========================================
col1, col2, col3, col4 = st.columns(4)
col1.metric("Sumur / Aset", "WELL-07", "Choke 28/64\"")
col2.metric("Risk Index Saat Ini", f"{current_risk:.2f} / 1.00")
col3.metric("Status Operasional", status_label)
col4.metric("Kualitas Sensor", latest_row["data_quality_flag"])

# Kotak Mock Alert jika melewati ambang
if current_risk >= threshold_amber:
    st.warning(
        f"**[ALERT | SAND-EARLY-WARNING]** Terdeteksi anomali pada **WELL-07** "
        f"(Risk Index: `{current_risk:.2f}`). Segera jadwalkan *sand grab sample* dan cek *acoustic probe*."
    )
else:
    st.success("Sistem berjalan normal. Tidak ada tren erosi pasir atau anomali *choke* yang terdeteksi.")

st.divider()

# ==========================================
# 5. GRAFIK TREN INTERAKTIF
# ==========================================
st.subheader("📈 Tren Risk Index & Parameter Sensor")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

# Plot 1: Risk Index
ax1.plot(df_view["timestamp"], df_view["risk_index"], color="#0F2027", linewidth=1.8, label="Risk Index (AI)")
ax1.axhline(threshold_amber, color="orange", linestyle="--", label=f"Amber ({threshold_amber})")
ax1.axhline(threshold_red, color="#C72C41", linestyle="--", label=f"Red ({threshold_red})")
ax1.set_ylabel("Risk Index (0 - 1)")
ax1.set_ylim(0, 1.05)
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3)

# Plot 2: Parameter Fisika Utama
ax2.plot(df_view["timestamp"], df_view["dp_choke_psi"], color="#1f77b4", label="dP Choke (psi)")
ax2_twin = ax2.twinx()
ax2_twin.plot(df_view["timestamp"], df_view["vib_rms_band_b"], color="#C72C41", alpha=0.8, label="Vibrasi RMS (g)")
ax2.set_ylabel("dP Choke (psi)", color="#1f77b4")
ax2_twin.set_ylabel("Vibrasi RMS (g)", color="#C72C41")
ax2.grid(True, alpha=0.3)

# Gabungkan legend ax2
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

plt.tight_layout()
st.pyplot(fig)

# ==========================================
# 6. TABEL DATA & LOG TERAKHIR
# ==========================================
with st.expander("Lihat Data Mentah & Hasil Skor (20 Baris Terakhir)"):
    st.dataframe(df_res.tail(20), use_container_width=True)
