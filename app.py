st.sidebar.markdown("**DATA SOURCE**")
uploaded_file = st.sidebar.file_uploader(
    "Upload file (CSV / Excel / JSON / Parquet)",
    type=["csv", "xlsx", "xls", "tsv", "txt", "json", "parquet"],
    label_visibility="collapsed"
)

required_cols = ["timestamp", "dp_choke_psi", "q_liq_bpd", "vib_rms_band_b", "acoustic_sand_raw"]
feature_labels = {
    "dp_choke_psi": "dP Choke (psi)",
    "q_liq_bpd": "Liquid Rate (bpd)",
    "vib_rms_band_b": "Vib RMS (g)",
    "acoustic_sand_raw": "Acoustic Raw"
}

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

if uploaded_file is not None:
    try:
        df_raw = read_any_tabular(uploaded_file)
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        st.stop()

    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()
    df_raw["timestamp"] = pd.to_datetime(df_raw["timestamp"], errors="coerce")
    df_raw = df_raw.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if "data_quality_flag" not in df_raw.columns:
        df_raw["data_quality_flag"] = "OK"
    if "regime_state" not in df_raw.columns:
        df_raw["regime_state"] = "STEADY"
    if "well_id" not in df_raw.columns:
        df_raw["well_id"] = "CUSTOM-WELL"
else:
    df_raw = load_sample_data()
    st.sidebar.caption("Using sample data (WELL-07)")
