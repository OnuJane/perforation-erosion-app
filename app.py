import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Perforation Erosion Predictor", layout="wide")
st.title("Perforation Erosion Predictor")

# Load model + expected features
model = joblib.load("final_ExtraTrees_binned_model.pkl")
FEATURES = joblib.load("final_model_features.pkl")  # 7 columns

# ---------------- Helpers ----------------
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        # core inputs
        "surface_pressure(psi)": "Surface_pressure(psi)",
        "Surface Pressure (psi)": "Surface_pressure(psi)",
        "SurfacePressure": "Surface_pressure(psi)",

        "injection_rate(bpm)": "Injection_rate(bpm)",
        "Injection Rate (bpm)": "Injection_rate(bpm)",
        "PumpRate(bpm)": "Injection_rate(bpm)",

        "cum_prop_lb": "CUM_PROP_LB",
        "Cum_Prop_LB": "CUM_PROP_LB",
        "Cumulative_Proppant_lb": "CUM_PROP_LB",

        "prop_lb_gal": "PROP_LB_GAL",
        "PPG": "PROP_LB_GAL",

        "prop_surf_lb_gal": "PROP_SURF_LB_GAL",
        "PROP_SURF_LB_GAL": "PROP_SURF_LB_GAL",

        "mesh": "mesh_size_num",
        "Mesh": "mesh_size_num",
        "Mesh_size": "mesh_size_num",

        # optional actuals (for validation)
        "PERFDIAM": "PERFDIAM_MEAN",
        "PERFDIAM_MEAN": "PERFDIAM_MEAN",
        "HYDRDIAM": "HYDR_DIAM_IN",
        "HYDR_DIAM_IN": "HYDR_DIAM_IN",
    }
    cols = {}
    for c in df.columns:
        key = c.strip()
        key_lower = key.lower()
        if key in rename_map:
            cols[key] = rename_map[key]
        elif key_lower in rename_map:
            cols[key] = rename_map[key_lower]
    return df.rename(columns=cols)

def ensure_required_inputs(df: pd.DataFrame, mesh_choice: str) -> pd.DataFrame:
    df = df.copy()

    # Create missing columns
    if "PROP_SURF_LB_GAL" not in df.columns:
        df["PROP_SURF_LB_GAL"] = df["PROP_LB_GAL"] if "PROP_LB_GAL" in df.columns else 0.0

    if "is_proppant" not in df.columns:
        if "PROP_LB_GAL" in df.columns:
            df["is_proppant"] = (pd.to_numeric(df["PROP_LB_GAL"], errors="coerce").fillna(0) > 0).astype(int)
        else:
            df["is_proppant"] = 0

    if "mesh_size_num" not in df.columns:
        df["mesh_size_num"] = str(mesh_choice)

    # Coerce numeric
    for c in ["CUM_PROP_LB", "Surface_pressure(psi)", "Injection_rate(bpm)", "PROP_LB_GAL", "PROP_SURF_LB_GAL"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["mesh_size_num"] = df["mesh_size_num"].astype(str)
    return df

def bin_and_aggregate(df: pd.DataFrame, bin_size: int) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["CUM_PROP_LB", "Surface_pressure(psi)", "Injection_rate(bpm)", "PROP_LB_GAL", "PROP_SURF_LB_GAL"])

    df["mass_bin"] = (df["CUM_PROP_LB"].astype(float) // bin_size) * bin_size

    agg = {
        "CUM_PROP_LB": "median",
        "Surface_pressure(psi)": "median",
        "Injection_rate(bpm)": "median",
        "PROP_LB_GAL": "median",
        "PROP_SURF_LB_GAL": "median",
        "is_proppant": "max",
        "mesh_size_num": lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0],
    }
    if "PERFDIAM_MEAN" in df.columns:
        agg["PERFDIAM_MEAN"] = "mean"
    if "HYDR_DIAM_IN" in df.columns:
        agg["HYDR_DIAM_IN"] = "mean"

    out = df.groupby("mass_bin", as_index=False).agg(agg).sort_values("CUM_PROP_LB").reset_index(drop=True)
    return out

def plot_curve(x, y_baseline, y_scn, y_true, ylabel, title, baseline_label="Predicted (baseline)", scenario_label="Predicted (scenario)"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y_baseline, linewidth=2.8, marker="o", markersize=3, label=baseline_label)

    if y_scn is not None:
        ax.plot(x, y_scn, linewidth=2.4, linestyle="--", marker="x", markersize=3, label=scenario_label)

    if y_true is not None:
        ax.plot(x, y_true, linewidth=2.0, linestyle=":", marker="s", markersize=3, label="Actual")

    ax.set_xlabel("Cumulative Proppant (lb)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig

# ---------------- Sidebar controls ----------------
st.sidebar.subheader("Mode")
mode = st.sidebar.radio("Choose mode", ["Field Upload (during pumping)", "Pre-Job Design (before pumping)"])

st.sidebar.subheader("Binning / Smoothing")
use_binning = st.sidebar.checkbox("Apply 5000-lb binning + aggregation", value=True)
bin_size = st.sidebar.number_input("Bin size (lb)", min_value=500, max_value=50000, value=5000, step=500)

st.sidebar.subheader("Mesh size")
mesh_choice = st.sidebar.selectbox("Use if file/design doesn't include mesh_size_num", ["20/40", "40/70", "100", "200", "Other"])
if mesh_choice == "Other":
    mesh_choice = st.sidebar.text_input("Type mesh_size_num", "20/40")

st.sidebar.subheader("Sensitivity (What-if)")
show_scenario = st.sidebar.checkbox("Overlay scenario curve", value=True)
rate_mult = st.sidebar.slider("Injection rate multiplier", 0.5, 1.5, 1.0, 0.05)
ppg_mult = st.sidebar.slider("Proppant concentration multiplier (PPG)", 0.5, 1.5, 1.0, 0.05)
press_offset = st.sidebar.slider("Surface pressure offset (psi)", -1500, 1500, 0, 50)

# ---------------- Main app logic ----------------
st.caption("Model inputs used: " + ", ".join(FEATURES))

df_model = None
raw_df = None

if mode == "Field Upload (during pumping)":
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        raw_df = pd.read_csv(uploaded)
        raw_df = standardize_columns(raw_df)

        st.subheader("Raw Data Preview")
        st.dataframe(raw_df.head(20), use_container_width=True)

        df = ensure_required_inputs(raw_df, mesh_choice)

        # optional binning
        if use_binning and bin_size > 0:
            df_model = bin_and_aggregate(df, int(bin_size))
            st.subheader("Binned/Aggregated Data (model input)")
            st.dataframe(df_model.head(30), use_container_width=True)
        else:
            df_model = df.dropna(subset=["CUM_PROP_LB", "Surface_pressure(psi)", "Injection_rate(bpm)", "PROP_LB_GAL", "PROP_SURF_LB_GAL"]).copy()

else:
    st.subheader("Pre-Job Design Inputs")

    colA, colB, colC = st.columns(3)
    with colA:
        total_prop = st.number_input("Total proppant (lb)", min_value=1000.0, value=250000.0, step=5000.0)
        n_points = st.number_input("Number of curve points", min_value=20, max_value=500, value=80, step=10)
    with colB:
        base_rate = st.number_input("Planned injection rate (bpm)", min_value=0.1, value=50.0, step=0.5)
        base_press = st.number_input("Planned surface pressure (psi)", min_value=0.0, value=6500.0, step=100.0)
    with colC:
        base_ppg = st.number_input("Planned proppant concentration (lb/gal)", min_value=0.0, value=4.5, step=0.1)
        # optional: pad fraction
        pad_frac = st.slider("Pad fraction (no proppant at start)", 0.0, 0.6, 0.15, 0.05)

    # Build synthetic “design schedule”
    cum = np.linspace(0, float(total_prop), int(n_points))

    # Create a simple pad stage (PPG=0 early)
    pad_cut = int(len(cum) * float(pad_frac))
    ppg_series = np.full_like(cum, float(base_ppg))
    if pad_cut > 0:
        ppg_series[:pad_cut] = 0.0

    df_model = pd.DataFrame({
        "CUM_PROP_LB": cum,
        "Surface_pressure(psi)": float(base_press),
        "Injection_rate(bpm)": float(base_rate),
        "PROP_LB_GAL": ppg_series,
        "PROP_SURF_LB_GAL": ppg_series,
        "mesh_size_num": str(mesh_choice),
    })
    df_model["is_proppant"] = (df_model["PROP_LB_GAL"] > 0).astype(int)

    if use_binning and bin_size > 0:
        df_model = bin_and_aggregate(df_model, int(bin_size))

    st.subheader("Generated Pre-Job Schedule (model input)")
    st.dataframe(df_model.head(30), use_container_width=True)

# If we have something to predict on:
if df_model is not None and len(df_model) > 0:

    # Check features exist
    missing = [c for c in FEATURES if c not in df_model.columns]
    if missing:
        st.error(f"Missing required model inputs: {missing}")
        st.stop()

    # Baseline prediction
    X = df_model[FEATURES].copy()
    pred = model.predict(X)
    df_model["PERFDIAM_PRED"] = pred[:, 0]
    df_model["HYDRDIAM_PRED"] = pred[:, 1]

    # Scenario prediction (sensitivity sliders)
    df_scn = None
    if show_scenario:
        df_scn = df_model.copy()
        df_scn["Injection_rate(bpm)"] = df_scn["Injection_rate(bpm)"] * rate_mult
        df_scn["PROP_LB_GAL"] = df_scn["PROP_LB_GAL"] * ppg_mult
        df_scn["PROP_SURF_LB_GAL"] = df_scn["PROP_SURF_LB_GAL"] * ppg_mult
        df_scn["Surface_pressure(psi)"] = df_scn["Surface_pressure(psi)"] + press_offset
        df_scn["is_proppant"] = (df_scn["PROP_LB_GAL"] > 0).astype(int)

        pred_s = model.predict(df_scn[FEATURES])
        df_model["PERFDIAM_PRED_SCN"] = pred_s[:, 0]
        df_model["HYDRDIAM_PRED_SCN"] = pred_s[:, 1]

    # ----- A: Key metrics -----
    st.subheader("Key Outputs")
    c1, c2 = st.columns(2)
    c1.metric("Final Predicted Perforation Diameter (in)", f"{df_model['PERFDIAM_PRED'].iloc[-1]:.4f}")
    c2.metric("Final Predicted Hydraulic Diameter (in)", f"{df_model['HYDRDIAM_PRED'].iloc[-1]:.4f}")

    if show_scenario and "PERFDIAM_PRED_SCN" in df_model.columns:
        c3, c4 = st.columns(2)
        c3.metric("Scenario Final Perf Diameter (in)", f"{df_model['PERFDIAM_PRED_SCN'].iloc[-1]:.4f}")
        c4.metric("Scenario Final Hydr Diameter (in)", f"{df_model['HYDRDIAM_PRED_SCN'].iloc[-1]:.4f}")

    st.info(
        "Curves show predicted erosion evolution as cumulative proppant increases. "
        "If actual columns exist in your uploaded file, we overlay them for validation."
    )

    # ----- Table -----
    st.subheader("Predictions Table")
    st.dataframe(df_model, use_container_width=True)

    # Optional actuals (if present)
    perf_true = df_model["PERFDIAM_MEAN"] if "PERFDIAM_MEAN" in df_model.columns else None
    hydr_true = df_model["HYDR_DIAM_IN"] if "HYDR_DIAM_IN" in df_model.columns else None

    # ----- A+B: Plots with scenario overlay -----
    st.subheader("Prediction Curves")
    colL, colR = st.columns(2)

    with colL:
        fig1 = plot_curve(
            df_model["CUM_PROP_LB"],
            df_model["PERFDIAM_PRED"],
            df_model["PERFDIAM_PRED_SCN"] if ("PERFDIAM_PRED_SCN" in df_model.columns) else None,
            perf_true,
            ylabel="Perforation Diameter (in)",
            title="Perf Diameter vs Cumulative Proppant",
        )
        st.pyplot(fig1)

    with colR:
        fig2 = plot_curve(
            df_model["CUM_PROP_LB"],
            df_model["HYDRDIAM_PRED"],
            df_model["HYDRDIAM_PRED_SCN"] if ("HYDRDIAM_PRED_SCN" in df_model.columns) else None,
            hydr_true,
            ylabel="Hydraulic Diameter (in)",
            title="Hydraulic Diameter vs Cumulative Proppant",
        )
        st.pyplot(fig2)

    # ----- Download -----
    st.subheader("Download")
    out = df_model.to_csv(index=False).encode("utf-8")
    st.download_button("Download predictions (CSV)", data=out, file_name="predictions.csv", mime="text/csv")

else:
    st.warning("Upload a file (Field mode) or enter design inputs (Pre-Job mode) to generate predictions.")