# ================================================================
# STREAMLIT APP -- Physics-Informed Digital Twin
# Cold Storage Cooling Predictor | 21 Physics-Informed Features
#
# IMPROVEMENTS MADE:
#   Fix 1 -- Plot range now matches slider range (no more 60-min cutoff)
#   Fix 2 -- Confidence band (+-1 MAE) shown on cooling curve
#   Fix 3 -- All velocity curves shown together for comparison
#
# HOW TO RUN:
#   cd C:/Users/Admin/Desktop/Cold_Storage_Digital_Twin/models
#   pip install -r ../requirements.txt
#   streamlit run app.py
# ================================================================

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import joblib
import pandas as pd
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Physics-Informed Digital Twin",
    page_icon="snowflake",
    layout="wide"
)

# ──────────────────────────────────────────────────────────────
# Load Model Artifacts
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_artifacts():
    base_dir    = Path(__file__).resolve().parent
    model_path  = base_dir / "model.pkl"
    scaler_path = base_dir / "scaler.pkl"
    t78_path    = base_dir / "t78_mixed.npy"

    if not (model_path.exists() and scaler_path.exists() and t78_path.exists()):
        st.error("Model files not found!")
        st.write("Ensure the following files are in the same folder as app.py:")
        st.write("  model.pkl  |  scaler.pkl  |  t78_mixed.npy")
        st.stop()

    model     = joblib.load(model_path)
    scaler    = joblib.load(scaler_path)
    t78_mixed = np.load(t78_path, allow_pickle=True).item()
    return model, scaler, t78_mixed


model, scaler, t78_mixed = load_model_artifacts()

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
AIR_TEMP = 1.0   # degrees C
MAE      = 0.8   # degrees C -- from experimental validation

VELS = [0.5, 1.0, 1.5, 2.0, 2.5]
COLORS = {
    0.5: '#4C9BE8',
    1.0: '#E85C5C',
    1.5: '#5CBE6E',
    2.0: '#B07FD4',
    2.5: '#F0A045'
}

# Dark plot style
BG_DARK  = '#0E1117'
BG_AXES  = '#161B22'
GRID_COL = '#2A2F3A'
TEXT_COL = '#E0E0E0'
SPINE_COL = '#2A2F3A'

# ──────────────────────────────────────────────────────────────
# Feature Engineering (21 Physics-Informed Features)
# ──────────────────────────────────────────────────────────────
def featurise21(t_arr, u_arr, t78d):
    t = np.asarray(t_arr, dtype=float)
    u = np.asarray(u_arr, dtype=float)

    vels  = np.array(sorted(t78d.keys()))
    times = np.array([t78d[k] for k in vels])
    t78_v = np.array([float(np.interp(ui, vels, times)) for ui in u])

    tn = t / np.maximum(t78_v, 0.01)
    tc = np.clip(tn, 1e-6, None)

    return np.column_stack([
        tn, u, tn * u, np.sqrt(tc), np.log1p(tn),
        tn**2, u**2, np.log1p(tn) * u, tn * u**2,
        np.exp(-tn * u * 0.5), t, t * u,
        np.sqrt(np.clip(t, 1e-6, None)),
        np.exp(-tn),
        np.exp(-tn * u / 1.5),
        u**0.6 / (1 + tn),
        np.log1p(tn)**2,
        t78_v,
        tn**3,
        u**3,
        np.sin(np.pi * np.clip(tn, 0, 1))
    ])

# ──────────────────────────────────────────────────────────────
# Prediction Functions
# ──────────────────────────────────────────────────────────────
def predict_temperature(time_val, velocity):
    X        = featurise21([time_val], [velocity], t78_mixed)
    X_scaled = scaler.transform(X)
    pred     = float(model.predict(X_scaled)[0])
    return max(pred, AIR_TEMP)

def predict_curve(velocity, t_max=120, n_points=400):
    t_arr    = np.linspace(0.01, t_max, n_points)
    X        = featurise21(t_arr, np.full(n_points, velocity), t78_mixed)
    X_scaled = scaler.transform(X)
    T_pred   = model.predict(X_scaled)
    T_pred   = np.maximum(T_pred, AIR_TEMP)
    return t_arr, T_pred

def get_t78(velocity):
    vels  = np.array(sorted(t78_mixed.keys()))
    times = np.array([t78_mixed[k] for k in vels])
    return float(np.interp(velocity, vels, times))

# ──────────────────────────────────────────────────────────────
# Dark Plot Helper
# ──────────────────────────────────────────────────────────────
def make_dark_fig(figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_AXES)
    ax.tick_params(colors=TEXT_COL, labelsize=10)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color(TEXT_COL)
    for spine in ax.spines.values():
        spine.set_edgecolor(SPINE_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.6, linestyle='-')
    return fig, ax

# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────
st.sidebar.header("Simulation Parameters")

velocity = st.sidebar.selectbox(
    "Inlet Air Velocity (m/s)",
    options=VELS,
    index=2
)

time_query = st.sidebar.slider(
    "Query Time (minutes)",
    min_value=0.1,
    max_value=120.0,
    value=10.0,
    step=0.1
)

show_all        = st.sidebar.checkbox("Compare All Velocities", value=False)
show_confidence = st.sidebar.checkbox("Show Confidence Band (+-MAE)", value=True)

# ──────────────────────────────────────────────────────────────
# Main Title
# ──────────────────────────────────────────────────────────────
st.title("Physics-Informed Digital Twin")
st.markdown(
    "Cold Storage Cooling Predictor &mdash; "
    "trained on CFD simulation data and validated against **297 experimental data points**."
)

# ──────────────────────────────────────────────────────────────
# Metrics Row
# ──────────────────────────────────────────────────────────────
predicted_temp = predict_temperature(time_query, velocity)
t78_val        = get_t78(velocity)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Predicted Temperature",
        value=f"{predicted_temp:.2f} C",
        help=f"At t = {time_query:.1f} min, u = {velocity} m/s"
    )

with col2:
    diff   = predicted_temp - 4.0
    status = "At / Below Target" if diff <= 0 else f"{diff:.2f} C Above Target"
    st.metric(label="Target Status (4 C)", value=status)

with col3:
    st.metric(
        label="Confidence Range",
        value=f"{predicted_temp - MAE:.2f} -- {predicted_temp + MAE:.2f} C",
        help=f"Model MAE = {MAE} C from experimental validation"
    )

st.markdown("---")

# ──────────────────────────────────────────────────────────────
# Cooling Curve Plot (dark theme matching screenshot)
# ──────────────────────────────────────────────────────────────
st.subheader("Predicted Cooling Curve")

fig, ax = make_dark_fig(figsize=(11, 5))

if show_all:
    for v in VELS:
        t_arr, T_arr = predict_curve(v, t_max=120)
        ax.plot(t_arr, T_arr, color=COLORS[v], linewidth=2,
                label=f'Model (u={v} m/s)')
        if show_confidence:
            ax.fill_between(t_arr, T_arr - MAE, T_arr + MAE,
                            color=COLORS[v], alpha=0.08)

    ax.axvline(time_query, color=TEXT_COL, linestyle='--',
               linewidth=0.8, alpha=0.5)
    ax.scatter([time_query], [predicted_temp],
               color='white', edgecolors=COLORS[velocity],
               linewidths=2, s=90, zorder=6,
               label=f'Query: {predicted_temp:.2f} C @ {time_query:.1f} min')

    title_str = f"Cooling Curves -- All Velocities | Query at {time_query:.1f} min"

else:
    t_arr, T_arr = predict_curve(velocity, t_max=120)

    if show_confidence:
        ax.fill_between(t_arr, T_arr - MAE, T_arr + MAE,
                        color=COLORS[velocity], alpha=0.15,
                        label=f'Confidence Band (+-{MAE} C)')

    ax.plot(t_arr, T_arr, color=COLORS[velocity], linewidth=2,
            label=f'Model (u={velocity} m/s)')

    # Dashed vertical line at query time (like screenshot)
    ax.axvline(time_query, color=TEXT_COL, linestyle='--',
               linewidth=0.9, alpha=0.6)

    # White circle with colored edge (like screenshot)
    ax.scatter([time_query], [predicted_temp],
               color='white', edgecolors=COLORS[velocity],
               linewidths=2.5, s=100, zorder=6,
               label=f'Query: {predicted_temp:.2f} C @ {time_query:.1f} min')

    title_str = f"Cooling Curve -- u = {velocity} m/s  |  t(7/8) = {t78_val:.2f} min"

# Reference lines
ax.axhline(4.0,      linestyle='--', color='#5CBE6E',
           linewidth=1.4, label='4 C target')
ax.axhline(AIR_TEMP, linestyle=':',  color=TEXT_COL,
           linewidth=1.0, alpha=0.6, label=f'Air ({AIR_TEMP:.1f} C)')

ax.set_xlim(0, 120)
ax.set_xlabel("Time (min)", fontsize=11)
ax.set_ylabel("Temperature (C)", fontsize=11)
ax.set_title(title_str, fontsize=13, pad=10)

legend = ax.legend(
    loc='upper right',
    facecolor=BG_DARK,
    edgecolor=SPINE_COL,
    labelcolor=TEXT_COL,
    fontsize=9.5
)

st.pyplot(fig)

# ──────────────────────────────────────────────────────────────
# Download
# ──────────────────────────────────────────────────────────────
st.subheader("Download Predicted Data")

if show_all:
    t_dl, _ = predict_curve(VELS[0], t_max=120)
    df_out  = pd.DataFrame({"Time (min)": t_dl})
    for v in VELS:
        _, T_dl = predict_curve(v, t_max=120)
        df_out[f"Temp u={v} m/s (C)"] = T_dl
    fname = "cooling_curves_all.csv"
else:
    t_dl, T_dl = predict_curve(velocity, t_max=120)
    df_out = pd.DataFrame({
        "Time (min)":            t_dl,
        "Predicted Temp (C)":    T_dl,
        f"Upper Bound +{MAE} C": T_dl + MAE,
        f"Lower Bound -{MAE} C": T_dl - MAE,
    })
    fname = f"cooling_curve_u{velocity}.csv"

st.download_button(
    label="Download CSV",
    data=df_out.to_csv(index=False).encode("utf-8"),
    file_name=fname,
    mime="text/csv"
)

# ──────────────────────────────────────────────────────────────
# Model Information
# ──────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("Model Information")
st.markdown(f"""
| Parameter | Value |
|---|---|
| **App** | Physics-Informed Digital Twin -- Cold Storage Cooling Predictor |
| **Model** | MLPRegressor (Neural Network) |
| **Features** | 21 physics-informed features |
| **Training Data** | CFD simulation data |
| **Validation** | 297 experimental data points |
| **Velocities** | 0.5 to 2.5 m/s |
| **R2** | approx. 0.99 |
| **MAE** | < {MAE} C |
| **Confidence Band** | +/- {MAE} C |
""")
