import streamlit as st
import pandas as pd
import joblib

# Application settings
st.set_page_config(
    page_title="Railway Track AI Prediction",
    page_icon="🚆",
    layout="wide"
)

# Load trained AI/ML model
@st.cache_resource
def load_model():
    return joblib.load("railway_track_model.pkl")

model = load_model()

# Application heading
st.title("🚆 Railway Track Degradation Prediction System")

st.write(
    "AI/ML-Based Railway Track Degradation "
    "Prediction using Random Forest Regression"
)

st.subheader("Enter Railway Track Parameters")

# Create input fields
col1, col2 = st.columns(2)

with col1:
    track_age = st.number_input(
        "Track Age (Years)",
        min_value=0.0,
        value=10.0
    )

    load_cycles = st.number_input(
        "Daily Load Cycles",
        min_value=0.0,
        value=500.0
    )

    load_amplitude = st.number_input(
        "Average Load Amplitude (N)",
        min_value=0.0,
        value=100000.0
    )

with col2:
    ballast = st.number_input(
        "Ballast Thickness (mm)",
        min_value=0.0,
        value=300.0
    )

    pressure = st.number_input(
        "Track Confining Pressure (kPa)",
        min_value=0.0,
        value=50.0
    )

    radius = st.number_input(
        "Curve Radius (Dataset Units)",
        min_value=0.0,
        value=1000.0
    )

# Prediction
if st.button("Predict Track Degradation"):

    input_data = pd.DataFrame([{
        "Track_age_yrs": track_age,
        "Load_cycles_daily": load_cycles,
        "Load_amplitude_avg_N": load_amplitude,
        "Balast_thickness_inmms": ballast,
        "track_confining_pressure_kPas": pressure,
        "curve_radius_mm": radius
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.success(
            f"Predicted Track Degradation: {prediction:.4f}"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.caption(
    "Academic demonstration only. Predictions must be "
    "validated before use in railway engineering decisions."
)
