import streamlit as st
import pandas as pd
import joblib

# =====================================
# 1. APPLICATION CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Railway Track AI Prediction",
    page_icon="🚆",
    layout="wide"
)

# =====================================
# 2. LOAD TRAINED AI/ML MODEL
# =====================================

@st.cache_resource
def load_model():
    return joblib.load("railway_track_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load AI/ML model: {e}")
    st.stop()

# =====================================
# 3. APPLICATION HEADER
# =====================================

st.title("🚆 Railway Track Degradation Prediction System")

st.write(
    "AI/ML-Based Railway Track Degradation "
    "Prediction Using Random Forest Regression"
)

st.markdown("---")

# =====================================
# 4. INPUT PARAMETERS
# =====================================

st.header("Railway Track Input Parameters")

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

st.markdown("---")

# =====================================
# 5. PREPARE INPUT DATA
# =====================================

input_data = pd.DataFrame([{
    "Track_age_yrs": track_age,
    "Load_cycles_daily": load_cycles,
    "Load_amplitude_avg_N": load_amplitude,
    "Balast_thickness_inmm": ballast,
    "track_confining_pressure_kPa": pressure,
    "curve_radius_mm": radius
}])

# Match the feature order used during training
if hasattr(model, "feature_names_in_"):
    expected_features = list(model.feature_names_in_)
    if set(expected_features) == set(input_data.columns):
        input_data = input_data[expected_features]

# =====================================
# 6. AI/ML PREDICTION
# =====================================

st.header("AI/ML Track Degradation Prediction")

if st.button(
    "Predict Track Degradation",
    type="primary"
):

    try:

        prediction = model.predict(input_data)[0]

        st.success(
            "AI/ML Prediction Completed Successfully!"
        )

        st.metric(
            label="Predicted Track Degradation",
            value=f"{prediction:.4f}"
        )

        st.subheader("Input Data Used for Prediction")

        st.dataframe(
            input_data,
            use_container_width=True
        )

        # =====================================
        # 7. DOWNLOAD PREDICTION RESULT
        # =====================================

        result = input_data.copy()

        result["Predicted_Track_Degradation"] = prediction

        csv = result.to_csv(index=False)

        st.download_button(
            label="Download Prediction Report (CSV)",
            data=csv,
            file_name="Railway_Track_Prediction.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"Prediction error: {e}")

# =====================================
# 8. APPLICATION FOOTER
# =====================================

st.markdown("---")

st.caption(
    "AI/ML-Based Railway Track Degradation "
    "Prediction System | Academic Project"
)

st.warning(
    "Predictions are for academic demonstration only. "
    "The model must be validated before use in "
    "railway maintenance or safety decisions."
)
