import streamlit as st

st.title("Railway Track Degradation Prediction System")

st.write("AI/ML-Based Railway Engineering Application")

track_age = st.number_input(
    "Enter Track Age (Years)",
    min_value=0,
    value=10
)

if st.button("Submit"):
    st.success(f"Track Age: {track_age} years")
