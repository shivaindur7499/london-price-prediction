import streamlit as st
from joblib import load
import pandas as pd

st.set_page_config(page_title="London Property Price Predictor", layout="centered")
st.title("🏡 London Property Price Predictor")

# Load the model safely
try:
    model = load("knn_model.joblib")
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Model loading failed: {type(e).__name__}: {e}")
    st.stop()

# --- User Input Form ---
st.header("📋 Enter Property Details")

with st.form("prediction_form"):
    property_type = st.selectbox("Property Type", ["Flat", "House"])
    bedrooms = st.number_input("Bedrooms", min_value=0, step=1)
    bathrooms = st.number_input("Bathrooms", min_value=0, step=1)
    size = st.number_input("Size (sq ft)", min_value=0)
    postcode = st.selectbox("Postcode", ["E1", "W1", "N1"])
    area = st.selectbox("Area", ["East", "West", "North"])
    area_avg_price = st.number_input("Area Avg Price", min_value=0)

    submitted = st.form_submit_button("Predict Price")

# --- Predict ---
if submitted:
    input_data = pd.DataFrame({
        "Property Type": [property_type],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Size": [size],
        "Postcode": [postcode],
        "Area": [area],
        "Area_Avg_Price": [area_avg_price],
    })

    try:
        prediction = model.predict(input_data)[0]
        st.success(f"💰 Estimated Price: £{prediction:,.2f}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
