import streamlit as st
import pickle

st.set_page_config(page_title="London Property Price Predictor", layout="centered")
st.title("🏡 London Property Price Predictor")

# Try to load the model safely
try:
    with open("knn_model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    st.error(f"❌ Failed to load model: {type(e).__name__}: {e}")
    st.stop()

# Form for user input
with st.form("prediction_form"):
    st.subheader("📋 Enter Property Details")

    property_type = st.selectbox("Property Type", ["Apartment", "Flat", "House", "Studio"])
    bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, step=1, value=1)
    bathrooms = st.number_input("Bathrooms", min_value=0, max_value=20, step=1, value=1)
    size = st.number_input("Size (in sq ft)", min_value=100.0, step=10.0, value=500.0)
    postcode = st.text_input("Postcode (e.g., E14)", value="E14")
    area = st.selectbox("Area", ["Eastern", "Western", "Northern", "Southern", "South Western", "Central"])
    area_avg_price = st.number_input("Area Average Price (£)", min_value=0.0, value=1_000_000.0, step=10000.0)

    submit = st.form_submit_button("📈 Predict Price")

# Prediction logic
if submit:
    try:
        input_data = [[property_type, bedrooms, bathrooms, size, postcode, area, area_avg_price]]
        prediction = model.predict(input_data)[0]
        st.success(f"💷 Estimated Property Price: **£{prediction:,.2f}**")
    except Exception as e:
        st.error(f"⚠️ Prediction error: {type(e).__name__}: {e}")
