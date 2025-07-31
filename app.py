
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="London Property Price Predictor", layout="centered")
st.title("🏡 London Property Price Predictor")

st.markdown("""
This app predicts **London property prices** based on various features such as property type, number of rooms, area, and income category.
""")

# Input fields
property_type = st.selectbox("🏘 Property Type", ['Flat', 'Detached', 'Semi-Detached', 'Terraced', 'Other'])
bedrooms = st.number_input("🛏 Bedrooms", min_value=0, max_value=10, value=2)
bathrooms = st.number_input("🛁 Bathrooms", min_value=0, max_value=10, value=1)
size = st.number_input("📏 Size (sq ft)", min_value=100, max_value=10000, value=800)
postcode = st.selectbox("📍 Postcode", ['E14', 'SE1', 'SW1A', 'NW1', 'W1G'])  # sample
area = st.selectbox("🌍 Area", ['Canary Wharf', 'Waterloo', 'Westminster', 'Camden', 'Mayfair'])  # sample
price_category = st.selectbox("💰 Price Category", ['Low', 'High'])
area_avg_price = st.number_input("📊 Area Avg Price", min_value=50000, max_value=2000000, value=500000)

# Load model
try:
    model = joblib.load("knn_model.pkl")
except Exception as e:
    st.error(f"❌ Failed to load model: {type(e).__name__}: {e}")
    st.stop()

# Prediction
if st.button("🔍 Predict Price"):
    input_df = pd.DataFrame([[
        property_type, bedrooms, bathrooms, size, postcode, area, price_category, area_avg_price
    ]], columns=[
        "Property Type", "Bedrooms", "Bathrooms", "Size", "Postcode", "Area", "Price_Category", "Area_Avg_Price"
    ])

    try:
        prediction = model.predict(input_df)[0]
        st.success(f"🏷 Estimated Property Price: £{round(prediction):,}")
        st.balloons()
    except Exception as e:
        st.error(f"Prediction failed: {e}")
