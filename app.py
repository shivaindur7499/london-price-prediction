
import streamlit as st
from joblib import load

st.set_page_config(page_title="London Property Price Predictor", layout="centered")
st.title("🏡 London Property Price Predictor")

# Load the model safely
try:
    model = load("knn_model.joblib")
except Exception as e:
    st.error(f"❌ Model loading failed: {type(e).__name__}: {e}")
    st.stop()

st.success("✅ Model loaded successfully!")
