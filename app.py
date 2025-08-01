import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor

st.set_page_config(page_title="🏡 London Property Price Predictor", layout="centered")
st.title("🏡 London Property Price Predictor")

@st.cache_resource
def train_model():
    # Dummy training data (replace with your dataset if needed)
    data = pd.DataFrame({
        'Property Type': ['Flat', 'House', 'Flat'],
        'Bedrooms': [2, 3, 1],
        'Bathrooms': [1, 2, 1],
        'Size': [750, 1200, 500],
        'Postcode': ['E1', 'W1', 'N1'],
        'Area': ['East', 'West', 'North'],
        'Area_Avg_Price': [450000, 700000, 300000],
        'Price': [475000, 715000, 320000]
    })

    X = data.drop(columns='Price')
    y = data['Price']

    num_cols = ['Bedrooms', 'Bathrooms', 'Size', 'Area_Avg_Price']
    cat_cols = ['Property Type', 'Postcode', 'Area']

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer()),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", KNeighborsRegressor(n_neighbors=2))
    ])

    model.fit(X, y)
    return model

model = train_model()
st.success("✅ Model trained and ready to use!")

# --- Prediction UI
st.subheader("Enter Property Details:")

property_type = st.selectbox("Property Type", ["Flat", "House"])
bedrooms = st.number_input("Bedrooms", 1, 10, 2)
bathrooms = st.number_input("Bathrooms", 1, 5, 1)
size = st.number_input("Size (sqft)", 100, 5000, 750)
postcode = st.selectbox("Postcode", ["E1", "W1", "N1"])
area = st.selectbox("Area", ["East", "West", "North"])
area_avg_price = st.number_input("Area Avg. Price (£)", 100000, 2000000, 450000)

if st.button("Predict Price"):
    input_df = pd.DataFrame([{
        'Property Type': property_type,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Size': size,
        'Postcode': postcode,
        'Area': area,
        'Area_Avg_Price': area_avg_price
    }])
    prediction = model.predict(input_df)[0]
    st.success(f"🏷️ Estimated Property Price: £{int(prediction):,}")
