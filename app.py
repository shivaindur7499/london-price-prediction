import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from joblib import dump, load
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("healthcare-dataset-stroke-data.csv")
    df.drop(columns=["id"], inplace=True)
    df["bmi"].fillna(df["bmi"].median(), inplace=True)
    return df

# Train model (cached)
@st.cache_resource
def train_model(df):
    y = df["stroke"].astype(int)
    X = df.drop(columns=["stroke"])

    categorical_cols = X.select_dtypes("object").columns.tolist()
    numeric_cols = X.select_dtypes(exclude="object").columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", KNeighborsClassifier())
    ])

    param_grid = {
        "model__n_neighbors": [3, 5, 7],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    grid = GridSearchCV(pipe, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)

    return grid.best_estimator_, X_test, y_test

# App layout
st.set_page_config("Stroke Prediction with KNN", layout="centered")
st.title("🧠 Stroke Prediction App (KNN Classifier)")

st.markdown("Predict stroke risk based on user input using a trained KNN model.")

# Load data and model
data = load_data()
model, X_test, y_test = train_model(data)

with st.expander("📊 Show Sample Data"):
    st.dataframe(data.head())

# User input
st.header("📝 Enter Patient Details")

user_input = {}

user_input["gender"] = st.selectbox("Gender", ["Male", "Female", "Other"])
user_input["age"] = st.slider("Age", 0, 100, 45)
user_input["hypertension"] = st.selectbox("Hypertension", [0, 1])
user_input["heart_disease"] = st.selectbox("Heart Disease", [0, 1])
user_input["ever_married"] = st.selectbox("Ever Married", ["Yes", "No"])
user_input["work_type"] = st.selectbox("Work Type", data["work_type"].unique())
user_input["Residence_type"] = st.selectbox("Residence Type", data["Residence_type"].unique())
user_input["avg_glucose_level"] = st.number_input("Average Glucose Level", value=100.0)
user_input["bmi"] = st.number_input("BMI", value=25.0)
user_input["smoking_status"] = st.selectbox("Smoking Status", data["smoking_status"].dropna().unique())

input_df = pd.DataFrame([user_input])

if st.button("Predict Stroke Risk"):
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    
    st.subheader("🔍 Prediction Result")
    st.write(f"**Stroke Risk:** {'High' if prediction == 1 else 'Low'}")
    st.write(f"**Probability of Stroke:** {proba:.2%}")

    st.success("Prediction completed!")

# Evaluation section
with st.expander("📈 Model Evaluation on Test Set"):
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    st.json(report)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    st.pyplot(fig)

    roc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    st.metric("ROC-AUC Score", f"{roc:.3f}")