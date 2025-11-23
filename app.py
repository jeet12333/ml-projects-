import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# =========================
#  TRAIN MODEL FUNCTION
# =========================
def train_model():

    df = pd.read_csv("synthetic_heart_disease_dataset.csv")

    selected_features = [
        'Age', 'Hypertension', 'Diabetes', 'Hyperlipidemia',
        'Previous_Heart_Attack', 'Systolic_BP', 'Diastolic_BP',
        'Cholesterol_Total', 'Blood_Sugar_Fasting', 'Heart_Rate',
        'Smoking', 'Physical_Activity'
    ]

    target = 'Heart_Disease'

    df = df[selected_features + [target]]

    # Handle missing values
    df.fillna(df.mode().iloc[0], inplace=True)

    # Label encode if needed
    label_cols = df.select_dtypes(include=['object']).columns
    le_dict = {}
    for col in label_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le

    joblib.dump(le_dict, "label_encoders.pkl")

    X = df[selected_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    joblib.dump(model, "model.pkl")

    return accuracy, report


# =========================
#  STREAMLIT APP
# =========================
st.title("❤️ Heart Disease Risk Prediction App")

# -------------------------
# Train model if not exists
# -------------------------
if not os.path.exists("model.pkl"):
    st.warning("Model not found. Training model...")
    acc, rep = train_model()
    st.success("Model trained successfully!")
    st.write("Accuracy:", acc)
    st.text(rep)

# Load saved model
model = joblib.load("model.pkl")

st.header("Enter Patient Details")

# Input fields
Age = st.number_input("Age", 1, 120, 30)
Hypertension = st.selectbox("Hypertension", [0, 1])
Diabetes = st.selectbox("Diabetes", [0, 1])
Hyperlipidemia = st.selectbox("Hyperlipidemia", [0, 1])
Previous_Heart_Attack = st.selectbox("Previous Heart Attack", [0, 1])
Systolic_BP = st.number_input("Systolic BP", 50, 250, 120)
Diastolic_BP = st.number_input("Diastolic BP", 40, 150, 80)
Cholesterol_Total = st.number_input("Total Cholesterol", 50, 400, 180)
Blood_Sugar_Fasting = st.number_input("Fasting Blood Sugar", 50, 300, 90)
Heart_Rate = st.number_input("Heart Rate", 30, 200, 75)
Smoking = st.selectbox("Smoking", [0, 1])
Physical_Activity = st.selectbox("Physical Activity (Active=1 / Not=0)", [0, 1])

# Predict Button
if st.button("Predict Risk"):

    user_data = np.array([
        Age, Hypertension, Diabetes, Hyperlipidemia,
        Previous_Heart_Attack, Systolic_BP, Diastolic_BP,
        Cholesterol_Total, Blood_Sugar_Fasting, Heart_Rate,
        Smoking, Physical_Activity
    ]).reshape(1, -1)

    prob = model.predict_proba(user_data)[0][1] * 100
    prob = round(prob, 2)

    st.subheader(f"🩺 Heart Disease Risk: **{prob}%**")

    if prob >= 80:
        st.error("⚠️ HIGH RISK — Red Zone")
    elif prob >= 40:
        st.warning("⚠️ MEDIUM RISK — Yellow Zone")
    else:
        st.success("✅ LOW RISK — Green Zone")
