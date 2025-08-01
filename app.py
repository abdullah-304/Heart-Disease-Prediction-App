import streamlit as st
import numpy as np
import joblib

# Load the saved model and scaler
model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

# Streamlit UI
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.title("💓 Heart Disease Prediction App")
st.markdown("This app uses a machine learning model to predict the likelihood of heart disease based on medical data.")

# Input form
with st.form("prediction_form"):
    st.subheader("Enter Patient Information:")

    age = st.slider("Age", 20, 80, 45)
    sex = st.radio("Sex", ["Male", "Female"])
    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
    trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fbs = st.radio("Fasting Blood Sugar > 120 mg/dl?", ["No", "Yes"])
    restecg = st.selectbox("Resting ECG", [0, 1, 2])
    thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)
    exang = st.radio("Exercise-Induced Angina", ["No", "Yes"])
    oldpeak = st.slider("ST Depression", 0.0, 6.0, 1.0)
    slope = st.selectbox("Slope of Peak Exercise ST Segment", [0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (0–3)", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia", [1, 2, 3])

    submitted = st.form_submit_button("Predict")

# Encode categorical inputs
if submitted:
    input_data = np.array([[age,
                            1 if sex == "Male" else 0,
                            cp,
                            trestbps,
                            chol,
                            1 if fbs == "Yes" else 0,
                            restecg,
                            thalach,
                            1 if exang == "Yes" else 0,
                            oldpeak,
                            slope,
                            ca,
                            thal]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.error("⚠️ The model predicts: Heart Disease Detected")
    else:
        st.success("✅ The model predicts: No Heart Disease")

    st.markdown("Note: This prediction is based on historical data and should not replace professional medical advice.")
