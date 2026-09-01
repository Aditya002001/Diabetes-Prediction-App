import streamlit as st
import pandas as pd
import joblib

# Load trained model and scaler
rfc_model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")


# App title
st.title("Diabetes Prediction System")

st.write("Enter patient information below to predict the likelihood of diabetes.")


# User input fields
pregnancies = st.number_input(
    "Pregnancies",
    min_value=0,
    value=0
)

glucose = st.number_input(
    "Glucose",
    min_value=0.0
)

blood_pressure = st.number_input(
    "Blood Pressure",
    min_value=0.0
)

skin_thickness = st.number_input(
    "Skin Thickness",
    min_value=0.0
)

insulin = st.number_input(
    "Insulin",
    min_value=0.0
)

bmi = st.number_input(
    "BMI",
    min_value=0.0
)

diabetes_pedigree = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0
)

age = st.number_input(
    "Age",
    min_value=1,
    value=20
)


# Prediction
if st.button("Predict Diabetes"):

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]
    )

    # Apply scaling
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = rfc_model.predict(input_scaled)[0]

    # Probability
    probability = rfc_model.predict_proba(input_scaled)[0][1]

    # Display result
    if prediction == 1:
        st.error("Prediction: Diabetes Detected")
    else:
        st.success("Prediction: No Diabetes Detected")

    st.write(f"Probability of Diabetes: {probability:.2%}")