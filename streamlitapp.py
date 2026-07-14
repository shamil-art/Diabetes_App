import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load the trained model and scaler
try:
    model = joblib.load('logistic_regression_model.joblib')
    scaler = joblib.load('standard_scaler.joblib')
    st.success("Model and scaler loaded successfully!")
except Exception as e:
    st.error(f"Error loading model or scaler: {e}")
    st.stop() # Stop the app if essential components can't be loaded

# Set the title of the app
st.title('Diabetes Prediction App')
st.write("Enter the patient's details to predict the likelihood of diabetes.")

# Input fields for features
# Based on the features in your X (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age)

pregnancies = st.number_input('Pregnancies', min_value=0, max_value=17, value=3)
glucose = st.number_input('Glucose', min_value=0, max_value=200, value=120)
blood_pressure = st.number_input('Blood Pressure', min_value=0, max_value=122, value=70)
skin_thickness = st.number_input('Skin Thickness', min_value=0, max_value=99, value=20)
insulin = st.number_input('Insulin', min_value=0, max_value=846, value=79)
bmi = st.number_input('BMI', min_value=0.0, max_value=67.1, value=32.0)
dpf = st.number_input('Diabetes Pedigree Function', min_value=0.0, max_value=2.42, value=0.471)
age = st.number_input('Age', min_value=21, max_value=81, value=33)

# Create a button for prediction
if st.button('Predict Diabetes') and model is not None and scaler is not None:
    # Collect inputs into a numpy array
    input_data = np.array([[
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, dpf, age
    ]])

    # Scale the input data using the loaded scaler
    scaled_input_data = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(scaled_input_data)
    prediction_proba = model.predict_proba(scaled_input_data)

    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.error(f"The model predicts: Diabetes (Probability: {prediction_proba[0, 1]:.2f})")
    else:
        st.success(f"The model predicts: No Diabetes (Probability: {prediction_proba[0, 0]:.2f})")

    st.write("Disclaimer: This is a predictive model and should not be used as medical advice.")

# To run this Streamlit app locally, save the above code as app.py and run 'streamlit run app.py' in your terminal.
