import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Customer Churn Prediction")

st.title("Customer Churn Prediction")

tenure = st.number_input("Tenure", min_value=0, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

if st.button("Predict"):

    data = {}

    # Create all columns with default value 0
    for col in model_columns:
        data[col] = 0

    # Fill important columns
    if "tenure" in data:
        data["tenure"] = tenure

    if "MonthlyCharges" in data:
        data["MonthlyCharges"] = monthly_charges

    if "TotalCharges" in data:
        data["TotalCharges"] = total_charges

    input_df = pd.DataFrame([data])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("High Churn Risk")
    else:
        st.success("Low Churn Risk")