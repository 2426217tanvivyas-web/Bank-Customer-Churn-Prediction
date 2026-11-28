import streamlit as st
import pandas as pd
import joblib

st.title("Bank Customer Churn Prediction System")

# Load Model
model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
columns = joblib.load("models/columns.pkl")

st.success("Model Loaded Successfully!")

st.write("Enter Customer Details")

# Input Fields
credit_score = st.number_input("Credit Score", 300, 900, 650)
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", 18, 100, 35)
tenure = st.slider("Tenure (Years)", 0, 10, 5)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
has_card = st.selectbox("Has Credit Card", ["Yes", "No"])
active_member = st.selectbox("Is Active Member", ["Yes", "No"])
salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

if st.button("Predict Customer Churn"):

    input_data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_card == "Yes" else 0,
        "IsActiveMember": 1 if active_member == "Yes" else 0,
        "EstimatedSalary": salary
    }])

    # Encoding
    input_data = pd.get_dummies(
        input_data,
        columns=["Geography", "Gender"],
        drop_first=True,
        dtype=int
    )

    # Match Model Columns
    input_data = input_data.reindex(columns=columns, fill_value=0)

    # Scaling
    scale_columns = [
        "CreditScore", "Age", "Tenure",
        "Balance", "NumOfProducts", "EstimatedSalary"
    ]

    input_data[scale_columns] = scaler.transform(
        input_data[scale_columns]
    )

    # Prediction
    prediction = model.predict(input_data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Customer may leave the bank (Churn).")
    else:
        st.success("✅ Customer is likely to stay with the bank.")