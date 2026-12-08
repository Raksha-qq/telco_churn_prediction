import joblib
import pandas as pd
import streamlit as st

st.title("Customer Churn Predictor")
st.write("Enter a customer's details to estimate their risk of leaving.")

bundle = joblib.load("churn_model.joblib")
model = bundle["model"]
threshold = bundle["threshold"]
columns = bundle["columns"]

yn = ["Yes", "No"]
addon = ["Yes", "No", "No internet service"]

left, right = st.columns(2)
with left:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Has partner", yn)
    dependents = st.selectbox("Has dependents", yn)
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone service", yn)
    lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
with right:
    security = st.selectbox("Online security", addon)
    backup = st.selectbox("Online backup", addon)
    protection = st.selectbox("Device protection", addon)
    support = st.selectbox("Tech support", addon)
    tv = st.selectbox("Streaming TV", addon)
    movies = st.selectbox("Streaming movies", addon)
    paperless = st.selectbox("Paperless billing", yn)
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0)

total = st.number_input("Total charges ($)", 0.0, 10000.0, float(monthly * tenure))

data = {
    "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner, "Dependents": dependents, "tenure": tenure,
    "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
    "OnlineSecurity": security, "OnlineBackup": backup,
    "DeviceProtection": protection, "TechSupport": support,
    "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
    "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": total,
}

if st.button("Predict"):
    row = pd.DataFrame([data])[columns]
    prob = model.predict_proba(row)[0, 1]
    st.metric("Churn score", f"{prob:.0%}")
    if prob >= threshold:
        st.error("High risk: consider a retention offer.")
    else:
        st.success("Lower risk.")
    st.caption("The score is a risk ranking, not an exact probability, because the model was trained with balanced class weights.")
