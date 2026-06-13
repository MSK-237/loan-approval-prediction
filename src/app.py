# Kredi onay tahmini için Streamlit uygulaması

import streamlit as st
import pandas as pd
import joblib

model = joblib.load("loan_approval_xgb_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Loan Approval Prediction", layout="centered")

st.title("Loan Approval Prediction")
st.write(
    "Bu uygulama, başvuru sahibinin finansal bilgilerine göre kredi onay durumunu tahmin eder."
)

person_age = st.number_input("Yaş", min_value=18, max_value=100, value=30)
person_income = st.number_input("Yıllık Gelir", min_value=0, value=50000)
person_home_ownership = st.selectbox(
    "Ev Sahipliği Durumu",
    ["RENT", "MORTGAGE", "OWN", "OTHER"]
)
person_emp_length = st.number_input("Çalışma Süresi (Yıl)", min_value=0.0, max_value=50.0, value=5.0)

loan_intent = st.selectbox(
    "Kredi Amacı",
    ["EDUCATION", "MEDICAL", "PERSONAL", "VENTURE", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
)

loan_grade = st.selectbox(
    "Kredi Notu",
    ["A", "B", "C", "D", "E", "F", "G"]
)

loan_amnt = st.number_input("Kredi Tutarı", min_value=0, value=10000)
loan_int_rate = st.number_input("Faiz Oranı", min_value=0.0, max_value=40.0, value=10.0)
loan_percent_income = st.number_input("Kredinin Gelire Oranı", min_value=0.0, max_value=1.0, value=0.20)

cb_person_default_on_file = st.selectbox(
    "Geçmiş Temerrüt Kaydı",
    ["N", "Y"]
)

cb_person_cred_hist_length = st.number_input(
    "Kredi Geçmişi Uzunluğu (Yıl)",
    min_value=0,
    max_value=50,
    value=5
)

input_data = pd.DataFrame({
    "person_age": [person_age],
    "person_income": [person_income],
    "person_home_ownership": [person_home_ownership],
    "person_emp_length": [person_emp_length],
    "loan_intent": [loan_intent],
    "loan_grade": [loan_grade],
    "loan_amnt": [loan_amnt],
    "loan_int_rate": [loan_int_rate],
    "loan_percent_income": [loan_percent_income],
    "cb_person_default_on_file": [cb_person_default_on_file],
    "cb_person_cred_hist_length": [cb_person_cred_hist_length]
})

input_data["income_to_loan_ratio"] = input_data["person_income"] / input_data["loan_amnt"]
input_data["credit_hist_age_ratio"] = input_data["cb_person_cred_hist_length"] / input_data["person_age"]
input_data["emp_age_ratio"] = input_data["person_emp_length"] / input_data["person_age"]

input_encoded = pd.get_dummies(input_data)

input_encoded = input_encoded.reindex(
    columns=model_columns,
    fill_value=0
)

if st.button("Tahmin Et"):
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    if prediction == 1:
        st.error("Sonuç: Kredi başvurusu riskli görünüyor.")
    else:
        st.success("Sonuç: Kredi başvurusu uygun görünüyor.")

    st.write(f"Risk Olasılığı: %{probability * 100:.2f}")