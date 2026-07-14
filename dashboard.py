import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Insurance Fraud Detection Engine", layout="wide")
st.title("Financial Claims Fraud Detection Engine")

@st.cache_resource
def load_assets():
    preprocessor = joblib.load("preprocessor.joblib")
    xgb_model = joblib.load("xgb_model.joblib")
    lr_model = joblib.load("lr_model.joblib")
    dt_model = joblib.load("dt_model.joblib")
    rf_model = joblib.load("rf_model.joblib")
    return preprocessor, xgb_model, lr_model, dt_model, rf_model

preprocessor, xgb_model, lr_model, dt_model, rf_model = load_assets()

st.subheader("Enter Claim Details")

tab1, tab2, tab3 = st.tabs([
    "Policyholder & Driver Profile", 
    "Vehicle & Policy Details", 
    "Incident & Claim Context"
])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        sex = st.selectbox("Sex", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Widow", "Divorced"])
        age = st.number_input("Exact Age", min_value=16, max_value=100, value=35)
        age_holder = st.selectbox("Age of Policy Holder (Bracket)", [
            "31 to 35", "36 to 40", "41 to 50", "51 to 65", "26 to 30", 
            "21 to 25", "16 to 17", "18 to 20", "over 65"
        ])
    with col2:
        driver_rating = st.selectbox("Driver Rating", [1, 2, 3, 4])
        number_of_cars = st.selectbox("Number of Cars on Policy", [
            "1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"
        ])
with tab2:
    col1, col2 = st.columns(2)
    with col1:
        make = st.selectbox("Vehicle Make", [
            "Pontiac", "Toyota", "Honda", "Mazda", "Chevrolet", "Accura", 
            "Ford", "VW", "Dodge", "Saab", "Mercury", "Saturn", "Nisson", 
            "BMW", "Jaguar", "Porche", "Mekury", "Ferrari", "Lexus"
        ])
        vehicle_category = st.selectbox("Vehicle Category", ["Sedan", "Sport", "Utility"])
        vehicle_price = st.selectbox("Vehicle Price", [
            "more than 69000", "20000 to 29000", "30000 to 39000", 
            "less than 20000", "40000 to 59000", "60000 to 69000"
        ])
        age_of_vehicle = st.selectbox("Age of Vehicle", [
            "3 years", "4 years", "5 years", "6 years", "7 years", 
            "more than 7", "new", "2 years"
        ])
    with col2:
        base_policy = st.selectbox("Base Policy Type", ["Liability", "Collision", "All Perils"])
        policy_type = st.selectbox("Detailed Policy Type", [
            "Sedan - Liability", "Sedan - Collision", "Sedan - All Perils", 
            "Sport - Liability", "Sport - Collision", "Sport - All Perils", 
            "Utility - Liability", "Utility - Collision", "Utility - All Perils"
        ])
        deductible = st.selectbox("Deductible Amount ($)", [400, 300, 500, 700, 1000])
        agent_type = st.selectbox("Agent Type", ["External", "Internal"])
with tab3:
    col1, col2 = st.columns(2)
    with col1:
        month = st.selectbox("Month of Accident", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        week_of_month = st.slider("Week of Month (Accident)", 1, 5, 2)
        day_of_week = st.selectbox("Day of Week (Accident)", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        accident_area = st.selectbox("Accident Area", ["Urban", "Rural"])
        fault = st.selectbox("Who was at Fault?", ["Policy Holder", "Third Party"])
        rep_number = st.number_input("Representative Number ID", min_value=1, max_value=16, value=1)
        year = st.number_input("Year of Accident", min_value=1990, max_value=2030, value=2026)
    with col2:
        month_claimed = st.selectbox("Month Claimed", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        week_of_month_claimed = st.slider("Week of Month (Claimed)", 1, 5, 2)
        day_of_week_claimed = st.selectbox("Day of Week (Claimed)", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        
        days_policy_accident = st.selectbox("Days: Policy to Accident", [
            "more than 30", "none", "1 to 7 days", "8 to 15 days", "16 to 30 days"
        ])
        days_policy_claim = st.selectbox("Days: Policy to Claim", [
            "more than 30", "none", "15 to 30 days", "8 to 15 days"
        ])
        past_number_of_claims = st.selectbox("Past Number of Claims", ["none", "1", "2 to 4", "more than 4"])
        number_of_suppliments = st.selectbox("Number of Supplements", ["none", "1 to 2", "3 to 5", "more than 5"])
        address_change_claim = st.selectbox("Address Change Relative to Claim", [
            "no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"
        ])
        police_report_filed = st.selectbox("Police Report Filed?", ["No", "Yes"])
        witness_present = st.selectbox("Witness Present?", ["No", "Yes"])
st.write("---")
if st.button("Run Fraud Risk Analysis", type="primary", use_container_width=True):
    input_dict = {
        'Month': month,
        'WeekOfMonth': week_of_month,
        'DayOfWeek': day_of_week,
        'Make': make,
        'AccidentArea': accident_area,
        'DayOfWeekClaimed': day_of_week_claimed,
        'MonthClaimed': month_claimed,
        'WeekOfMonthClaimed': week_of_month_claimed,
        'Sex': sex,
        'MaritalStatus': marital_status,
        'Age': age,
        'Fault': fault,
        'PolicyType': policy_type,
        'VehicleCategory': vehicle_category,
        'VehiclePrice': vehicle_price,
        'RepNumber': rep_number,
        'Deductible': deductible,
        'DriverRating': driver_rating,
        'Days_Policy_Accident': days_policy_accident,
        'Days_Policy_Claim': days_policy_claim,
        'PastNumberOfClaims': past_number_of_claims,
        'AgeOfVehicle': age_of_vehicle,
        'AgeOfPolicyHolder': age_holder,
        'PoliceReportFiled': police_report_filed,
        'WitnessPresent': witness_present,
        'AgentType': agent_type,
        'NumberOfSuppliments': number_of_suppliments,
        'AddressChange_Claim': address_change_claim,
        'NumberOfCars': number_of_cars,
        'Year': year,
        'BasePolicy': base_policy
    }
    input_df = pd.DataFrame([input_dict])
    
    try:
        processed_input = preprocessor.transform(input_df)
        xgb_fraud_probability = xgb_model.predict_proba(processed_input)[0, 1]
        xgb_confidence_pct = round(xgb_fraud_probability * 100, 2)
        lr_fraud_probability = lr_model.predict_proba(processed_input)[0, 1]
        lr_confidence_pct = round(lr_fraud_probability * 100, 2)
        dt_fraud_probability = dt_model.predict_proba(processed_input)[0, 1]
        dt_confidence_pct = round(dt_fraud_probability * 100, 2)
        rf_fraud_probability = rf_model.predict_proba(processed_input)[0, 1]
        rf_confidence_pct = round(rf_fraud_probability * 100, 2)
        st.subheader("Model Assessment Output")
        risk_threshold = 0.25
        st.success(f"Random Forest: {rf_confidence_pct}% chances of fraud.")
        st.success(f"Decision Tree: {dt_confidence_pct}% chances of fraud.")
        st.success(f"Logistic Regression: {lr_confidence_pct}% chances of fraud.")
        st.success(f"XGBoost: {xgb_confidence_pct}% chances of fraud.")
            
    except Exception as e:
        st.error(f"Pipeline Execution Failed: {str(e)}")
        st.info("Check if your preprocessor expectations match the categories loaded in this app.")