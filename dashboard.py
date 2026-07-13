import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Insurance Fraud Detection", layout="centered")
st.title("Insurance Fraud Detection")

@st.cache_resource
def load_assets():
    preprocessor = joblib.load('preprocessor.joblib')
    xgboost_model = joblib.load('xgb_model.joblib')
    dt_model = joblib.load('dt_model.joblib')
    rf_model = joblib.load('rf_model.joblib')
    lr_model = joblib.load('lr_model.joblib')
    xgboost_model.set_params(device="cpu")

    return preprocessor, xgboost_model, dt_model, rf_model, lr_model

try:
    preprocessor, xgboost_model, dt_model, rf_model, lr_model = load_assets()
except Exception as e:
    st.error("Failed to load assets")
    st.stop()

st.header("Claim Details")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Driver & Demographics")
    age = st.number_input("Age", min_value=16, max_value=100, value=35)
    sex = st.selectbox("Sex", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Widow", "Divorced"])
    driver_rating = st.selectbox("Driver Rating", [1, 2, 3, 4])
    past_claims = st.selectbox("Past Number of Claims", ["none", "1", "2 to 4", "more than 4"])
    address_change = st.selectbox("Address Change (Claim)", ["no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"])

    st.subheader("Vehicle Information")
    make = st.selectbox("Make", ['Honda', 'Toyota', 'Ford', 'Mazda', 'Chevrolet', 'Pontiac', 'Accura', 'Dodge', 'Mercury', 'Jaguar', 'Nisson', 'VW', 'Saab', 'Saturn', 'Porche', 'BMW', 'Mecedes', 'Ferrari', 'Lexus'])
    vehicle_category = st.selectbox("Vehicle Category", ["Sport", "Sedan", "Utility"])
    vehicle_price = st.selectbox("Vehicle Price", ['less than 20000', '20000 to 29000', '30000 to 39000', '40000 to 59000', '60000 to 69000', 'more than 69000'])
    age_of_vehicle = st.selectbox("Age of Vehicle", ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"])
with col2:
    st.subheader("Policy Information")
    policy_type = st.selectbox("Policy Type", ['Sport - Collision', 'Sport - Liability', 'Sport - All Perils', 'Sedan - Liability', 'Sedan - Collision', 'Sedan - All Perils', 'Utility - All Perils', 'Utility - Collision', 'Utility - Liability'])
    base_policy = st.selectbox("Base Policy", ["Liability", "Collision", "All Perils"])
    deductible = st.selectbox("Deductible", [300, 400, 500, 700])
    fault = st.selectbox("Fault", ["Policy Holder", "Third Party"])
    agent_type = st.selectbox("Agent Type", ["External", "Internal"])
    
    st.subheader("Accident Details")
    accident_area = st.selectbox("Accident Area", ["Urban", "Rural"])
    police_report = st.selectbox("Police Report Filed", ["No", "Yes"])
    witness = st.selectbox("Witness Present", ["No", "Yes"])
    supplements = st.selectbox("Number of Supplements", ["none", "1 to 2", "3 to 5", "more than 5"])
    days_policy_accident = st.selectbox("Days: Policy to Accident", ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"])

if st.button("Evaluate Claim", type="primary"):
    input_data = pd.DataFrame({
        'Month': ['Jan'],
        'WeekOfMonth': ['1'],
        'DayOfWeek': ['Monday'],
        'Make': [make],
        'AccidentArea': [accident_area],
        'DayOfWeekClaimed': ['Tuesday'],
        'MonthClaimed': ['Jan'],
        'WeekOfMonthClaimed': ['1'],
        'Sex': [sex],
        'MaritalStatus': [marital_status],
        'Age': [age],
        'Fault': [fault],
        'PolicyType': [policy_type],
        'VehicleCategory': [vehicle_category],
        'VehiclePrice': [vehicle_price],
        'RepNumber': [1],
        'Deductible': [deductible],
        'DriverRating': [driver_rating],
        'Days_Policy_Accident': [days_policy_accident],
        'Days_Policy_Claim': ['more than 30'],
        'PastNumberOfClaims': [past_claims],
        'AgeOfVehicle': [age_of_vehicle],
        'AgeOfPolicyHolder': ['31 to 35'],
        'PoliceReportFiled': [police_report],
        'WitnessPresent': [witness],
        'AgentType': [agent_type],
        'NumberOfSuppliments': [supplements],
        'AddressChange_Claim': [address_change],
        'NumberOfCars': ['1 vehicle'],
        'Year': [1994],
        'BasePolicy': [base_policy]
    })
    try:
        X_processed = preprocessor.transform(input_data)
        xgb_prediction = xgboost_model.predict(X_processed)[0]
        xgb_probability = xgboost_model.predict_proba(X_processed)[0][1]
        lr_prediction = xgboost_model.predict(X_processed)[0]
        lr_probability = xgboost_model.predict_proba(X_processed)[0][1]
        dt_prediction = xgboost_model.predict(X_processed)[0]
        dt_probability = xgboost_model.predict_proba(X_processed)[0][1]
        rf_prediction = xgboost_model.predict(X_processed)[0]
        rf_probability = xgboost_model.predict_proba(X_processed)[0][1]
        st.divider()
        if xgb_prediction == 1:
            st.error(f"**HIGH RISK: Potential Fraud Detected!**")
            st.write(f"The XGB model is **{xgb_probability:.2%}** confident that this claim is fraudulent.")
        else:
            st.success(f"**LOW RISK: Claim appears legitimate.**")
            st.write(f"The XGB model assigned only a **{xgb_probability:.2%}** probability of fraud.")
        if lr_prediction == 1:
            st.error(f"**HIGH RISK: Potential Fraud Detected!**")
            st.write(f"The LR model is **{lr_probability:.2%}** confident that this claim is fraudulent.")
        else:
            st.success(f"**LOW RISK: Claim appears legitimate.**")
            st.write(f"The LR model assigned only a **{lr_probability:.2%}** probability of fraud.")
        if dt_prediction == 1:
            st.error(f"**HIGH RISK: Potential Fraud Detected!**")
            st.write(f"The DT model is **{dt_probability:.2%}** confident that this claim is fraudulent.")
        else:
            st.success(f"**LOW RISK: Claim appears legitimate.**")
            st.write(f"The DT model assigned only a **{dt_probability:.2%}** probability of fraud.")
        if rf_prediction == 1:
            st.error(f"**HIGH RISK: Potential Fraud Detected!**")
            st.write(f"The RF model is **{rf_probability:.2%}** confident that this claim is fraudulent.")
        else:
            st.success(f"**LOW RISK: Claim appears legitimate.**")
            st.write(f"The RF model assigned only a **{rf_probability:.2%}** probability of fraud.")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")