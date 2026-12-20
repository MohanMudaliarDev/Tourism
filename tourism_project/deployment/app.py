# Streamlit front-end: collects customer details, builds a DataFrame and shows the model's prediction
import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "tourism_v1.joblib")
model = joblib.load(model_path)  # trained pipeline (preprocessing + XGBoost)

st.title("Tourism Prediction App")
st.write("""
This application predicts the likelihood of a prospectiive customer purchasing a package from the company.
Enter the relevant data below to get a prediction.
""")

# --- Numeric inputs: (label, min, max, default, step) ---
age = st.number_input("Age", 18, 90, 25, 1)
monthly_income = st.number_input("Monthly Income", 50000, 1000000, 200000, 10000)
pitch_duration = st.number_input("Duration Of Pitch (min)", 20, 120, 30, 10)
number_persons = st.number_input("Number Of Person Visiting", 1, 5, 1, 1)
number_followups = st.number_input("Number Of Followups", 1, 5, 1, 1)
number_trips = st.number_input("Number Of Trips", 1, 10, 1, 1)
number_children = st.number_input("Number Of Children Visiting", 1, 5, 1, 1)

# --- Categorical inputs (dropdowns) ---
contact_type = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
gender = st.selectbox("Gender", ['Female', 'Male'])
marital_status = st.selectbox("Marital status", ['Divorced', 'Married', 'Single'])
city_tier = st.selectbox("City tier", ['1', '2', '3'])
preferred_star = st.selectbox("Preferred property star", ['3', '4', '5'])
pitch_satisfaction_score = st.selectbox("Pitch satisfaction score", ['1', '2', '3', '4', '5'])
product_pitched = st.selectbox("Product pitched", ['Deluxe', 'Basic', 'Standard', 'Super Deluxe', 'King'])
designation = st.selectbox("Designation", ['Manager', 'Executive', 'Senior Manager', 'AVP', 'VP'])
passport = st.selectbox("Have passport", ['Yes', 'No'])
own_car = st.selectbox("Have car", ['Yes', 'No'])

# Collect the inputs into a single-row DataFrame; column names must match the training data
input_data = pd.DataFrame([{
    "Age": age,
    "MonthlyIncome": monthly_income,
    "DurationOfPitch": pitch_duration,
    "NumberOfPersonVisiting": number_persons,
    "NumberOfFollowups": number_followups,
    "NumberOfTrips": number_trips,
    "NumberOfChildrenVisiting": number_children,
    "TypeofContact": contact_type,
    "Occupation": occupation,
    "Gender": gender,
    "MaritalStatus": marital_status,
    "CityTier": city_tier,
    "PreferredPropertyStar": preferred_star,
    "PitchSatisfactionScore": pitch_satisfaction_score,
    "ProductPitched": product_pitched,
    "Designation": designation,
    "Passport": passport,
    "OwnCar": own_car,
}])

# Predict only when the user clicks the button
if st.button("Make prediction"):
    prediction = model.predict(input_data)[0]  # 1 = will purchase, 0 = will not
    result = "Tour Booked!" if prediction == 1 else "Tour not taken"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: *{result}*")  # display the outcome
