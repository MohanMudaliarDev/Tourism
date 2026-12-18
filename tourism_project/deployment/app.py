import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(_file_), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

st.title("Tourism Prediction App")
st.write("""
This is a leading travel company. The company can identify potential customers
based on their demographic, economic and other features. 
""")

#Numerical variables
age = st.number_input("Age", 18, 90, 25, 1)
monthly_income = st.number_input("Monthly Income", 50000, 1000000, 200000, 10000)
pitch_duration = st.number_input("Duration Of Pitch (min)", 20, 120, 30, 10)
number_persons = st.number_input("Number Of Person Visiting", 1, 5, 1, 1)
number_followups = st.number_input("Number Of Followups", 1, 10, 1, 1)
number_trips = st.number_input("Number Of Trips", 1, 10, 1, 1)
number_children = st.number_input("Number Of Children Visiting", 1, 5, 1, 1)

#Categorical variables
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

input_data = pd.DataFrame([{
    "Age": age,
    "Monthly Income": monthly_income,
    "Duration Of Pitch (min)": pitch_duration,
    "Number Of Person Visiting": number_persons,
    "Number Of Followups": number_followups,
    "Number Of Trips": number_trips,
    "Number Of Children Visiting": number_children,
    "Type of contact": contact_type,
    "Occupation": occupation,
    "Gender": gender,
    "Marital status": marital_status,
    "City tier": city_tier,
    "Preferred property star": preferred_star,
    "Pitch satisfaction score": pitch_satisfaction_score,
    "Product pitched": product_pitched,
    "Designation": designation,
    "Have passport": passport,
    "Have car": own_car,
}])

if st.button("Make prediction"):
    prediction = model.predict(input_data)[0]
    result = "Tour Booked!" if prediction == 1 else "Tour not taken"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: *{result}*")
