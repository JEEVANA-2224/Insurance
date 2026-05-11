# -----------------------------------------
# Streamlit Insurance Prediction App
# -----------------------------------------

import streamlit as st
import pickle
import numpy as np

# -----------------------------------------
# Load Pickle Model
# -----------------------------------------

with open('logistic_model.pkl', 'rb') as file:
    model = pickle.load(file)

# -----------------------------------------
# Title
# -----------------------------------------

st.title("Insurance Prediction System")

st.subheader("Logistic Regression Model")

st.write("Predict whether a person will buy insurance based on age")

# -----------------------------------------
# User Input
# -----------------------------------------

age = st.number_input(
    "Enter Age",
    min_value=1,
    max_value=100,
    value=25
)

# -----------------------------------------
# Prediction Button
# -----------------------------------------

if st.button("Predict"):

    # Convert input into 2D array
    age_input = np.array([[age]])

    # Prediction
    prediction = model.predict(age_input)

    # Probability
    probability = model.predict_proba(age_input)

    # Output
    if prediction[0] == 1:
        st.success("Person will BUY insurance")
    else:
        st.error("Person will NOT BUY insurance")

    # Show Probability
    st.subheader("Prediction Probability")

    st.write(
        "Probability of NOT Buying Insurance:",
        round(probability[0][0] * 100, 2),
        "%"
    )

    st.write(
        "Probability of Buying Insurance:",
        round(probability[0][1] * 100, 2),
        "%"
    )

# -----------------------------------------
# Footer
# -----------------------------------------

st.write("Machine Learning Project using Logistic Regression")