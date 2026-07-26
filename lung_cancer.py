import streamlit as st
import numpy as np
from sklearn.linear_model import LogisticRegression

# Page configuration
st.set_page_config(
    page_title="Lung Cancer Prediction",
    page_icon="🫁",
    layout="centered"
)

# Create sample training data
# Features:
# Age, Smoking, Yellow Fingers, Anxiety, Peer Pressure,
# Chronic Disease, Fatigue, Allergy, Wheezing

X_train = np.array([
    [30,0,0,0,0,0,0,0,0],
    [45,1,1,1,1,0,1,0,1],
    [60,1,1,1,1,1,1,1,1],
    [35,0,0,0,0,0,1,0,0],
    [55,1,1,1,1,1,1,1,1],
    [40,1,0,1,0,0,1,0,1],
    [65,1,1,1,1,1,1,1,1],
    [25,0,0,0,0,0,0,0,0]
])

# 0 = No Lung Cancer, 1 = Lung Cancer
y_train = np.array([0,1,1,0,1,1,1,0])

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)


# Title
st.title("🫁 Lung Cancer Prediction System")
st.write("Enter patient details to predict lung cancer risk")

st.divider()

# User inputs

age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=30
)

smoking = st.selectbox(
    "Smoking",
    ["No", "Yes"]
)

yellow_fingers = st.selectbox(
    "Yellow Fingers",
    ["No", "Yes"]
)

anxiety = st.selectbox(
    "Anxiety",
    ["No", "Yes"]
)

peer_pressure = st.selectbox(
    "Peer Pressure",
    ["No", "Yes"]
)

chronic_disease = st.selectbox(
    "Chronic Disease",
    ["No", "Yes"]
)

fatigue = st.selectbox(
    "Fatigue",
    ["No", "Yes"]
)

allergy = st.selectbox(
    "Allergy",
    ["No", "Yes"]
)

wheezing = st.selectbox(
    "Wheezing",
    ["No", "Yes"]
)


st.divider()

if st.button("Predict"):

    test_data = np.array([[
        age,
        1 if smoking == "Yes" else 0,
        1 if yellow_fingers == "Yes" else 0,
        1 if anxiety == "Yes" else 0,
        1 if peer_pressure == "Yes" else 0,
        1 if chronic_disease == "Yes" else 0,
        1 if fatigue == "Yes" else 0,
        1 if allergy == "Yes" else 0,
        1 if wheezing == "Yes" else 0
    ]])

    prediction = model.predict(test_data)[0]

    if prediction == 1:
        st.error("⚠️ High risk of lung cancer detected")
        st.warning("Please consult a medical professional for proper diagnosis.")
    else:
        st.success("✅ Low risk of lung cancer detected")