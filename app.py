import streamlit as st
import numpy as np
import pickle

# Load trained model
model = pickle.load(open("heart_model.pkl","rb"))

st.title("❤️ Heart Disease Prediction")
st.warning("Educational purpose only – not medical advice")

# Inputs
age = st.number_input("Age", 1, 120)
sex = st.selectbox("Sex (0=Female,1=Male)", [0,1])
cp = st.number_input("Chest Pain (0–3)")
trestbps = st.number_input("Rest BP")
chol = st.number_input("Cholesterol")
fbs = st.selectbox("FBS >120", [0,1])
restecg = st.number_input("Rest ECG")
thalach = st.number_input("Max HR")
exang = st.selectbox("Exercise Angina", [0,1])
oldpeak = st.number_input("Oldpeak")
slope = st.number_input("Slope")
ca = st.number_input("CA")
thal = st.number_input("Thal")

if st.button("Predict"):

    arr = np.array([[age,sex,cp,trestbps,chol,fbs,restecg,
                     thalach,exang,oldpeak,slope,ca,thal]])

    # ML probability
    prob = model.predict_proba(arr)[0][1]
    st.write("Risk Probability:", round(prob*100,2), "%")

    # ---------- RULE BASED OVERRIDE (for realistic demo) ----------
    # Obvious high risk conditions
    if age >= 60 and trestbps >= 140 and chol >= 250:
        st.error("⚠️ High Risk (Rule Based)")
    elif exang == 1 and oldpeak >= 2:
        st.error("⚠️ High Risk (Rule Based)")
    elif prob > 0.5:
        st.error("⚠️ High Risk (ML)")
    else:
        st.success("✅ Low Risk")
