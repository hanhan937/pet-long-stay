"""Placeholder Streamlit app for the pet long-stay project.

Run from the repo root:
    uv run streamlit run app/app.py

No model is connected yet. The Predict button only echoes the inputs.
"""

import streamlit as st

st.set_page_config(page_title="Pet Long-Stay Predictor", page_icon="🐾")

st.title("Pet Long-Stay Predictor")
st.write(
    "Predict whether a cat or dog entering the Austin Animal Center will stay "
    "**longer than 30 days**."
)
st.info("Prototype: the model is not connected yet. Predictions are placeholders.")

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

with st.form("intake_form"):
    col1, col2 = st.columns(2)
    with col1:
        animal_type = st.selectbox("Animal type", ["Dog", "Cat"])
        age_value = st.number_input("Age", min_value=0, max_value=30, value=1, step=1)
        age_unit = st.selectbox("Age unit", ["days", "weeks", "months", "years"], index=3)
        sex = st.selectbox("Sex upon intake", ["Intact Male", "Intact Female",
                                               "Neutered Male", "Spayed Female", "Unknown"])
    with col2:
        breed = st.text_input("Breed", placeholder="e.g. Labrador Retriever Mix")
        color = st.text_input("Color", placeholder="e.g. Black/White")
        intake_type = st.selectbox("Intake type", ["Stray", "Owner Surrender",
                                                   "Public Assist", "Abandoned",
                                                   "Euthanasia Request", "Other"])
        intake_condition = st.selectbox("Intake condition", ["Normal", "Injured", "Sick",
                                                             "Nursing", "Neonatal", "Aged",
                                                             "Feral", "Pregnant", "Other"])
    intake_month = st.selectbox("Intake month", MONTHS)
    submitted = st.form_submit_button("Predict")

if submitted:
    st.warning(
        "**PLACEHOLDER — no prediction yet.** The model has not been trained or "
        "connected, so no probability is shown."
    )
    st.write("Inputs received:")
    st.json({
        "animal_type": animal_type,
        "age": f"{age_value} {age_unit}",
        "sex_upon_intake": sex,
        "breed": breed,
        "color": color,
        "intake_type": intake_type,
        "intake_condition": intake_condition,
        "intake_month": intake_month,
    })
