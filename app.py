
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Medical Triage AI",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 AI-Based Emergency Triage System")
st.subheader("Uncertainty-Aware Clinical Decision Support")

st.write(
    "This system uses Machine Learning to support "
    "patient triage assessment."
)

st.warning(
    "Academic prototype only. This system does not replace "
    "doctors or professional emergency medical assessment."
)

# ==========================================
# 2. LOAD DATASET AND MODEL
# ==========================================

@st.cache_resource
def load_resources():

    dataset = pd.read_csv("cleaned_train.csv")

    model = joblib.load("triage_calibrated_model.pkl")

    excluded = [
        "patient_id",
        "site_id",
        "triage_nurse_id",
        "disposition",
        "ed_los_hours",
        "triage_acuity"
    ]

    features = dataset.drop(columns=excluded)

    return dataset, model, features


try:
    df, model, feature_data = load_resources()

except FileNotFoundError as error:
    st.error(
        f"Required file not found: {error.filename}. "
        "Check that cleaned_train.csv and "
        "triage_calibrated_model.pkl are in the project folder."
    )
    st.stop()

except Exception as error:
    st.error(f"Could not load model or dataset: {error}")
    st.stop()


# ==========================================
# 3. SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ System Settings")

threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.50,
    max_value=0.95,
    value=0.80,
    step=0.05
)

st.sidebar.caption(
    "0.80 is a provisional demonstration threshold, "
    "not a clinically validated threshold."
)

st.sidebar.divider()

st.sidebar.write("Dataset Records:", len(df))
st.sidebar.write("Model Features:", len(feature_data.columns))


# ==========================================
# 4. PATIENT REGISTRATION
# ==========================================

st.divider()
st.header("👤 Patient Registration")

col1, col2 = st.columns(2)

with col1:
    patient_name = st.text_input("Patient Name")
    patient_age = st.number_input(
        "Patient Age",
        min_value=0,
        max_value=120,
        value=25
    )

with col2:
    patient_id = st.text_input("Patient ID")
    gender = st.selectbox(
        "Gender",
        ["Select", "Male", "Female", "Other"]
    )

st.subheader("Accident Information")

col1, col2 = st.columns(2)

with col1:
    accident_type = st.selectbox(
        "Accident Type",
        ["Select", "Road Accident", "Fall", "Burn", "Other"]
    )

with col2:
    injury_location = st.text_input("Injury Location")


# ==========================================
# 5. PATIENT MEDICAL HISTORY
# ==========================================

st.divider()
st.header("📋 Patient Medical History")

medical_conditions = st.multiselect(
    "Existing Medical Conditions",
    [
        "Diabetes",
        "Hypertension",
        "Heart Disease",
        "Asthma",
        "Kidney Disease",
        "None"
    ]
)

medications = st.text_area(
    "Current Medications",
    placeholder="Enter medicines if known"
)

allergies = st.text_area(
    "Known Allergies",
    placeholder="Enter allergies or write Unknown"
)

previous_surgery = st.selectbox(
    "Previous Surgery",
    ["Select", "Yes", "No", "Unknown"]
)

medical_notes = st.text_area(
    "Additional Medical Information"
)


# ==========================================
# 6. MODEL INPUT FORM
# ==========================================

st.divider()
st.header("🩺 Patient Clinical Assessment")

st.write(
    "Enter the clinical features required by the trained model. "
    "Use measured or verified information. Do not guess missing values."
)

input_data = {}

with st.form("clinical_assessment_form"):

    numeric_cols = feature_data.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = [
        col for col in feature_data.columns
        if col not in numeric_cols
    ]

    st.subheader("Clinical Measurements")

    numeric_layout = st.columns(2)

    for index, column in enumerate(numeric_cols):

        median_value = feature_data[column].median()

        if pd.isna(median_value):
            median_value = 0.0

        # Use registered age as the default age
        if column == "age":
            default_value = float(patient_age)
        else:
            default_value = float(median_value)

        with numeric_layout[index % 2]:

            input_data[column] = st.number_input(
                column.replace("_", " ").title(),
                value=default_value,
                key=f"numeric_{column}"
            )

    st.divider()
    st.subheader("Patient Information and Symptoms")

    categorical_layout = st.columns(2)

    for index, column in enumerate(categorical_cols):

        values = (
            feature_data[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        values = sorted(values)

        if not values:
            values = ["Unknown"]

        # Match registered gender when dataset labels allow it
        if column == "sex" and gender != "Select":
            gender_map = {
                "male": ["male", "m"],
                "female": ["female", "f"],
                "other": ["other"]
            }

            possible = gender_map.get(gender.lower(), [])
            matching = next(
                (
                    value for value in values
                    if value.lower() in possible
                ),
                None
            )

            if matching is not None:
                default_index = values.index(matching)
            else:
                default_index = 0

        else:
            default_index = 0

        with categorical_layout[index % 2]:

            input_data[column] = st.selectbox(
                column.replace("_", " ").title(),
                options=values,
                index=default_index,
                key=f"category_{column}"
            )

    st.divider()

    analyse_button = st.form_submit_button(
        "🤖 Analyse Patient",
        type="primary",
        use_container_width=True
    )


# ==========================================
# 7. AI TRIAGE PREDICTION
# ==========================================

if analyse_button:

    if not patient_name.strip():
        st.error("Please enter the patient name.")

    elif not patient_id.strip():
        st.error("Please enter the patient ID.")

    elif gender == "Select":
        st.error("Please select the patient's gender.")

    elif accident_type == "Select":
        st.error("Please select the accident type.")

    elif previous_surgery == "Select":
        st.error("Please select previous surgery status.")

    else:

        try:

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_data.columns
            )

            probabilities = model.predict_proba(input_df)

            predicted_index = np.argmax(
                probabilities[0]
            )

            predicted_class = model.classes_[predicted_index]

            confidence = float(
                np.max(probabilities[0])
            )

            st.divider()
            st.header("🤖 AI Triage Prediction")

            st.write("Patient:", patient_name)
            st.write("Patient ID:", patient_id)

            st.metric(
                "Predicted Triage Acuity Class",
                str(predicted_class)
            )

            st.metric(
                "Model Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.progress(confidence)

            # Abstention decision
            if confidence >= threshold:

                st.success(
                    "Model accepted the prediction "
                    "based on the selected confidence threshold."
                )

                st.info(
                    "Clinical staff must independently review "
                    "the patient assessment."
                )

            else:

                st.error(
                    "⚠️ HUMAN REVIEW REQUIRED"
                )

                st.warning(
                    "Model confidence is below the selected threshold. "
                    "The system is abstaining from providing an "
                    "automated triage decision."
                )

            # Class probabilities
            st.subheader("Class Probability Distribution")

            probability_df = pd.DataFrame({
                "Triage Class": model.classes_,
                "Probability (%)": (
                    probabilities[0] * 100
                ).round(2)
            })

            st.bar_chart(
                probability_df.set_index("Triage Class")
            )

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Predictions are experimental outputs from an "
                "academic model and must not guide real patient care."
            )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Medical Triage AI | Academic Machine Learning Project"
)
