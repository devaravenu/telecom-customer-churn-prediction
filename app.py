import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

MODEL_PATH = Path("churn_model.joblib")

st.set_page_config(
    page_title="No-Churn Telecom | Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 No-Churn Telecom Customer Churn Prediction")
st.write(
    "Enter customer information to generate an experimental churn probability "
    "using the trained project model."
)

st.warning(
    "Project limitation: the model achieved ROC-AUC values close to 0.50 "
    "during evaluation. Predictions are for demonstration and learning only. "
    "Do not use them to make real customer-retention decisions."
)

if not MODEL_PATH.exists():
    st.error(
        "Trained model not found. First place telecom_churn_data.csv in this "
        "folder and run `python main.py` to train and save the model."
    )
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

st.subheader("Customer details")

with st.form("customer_input_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        telecom_partner = st.selectbox(
            "Telecom partner",
            ["Reliance Jio", "Airtel", "Vodafone", "BSNL"]
        )
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=1, max_value=110, value=30)
        state = st.text_input("State", value="Telangana")
        city = st.text_input("City", value="Hyderabad")

    with c2:
        num_dependents = st.number_input(
            "Number of dependents", min_value=0, max_value=20, value=1
        )
        estimated_salary = st.number_input(
            "Estimated salary", min_value=0.0, value=30000.0, step=1000.0
        )
        calls_made = st.number_input(
            "Calls made", value=100.0, step=1.0
        )
        sms_sent = st.number_input(
            "SMS sent", value=50.0, step=1.0
        )
        data_used = st.number_input(
            "Data used", value=10.0, step=0.5
        )

    with c3:
        registration_date = st.date_input(
            "Date of registration",
            value=pd.Timestamp("2022-01-01").date()
        )
        st.caption(
            "Negative usage values are accepted as entered and handled using "
            "the same anomaly-flag approach as the notebook."
        )

    submitted = st.form_submit_button(
        "Predict churn",
        type="primary",
        use_container_width=True
    )

if submitted:
    registration_date = pd.Timestamp(registration_date)

    input_data = pd.DataFrame([{
        "telecom_partner": telecom_partner,
        "gender": gender,
        "age": age,
        "state": state.strip(),
        "city": city.strip(),
        "num_dependents": num_dependents,
        "estimated_salary": estimated_salary,
        "calls_made": calls_made,
        "sms_sent": sms_sent,
        "data_used": data_used,
        "calls_made_negative_flag": int(calls_made < 0),
        "sms_sent_negative_flag": int(sms_sent < 0),
        "data_used_negative_flag": int(data_used < 0),
        "registration_year": registration_date.year,
        "registration_month": registration_date.month,
        "registration_day": registration_date.day
    }])

    for col in ["calls_made", "sms_sent", "data_used"]:
        if input_data.loc[0, col] < 0:
            input_data.loc[0, col] = float("nan")

    try:
        probability = float(model.predict_proba(input_data)[0][1])
        predicted_class = int(probability >= 0.5)

        st.subheader("Prediction result")
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.progress(min(max(probability, 0.0), 1.0))

        if predicted_class == 1:
            st.error("Model classification: Churn (1)")
        else:
            st.success("Model classification: No Churn (0)")

        st.caption(
            "This is a model output, not a reliable assessment of an "
            "individual customer's future behavior."
        )
        st.dataframe(input_data, use_container_width=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info(
            "Check that the trained model was created from the same dataset "
            "and feature-preparation steps."
        )
