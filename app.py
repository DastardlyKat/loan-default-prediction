import streamlit as st
import joblib
import pandas as pd

MODEL_PATH = "loan_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

def preprocess_input(data: dict) -> pd.DataFrame:
    # same mappings you used in FastAPI code
    gender_map = {"Male": 1, "Female": 0}
    married_map = {"Yes": 1, "No": 0}
    depend_map = {"0": 0, "1": 1, "2": 2, "3+": 3}
    education_map = {"Graduate": 1, "Not Graduate": 0}
    self_map = {"Yes": 1, "No": 0}
    property_map = {"Urban": 1, "Semiurban": 2, "Rural": 3}

    processed = {}

    processed["Gender"] = gender_map[data["Gender"]]
    processed["Married"] = married_map[data["Married"]]
    processed["Dependents"] = depend_map[data["Dependents"]]
    processed["Education"] = education_map[data["Education"]]
    processed["Self_Employed"] = self_map[data["Self_Employed"]]
    processed["ApplicantIncome"] = float(data["ApplicantIncome"])
    processed["CoapplicantIncome"] = float(data["CoapplicantIncome"])
    processed["LoanAmount"] = float(data["LoanAmount"])
    processed["Loan_Amount_Term"] = float(data["Loan_Amount_Term"])
    processed["Credit_History"] = int(data["Credit_History"])
    processed["Property_Area"] = property_map[data["Property_Area"]]

    # IMPORTANT: column order must match what you used when training
    columns_order = [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area",
    ]

    df = pd.DataFrame([processed], columns=columns_order)
    return df

st.set_page_config(page_title="Loan Default Prediction", layout="centered")

st.title("🏦 Loan Default Risk Prediction")
st.write(
    "Enter applicant details below. The model will predict whether the loan is likely to be **Approved** or **Rejected**, "
    "and show the probability."
)

with st.form("loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    with col2:
        applicant_income = st.number_input("Applicant Income", min_value=0.0, step=500.0, value=5000.0)
        coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, step=500.0, value=0.0)
        loan_amount = st.number_input("Loan Amount", min_value=0.0, step=10.0, value=150.0)
        loan_amount_term = st.number_input("Loan Amount Term (in days)", min_value=0.0, step=12.0, value=360.0)
        credit_history = st.selectbox("Credit History", [1, 0], format_func=lambda x: "Good (1)" if x == 1 else "Bad (0)")

    submitted = st.form_submit_button("Predict")

    if submitted:
        raw_input = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": credit_history,
            "Property_Area": property_area,
        }

        try:
            input_df = preprocess_input(raw_input)
            pred = model.predict(input_df)[0]

            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_df)[0][1]  # probability of Approved or Default depending on label

            try:
                pred_int = int(pred)
            except Exception:
                pred_int = int(float(pred))

            label = "✅ Approved" if pred_int == 1 else "❌ Rejected"

            st.subheader(f"Result: {label}")
            if proba is not None:
                st.write(f"Prediction probability (class 1): **{proba:.2f}**")

            st.markdown("### Input Summary")
            st.json(raw_input)

        except Exception as e:
            st.error(f"Error during prediction: {e}")
