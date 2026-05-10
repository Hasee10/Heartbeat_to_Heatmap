from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb


st.set_page_config(page_title="Heart Disease Risk Dashboard", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: #f6f8fb;
        color: #1f2937;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2.4rem;
        padding-bottom: 3rem;
    }
    .hero {
        background: linear-gradient(135deg, #143d59 0%, #2f6f73 100%);
        color: white;
        padding: 28px 32px;
        border-radius: 8px;
        margin-bottom: 22px;
        box-shadow: 0 18px 36px rgba(15, 23, 42, 0.14);
    }
    .hero h1 {
        margin: 0 0 8px 0;
        font-size: 2.15rem;
        letter-spacing: 0;
    }
    .hero p {
        margin: 0;
        max-width: 780px;
        color: #e6f4f1;
        font-size: 1rem;
    }
    .panel {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
        margin-bottom: 14px;
    }
    .panel h3 {
        margin: 0 0 12px 0;
        font-size: 1rem;
        color: #143d59;
    }
    .result-card {
        border-radius: 8px;
        padding: 20px 22px;
        margin-top: 10px;
        border: 1px solid #d1d5db;
        background: white;
    }
    .risk-high {
        border-left: 6px solid #b91c1c;
        background: #fff5f5;
    }
    .risk-low {
        border-left: 6px solid #15803d;
        background: #f0fdf4;
    }
    .small-note {
        color: #6b7280;
        font-size: 0.92rem;
        margin-top: -4px;
    }
    div.stButton > button {
        width: 100%;
        border-radius: 6px;
        height: 3rem;
        background: #143d59;
        color: white;
        border: 0;
        font-weight: 700;
    }
    div.stButton > button:hover {
        background: #0f2e43;
        color: white;
        border: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>Heart Disease Risk Screening Dashboard</h1>
        <p>Enter patient indicators, run the prediction, and review the strongest model signals in one place.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle = joblib.load(Path(__file__).resolve().parent / "model.pkl")
model, scaler = bundle["model"], bundle["scaler"]
cat_cols, num_cols = bundle["cat_cols"], bundle["num_cols"]
feature_columns = bundle["feature_columns"]
ref = bundle["reference_row"]


def option_index(options, value, fallback=0):
    value = int(value)
    return options.index(value) if value in options else fallback


def prepare_patient(patient):
    x = pd.get_dummies(patient, columns=cat_cols, drop_first=False)
    for column in feature_columns:
        if column not in x.columns:
            x[column] = 0
    x = x[feature_columns].copy()
    x[num_cols] = scaler.transform(x[num_cols])
    return x


with st.form("patient_form"):
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="panel"><h3>Vitals and labs</h3>', unsafe_allow_html=True)
        age = st.slider("Age", 29, 77, int(ref["age"]))
        trestbps = st.slider("Resting blood pressure", 90, 200, int(ref["trestbps"]))
        chol = st.slider("Serum cholesterol", 120, 570, int(ref["chol"]))
        thalach = st.slider("Maximum heart rate", 70, 210, int(ref["thalach"]))
        oldpeak = st.slider("ST depression", 0.0, 7.0, float(ref["oldpeak"]), step=0.1)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel"><h3>Clinical profile</h3>', unsafe_allow_html=True)
        sex = st.selectbox("Sex", [0, 1], index=option_index([0, 1], ref["sex"]), format_func=lambda v: "Female" if v == 0 else "Male")
        cp = st.selectbox("Chest pain type", [1, 2, 3, 4], index=option_index([1, 2, 3, 4], ref["cp"]))
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1], index=option_index([0, 1], ref["fbs"]), format_func=lambda v: "No" if v == 0 else "Yes")
        restecg = st.selectbox("Resting ECG", [0, 1, 2], index=option_index([0, 1, 2], ref["restecg"]))
        exang = st.selectbox("Exercise induced angina", [0, 1], index=option_index([0, 1], ref["exang"]), format_func=lambda v: "No" if v == 0 else "Yes")
        slope = st.selectbox("ST segment slope", [1, 2, 3], index=option_index([1, 2, 3], ref["slope"]))
        ca = st.slider("Major vessels colored", 0, 4, int(ref["ca"]))
        thal = st.selectbox("Thalassemia", [3, 6, 7], index=option_index([3, 6, 7], ref["thal"]))
        st.markdown("</div>", unsafe_allow_html=True)

    submitted = st.form_submit_button("Predict risk")

patient = pd.DataFrame(
    [
        {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }
    ]
)

if submitted:
    x = prepare_patient(patient)
    prob = float(model.predict_proba(x)[:, 1][0]) if hasattr(model, "predict_proba") else float(model.predict(x, verbose=0).ravel()[0])
    pred = int(prob >= 0.5)
    label = "Disease risk detected" if pred else "No disease risk detected"
    card_class = "risk-high" if pred else "risk-low"

    r1, r2 = st.columns([0.95, 1.05], gap="large")
    with r1:
        st.markdown(
            f"""
            <div class="result-card {card_class}">
                <div class="small-note">Screening result</div>
                <h2>{label}</h2>
                <h3>Confidence: {prob * 100:.2f}%</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

    feats = []
    val3 = []
    x_num = x.astype(np.float32)
    try:
        if hasattr(model, "get_booster"):
            dm = xgb.DMatrix(x_num, feature_names=x_num.columns.tolist())
            contrib = model.get_booster().predict(dm, pred_contribs=True)
            vals = np.abs(contrib[0, :-1])
        elif hasattr(model, "feature_importances_"):
            vals = np.abs(np.asarray(model.feature_importances_, dtype=float))
        else:
            vals = np.zeros(len(feature_columns))

        idx = np.argsort(vals)[-3:][::-1]
        feats = [x_num.columns[i] for i in idx]
        val3 = vals[idx]
    except Exception:
        feats = []
        val3 = []

    with r2:
        if len(feats) == 3 and np.isfinite(np.asarray(val3)).all():
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(feats[::-1], np.asarray(val3)[::-1], color=["#2f6f73", "#547b95", "#b85c38"])
            ax.set_title("Top model signals")
            ax.set_xlabel("Relative contribution")
            ax.set_ylabel("")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig, use_container_width=True)
            msg = f"The model flags risk mainly due to {feats[0]}, {feats[1]}, and {feats[2]}."
        else:
            msg = "The model used key cardiovascular indicators to estimate risk."

    st.markdown("#### Nurse-readable explanation")
    st.write(msg)
else:
    st.info("Adjust the patient values and click Predict risk to calculate the screening result.")
