"""
=============================================================================
Project: Medical Insurance Premium Cost Prediction
Algorithm: K-Nearest Neighbors (KNN) Regressor
File: app.py
Description:
    Streamlit Web Application featuring:
    1. Home Page: Project Intro, Objective & KNN Algorithm In-Depth Guide
    2. Prediction Page: Comprehensive Health Input Form & Instant Premium Estimation (₹)
    3. Model Performance Page: MAE, MSE, RMSE, R² Score & Diagnostic Visualizations
    4. Dataset Overview Page: Dataset Shape, Stats, Data Sample & Feature Distributions
=============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & THEME STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Medical Insurance Premium Cost Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Healthcare/Medical theme styling (Light Blue, Teal & Clean Crisp White)
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f0f9ff 0%, #e0f2fe 100%);
        border-right: 1px solid #bae6fd;
    }

    /* Primary Healthcare Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 50%, #075985 100%);
        color: white;
        padding: 2.2rem 2.4rem;
        border-radius: 18px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(2, 132, 199, 0.25);
    }
    .hero-banner h1 {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        color: #ffffff;
    }
    .hero-banner p {
        font-size: 1.05rem;
        color: #e0f2fe;
        margin: 0;
        line-height: 1.5;
    }

    /* Professional Card Component */
    .med-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1.3rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .med-card:hover {
        box-shadow: 0 10px 15px -3px rgba(2, 132, 199, 0.1);
        border-color: #7dd3fc;
    }
    .med-card-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Metric Cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0284c7;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }
    .metric-val {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0369a1;
        margin: 0;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }

    /* Prediction Result Showcase */
    .premium-result-card {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        border: 2px solid #0284c7;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 10px 25px -5px rgba(2, 132, 199, 0.2);
    }
    .premium-result-label {
        font-size: 1rem;
        font-weight: 600;
        color: #0369a1;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .premium-result-value {
        font-size: 3rem;
        font-weight: 800;
        color: #0c4a6e;
        margin: 0.5rem 0;
    }
    .premium-result-sub {
        font-size: 0.95rem;
        color: #475569;
    }

    /* Badge Tag */
    .health-badge {
        display: inline-block;
        background-color: #e0f2fe;
        color: #0369a1;
        font-size: 0.82rem;
        font-weight: 700;
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        border: 1px solid #bae6fd;
    }

    /* Streamlit Button Restyling */
    div.stButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        border: none;
        width: 100%;
        box-shadow: 0 4px 6px -1px rgba(2, 132, 199, 0.3);
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%);
        box-shadow: 0 8px 15px -3px rgba(2, 132, 199, 0.4);
        transform: translateY(-1px);
        color: #ffffff;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. DATA AND MODEL LOADING HELPERS
# -----------------------------------------------------------------------------
DATASET_PATH = "Medicalpremium.csv"
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
METRICS_PATH = "metrics.json"

@st.cache_data
def load_dataset():
    if os.path.exists(DATASET_PATH):
        return pd.read_csv(DATASET_PATH)
    return None

@st.cache_resource
def load_model_and_scaler():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    return None, None

@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return None

df = load_dataset()
model, scaler = load_model_and_scaler()
metrics_data = load_metrics()

# -----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://cdn-icons-png.flaticon.com/512/2966/2966327.png",
        width=75
    )
    st.markdown("### **MedCare Analytics**")
    st.caption("AI-Powered Insurance Underwriting")
    st.markdown("---")

    menu_option = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "🔮 Predict Premium",
            "📊 Model Performance",
            "📁 Dataset Overview"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("#### **System Status**")
    if model is not None and scaler is not None:
        st.success("● KNN Model Active (Ready)", icon="✅")
    else:
        st.error("Model not trained yet", icon="⚠️")

    if df is not None:
        st.info(f"Dataset: **{df.shape[0]} records**", icon="📄")

    st.markdown("---")
    st.caption("Built with Python, Scikit-learn & Streamlit")

# -----------------------------------------------------------------------------
# 4. PAGE 1: HOME PAGE
# -----------------------------------------------------------------------------
if menu_option == "🏠 Home":
    st.markdown(
        """
        <div class="hero-banner">
            <span class="health-badge" style="background: rgba(255,255,255,0.2); color: #ffffff; border-color: rgba(255,255,255,0.4); margin-bottom: 0.8rem;">
                Machine Learning for Healthcare
            </span>
            <h1>Medical Insurance Premium Cost Prediction</h1>
            <p>
                An intelligent clinical actuarial system utilizing the K-Nearest Neighbors (KNN) Regression algorithm
                to estimate personalized medical insurance premiums accurately based on personal health attributes,
                surgical background, and chronic conditions.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.3, 1], gap="large")

    with col1:
        st.markdown(
            """
            <div class="med-card">
                <div class="med-card-title">🎯 Project Objective</div>
                <p style="color: #334155; line-height: 1.6;">
                    Accurate medical insurance pricing is critical for both insurance providers and policyholders.
                    The primary objective of this project is to build an end-to-end Machine Learning pipeline that
                    estimates a person's expected annual <b>Medical Insurance Premium (in Indian Rupees ₹)</b>
                    based on comprehensive health factors including:
                </p>
                <ul style="color: #475569; line-height: 1.8;">
                    <li><b>Demographics:</b> Age, Height, and Weight (Body Mass Index).</li>
                    <li><b>Metabolic & Cardiovascular Health:</b> Diabetes and Blood Pressure status.</li>
                    <li><b>Critical Medical History:</b> Organ transplants, chronic conditions, and hereditary cancer risk.</li>
                    <li><b>Surgical Record:</b> Total count of major past surgeries.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="med-card">
                <div class="med-card-title">🔬 K-Nearest Neighbors (KNN) Regressor Explained</div>
                <p style="color: #334155; line-height: 1.6;">
                    <b>K-Nearest Neighbors</b> is a supervised, instance-based, non-parametric machine learning algorithm.
                    Instead of learning an explicit mathematical equation during training, KNN retains the standardized training instances
                    in memory and performs inference locally:
                </p>
                <ol style="color: #475569; line-height: 1.8;">
                    <li><b>Distance Computation:</b> When a new individual’s attributes are submitted, KNN calculates the mathematical distance between this person and every individual in the dataset.</li>
                    <li><b>Neighbor Selection:</b> It identifies the <b>K closest individuals</b> in the scaled multi-dimensional feature space.</li>
                    <li><b>Continuous Target Estimation:</b> The model calculates the predicted premium as the average (or distance-weighted average) of those K nearest individuals' premiums.</li>
                </ol>
                <div style="background: #f8fafc; border-left: 4px solid #0284c7; padding: 0.8rem 1rem; border-radius: 4px; margin-top: 0.8rem;">
                    <b>Why Feature Scaling is Essential:</b><br>
                    Because KNN relies on distance measurements (such as Euclidean distance &radic;(&sum;(x<sub>i</sub> - y<sub>i</sub>)<sup>2</sup>)),
                    features with large numerical magnitudes (e.g. Height in cm or Weight in kg) would dominate binary flags (0 or 1 for Diabetes or Transplants)
                    without <b>StandardScaler</b>. Scaling ensures all health variables contribute proportionally to proximity.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="med-card">
                <div class="med-card-title">⚙️ Architecture & Tech Stack</div>
                <table style="width: 100%; border-collapse: collapse; font-size: 0.92rem; color: #334155;">
                    <tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 0.5rem 0;"><b>Algorithm</b></td>
                        <td style="padding: 0.5rem 0; color: #0284c7;">KNN Regressor</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 0.5rem 0;"><b>Preprocessing</b></td>
                        <td style="padding: 0.5rem 0;">StandardScaler (No Leakage)</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 0.5rem 0;"><b>Tuning</b></td>
                        <td style="padding: 0.5rem 0;">5-Fold GridSearchCV</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 0.5rem 0;"><b>Data Handling</b></td>
                        <td style="padding: 0.5rem 0;">Pandas & NumPy</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 0.5rem 0;"><b>Frontend UI</b></td>
                        <td style="padding: 0.5rem 0;">Streamlit Healthcare Dashboard</td>
                    </tr>
                    <tr>
                        <td style="padding: 0.5rem 0;"><b>Serialization</b></td>
                        <td style="padding: 0.5rem 0;">Joblib (model.pkl & scaler.pkl)</td>
                    </tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True
        )

        if metrics_data:
            eval_metrics = metrics_data.get("evaluation_metrics", {})
            st.markdown(
                f"""
                <div class="med-card" style="border-color: #38bdf8;">
                    <div class="med-card-title">📈 Quick Performance Snapshot</div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; text-align: center;">
                        <div style="background: #f0f9ff; padding: 0.8rem; border-radius: 8px;">
                            <div style="font-size: 0.75rem; color: #0284c7; font-weight: 700;">R² SCORE</div>
                            <div style="font-size: 1.4rem; font-weight: 800; color: #0369a1;">{eval_metrics.get('R2_Score', 0.0):.4f}</div>
                        </div>
                        <div style="background: #f0f9ff; padding: 0.8rem; border-radius: 8px;">
                            <div style="font-size: 0.75rem; color: #0284c7; font-weight: 700;">TEST MAE</div>
                            <div style="font-size: 1.4rem; font-weight: 800; color: #0369a1;">₹{eval_metrics.get('MAE', 0.0):,.0f}</div>
                        </div>
                    </div>
                    <p style="font-size: 0.82rem; color: #64748b; margin-top: 0.8rem; text-align: center;">
                        Optimal K = <b>{metrics_data.get('best_hyperparameters', {}).get('n_neighbors', 'N/A')}</b> |
                        Weighting: <b>{metrics_data.get('best_hyperparameters', {}).get('weights', 'N/A')}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            """
            <div class="med-card" style="background: #f8fafc;">
                <div class="med-card-title">💡 How to Use This App</div>
                <p style="font-size: 0.9rem; color: #475569; margin: 0; line-height: 1.6;">
                    Navigate to <b>🔮 Predict Premium</b> from the sidebar, fill in the applicant's physiological and health attributes,
                    and click <b>Predict Premium</b> to receive a real-time actuarial quote in Indian Rupees (₹).
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------------------------------------------------------
# 5. PAGE 2: PREDICTION PAGE
# -----------------------------------------------------------------------------
elif menu_option == "🔮 Predict Premium":
    st.markdown(
        """
        <div class="hero-banner" style="padding: 1.8rem 2rem; margin-bottom: 1.5rem;">
            <h1>Insurance Premium Estimator</h1>
            <p>Input patient health metrics, medical conditions, and surgical background to calculate the estimated insurance premium cost.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if model is None or scaler is None:
        st.error("⚠️ Model or Scaler file not found. Please run `train_model.py` first to generate `model.pkl` and `scaler.pkl`.")
    else:
        with st.form("premium_prediction_form"):
            st.markdown("#### **Step 1: Patient Demographics & Body Metrics**")
            p_col1, p_col2, p_col3 = st.columns(3)

            with p_col1:
                age = st.slider("Age (Years)", min_value=18, max_value=85, value=35, help="Age of the insured individual.")
            with p_col2:
                height = st.number_input("Height (cm)", min_value=120, max_value=220, value=170, step=1, help="Height measured in centimeters.")
            with p_col3:
                weight = st.number_input("Weight (kg)", min_value=35, max_value=180, value=72, step=1, help="Weight measured in kilograms.")

            # Dynamic BMI calculation preview
            bmi = weight / ((height / 100) ** 2)
            if bmi < 18.5:
                bmi_cat = "Underweight"
                bmi_color = "#eab308"
            elif 18.5 <= bmi < 25.0:
                bmi_cat = "Normal Weight"
                bmi_color = "#16a34a"
            elif 25.0 <= bmi < 30.0:
                bmi_cat = "Overweight"
                bmi_color = "#ea580c"
            else:
                bmi_cat = "Obese"
                bmi_color = "#dc2626"

            st.caption(f"Calculated BMI: **{bmi:.1f} kg/m²** — Status: <span style='color:{bmi_color}; font-weight:700;'>{bmi_cat}</span>", unsafe_allow_html=True)
            st.markdown("---")

            st.markdown("#### **Step 2: Chronic Health Conditions**")
            c_col1, c_col2 = st.columns(2)

            with c_col1:
                diabetes_str = st.radio("Diabetes Diagnosis", ["No", "Yes"], horizontal=True, help="Does the patient have diagnosed diabetes?")
                bp_str = st.radio("Blood Pressure Problems", ["No", "Yes"], horizontal=True, help="Does the patient suffer from hypertension or blood pressure issues?")

            with c_col2:
                chronic_str = st.radio("Any Chronic Diseases", ["No", "Yes"], horizontal=True, help="Presence of long-term medical conditions (e.g. asthma, thyroid, kidney disease)?")
                allergies_str = st.radio("Known Drug/Food Allergies", ["No", "Yes"], horizontal=True, help="Does the patient have known allergies?")

            st.markdown("---")
            st.markdown("#### **Step 3: Surgical & Hereditary Risk Profile**")
            s_col1, s_col2 = st.columns(2)

            with s_col1:
                transplants_str = st.radio("Any Major Organ Transplants", ["No", "Yes"], horizontal=True, help="Has the patient undergone any organ transplants?")
                cancer_str = st.radio("Family History of Cancer", ["No", "Yes"], horizontal=True, help="Does immediate family have a medical history of oncological conditions?")

            with s_col2:
                surgeries = st.selectbox(
                    "Number of Major Surgeries",
                    options=[0, 1, 2, 3, 4],
                    index=0,
                    help="Count of major surgical procedures previously performed."
                )

            st.markdown("<br>", unsafe_allow_html=True)
            submit_btn = st.form_submit_button("Predict Premium 💳", use_container_width=True)

        if submit_btn:
            # Map human inputs to numerical binary representations
            diabetes_val = 1 if diabetes_str == "Yes" else 0
            bp_val = 1 if bp_str == "Yes" else 0
            chronic_val = 1 if chronic_str == "Yes" else 0
            allergies_val = 1 if allergies_str == "Yes" else 0
            transplants_val = 1 if transplants_str == "Yes" else 0
            cancer_val = 1 if cancer_str == "Yes" else 0

            # Construct input vector matching exact training column ordering:
            # ['Age', 'Diabetes', 'BloodPressureProblems', 'AnyTransplants', 'AnyChronicDiseases',
            #  'Height', 'Weight', 'KnownAllergies', 'HistoryOfCancerInFamily', 'NumberOfMajorSurgeries']
            feature_cols = [
                'Age', 'Diabetes', 'BloodPressureProblems', 'AnyTransplants',
                'AnyChronicDiseases', 'Height', 'Weight', 'KnownAllergies',
                'HistoryOfCancerInFamily', 'NumberOfMajorSurgeries'
            ]
            raw_input_df = pd.DataFrame([[
                age, diabetes_val, bp_val, transplants_val, chronic_val,
                height, weight, allergies_val, cancer_val, surgeries
            ]], columns=feature_cols)

            # Apply identical StandardScaler transformation used in model training
            scaled_input = scaler.transform(raw_input_df)

            # Generate prediction via trained KNN Regressor
            predicted_price = model.predict(scaled_input)[0]

            # Round to nearest rupee for realistic financial representation
            formatted_price = f"₹{predicted_price:,.0f}"

            # Display prediction card
            st.markdown(
                f"""
                <div class="premium-result-card">
                    <div class="premium-result-label">Estimated Annual Medical Insurance Premium</div>
                    <div class="premium-result-value">{formatted_price}</div>
                    <div class="premium-result-sub">
                        Calculated using K-Nearest Neighbors Regression (Model K = {getattr(model, 'n_neighbors', 'optimal')})
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Clinical Insights & Contributing Factors Breakdown
            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                st.markdown(
                    """
                    <div class="med-card">
                        <div class="med-card-title">📋 Input Parameters Summary</div>
                    """,
                    unsafe_allow_html=True
                )
                summary_data = {
                    "Attribute": [
                        "Age", "Height & Weight", "Calculated BMI",
                        "Diabetes", "Blood Pressure", "Any Transplants",
                        "Chronic Diseases", "Allergies", "Family Cancer History",
                        "Major Surgeries"
                    ],
                    "Patient Value": [
                        f"{age} years", f"{height} cm / {weight} kg", f"{bmi:.1f} ({bmi_cat})",
                        diabetes_str, bp_str, transplants_str,
                        chronic_str, allergies_str, cancer_str,
                        str(surgeries)
                    ]
                }
                st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with res_col2:
                st.markdown(
                    """
                    <div class="med-card">
                        <div class="med-card-title">🔍 Actuarial Risk Factors Detected</div>
                    """,
                    unsafe_allow_html=True
                )
                risk_factors = []
                if transplants_val == 1:
                    risk_factors.append(("Major Organ Transplant", "High Impact: Requires continuous immunosuppressant management and specialized care."))
                if chronic_val == 1:
                    risk_factors.append(("Chronic Condition Present", "Medium-High Impact: Increases ongoing healthcare utilization."))
                if cancer_val == 1:
                    risk_factors.append(("Family History of Cancer", "Medium Impact: Elevated hereditary predisposition requiring preventive screenings."))
                if age >= 55:
                    risk_factors.append(("Advanced Age Bracket (55+)", "High Impact: Actuarial baseline rates naturally scale with age."))
                elif age >= 40:
                    risk_factors.append(("Mature Age Bracket (40-54)", "Moderate Impact: Standard mid-career premium scale."))
                if surgeries >= 2:
                    risk_factors.append((f"{surgeries} Major Surgeries", "Medium Impact: Prior surgical interventions correlate with complications."))
                if bp_val == 1 or diabetes_val == 1:
                    risk_factors.append(("Cardiovascular/Metabolic Flags", "Moderate Impact: Hypertension or diabetes requires chronic therapy."))
                if bmi >= 30:
                    risk_factors.append((f"Obesity Level (BMI {bmi:.1f})", "Moderate Impact: Heightened comorbidity likelihood."))

                if not risk_factors:
                    st.success("✅ **Favorable Health Profile**: No significant adverse chronic risk factors identified. The applicant falls into the lowest risk baseline category.")
                else:
                    for title, desc in risk_factors:
                        st.markdown(f"• **{title}**: <span style='color: #475569; font-size: 0.9rem;'>{desc}</span>", unsafe_allow_html=True)

                st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 6. PAGE 3: MODEL PERFORMANCE PAGE
# -----------------------------------------------------------------------------
elif menu_option == "📊 Model Performance":
    st.markdown(
        """
        <div class="hero-banner" style="padding: 1.8rem 2rem; margin-bottom: 1.5rem;">
            <h1>KNN Regression Performance & Evaluation</h1>
            <p>Comprehensive evaluation metrics, diagnostic curves, and test set residuals benchmarking.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if metrics_data is None:
        st.warning("⚠️ Metrics data not found. Please run `train_model.py` to generate the evaluation report.")
    else:
        eval_metrics = metrics_data.get("evaluation_metrics", {})
        hyperparams = metrics_data.get("best_hyperparameters", {})

        # 4 Metric Cards
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)

        with m_col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Mean Absolute Error</div>
                    <div class="metric-val">₹{eval_metrics.get('MAE', 0.0):,.0f}</div>
                    <div class="metric-sub">Average absolute prediction deviation</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with m_col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Root Mean Squared Error</div>
                    <div class="metric-val">₹{eval_metrics.get('RMSE', 0.0):,.0f}</div>
                    <div class="metric-sub">Penalizes large outlier errors</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with m_col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">R-Squared Score (R²)</div>
                    <div class="metric-val">{eval_metrics.get('R2_Score', 0.0):.4f}</div>
                    <div class="metric-sub">Variance explained: {eval_metrics.get('R2_Score', 0.0)*100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with m_col4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Mean Squared Error</div>
                    <div class="metric-val">{eval_metrics.get('MSE', 0.0):,.0f}</div>
                    <div class="metric-sub">Sum of squared differences</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Best Hyperparameters Summary
        st.markdown(
            f"""
            <div class="med-card" style="border-left: 4px solid #0284c7;">
                <div class="med-card-title">🏆 Optimal Hyperparameters (GridSearchCV 5-Fold)</div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; color: #334155; font-size: 0.95rem;">
                    <div><b>Optimal K (n_neighbors):</b> <span class="health-badge">{hyperparams.get('n_neighbors', 'N/A')}</span></div>
                    <div><b>Weight Function:</b> <span class="health-badge">{hyperparams.get('weights', 'N/A')}</span></div>
                    <div><b>Distance Metric:</b> <span class="health-badge">{hyperparams.get('distance_type', 'N/A')} (p={hyperparams.get('p', 'N/A')})</span></div>
                    <div><b>Train/Test Split:</b> <span class="health-badge">80% Train / 20% Test</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Visualizations Section
        v_col1, v_col2 = st.columns(2)

        with v_col1:
            st.markdown("#### **Actual vs Predicted Premium Price**")
            act_vs_pred_file = os.path.join("plots", "actual_vs_predicted.png")
            if os.path.exists(act_vs_pred_file):
                st.image(act_vs_pred_file, use_container_width=True, caption="Scatter plot of ground truth vs KNN predicted premium values.")
            else:
                st.info("Run `python train_model.py` to render this diagnostic plot.")

        with v_col2:
            st.markdown("#### **Feature Relationship / Permutation Importance**")
            feat_imp_file = os.path.join("plots", "feature_importance_relationship.png")
            if os.path.exists(feat_imp_file):
                st.image(feat_imp_file, use_container_width=True, caption="Permutation importance showing drop in R² when features are shuffled.")
            else:
                st.info("Run `python train_model.py` to render this diagnostic plot.")

        st.markdown(
            """
            <div class="med-card" style="margin-top: 1.5rem; background: #f8fafc;">
                <div class="med-card-title">ℹ️ Methodological Note on KNN Feature Importance</div>
                <p style="color: #475569; font-size: 0.9rem; margin: 0; line-height: 1.6;">
                    Unlike tree algorithms (e.g. Random Forest or Decision Trees) which calculate impurity reduction splits,
                    <b>K-Nearest Neighbors does not possess an internal feature importance mechanism</b>.
                    To honestly and rigorously evaluate which variables matter most to the KNN model, we compute
                    <b>Permutation Importance</b>: measuring the degradation in the R² score when each standardized feature is randomly shuffled on the test set.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------------------------------------------------------
# 7. PAGE 4: DATASET OVERVIEW PAGE
# -----------------------------------------------------------------------------
elif menu_option == "📁 Dataset Overview":
    st.markdown(
        """
        <div class="hero-banner" style="padding: 1.8rem 2rem; margin-bottom: 1.5rem;">
            <h1>Dataset Exploration & Statistics</h1>
            <p>Comprehensive overview of the Medical Insurance dataset (<code>Medicalpremium.csv</code>), including schema, distributions, and correlation structure.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if df is None:
        st.error("⚠️ Dataset `Medicalpremium.csv` not found in workspace.")
    else:
        # Quick Statistics Grid
        q_col1, q_col2, q_col3, q_col4 = st.columns(4)
        with q_col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Total Records</div>
                    <div class="metric-val">{df.shape[0]}</div>
                    <div class="metric-sub">Insured individuals</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with q_col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Total Columns</div>
                    <div class="metric-val">{df.shape[1]}</div>
                    <div class="metric-sub">10 Features + 1 Target</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with q_col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Missing Values</div>
                    <div class="metric-val">{df.isnull().sum().sum()}</div>
                    <div class="metric-sub">100% complete dataset</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with q_col4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Duplicate Rows</div>
                    <div class="metric-val">{df.duplicated().sum()}</div>
                    <div class="metric-sub">Retained natural variance</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Tabbed Data Inspection
        data_tab1, data_tab2, data_tab3 = st.tabs(["📋 Data Preview (First 5 Rows)", "📊 Summary Statistics", "🔍 Column Specifications"])

        with data_tab1:
            st.markdown("##### **First 5 Sample Records**")
            st.dataframe(df.head(5), use_container_width=True)

        with data_tab2:
            st.markdown("##### **Descriptive Statistical Summary**")
            st.dataframe(df.describe().T, use_container_width=True)

        with data_tab3:
            st.markdown("##### **Column Data Types & Information**")
            col_info = pd.DataFrame({
                "Column Name": df.columns,
                "Data Type": df.dtypes.astype(str),
                "Non-Null Count": df.notnull().sum(),
                "Unique Values": df.nunique(),
                "Min Value": [df[c].min() for c in df.columns],
                "Max Value": [df[c].max() for c in df.columns]
            })
            st.dataframe(col_info, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### **Data Visualizations & Feature Distributions**")

        dv_col1, dv_col2 = st.columns(2)

        with dv_col1:
            st.markdown("#### **Age Distribution**")
            age_plot_path = os.path.join("plots", "age_distribution.png")
            if os.path.exists(age_plot_path):
                st.image(age_plot_path, use_container_width=True)
            else:
                fig, ax = plt.subplots(figsize=(7, 4.5))
                sns.histplot(df['Age'], kde=True, color='#0284c7', bins=20, ax=ax)
                ax.set_title("Age Distribution", fontweight='bold')
                st.pyplot(fig)

        with dv_col2:
            st.markdown("#### **Premium Price Distribution**")
            prem_plot_path = os.path.join("plots", "premium_distribution.png")
            if os.path.exists(prem_plot_path):
                st.image(prem_plot_path, use_container_width=True)
            else:
                fig, ax = plt.subplots(figsize=(7, 4.5))
                sns.histplot(df['PremiumPrice'], kde=True, color='#0ea5e9', bins=20, ax=ax)
                ax.set_title("Premium Price Distribution (₹)", fontweight='bold')
                st.pyplot(fig)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### **Correlation Matrix Heatmap**")
        heat_plot_path = os.path.join("plots", "correlation_heatmap.png")
        if os.path.exists(heat_plot_path):
            st.image(heat_plot_path, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(9, 7))
            sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='Blues', ax=ax, square=True)
            ax.set_title("Correlation Heatmap", fontweight='bold')
            st.pyplot(fig)

# -----------------------------------------------------------------------------
# 8. FOOTER
# -----------------------------------------------------------------------------
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="text-align: center; color: #94a3b8; font-size: 0.85rem; padding: 1rem 0;">
        <b>Medical Insurance Premium Cost Prediction System</b> • Powered by Scikit-learn KNN Regressor & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
