import streamlit as st
import joblib
import numpy as np

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

saved_data = joblib.load("diabetes_model.pkl")

imputer = saved_data["imputer"]
model = saved_data["model"]

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F8FB;
}

.block-container {
    padding-top: 2rem;
}

/* Main title */
.main-title {
    color: #087E8B !important;
    font-size: 38px !important;
    font-weight: 800 !important;
}

/* Subtitle */
.subtitle {
    color: #526B7A !important;
    font-size: 17px !important;
}

/* Section heading */
.section-title {
    color: #123B52 !important;
    font-size: 25px !important;
    font-weight: 750 !important;
}

/* Description */
.description {
    color: #526B7A !important;
    font-size: 16px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #123B52 !important;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Input labels */
div[data-testid="stNumberInput"] label {
    color: #123B52 !important;
    font-weight: 650 !important;
}

/* Buttons */
.stButton > button {
    background-color: #087E8B !important;
    color: white !important;
    border-radius: 9px !important;
    border: none !important;
    font-weight: 700 !important;
    padding: 10px 25px !important;
}

.stButton > button:hover {
    background-color: #06636D !important;
    color: white !important;
}

/* Prediction result cards */
.result-card {
    padding: 18px;
    border-radius: 10px;
    margin-top: 15px;
    font-size: 22px;
    font-weight: 750;
}

.class-zero {
    background-color: #E2F5F1;
    color: #087E8B;
    border-left: 6px solid #087E8B;
}

.class-one {
    background-color: #FFF0E8;
    color: #B54708;
    border-left: 6px solid #E67E22;
}

/* Probability card */
.probability-card {
    background-color: #EAF1FA;
    border-left: 6px solid #2878B5;
    padding: 18px;
    border-radius: 10px;
    margin-top: 18px;
}

.probability-title {
    color: #123B52;
    font-size: 18px;
    font-weight: 700;
}

.probability-value {
    color: #1769AA;
    font-size: 32px;
    font-weight: 800;
}

/* Divider */
hr {
    border-color: #CBD8E0 !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. SIDEBAR MENU
# ==========================================

st.sidebar.title("🏥 Health Analytics")

st.sidebar.write("Healthcare Prediction System")

st.sidebar.divider()

st.sidebar.markdown("### NAVIGATION")

page = st.sidebar.radio(
    "Select Page",
    ["Prediction", "About Project"],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning Based Educational Project"
)

# ==========================================
# 5. PREDICTION PAGE
# ==========================================

if page == "Prediction":

    st.markdown(
        '<h1 class="main-title">Diabetes Risk Prediction</h1>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Machine Learning Healthcare Analytics Dashboard</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        '<h2 class="section-title">Patient Dataset Features</h2>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="description">Enter sample values to demonstrate the trained ML model.</p>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            value=0,
            step=1
        )

        glucose = st.number_input(
            "Glucose",
            min_value=0.0,
            value=100.0
        )

        bp = st.number_input(
            "Blood Pressure",
            min_value=0.0,
            value=70.0
        )

        skin = st.number_input(
            "Skin Thickness",
            min_value=0.0,
            value=20.0
        )

    with col2:

        insulin = st.number_input(
            "Insulin",
            min_value=0.0,
            value=80.0
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            value=25.0
        )

        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            value=0.50
        )

        age = st.number_input(
            "Age",
            min_value=1,
            value=25,
            step=1
        )

    st.divider()

    # ======================================
    # 6. PREDICTION AND RESULT
    # ======================================

    if st.button("🔍 Predict", use_container_width=True):

        input_data = np.array([[
            pregnancies,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            dpf,
            age
        ]])

        # Apply saved preprocessing
        processed_data = imputer.transform(input_data)

        # Model prediction
        prediction = model.predict(processed_data)[0]

        st.markdown(
            '<h2 class="section-title">Prediction Result</h2>',
            unsafe_allow_html=True
        )

        # Display coloured prediction result
        if prediction == 1:

            st.markdown(
                """
                <div class="result-card class-one">
                    Dataset Prediction: Class 1
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class="result-card class-zero">
                    Dataset Prediction: Class 0
                </div>
                """,
                unsafe_allow_html=True
            )

        # Model probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(processed_data)[0]

            positive_probability = probabilities[
                list(model.classes_).index(1)
            ]

            st.markdown(
                """
                <div class="probability-card">
                    <div class="probability-title">
                        Model Probability for Class 1
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <h2 style="color:#1769AA; font-size:32px;">
                    {positive_probability * 100:.2f}%
                </h2>
                """,
                unsafe_allow_html=True
            )

            st.progress(float(positive_probability))

        st.info(
            "Class 0 and Class 1 are labels from the training dataset. "
            "This educational output is not a medical diagnosis or "
            "a clinically validated assessment of diabetes risk."
        )

# ==========================================
# 7. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown(
        '<h1 class="main-title">About Project</h1>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Diabetes Risk Prediction Using Machine Learning</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        '<h2 class="section-title">Project Overview</h2>',
        unsafe_allow_html=True
    )

    st.write(
        "This project demonstrates how Machine Learning "
        "can classify sample records using a trained model."
    )

    st.markdown(
        '<h2 class="section-title">Technologies Used</h2>',
        unsafe_allow_html=True
    )

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Streamlit
    - Joblib
    """)

    st.markdown(
        '<h2 class="section-title">Working Process</h2>',
        unsafe_allow_html=True
    )

    st.markdown("""
    1. Dataset Collection
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Data Preprocessing
    5. Model Training
    6. Model Evaluation
    7. Model Saving
    8. Dashboard Development
    9. Sample Prediction
    """)

    st.markdown(
        '<h2 class="section-title">Project Objective</h2>',
        unsafe_allow_html=True
    )

    st.write(
        "To demonstrate a complete beginner-level "
        "Machine Learning workflow through an interactive dashboard."
    )

    st.warning(
        "This project is for academic and educational demonstration only. "
        "It must not be used for medical diagnosis or treatment decisions."
    )

# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <p style="
        text-align:center;
        color:#526B7A;
        font-size:14px;
    ">
        Diabetes Risk Prediction | Machine Learning Project
    </p>
    """,
    unsafe_allow_html=True
)