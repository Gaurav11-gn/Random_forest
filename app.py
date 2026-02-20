import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Luxury Product Purchase Predictor",
    page_icon="💼",
    layout="wide"
)

# ---------------- Custom CSS ----------------
st.markdown("""
<style>

/* Background Gradient */
.stApp {
    background: linear-gradient(to right, #141E30, #243B55);
    color: white;
}

/* Form Styling */
div[data-testid="stForm"] {
    background-color: rgba(255, 255, 255, 0.08);
    padding: 30px;
    border-radius: 20px;
    backdrop-filter: blur(10px);
}

/* Button Styling */
.stButton>button {
    background: linear-gradient(45deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-weight: bold;
    border: none;
}

.stButton>button:hover {
    background: linear-gradient(45deg, #0072ff, #00c6ff);
}

/* Metric Box */
.metric-box {
    background-color: rgba(255, 255, 255, 0.1);
    padding: 15px;
    border-radius: 15px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# ---------------- Title ----------------
st.markdown(
    "<h1 style='text-align: center;'>💼 Luxury Customer Purchase Intelligence</h1>",
    unsafe_allow_html=True
)

st.write("---")

# ---------------- Sidebar ----------------
st.sidebar.title("📊 Model Insights")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Accuracy: 87%")
st.sidebar.write("Features Used: 17")
st.sidebar.write("Domain: Travel Product Prediction")

# ---------------- Load Model ----------------
model = joblib.load("model.joblib")
preprocessor = joblib.load("preprocessor.joblib")

# ---------------- Form ----------------
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧾 Customer Information")

        Age = st.number_input("Age", 18, 100, 30)
        TypeofContact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
        CityTier = st.selectbox("City Tier", [1, 2, 3])
        MaritalStatus = st.selectbox("Marital Status", ["Unmarried", "Married", "Divorced"])
        DurationOfPitch = st.number_input("Duration Of Pitch (minutes)", 0, 60, 10)
        Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        Gender = st.selectbox("Gender", ["Male", "Female"])
        NumberOfFollowups = st.number_input("Number Of Followups", 0, 10, 2)
        ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])

    with col2:
        st.subheader("🏠 Additional Details")

        PreferredPropertyStar = st.selectbox("Preferred Property Star", [3, 4, 5])
        NumberOfTrips = st.number_input("Number Of Trips", 0, 20, 1)
        Passport = st.selectbox("Passport", [0, 1])
        PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 1, 5, 3)
        OwnCar = st.selectbox("Own Car", [0, 1])
        Designation = st.selectbox("Designation", ["Manager", "Executive", "Senior Manager", "AVP", "VP"])
        MonthlyIncome = st.number_input("Monthly Income", 0, 1000000, 30000)
        TotalVisiting = st.number_input("Total Visiting", 0, 20, 1)

    submit = st.form_submit_button("🚀 Predict Now")

# ---------------- Prediction Section ----------------
if submit:

    input_data = pd.DataFrame([{
        'Age': Age,
        'TypeofContact': TypeofContact,
        'CityTier': CityTier,
        'DurationOfPitch': DurationOfPitch,
        'Occupation': Occupation,
        'Gender': Gender,
        'NumberOfFollowups': NumberOfFollowups,
        'ProductPitched': ProductPitched,
        'PreferredPropertyStar': PreferredPropertyStar,
        'MaritalStatus': MaritalStatus,
        'NumberOfTrips': NumberOfTrips,
        'Passport': Passport,
        'PitchSatisfactionScore': PitchSatisfactionScore,
        'OwnCar': OwnCar,
        'Designation': Designation,
        'MonthlyIncome': MonthlyIncome,
        'TotalVisiting': TotalVisiting
    }])

    # Preprocess
    processed_data = preprocessor.transform(input_data)

    # Predict
    prediction = model.predict(processed_data)[0]
    probability = model.predict_proba(processed_data)[0][1]

    st.write("---")
    st.subheader("📈 Prediction Result")

    colA, colB = st.columns(2)

    with colA:
        if prediction == 1:
            st.success("🎉 Customer is Highly Likely to Take the Product!")
            st.balloons()
        else:
            st.error("⚠️ Customer is Not Likely to Take the Product")

    with colB:
        st.metric("Probability Score", f"{round(probability*100,2)} %")

    st.progress(int(probability * 100))

    # ---------------- Pie Chart ----------------
    st.subheader("📊 Probability Distribution")

    fig = plt.figure(figsize=(5,5))
    plt.pie(
        [probability, 1 - probability],
        labels=["Will Take", "Will Not Take"],
        autopct="%1.1f%%",
        wedgeprops={"edgecolor":"white"},
    )
    plt.title("Customer Decision Probability")
    st.pyplot(fig)

    # ---------------- Customer Indicators ----------------
    st.subheader("📌 Customer Key Indicators")

    col1, col2, col3 = st.columns(3)

    col1.metric("Age", Age)
    col2.metric("Income", f"₹ {MonthlyIncome}")
    col3.metric("Trips", NumberOfTrips)

    col1.metric("Followups", NumberOfFollowups)
    col2.metric("Visits", TotalVisiting)