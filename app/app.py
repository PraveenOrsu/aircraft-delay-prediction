import streamlit as st
import pickle
import numpy as np
import time
from pathlib import Path

# ==================================================
# 1️⃣ PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Aircraft Delay Prediction",
    page_icon="✈️",
    layout="centered"
)

# ==================================================
# 2️⃣ BACKGROUND + ANIMATED UI (FIXED)
# ==================================================
def add_background():
    st.markdown("""
    <style>
    .stApp {
        background-image: url("https://i.pinimg.com/1200x/05/63/56/056356827357a7da3f58132bf77b0c00.jpg");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }

    .main {
        padding-top: 40px !important;
    }

    /* MAIN CONTAINER (NO overflow:hidden ❗) */
    .block-container {
        position: relative;
        max-width: 900px;
        margin: 50px auto 70px auto;
        background: rgba(10, 15, 30, 0.88);
        padding: 40px 45px 60px 45px;
        border-radius: 26px;
        border: 2px solid rgba(0, 255, 255, 0.6);
        box-shadow: 0px 14px 40px rgba(0, 255, 255, 0.35);
        animation: fadeInUp 1.1s ease-out;
    }

    /* Top glowing animation */
    .block-container::before {
        content: "";
        position: absolute;
        top: 0;
        left: -20%;
        width: 140%;
        height: 6px;
        background: linear-gradient(
            90deg,
            transparent,
            #00E5FF,
            #1E90FF,
            #00E5FF,
            transparent
        );
        animation: topGlow 3s linear infinite;
    }

    h1, h2, h3, h4, h5, h6, p, label, span {
        color: #E6F1FF !important;
    }

    div[data-testid="stAlert"] {
        background: rgba(0, 0, 0, 0.75);
        border-left: 6px solid #00E5FF;
        border-radius: 14px;
        padding: 16px;
        margin-top: 15px;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #00E5FF, #1E90FF);
        color: black;
        border-radius: 16px;
        font-size: 18px;
        font-weight: bold;
        height: 3.2em;
        margin-top: 18px;
        transition: all 0.3s ease;
        border: none;
    }

    div.stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 22px #00E5FF;
    }

    @keyframes fadeInUp {
        from {opacity: 0; transform: translateY(25px);}
        to {opacity: 1; transform: translateY(0);}
    }

    @keyframes topGlow {
        0% { transform: translateX(-30%); opacity: 0.6; }
        50% { opacity: 1; }
        100% { transform: translateX(30%); opacity: 0.6; }
    }
    </style>
    """, unsafe_allow_html=True)

add_background()

# ==================================================
# 3️⃣ LOAD MODEL & ENCODERS
# ==================================================
BASE_DIR = Path(__file__).resolve().parent.parent
model = pickle.load(open(BASE_DIR / "model" / "flight_delay_model.pkl", "rb"))
encoders = pickle.load(open(BASE_DIR / "model" / "encoders.pkl", "rb"))

# ==================================================
# 4️⃣ SIDEBAR NAVIGATION
# ==================================================
st.sidebar.title("✈️ Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🔍 Predict Delay", "📊 Model Info", "ℹ️ About"]
)

# ==================================================
# 5️⃣ HOME PAGE
# ==================================================
if page == "🏠 Home":
    st.markdown("""
    <div style="
        margin: 20px auto 30px auto;
        max-width: 700px;
        background: rgba(0,0,0,0.7);
        padding: 35px;
        border-radius: 22px;
        border: 2px solid #FFD700;
        text-align: center;
        box-shadow: 0px 10px 30px rgba(255,215,0,0.55);
    ">
        <h1>✈️ Aircraft Delay Prediction</h1>
        <h3 style="color:#FFD700;">Smart ML-Based System</h3>
    </div>
    """, unsafe_allow_html=True)

    st.info("📌 Predict flight delays using Machine Learning.")
    st.success("🚀 Built using Synthetic Data & Random Forest Algorithm")

# ==================================================
# 6️⃣ PREDICTION PAGE (OUTPUT FIXED)
# ==================================================
elif page == "🔍 Predict Delay":
    st.markdown("## ✈️ Enter Flight Parameters")

    col1, col2 = st.columns(2)

    with col1:
        airline = st.selectbox("✈ Airline", encoders['Airline'].classes_)
        origin = st.selectbox("🛫 Origin Airport", encoders['Origin'].classes_)
        departure_hour = st.slider("⏰ Departure Hour", 0, 23, 10)

    with col2:
        destination = st.selectbox("🛬 Destination Airport", encoders['Destination'].classes_)
        weather = st.selectbox("🌦 Weather Condition", encoders['Weather'].classes_)
        distance = st.number_input("📏 Distance (km)", 300, 3000, 1000)

    day_of_week = st.selectbox(
        "📅 Day of Week",
        [(0, "Monday"), (1, "Tuesday"), (2, "Wednesday"),
         (3, "Thursday"), (4, "Friday"), (5, "Saturday"), (6, "Sunday")],
        format_func=lambda x: x[1]
    )[0]

    result_anchor = st.empty()  # anchor to force visibility

    if st.button("🚦 Predict Flight Status"):
        with st.spinner("✈️ Analyzing flight conditions..."):
            time.sleep(1.5)

            input_data = [[
                encoders['Airline'].transform([airline])[0],
                encoders['Origin'].transform([origin])[0],
                encoders['Destination'].transform([destination])[0],
                departure_hour,
                day_of_week,
                distance,
                encoders['Weather'].transform([weather])[0]
            ]]

            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]

        with result_anchor:
            st.progress(int(probability * 100))

            if prediction == 1:
                st.markdown(f"""
                <div style="
                    background: rgba(255,0,0,0.75);
                    padding: 22px;
                    border-radius: 18px;
                    text-align: center;
                    font-size: 20px;
                    box-shadow: 0px 0px 18px red;
                ">
                    ⛔ <b>FLIGHT DELAYED</b><br>
                    Probability: {probability*100:.1f}%
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="
                    background: rgba(0,255,150,0.75);
                    padding: 22px;
                    border-radius: 18px;
                    text-align: center;
                    font-size: 20px;
                    box-shadow: 0px 0px 18px #00FFAA;
                    color:black;
                ">
                    ✅ <b>FLIGHT ON TIME</b><br>
                    Confidence: {(1-probability)*100:.1f}%
                </div>
                """, unsafe_allow_html=True)

# ==================================================
# 7️⃣ MODEL INFO
# ==================================================
elif page == "📊 Model Info":
    st.subheader("📊 Model Information")
    st.write("""
    • Algorithm: Random Forest Classifier  
    • Dataset: Synthetic Flight Data  
    • Features: Airline, Route, Time, Weather, Distance  
    • Output: Delay / On-Time
    """)

# ==================================================
# 8️⃣ ABOUT PAGE
# ==================================================
elif page == "ℹ️ About":
    st.subheader("ℹ️ About This Project")
    st.write("""
    🎓 Academic Machine Learning Project  
    ✈️ Aircraft Delay Prediction System  
    🧠 Built using Python, Scikit-learn & Streamlit  
    """)
