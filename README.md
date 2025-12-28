✈️ Aircraft Delay Prediction Using Machine Learning
📌 Project Overview

Flight delays cause inconvenience to passengers and operational losses to airlines.
This project aims to predict whether a flight will be delayed or on-time using Machine Learning, based on flight-related parameters such as airline, route, departure time, distance, and weather conditions.

The system uses:

Synthetic flight data (realistic, rule-based)

Random Forest Classifier

Streamlit web application with an interactive UI and background styling

🎯 Objectives

Generate a realistic synthetic flight dataset

Train a machine learning model for delay prediction

Build an interactive web application for prediction

Demonstrate end-to-end ML workflow (data → model → deployment)

🧠 Problem Statement

Given flight parameters such as airline, origin, destination, departure time, day of travel, distance, and weather conditions, predict whether the flight will be Delayed or On-Time.

📊 Dataset Description (Synthetic Data)

Since real airline operational data is restricted, a synthetic dataset was generated using realistic aviation delay rules.

Features Used:
Feature	Description
Airline	Name of airline
Origin	Departure airport
Destination	Arrival airport
DepartureHour	Scheduled departure hour (0–23)
DayOfWeek	Day of the week (0–6)
Distance	Flight distance (km)
Weather	Weather condition
Delayed	Target variable (0 = On-Time, 1 = Delayed)
Delay Logic (Example):

Night flights → higher delay probability

Rain/Fog → higher delay probability

Long-distance flights → higher delay probability

Weekend travel → moderate delay impact

🗂️ Project Directory Structure
Aircraft_Delay_Prediction/
│
├── app/
│   └── app.py                 # Streamlit web application
│
├── data/
│   ├── raw/
│   │   └── synthetic_flight_data.csv
│   └── processed/
│
├── model/
│   ├── flight_delay_model.pkl
│   └── encoders.pkl
│
├── src/
│   ├── generate_dataset.py
│   └── train_model.py
│
├── notebooks/
│   └── EDA.ipynb
│
├── requirements.txt
└── README.md

⚙️ Technologies Used

Python

NumPy

Pandas

Scikit-learn

Streamlit

Pickle

🧪 Step-by-Step Implementation
1️⃣ Synthetic Dataset Generation

Implemented in src/generate_dataset.py

Created 5000 records with realistic delay behavior

Saved as data/raw/synthetic_flight_data.csv

2️⃣ Data Preprocessing & Model Training

Implemented in src/train_model.py

Categorical features encoded using LabelEncoder

Model trained using Random Forest Classifier

Model and encoders saved using pickle

3️⃣ Model Evaluation

Train-test split (80/20)

Accuracy used as evaluation metric

Random Forest chosen for robustness and performance

4️⃣ Web Application (Streamlit)

Implemented in app/app.py

Features:

Sidebar navigation (multi-page feel)

Aircraft-themed background image

Animated spinner & progress bar

Probability-based prediction output

🌐 Application Workflow
User Inputs
   ↓
Feature Encoding
   ↓
Trained ML Model
   ↓
Prediction (Delayed / On-Time)
   ↓
Result Displayed in Web UI

▶️ How to Run the Project
Step 1: Install Dependencies
pip install -r requirements.txt

Step 2: Generate Dataset
python src/generate_dataset.py

Step 3: Train Model
python src/train_model.py

Step 4: Run Streamlit App
streamlit run app/app.py

🖥️ Output Screens

Home page with project description

Prediction page with user inputs

Model information page

About page with project details

🎓 Academic Relevance

Demonstrates full Machine Learning pipeline

Suitable for:

Mini project

Major project

Internship showcase

Viva & practical exams

🔮 Future Enhancements

Predict delay duration (regression)

Integrate real-time weather API

Feature importance visualization

Cloud deployment (Streamlit Cloud / AWS)

Dark/Light mode UI toggle

📌 Conclusion

This project successfully demonstrates how machine learning can be applied to predict aircraft delays using realistic synthetic data and deployed as an interactive web application. The modular structure ensures scalability and ease of maintenance.