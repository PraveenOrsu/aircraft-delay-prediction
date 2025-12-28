import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------
data_path = "data/raw/synthetic_flight_data.csv"
df = pd.read_csv(data_path)

print("✅ Dataset loaded successfully")

# -----------------------------
# Encode Categorical Columns
# -----------------------------
categorical_cols = ['Airline', 'Origin', 'Destination', 'Weather']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("✅ Categorical features encoded")

# -----------------------------
# Feature Selection
# -----------------------------
X = df[['Airline', 'Origin', 'Destination',
        'DepartureHour', 'DayOfWeek', 'Distance', 'Weather']]
y = df['Delayed']

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Random Forest Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

print("✅ Model training completed")

# -----------------------------
# Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"🎯 Model Accuracy: {accuracy:.2f}")

# -----------------------------
# Save Model & Encoders
# -----------------------------
os.makedirs("model", exist_ok=True)

with open("model/flight_delay_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

print("✅ Model and encoders saved in 'model/' folder")
