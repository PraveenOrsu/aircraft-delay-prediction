import numpy as np
import pandas as pd
import os

np.random.seed(42)

rows = 5000

airlines = ['Indigo', 'Air India', 'SpiceJet', 'Vistara']
airports = ['HYD', 'DEL', 'BOM', 'BLR', 'MAA']
weather_conditions = ['Clear', 'Rain', 'Fog']

data = {
    'Airline': np.random.choice(airlines, rows),
    'Origin': np.random.choice(airports, rows),
    'Destination': np.random.choice(airports, rows),
    'DepartureHour': np.random.randint(0, 24, rows),
    'DayOfWeek': np.random.randint(0, 7, rows),
    'Distance': np.random.randint(300, 3000, rows),
    'Weather': np.random.choice(weather_conditions, rows)
}

df = pd.DataFrame(data)

delay_score = (
    (df['DepartureHour'].between(18, 23)) * 2 +
    (df['Weather'] != 'Clear') * 3 +
    (df['Distance'] > 1500) * 2 +
    (df['DayOfWeek'].isin([0, 5, 6])) * 1
)

df['Delayed'] = (delay_score >= 4).astype(int)

# Ensure output directory exists
os.makedirs("data/raw", exist_ok=True)

df.to_csv("data/raw/synthetic_flight_data.csv", index=False)

print("✅ Dataset generated at data/raw/synthetic_flight_data.csv")
