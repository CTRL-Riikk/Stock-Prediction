import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(page_title="AI Demand Forecast", layout="wide")
st.title("End-to-End AI Forecasting Dashboard")

# 1. READ DIRECTLY FROM GOOGLE SHEETS
# This is the exact ID of the sheet we created earlier
sheet_id = "1qsiJdIRSBiZJxLpZ_ymYE0mZeKGDnLsKC2cYCnZXLNc"
csv_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"

@st.cache_data # This tells Streamlit not to re-download the data on every click
def load_data():
    return pd.read_csv(csv_url)

try:
    df = load_data()
    st.success("Successfully connected to Google Sheets!")
except Exception as e:
    st.error("Could not read the Google Sheet. Make sure 'Anyone with the link' can view it.")
    st.stop()

# 2. PREPARE THE DATA & TRAIN THE AI
# Clean the price column by removing the '$' symbol and converting to a number
df['Price'] = df['Price'].astype(str).str.replace('$', '', regex=False).astype(float)

# Convert text to numbers for the math model
df['Is_Weekend'] = df['Is_Weekend'].astype(int)
df['Weather_Score'] = df['Weather'].map({"Sunny": 1, "Cloudy": 0, "Raining": -1})

# Define Inputs (X) and Target (y)
X = df[['Price', 'Is_Weekend', 'Weather_Score']]
y = df['Units_Sold']

# Train the model
model = LinearRegression()
model.fit(X, y)

# 3. BUILD THE INTERACTIVE DASHBOARD
st.write("### Simulate Tomorrow's Conditions")

# Create interactive sliders for the user to play with
col1, col2, col3 = st.columns(3)
with col1:
    sim_price = st.slider("Set Tomorrow's Price ($)", min_value=10.0, max_value=20.0, value=15.0, step=0.5)
with col2:
    sim_weather = st.selectbox("Weather Forecast", ["Sunny", "Cloudy", "Raining"])
with col3:
    sim_weekend = st.radio("Is it a Weekend?", ["No", "Yes"])

# Translate user inputs into numbers for the AI
weather_val = 1 if sim_weather == "Sunny" else (0 if sim_weather == "Cloudy" else -1)
weekend_val = 1 if sim_weekend == "Yes" else 0

# 4. GENERATE THE LIVE PREDICTION
prediction = model.predict([[sim_price, weekend_val, weather_val]])
predicted_units = int(prediction[0])

# Display the result
st.metric(label="Predicted Units Sold Tomorrow", value=predicted_units, delta="AI Forecast")

# Show the raw data table for transparency
st.write("### Raw Data from Google Sheets")
st.dataframe(df.head(10))