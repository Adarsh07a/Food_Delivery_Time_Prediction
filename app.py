import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

st.title("🚚 Food Delivery Time Prediction App")

st.write("Predict food delivery time using Machine Learning (Linear Regression)")

# Load dataset
df = pd.read_csv("Food_Delivery_Times.csv")


df.fillna(df.mean(numeric_only=True), inplace=True)
for col in df.select_dtypes(include='object'):
    df[col].fillna(df[col].mode()[0], inplace=True)

# Show dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Show dataset shape
st.write("Dataset Shape:", df.shape)

# Encoding categorical features
le_weather = LabelEncoder()
le_traffic = LabelEncoder()
le_time = LabelEncoder()
le_vehicle = LabelEncoder()

df["Weather"] = le_weather.fit_transform(df["Weather"])
df["Traffic_Level"] = le_traffic.fit_transform(df["Traffic_Level"])
df["Time_of_Day"] = le_time.fit_transform(df["Time_of_Day"])
df["Vehicle_Type"] = le_vehicle.fit_transform(df["Vehicle_Type"])

# Features and target
X = df.drop(["Delivery_Time_min","Order_ID"], axis=1)
y = df["Delivery_Time_min"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train,y_train)

# Model performance
y_pred = model.predict(X_test)
score = r2_score(y_test,y_pred)

st.subheader("📊 Model Performance")
st.write("R² Score:", round(score,3))

# Visualization
st.subheader("📈 Distance vs Delivery Time")

fig, ax = plt.subplots()
ax.scatter(df["Distance_km"], df["Delivery_Time_min"])
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Delivery Time (minutes)")
st.pyplot(fig)

# Prediction section
st.subheader("🚚 Predict Delivery Time")

distance = st.number_input("Distance (km)",0.0,50.0)
prep_time = st.number_input("Preparation Time (minutes)",0,60)
experience = st.number_input("Courier Experience (years)",0,15)

weather = st.selectbox("Weather", le_weather.classes_)
traffic = st.selectbox("Traffic Level", le_traffic.classes_)
time_day = st.selectbox("Time of Day", le_time.classes_)
vehicle = st.selectbox("Vehicle Type", le_vehicle.classes_)

# Encode inputs
weather = le_weather.transform([weather])[0]
traffic = le_traffic.transform([traffic])[0]
time_day = le_time.transform([time_day])[0]
vehicle = le_vehicle.transform([vehicle])[0]

if st.button("Predict Delivery Time"):

    input_data = [[distance, weather, traffic, time_day, vehicle, prep_time, experience]]

    prediction = model.predict(input_data)

    st.success(f"Estimated Delivery Time: {round(prediction[0],2)} minutes")