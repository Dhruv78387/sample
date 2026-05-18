from sklearn.linear_model import LinearRegression
import numpy as np
import streamlit as st

x = np.array([1, 2, 3, 4]).reshape(-1, 1)
y = np.array([40, 50, 60, 70])

model = LinearRegression()
model.fit(x, y)

st.title("Study Hours - Marks Predictor")
st.write("Enter your study hours to predict your marks")

hours = st.number_input("Study Hours", min_value=0, max_value=24, value=1, step=1)

if st.button("Predict Marks"):
    prediction = model.predict([[hours]])
    st.success(f"Predicted Marks: {prediction[0]:.2f}")