import streamlit as st
import pandas as pd
import pickle

# Load model
# Ensure 'model.pkl' is available in your Colab environment
try:
    model, le = pickle.load(open("model.pkl", "rb"))
except FileNotFoundError:
    st.error("Error: model.pkl not found. Please upload it to your Colab environment.")
    st.stop() # Stop the Streamlit app if model isn't found

st.title("Dry Bean Classification App")

st.write("Enter feature values:")

feature_names = ['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 
                 'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter', 
                 'Extent', 'Solidity', 'roundness', 'Compactness', 'ShapeFactor1', 
                 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4']

inputs = []
for col in feature_names:
    val = st.number_input(col)
    inputs.append(val)

if st.button("Predict"):
    data = pd.DataFrame([inputs], columns=feature_names)
    pred = model.predict(data)
    result = le.inverse_transform(pred)
    st.success(f"Predicted Class: {result[0]}")
