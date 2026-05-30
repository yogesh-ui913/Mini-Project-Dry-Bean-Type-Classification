import streamlit as st
import pandas as pd
import pickle

# Load model
# Ensure model.pkl is in the same directory or provide the full path
model, le = pickle.load(open("model.pkl", "rb"))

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
