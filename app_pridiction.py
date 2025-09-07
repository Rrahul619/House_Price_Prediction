import streamlit as st
import pickle
import json
import numpy as np

# Load artifacts
def load_saved_artifacts():
    global __data_columns
    global __locations
    global __model

    with open("./artifacts/columns.json", "r") as f:
        __data_columns = json.load(f)['data_columns']
        __locations = __data_columns[3:]  # First 3 columns are sqft, bath, bhk

    with open("./artifacts/banglore_home_prices_model.pickle", "rb") as f:
        __model = pickle.load(f)

# Fetch location names
def get_location_names():
    return __locations

# Get estimated price
def get_estimated_price(location, sqft, bhk, bath):
    try:
        loc_index = __data_columns.index(location.lower())
    except:
        loc_index = -1

    x = np.zeros(len(__data_columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1

    return round(__model.predict([x])[0], 2)

# Streamlit App Code
load_saved_artifacts()

st.title("Analysis of House Price Prediction using Decision Tree, Random Forest & KNN")

# Input fields
sqft = st.text_input("Enter Area (Square Feet)", value="1000")
bath = st.selectbox("Select Number of Bathrooms", options=list(range(1, 7)), index=1)
bhk = st.selectbox("Select Number of BHK", options=list(range(1, 7)), index=1)
location = st.selectbox("Select Location", options=get_location_names())

# Estimate price
if st.button("Estimate Price"):
    try:
        sqft = float(sqft)
        estimated_price = get_estimated_price(location, sqft, bhk, bath)
        st.success(f"Estimated Price: ₹{estimated_price} Lakh")
    except ValueError:
        st.error("Please enter a valid numeric value for Area (Square Feet).")
