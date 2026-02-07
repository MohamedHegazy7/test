import streamlit as st
import pandas as pd
from ydata_profiling import ProfileReport   
st.title("Data Exploration")
df=pd.read_csv("car_insurance_claim.csv")
profile_report = ProfileReport(df)
