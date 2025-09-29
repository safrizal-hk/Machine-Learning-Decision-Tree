import streamlit as st
import pandas as pd
import numpy as np
import joblib

try:
    model = joblib.load('decision_tree_model.joblib')
except FileNotFoundError:
    st.error("Model file not found. Please run the `analysis.py` script first to train and save the model.")
    st.stop()

st.set_page_config(page_title="Patient Diagnosis Predictor", layout="wide")

# UI Title
st.title('🩺 Klasifikasi / Prediksi Input Pasien')
st.write("Aplikasi ini memprediksi status pasien (Positif/Negatif) menggunakan model Decision Tree.")

# Sidebar for user inputs
st.sidebar.header('Input Data Pasien')

def user_input_features():
    """
    Creates sidebar inputs and returns a DataFrame.
    """
    age = st.sidebar.number_input("Umur Pasien", min_value=1, max_value=100, value=30) 
    
    gender = st.sidebar.selectbox("Jenis Kelamin Pasien", ('Laki-Laki', 'Perempuan'))
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("Isi **'Yes'** jika mengalami, **'No'** jika tidak.")
    
    c_symptom = st.sidebar.radio("Apakah pasien mengalami C?", ('Yes', 'No'), key='c') 

    d_symptom = st.sidebar.radio("Apakah pasien mengalami D?", ('Yes', 'No'), key='d')
    e_symptom = st.sidebar.radio("Apakah pasien mengalami E?", ('Yes', 'No'), key='e')
    f_symptom = st.sidebar.radio("Apakah pasien mengalami F?", ('Yes', 'No'), key='f')
    g_symptom = st.sidebar.radio("Apakah pasien mengalami G?", ('Yes', 'No'), key='g')
    h_symptom = st.sidebar.radio("Apakah pasien mengalami H?", ('Yes', 'No'), key='h')
    i_symptom = st.sidebar.radio("Apakah pasien mengalami I?", ('Yes', 'No'), key='i')
    j_symptom = st.sidebar.radio("Apakah pasien mengalami J?", ('Yes', 'No'), key='j')
    k_symptom = st.sidebar.radio("Apakah pasien mengalami K?", ('Yes', 'No'), key='k')
    l_symptom = st.sidebar.radio("Apakah pasien mengalami L?", ('Yes', 'No'), key='l')
    m_symptom = st.sidebar.radio("Apakah pasien mengalami M?", ('Yes', 'No'), key='m')

    # --- Pre-processing logic from the PDF ---
    if age < 21: A_k = 1
    elif 21 <= age < 31: A_k = 2
    elif 31 <= age < 41: A_k = 3
    elif 41 <= age < 51: A_k = 4
    else: A_k = 5
        
    # NOTE: The PDF's code `if B=='P': B_k=1` implies Perempuan=1, Laki-Laki=0.
    B_k = 1 if gender == 'Perempuan' else 0

    # Symptom encoding
    symptom_map = {'Yes': 1, 'No': 0}
    C = symptom_map[c_symptom]
    D = symptom_map[d_symptom]
    E = symptom_map[e_symptom]
    F = symptom_map[f_symptom]
    G = symptom_map[g_symptom]
    H = symptom_map[h_symptom]
    I = symptom_map[i_symptom]
    J = symptom_map[j_symptom]
    K = symptom_map[k_symptom]
    L = symptom_map[l_symptom]
    M = symptom_map[m_symptom]

    # Create the final feature list for prediction
    processed_features = [A_k, B_k, C, D, E, F, G, H, I, J, K, L, M]
    
    return processed_features

# Get user input
input_features = user_input_features()

# Display the processed input
st.subheader('Input yang Telah Diproses:')
st.write(f"Berikut adalah data yang akan digunakan untuk prediksi: **{input_features}**")
st.write(f"(Kode Umur: **{input_features[0]}**)")

# Prediction button
if st.button('🚀 Lakukan Prediksi', help="Klik untuk melihat hasil prediksi"):
    # Convert to numpy array for the model
    prediction_data = np.array(input_features).reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(prediction_data)
    prediction_proba = model.predict_proba(prediction_data)
    
    st.subheader('Hasil Prediksi:')
    
    if prediction[0] == 1:
        st.success(f"**Pasien Positive**", icon="✅")
    else:
        st.error(f"**Pasien Negative**", icon="❌")
    
    st.write("Probabilitas Hasil:")
    st.info(f"Probabilitas Negatif: **{prediction_proba[0][0]*100:.2f}%**")
    st.info(f"Probabilitas Positif: **{prediction_proba[0][1]*100:.2f}%**")