
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Neuro-Vision Tumor Tracker",
    page_icon="🧠",
    layout="wide"
)

# Custom design
st.markdown("""
<style>
.stApp {
    background-color: #0e1726;
    color: white;
}

.main-header {
    background-color: #172c48;
    padding: 35px;
    text-align: center;
    border-radius: 10px;
    margin-bottom: 30px;
}

.main-header h1 {
    color: #35c9df;
    font-size: 38px;
}

.main-header p {
    color: white;
    font-size: 18px;
}

.section-card {
    background-color: #1d3048;
    padding: 30px;
    border-radius: 15px;
    margin: 25px 0;
    text-align: center;
}

.result-card {
    background-color: #1d3048;
    padding: 25px;
    border-radius: 12px;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🧠 Neuro-Vision Tumor Tracker</h1>
    <p>AI-powered Brain MRI Classification Research Prototype</p>
</div>
""", unsafe_allow_html=True)

# Load CNN model
MODEL_PATH = os.path.join(
    "model", "brain_tumor_model.keras"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# MRI Upload section
st.markdown("""
<div class="section-card">
    <h2>Upload Brain MRI</h2>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

CLASSES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Brain MRI", width=300)

    if st.button("Analyze MRI", type="primary"):

        with st.spinner("Analyzing MRI image..."):

            model = load_model()

            resized = image.resize((224, 224))
            image_array = np.array(resized)
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(
                image_array, verbose=0
            )[0]

            index = int(np.argmax(predictions))
            confidence = float(predictions[index]) * 100

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.subheader("MRI Analysis Result")
        st.success(f"Prediction: {CLASSES[index]}")
        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.markdown('</div>', unsafe_allow_html=True)

        st.warning(
            "Research prototype only. This result is not a medical diagnosis."
        )

# Doctor Directory
st.markdown("---")
st.markdown("""
<div class="section-card">
    <h2>👨‍⚕️ Doctor Directory - Demo Data</h2>
    <p>Fictional demonstration entries only, not real medical contacts.</p>
</div>
""", unsafe_allow_html=True)

doctor_path = os.path.join("dataset", "doctors.csv")

if os.path.exists(doctor_path):

    doctors = pd.read_csv(doctor_path)

    for _, doctor in doctors.iterrows():
        st.markdown(
            f"<div style='text-align:center; padding:10px;'>"
            f"<b>{doctor['Name']}</b> - {doctor['Specialization']}"
            f"</div>",
            unsafe_allow_html=True
        )

else:
    st.error("Doctor directory file not found.")

# Medical Guidance
st.markdown("""
<div class="section-card">
    <h2>Medical Guidance</h2>
    <p>
    This is an educational research prototype, not a medical diagnosis.
    Please consult a qualified medical professional for medical advice.
    </p>
</div>
""", unsafe_allow_html=True)
