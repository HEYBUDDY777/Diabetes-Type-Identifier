import streamlit as st
import requests
import json

st.set_page_config(
    page_title="Diabetes Type Identifier",
    page_icon="🩺",
    layout="wide"
)

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🩺 Diabetes Type Identifier")
st.markdown("### Production-Ready AI Diagnostic Assistant")
st.write("Input patient clinical metrics below to predict the type of diabetes.")

# Input Form
with st.sidebar:
    st.header("Patient Metrics")
    pregnancies = st.slider("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose Level (mg/dL)", 0, 300, 120)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", 0, 200, 70)
    skin_thickness = st.number_input("Skin Thickness (mm)", 0, 100, 20)
    insulin = st.number_input("Insulin Level (mu U/ml)", 0, 900, 80)
    bmi = st.number_input("BMI (Body Mass Index)", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age (Years)", 0, 120, 30)

if st.button("Identify Diabetes Type"):
    # Prepare payload
    payload = {
        "pregnancies": float(pregnancies),
        "glucose": float(glucose),
        "blood_pressure": float(blood_pressure),
        "skin_thickness": float(skin_thickness),
        "insulin": float(insulin),
        "bmi": float(bmi),
        "dpf": float(dpf),
        "age": float(age)
    }
    
    try:
        # Call API
        response = requests.post("http://localhost:8000/predict", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            prediction = result['prediction']
            confidences = result['confidence_scores']
            
            # Display Result
            st.success(f"### Prediction: {prediction}")
            
            # Use columns for detailed confidence
            cols = st.columns(len(confidences))
            for i, (label, score) in enumerate(confidences.items()):
                with cols[i]:
                    st.metric(label, f"{score*100:.1f}%")
            
            # Interpretation based on type
            st.info("#### Medical Context")
            if prediction == "Type 1 Diabetes":
                st.write("**Type 1:** Often diagnosed in children and young adults. The body does not produce insulin.")
            elif prediction == "Type 2 Diabetes":
                st.write("**Type 2:** The most common form. The body does not use insulin properly.")
            elif prediction == "Gestational Diabetes":
                st.write("**Gestational:** Occurs during pregnancy in women who didn't have diabetes before pregnancy.")
            else:
                st.write("**No Diabetes:** Patient metrics are within normal ranges for diabetes indicators.")
                
        else:
            st.error(f"Error from API: {response.text}")
            
    except Exception as e:
        st.error(f"Could not connect to API: {e}. Please ensure the backend is running on port 8000.")

# Footer
st.markdown("---")
st.markdown("*Note: This is an AI-powered educational tool. For clinical diagnosis, please consult a healthcare professional.*")
