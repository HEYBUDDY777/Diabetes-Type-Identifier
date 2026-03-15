from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import os

app = FastAPI(title="Diabetes Type Identifier API")

# Load artifacts
try:
    model = joblib.load("models/diabetes_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    label_encoder = joblib.load("models/label_encoder.joblib")
except Exception as e:
    print(f"Error loading model artifacts: {e}")

class PatientData(BaseModel):
    pregnancies: float
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    dpf: float  # Diabetes Pedigree Function
    age: float

@app.get("/")
def home():
    return {"message": "Diabetes Type Identifier API is running"}

@app.post("/predict")
def predict(data: PatientData):
    try:
        # Convert input to array
        input_data = np.array([[
            data.pregnancies, data.glucose, data.blood_pressure, 
            data.skin_thickness, data.insulin, data.bmi, 
            data.dpf, data.age
        ]])
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Predict
        prediction_encoded = model.predict(input_scaled)
        prediction_label = label_encoder.inverse_transform(prediction_encoded)[0]
        
        # Probabilities
        probabilities = model.predict_proba(input_scaled)[0]
        probs_dict = {label_encoder.classes_[i]: float(probabilities[i]) for i in range(len(probabilities))}
        
        return {
            "prediction": prediction_label,
            "confidence_scores": probs_dict
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
