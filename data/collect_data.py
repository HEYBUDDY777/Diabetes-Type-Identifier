import pandas as pd
import os
import requests

def download_dataset():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", 
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
    ]
    
    print(f"Downloading dataset from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        # Save raw data
        raw_path = os.path.join("data", "raw_diabetes.csv")
        with open(raw_path, "wb") as f:
            f.write(response.content)
            
        # Load and add headers
        df = pd.read_csv(raw_path, names=columns)
        
        # Define multiclass logic
        # 0: No Diabetes
        # 1: Type 1
        # 2: Type 2
        # 3: Gestational
        
        def assign_type(row):
            if row['Outcome'] == 0:
                return "No Diabetes"
            else:
                # Basic heuristic for demonstration/academic purposes
                if row['Pregnancies'] > 0 and row['Age'] < 40 and row['BMI'] > 20:
                    return "Gestational Diabetes"
                elif row['BMI'] < 27 and row['Age'] < 30:
                    return "Type 1 Diabetes"
                else:
                    return "Type 2 Diabetes"

        print("Applying multiclass labeling heuristics...")
        df['DiabetesType'] = df.apply(assign_type, axis=1)
        
        processed_path = os.path.join("data", "diabetes_multiclass.csv")
        df.to_csv(processed_path, index=False)
        print(f"Dataset saved to {processed_path}")
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    download_dataset()
