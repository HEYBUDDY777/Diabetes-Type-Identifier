import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import joblib

def preprocess():
    # Load dataset
    df = pd.read_csv("data/diabetes_multiclass.csv")
    
    print("Initial Data Summary:")
    print(df.describe())
    
    # Handle missing values (0s in these columns are actually NaNs)
    cols_with_zeros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in cols_with_zeros:
        df[col] = df[col].replace(0, np.nan)
        
    # Fill missing values with median
    df[cols_with_zeros] = df[cols_with_zeros].fillna(df[cols_with_zeros].median())
    
    # Feature scaling (excluding Outcome and DiabetesType)
    features = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", 
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
    ]
    
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[features] = scaler.fit_transform(df[features])
    
    # Save the scaler for future use in API
    if not os.path.exists("models"):
        os.makedirs("models")
    joblib.dump(scaler, "models/scaler.joblib")
    
    # EDA: Visualizations
    if not os.path.exists("plots"):
        os.makedirs("plots")
        
    # 1. Target Distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(x='DiabetesType', data=df, palette='viridis')
    plt.title('Distribution of Diabetes Types')
    plt.savefig('plots/target_distribution.png')
    plt.close()
    
    # 2. Correlation Matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(df[features + ['Outcome']].corr(), annot=True, cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    plt.savefig('plots/correlation_matrix.png')
    plt.close()
    
    # 3. Glucose vs BMI by Type
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Glucose', y='BMI', hue='DiabetesType', data=df, palette='magma')
    plt.title('Glucose vs BMI grouped by Diabetes Type')
    plt.savefig('plots/glucose_vs_bmi.png')
    plt.close()
    
    # Save cleaned data
    df_scaled.to_csv("data/cleaned_diabetes.csv", index=False)
    print("Preprocessing complete. Scaler and plots saved.")

if __name__ == "__main__":
    preprocess()
