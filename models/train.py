import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder

def train():
    # Load cleaned data
    df = pd.read_csv("data/cleaned_diabetes.csv")
    
    # Encode target
    le = LabelEncoder()
    df['EncodedType'] = le.fit_transform(df['DiabetesType'])
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"Target mapping: {mapping}")
    
    # Save the label encoder
    joblib.dump(le, "models/label_encoder.joblib")
    
    X = df.drop(['Outcome', 'DiabetesType', 'EncodedType'], axis=1)
    y = df['EncodedType']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Handle imbalance with SMOTE
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }
    
    best_model = None
    best_f1 = 0
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test)
        
        # Metrics (using weighted average for multiclass)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # ROC-AUC (requires probability)
        y_proba = model.predict_proba(X_test)
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
        
        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "ROC-AUC": auc
        }
        
        print(f"{name} Results:")
        print(f"Accuracy: {acc:.4f}, F1-Score: {f1:.4f}, ROC-AUC: {auc:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name
            
    print(f"\nBest Model: {best_name} with F1-Score: {best_f1:.4f}")
    
    # Save best model
    joblib.dump(best_model, "models/diabetes_model.joblib")
    print(f"Model saved to models/diabetes_model.joblib")
    
    # Save report
    with open("models/evaluation_report.txt", "w") as f:
        f.write("Diabetes Type Identifier - Model Evaluation Report\n")
        f.write("="*50 + "\n\n")
        for name, metrics in results.items():
            f.write(f"Model: {name}\n")
            for m_name, m_val in metrics.items():
                f.write(f"  {m_name}: {m_val:.4f}\n")
            f.write("\n")
        f.write(f"BEST MODEL: {best_name}\n")

if __name__ == "__main__":
    train()
