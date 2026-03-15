# Diabetes Type Identifier 🩺

A production-ready AI/ML system to classify patients into four categories: **Type 1, Type 2, Gestational, or No Diabetes**.

## Project Highlights
- **End-to-End Pipeline:** Data collection → Preprocessing → Model Training → API → Frontend.
- **Advanced ML:** Handles multiclass classification and imbalanced data using **SMOTE**.
- **Production Stacks:** FastAPI for backend, Streamlit for frontend, and Docker for deployment.
- **Medical Metrics:** Evaluated using Weighted Precision, Recall, F1-Score, and ROC-AUC.

## Project Structure
```text
├── data/               # Raw and processed datasets
├── preprocessing/      # Data cleaning and scaling scripts
├── models/             # ML training logic and saved artifacts (.joblib)
├── api/                # FastAPI source code
├── frontend/           # Streamlit application
├── deployment/         # Docker configuration
├── plots/              # EDA visualization results
└── requirements.txt    # Project dependencies
```

## Setup Instructions

### 1. Manual Setup
1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Collect and Preprocess Data:**
   ```bash
   python data/collect_data.py
   python preprocessing/clean_data.py
   ```
3. **Train Models:**
   ```bash
   python models/train.py
   ```
4. **Run API:**
   ```bash
   python api/main.py
   ```
5. **Run Frontend:**
   ```bash
   streamlit run frontend/app.py
   ```

### 2. Docker Setup
Build and run the API container:
```bash
docker build -t diabetes-api -f deployment/Dockerfile .
docker run -p 8000:8000 diabetes-api
```

## Deployment Guide

### Render / Railway
1. Push this repository to GitHub.
2. Connect the repository to **Render** or **Railway**.
3. Set the build command to `pip install -r requirements.txt`.
4. Set the start command to `uvicorn api.main:app --host 0.0.0.0 --port $PORT`.

### Hugging Face Spaces
1. Create a new "Streamlit" Space.
2. Upload the files or push via Git.
3. Hugging Face will automatically install `requirements.txt` and run the app.

## Model Evaluation
The system evaluates three models (Logistic Regression, Random Forest, Decision Tree). The best model is automatically selected based on the weighted F1-Score to ensure safety in medical classification. Detailed reports are saved in `models/evaluation_report.txt`.

## License
This project is designed for academic and demonstration purposes.

backend(terminal 1)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

frontend(terminal 2)
streamlit run frontend/app.py
