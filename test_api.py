"""Test script for Loan Approval API"""

import requests
import json

# Test data
sample_application = {
    "Applicant_Income": 50000,
    "Coapplicant_Income": 20000,
    "Employment_Status": "Self_Employed",
    "Age": 35,
    "Marital_Status": "Married",
    "Dependents": 2,
    "Credit_Score": 700,
    "Existing_Loans": 1,
    "DTI_Ratio": 0.3,
    "Savings": 50000,
    "Collateral_Value": 100000,
    "Loan_Amount": 200000,
    "Loan_Term": 36,
    "Loan_Purpose": "Home",
    "Property_Area": "Urban",
    "Education_Level": "Graduate",
    "Gender": "Male",
    "Employer_Category": "Business"
}

# Test health endpoint
try:
    response = requests.get("http://localhost:8000/health")
    print(f"Health Check: {response.status_code} - {response.json()}")
except Exception as e:
    print(f"Health check failed: {e}")

# Test prediction endpoint
try:
    response = requests.post("http://localhost:8000/predict", json=sample_application)
    print(f"\nPrediction: {response.status_code}")
    print(f"Result: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"Prediction failed: {e}")

