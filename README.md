# Loan Approval Model - Deployment Package

## Files Created

### Already Generated (in C:/Users/ritik/Desktop/)
- `loan_data.pkl` - Data in pandas pickle format
- `loan_data_raw.pkl` - Data in raw pickle format

### For Full Model Deployment

Copy these files to share with others:

**Python Scripts:**
- `run_in_notebook.py` - Run this in Jupyter to create model .pkl files
- `inference.py` - Easy prediction script (run after .pkl files are created)
- `requirements.txt` - Required packages

## How to Use

### Step 1: Generate Model Files
Open `run_in_notebook.py` in Jupyter Notebook and run all cells.
This will create these files:
- `model.pkl` - Trained XGBoost model
- `scaler.pkl` - StandardScaler
- `ohe_encoder.pkl` - OneHotEncoder
- `label_encoder.pkl` - LabelEncoder
- `numerical_imputer.pkl` - Imputer for numeric columns
- `categorical_imputer.pkl` - Imputer for categorical columns
- `feature_names.pkl` - Feature column names
- `column_info.pkl` - Column configuration

### Step 2: Share with Others
Share the entire `deployment_package` folder.
Others need:
- All .pkl files
- `inference.py` or `predict.py`
- `requirements.txt` installed (`pip install -r requirements.txt`)

### Step 3: Make Predictions
```python
from inference import predict

sample = {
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

result = predict(sample)
print(result)
```

## Quick Test
```python
import pandas as pd

# Load the data pickle
df = pd.read_pickle("loan_data.pkl")
print(df.head())
```

