# """
# Loan Approval Prediction API
# FastAPI application for predicting loan approval.
# """

# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel, Field
# import pickle
# import pandas as pd
# from fastapi.middleware.cors import CORSMiddleware
# # ================ CONFIGURATION ================
# app = FastAPI(
#     title="Loan Approval Prediction API",
#     description="API for predicting loan approval based on applicant details",
#     version="1.0.0"
# )
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],      # For development
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# MODEL_DIR = "C:/Users/ritik/Desktop/deployment_package/backend"
# # ================ MODEL CLASSES ================
# class LoanApplication(BaseModel):
#     Applicant_Income: float = Field(..., description="Applicant's monthly income")
#     Coapplicant_Income: float = Field(..., description="Co-applicant's monthly income")
#     Employment_Status: str = Field(..., description="Employment status (Self_Employed, Salaried, etc.)")
#     Age: int = Field(..., description="Applicant's age in years")
#     Marital_Status: str = Field(..., description="Marital status (Married, Single, etc.)")
#     Dependents: int = Field(..., description="Number of dependents")
#     Credit_Score: float = Field(..., description="Credit score")
#     Existing_Loans: int = Field(..., description="Number of existing loans")
#     DTI_Ratio: float = Field(..., description="Debt-to-income ratio")
#     Savings: float = Field(..., description="Savings amount")
#     Collateral_Value: float = Field(..., description="Value of collateral")
#     Loan_Amount: float = Field(..., description="Requested loan amount")
#     Loan_Term: int = Field(..., description="Loan term in months")
#     Loan_Purpose: str = Field(..., description="Purpose of loan (Home, Business, Education, etc.)")
#     Property_Area: str = Field(..., description="Property area (Urban, Rural, Semiurban)")
#     Education_Level: str = Field(..., description="Education level (Graduate, Not_Graduate)")
#     Gender: str = Field(..., description="Gender (Male, Female)")
#     Employer_Category: str = Field(..., description="Employer category (Private, Government, Business, etc.)")


# class PredictionResponse(BaseModel):
#     prediction: str
#     approved_probability: float
#     rejected_probability: float


# # ================ MODEL LOADING ================
# def load_components():
#     """Load all model components"""
#     with open(f"{MODEL_DIR}/model.pkl", "rb") as f:
#         model = pickle.load(f)
#     with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
#         scaler = pickle.load(f)
#     with open(f"{MODEL_DIR}/ohe_encoder.pkl", "rb") as f:
#         ohe = pickle.load(f)
#     with open(f"{MODEL_DIR}/education_encoder.pkl", "rb") as f:
#         le = pickle.load(f)
#     with open(f"{MODEL_DIR}/numerical_imputer.pkl", "rb") as f:
#         nums_imp = pickle.load(f)
#     with open(f"{MODEL_DIR}/categorical_imputer.pkl", "rb") as f:
#         cat_imp = pickle.load(f)
#     with open(f"{MODEL_DIR}/feature_names.pkl", "rb") as f:
#         feature_names = pickle.load(f)
#     with open(f"{MODEL_DIR}/column_info.pkl", "rb") as f:
#         column_info = pickle.load(f)
    
#     return model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info


# def predict(input_data):
#     """
#     Predict loan approval.
    
#     Args:
#         input_data: dict with feature values
    
#     Returns:
#         dict with 'prediction' and 'probabilities'
#     """
#     model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info = load_components()
    
#     df = pd.DataFrame([input_data])
    
#     # Impute missing values
#     df[column_info["numerical_cols"]] = nums_imp.transform(df[column_info["numerical_cols"]])
#     df[column_info["categorical_cols"]] = cat_imp.transform(df[column_info["categorical_cols"]])
    
#     # Feature engineering
#     df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
#     df["Credit_Score_sq"] = df["Credit_Score"] ** 2
    
#     # Encode
#     df["Education_Level"] = le.transform(df["Education_Level"])
    
#     # One-hot encode
#     encoded = ohe.transform(df[column_info["nom_cols"]])
#     encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(column_info["nom_cols"]), index=df.index)
    
#     # Combine
#     df = df.drop(columns=column_info["nom_cols"])
#     df_processed = pd.concat([df, encoded_df], axis=1)
#     # Remove Loan_Approved if it exists
#     if "Loan_Approved" in df_processed.columns:
#         df_processed = df_processed.drop(columns=["Loan_Approved"])
    
#     # Ensure correct column order
#     for col in feature_names:
#         if col not in df_processed.columns:
#             df_processed[col] = 0
#     df_processed = df_processed[feature_names]
    
#     # Scale
#     X = scaler.transform(df_processed)
    
#     # Predict
#     pred = model.predict(X)[0]
#     prob = model.predict_proba(X)[0]
    
#     return {
#         "prediction": "Approved" if pred == 1 else "Rejected",
#         "approved_probability": round(prob[1] * 100, 2),
#         "rejected_probability": round(prob[0] * 100, 2)
#     }


# # ================ API ENDPOINTS ================
# @app.get("/")
# def root():
#     """API information endpoint"""
#     return {
#         "message": "Loan Approval Prediction API",
#         "version": "1.0.0",
#         "endpoints": {
#             "POST /predict": "Predict loan approval",
#             "GET /health": "Health check endpoint"
#         }
#     }


# @app.get("/health")
# def health_check():
#     """Health check endpoint"""
#     return {"status": "healthy"}


# @app.post("/predict", response_model=PredictionResponse)
# def predict_loan(application: LoanApplication):
#     """
#     Predict loan approval based on applicant details.
    
#     Args:
#         application: LoanApplication object with applicant details
    
#     Returns:
#         PredictionResponse with prediction and probabilities
#     """
#     try:
#         # Convert Pydantic model to dict
#         input_data = application.dict()
        
#         # Get prediction
#         result = predict(input_data)
        
#         return PredictionResponse(
#             prediction=result["prediction"],
#             approved_probability=result["approved_probability"],
#             rejected_probability=result["rejected_probability"]
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# # ================ RUN SERVER ================
# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8080)

#2nd file

"""
Loan Approval Prediction API
FastAPI application for predicting loan approval.
"""

import os
import pickle

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ================ CONFIGURATION ================
app = FastAPI(
    title="Loan Approval Prediction API",
    description="API for predicting loan approval based on applicant details",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # For development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Use a path relative to this file instead of a hardcoded Windows path.
# This makes the app portable across machines / deployment platforms.
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))


# ================ MODEL CLASSES ================
class LoanApplication(BaseModel):
    Applicant_Income: float = Field(..., description="Applicant's monthly income")
    Coapplicant_Income: float = Field(..., description="Co-applicant's monthly income")
    Employment_Status: str = Field(..., description="Employment status (Self_Employed, Salaried, etc.)")
    Age: int = Field(..., description="Applicant's age in years")
    Marital_Status: str = Field(..., description="Marital status (Married, Single, etc.)")
    Dependents: int = Field(..., description="Number of dependents")
    Credit_Score: float = Field(..., description="Credit score")
    Existing_Loans: int = Field(..., description="Number of existing loans")
    DTI_Ratio: float = Field(..., description="Debt-to-income ratio")
    Savings: float = Field(..., description="Savings amount")
    Collateral_Value: float = Field(..., description="Value of collateral")
    Loan_Amount: float = Field(..., description="Requested loan amount")
    Loan_Term: int = Field(..., description="Loan term in months")
    Loan_Purpose: str = Field(..., description="Purpose of loan (Home, Business, Education, etc.)")
    Property_Area: str = Field(..., description="Property area (Urban, Rural, Semiurban)")
    Education_Level: str = Field(..., description="Education level (Graduate, Not_Graduate)")
    Gender: str = Field(..., description="Gender (Male, Female)")
    Employer_Category: str = Field(..., description="Employer category (Private, Government, Business, etc.)")


class PredictionResponse(BaseModel):
    prediction: str
    approved_probability: float
    rejected_probability: float


# ================ MODEL LOADING ================
# Load components once at startup instead of on every request.
# Re-opening 8 pickle files on every /predict call is wasteful and slow.
_components = None


def load_components():
    """Load all model components (cached after first call)."""
    global _components
    if _components is not None:
        return _components

    def _load(filename):
        path = os.path.join(MODEL_DIR, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required model file not found: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)

    model = _load("model.pkl")
    scaler = _load("scaler.pkl")
    ohe = _load("ohe_encoder.pkl")
    le = _load("education_encoder.pkl")
    nums_imp = _load("numerical_imputer.pkl")
    cat_imp = _load("categorical_imputer.pkl")
    feature_names = _load("feature_names.pkl")
    column_info = _load("column_info.pkl")

    _components = (model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info)
    return _components


def predict(input_data):
    """
    Predict loan approval.

    Args:
        input_data: dict with feature values

    Returns:
        dict with 'prediction' and probabilities
    """
    model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info = load_components()

    df = pd.DataFrame([input_data])

    # Impute missing values
    df[column_info["numerical_cols"]] = nums_imp.transform(df[column_info["numerical_cols"]])
    df[column_info["categorical_cols"]] = cat_imp.transform(df[column_info["categorical_cols"]])

    # Feature engineering
    df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
    df["Credit_Score_sq"] = df["Credit_Score"] ** 2

    # Label encode
    df["Education_Level"] = le.transform(df["Education_Level"])

    # One-hot encode
    encoded = ohe.transform(df[column_info["nom_cols"]])
    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(column_info["nom_cols"]),
        index=df.index
    )

    # Combine
    df = df.drop(columns=column_info["nom_cols"])
    df_processed = pd.concat([df, encoded_df], axis=1)

    # Remove target column if present
    if "Loan_Approved" in df_processed.columns:
        df_processed = df_processed.drop(columns=["Loan_Approved"])

    # Ensure correct column order / fill any missing engineered columns
    for col in feature_names:
        if col not in df_processed.columns:
            df_processed[col] = 0
    df_processed = df_processed[feature_names]

    # Scale
    X = scaler.transform(df_processed)

    # Predict
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]

    return {
        "prediction": "Approved" if pred == 1 else "Rejected",
        "approved_probability": round(float(prob[1]) * 100, 2),
        "rejected_probability": round(float(prob[0]) * 100, 2)
    }


# ================ API ENDPOINTS ================
@app.get("/")
def root():
    """API information endpoint"""
    return {
        "message": "Loan Approval Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Predict loan approval",
            "GET /health": "Health check endpoint"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict_loan(application: LoanApplication):
    """
    Predict loan approval based on applicant details.

    Args:
        application: LoanApplication object with applicant details

    Returns:
        PredictionResponse with prediction and probabilities
    """
    try:
        input_data = application.dict()
        result = predict(input_data)

        return PredictionResponse(
            prediction=result["prediction"],
            approved_probability=result["approved_probability"],
            rejected_probability=result["rejected_probability"]
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Model files missing: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ================ RUN SERVER ================
if __name__ == "__main__":
    import uvicorn
    # NOTE: loan_predict.html calls http://127.0.0.1:8080/predict,
    # so the server must run on port 8080 to match. Keep these in sync,
    # or better, make the frontend URL configurable instead of hardcoded.
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)