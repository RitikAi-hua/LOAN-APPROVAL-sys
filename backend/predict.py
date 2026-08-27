# """
# Loan Approval Model - Inference Script
# Use this to make predictions with the saved model.
# Run this AFTER running run_in_notebook.py to create the .pkl files.
# """

# import pickle
# import pandas as pd
# import numpy as np

# # Load all components
# def load_model_components():
#     """Load all saved model components"""
#     output_dir = "C:/Users/ritik/Desktop/deployment_package"
    
#     with open(f"{output_dir}/model.pkl", "rb") as f:
#         model = pickle.load(f)
    
#     with open(f"{output_dir}/scaler.pkl", "rb") as f:
#         scaler = pickle.load(f)
    
#     with open(f"{output_dir}/ohe_encoder.pkl", "rb") as f:
#         ohe = pickle.load(f)
    
#     with open(f"{output_dir}/label_encoder.pkl", "rb") as f:
#         le = pickle.load(f)
    
#     with open(f"{output_dir}/numerical_imputer.pkl", "rb") as f:
#         nums_imp = pickle.load(f)
    
#     with open(f"{output_dir}/categorical_imputer.pkl", "rb") as f:
#         cat_imp = pickle.load(f)
    
#     with open(f"{output_dir}/feature_names.pkl", "rb") as f:
#         feature_names = pickle.load(f)
    
#     with open(f"{output_dir}/column_info.pkl", "rb") as f:
#         column_info = pickle.load(f)
    
#     return model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info

# def predict_loan_approval(input_data):
#     """
#     Predict loan approval for a single application.
    
#     Args:
#         input_data: dict with keys like 'Age', 'Income', 'Credit_Score', etc.
    
#     Returns:
#         prediction: 0 (Rejected) or 1 (Approved)
#         probability: probability of approval
#     """
#     # Load components
#     model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info = load_model_components()
    
#     # Convert input to DataFrame
#     df = pd.DataFrame([input_data])
    
#     # Apply imputers
#     df[column_info["numerical_cols"]] = nums_imp.transform(df[column_info["numerical_cols"]])
#     df[column_info["categorical_cols"]] = cat_imp.transform(df[column_info["categorical_cols"]])
    
#     # Feature engineering
#     df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
#     df["Credit_Score_sq"] = df["Credit_Score"] ** 2
    
#     # Label encode Education_Level
#     df["Education_Level"] = le.transform(df["Education_Level"])
    
#     # One-hot encode nominal columns
#     encoded = ohe.transform(df[column_info["nom_cols"]])
#     encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(column_info["nom_cols"]), index=df.index)
    
#     # Combine features
#     df = df.drop(columns=column_info["nom_cols"])
#     df_processed = pd.concat([df, encoded_df], axis=1)
    
#     # Ensure correct column order
#     for col in feature_names:
#         if col not in df_processed.columns:
#             df_processed[col] = 0
#     df_processed = df_processed[feature_names]
    
#     # Scale features
#     X = scaler.transform(df_processed)
    
#     # Predict
#     prediction = model.predict(X)[0]
#     probability = model.predict_proba(X)[0]
    
#     return prediction, probability

# # Example usage
# if __name__ == "__main__":
#     # Example input data
#     sample_input = {
#         "Applicant_Income": 50000,
#         "Coapplicant_Income": 20000,
#         "Employment_Status": "Self_Employed",
#         "Age": 35,
#         "Marital_Status": "Married",
#         "Dependents": 2,
#         "Credit_Score": 700,
#         "Existing_Loans": 1,
#         "DTI_Ratio": 0.3,
#         "Savings": 50000,
#         "Collateral_Value": 100000,
#         "Loan_Amount": 200000,
#         "Loan_Term": 36,
#         "Loan_Purpose": "Home",
#         "Property_Area": "Urban",
#         "Education_Level": "Graduate",
#         "Gender": "Male",
#         "Employer_Category": "Business"
#     }
    
#     try:
#         pred, prob = predict_loan_approval(sample_input)
#         print(f"\nPrediction: {'Approved' if pred == 1 else 'Rejected'}")
#         print(f"Probability: {prob[1]:.2%} (Approval), {prob[0]:.2%} (Rejection)")
#     except Exception as e:
#         print(f"Error: {e}")
#         print("\nMake sure to run run_in_notebook.py first to create the .pkl files!")

#2nd file
"""
Loan Approval Model - Inference Script
Use this to make predictions with the saved model.
Run this AFTER running run_in_notebook.py to create the .pkl files.
"""

import os
import pickle

import numpy as np
import pandas as pd

# Use a path relative to this file instead of a hardcoded Windows path.
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model_components():
    """Load all saved model components"""

    def _load(filename):
        path = os.path.join(OUTPUT_DIR, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing '{filename}'. Run run_in_notebook.py first to create the .pkl files."
            )
        with open(path, "rb") as f:
            return pickle.load(f)

    model = _load("model.pkl")
    scaler = _load("scaler.pkl")
    ohe = _load("ohe_encoder.pkl")
    # FIX: run_in_notebook.py saves "education_encoder.pkl" and
    # "loan_encoder.pkl" separately — there is no "label_encoder.pkl".
    le = _load("education_encoder.pkl")
    nums_imp = _load("numerical_imputer.pkl")
    cat_imp = _load("categorical_imputer.pkl")
    feature_names = _load("feature_names.pkl")
    column_info = _load("column_info.pkl")

    return model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info


def predict_loan_approval(input_data):
    """
    Predict loan approval for a single application.

    Args:
        input_data: dict with keys like 'Age', 'Credit_Score', etc.

    Returns:
        prediction: 0 (Rejected) or 1 (Approved)
        probability: array [prob_rejected, prob_approved]
    """
    model, scaler, ohe, le, nums_imp, cat_imp, feature_names, column_info = load_model_components()

    df = pd.DataFrame([input_data])

    # Apply imputers
    df[column_info["numerical_cols"]] = nums_imp.transform(df[column_info["numerical_cols"]])
    df[column_info["categorical_cols"]] = cat_imp.transform(df[column_info["categorical_cols"]])

    # Feature engineering
    df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
    df["Credit_Score_sq"] = df["Credit_Score"] ** 2

    # Label encode Education_Level
    df["Education_Level"] = le.transform(df["Education_Level"])

    # One-hot encode nominal columns
    encoded = ohe.transform(df[column_info["nom_cols"]])
    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(column_info["nom_cols"]),
        index=df.index
    )

    # Combine features
    df = df.drop(columns=column_info["nom_cols"])
    df_processed = pd.concat([df, encoded_df], axis=1)

    # Ensure correct column order
    for col in feature_names:
        if col not in df_processed.columns:
            df_processed[col] = 0
    df_processed = df_processed[feature_names]

    # Scale features
    X = scaler.transform(df_processed)

    # Predict
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0]

    return prediction, probability


# Example usage
if __name__ == "__main__":
    sample_input = {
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

    try:
        pred, prob = predict_loan_approval(sample_input)
        print(f"\nPrediction: {'Approved' if pred == 1 else 'Rejected'}")
        print(f"Probability: {prob[1]:.2%} (Approval), {prob[0]:.2%} (Rejection)")
    except Exception as e:
        print(f"Error: {e}")