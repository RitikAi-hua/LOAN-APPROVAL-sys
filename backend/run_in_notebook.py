"""
RUN THIS IN YOUR JUPYTER NOTEBOOK
Loan Approval Model - Complete Deployment Package
This creates all .pkl files needed for deployment.
"""

# import pandas as pd
# import numpy as np
# import pickle
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
# from sklearn.impute import SimpleImputer
# from xgboost import XGBClassifier
# from sklearn.metrics import accuracy_score, precision_score, recall_score

# # Create output directory
# output_dir = "C:/Users/ritik/Desktop/deployment_package"
# os.makedirs(output_dir, exist_ok=True)

# # Load the data
# print("Loading data...")
# df = pd.read_csv("C:/Users/ritik/Downloads/loan_approval_data.csv")
# print(f"Data shape: {df.shape}")

# # ============ DATA PREPROCESSING ============
# print("\nPreprocessing data...")

# # Store original columns for reference
# original_columns = df.columns.tolist()

# # Handle missing values
# numerical_cols = df.select_dtypes(include=["float64"]).columns.tolist()
# categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
# if "Loan_Approved" in categorical_cols:
#     categorical_cols.remove("Loan_Approved")
# # Remove Applicant_ID from processing
# if "Applicant_ID" in numerical_cols:
#     numerical_cols.remove("Applicant_ID")

# nums_imp = SimpleImputer(strategy="mean")
# df[numerical_cols] = nums_imp.fit_transform(df[numerical_cols])

# cat_imp = SimpleImputer(strategy="most_frequent")
# df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])

# # Drop Applicant_ID column
# if "Applicant_ID" in df.columns:
#     df = df.drop(columns=["Applicant_ID"])

# # Feature Engineering
# df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
# df["Credit_Score_sq"] = df["Credit_Score"] ** 2

# # Encode categorical variables
# le = LabelEncoder()
# df["Education_Level"] = le.fit_transform(df["Education_Level"])
# print("Original Loan_Approved values:")
# print(df["Loan_Approved"].value_counts())
# print(df["Loan_Approved"].unique())
# df["Loan_Approved"] = le.fit_transform(df["Loan_Approved"])

# print("Encoded classes:", le.classes_)
# print("Encoded values:", np.unique(df["Loan_Approved"]))
# # OneHotEncoder for nominal columns
# nom_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
# ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
# encoded = ohe.fit_transform(df[nom_cols])
# encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(nom_cols), index=df.index)

# # Combine processed data
# df_processed = pd.concat([df.drop(columns=nom_cols), encoded_df], axis=1)

# # Prepare features and target
# x = df_processed.drop(columns=["Loan_Approved", "DTI_Ratio", "Credit_Score"])
# y = df_processed["Loan_Approved"]

# # Train-test split
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# # Scale features
# scaler = StandardScaler()
# x_train_scaled = scaler.fit_transform(x_train)
# x_test_scaled = scaler.transform(x_test)

# # ============ TRAIN MODEL ============
# print("\nTraining model...")
# scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
# model = XGBClassifier(
#     n_estimators=300,
#     learning_rate=0.05,
#     max_depth=4,
#     scale_pos_weight=scale_pos_weight,
#     random_state=42,
#     eval_metric="logloss"
# )
# model.fit(x_train_scaled, y_train)

# # Evaluate
# y_pred = model.predict(x_test_scaled)
# print(f"\nModel Performance:")
# print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
# print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
# print(f"  Recall:    {recall_score(y_test, y_pred):.4f}")

# # ============ SAVE ALL COMPONENTS ============
# print("\nSaving all deployment components...")

# # 1. Save trained model
# with open(f"{output_dir}/model.pkl", "wb") as f:
#     pickle.dump(model, f)
# print("  ✓ model.pkl")

# # 2. Save scaler
# with open(f"{output_dir}/scaler.pkl", "wb") as f:
#     pickle.dump(scaler, f)
# print("  ✓ scaler.pkl")

# # 3. Save OneHotEncoder
# with open(f"{output_dir}/ohe_encoder.pkl", "wb") as f:
#     pickle.dump(ohe, f)
# print("  ✓ ohe_encoder.pkl")

# # 4. Save LabelEncoder
# with open(f"{output_dir}/label_encoder.pkl", "wb") as f:
#     pickle.dump(le, f)
# print("  ✓ label_encoder.pkl")

# # 5. Save numerical imputer
# with open(f"{output_dir}/numerical_imputer.pkl", "wb") as f:
#     pickle.dump(nums_imp, f)
# print("  ✓ numerical_imputer.pkl")

# # 6. Save categorical imputer
# with open(f"{output_dir}/categorical_imputer.pkl", "wb") as f:
#     pickle.dump(cat_imp, f)
# print("  ✓ categorical_imputer.pkl")

# # 7. Save feature names
# feature_names = x.columns.tolist()
# with open(f"{output_dir}/feature_names.pkl", "wb") as f:
#     pickle.dump(feature_names, f)
# print("  ✓ feature_names.pkl")

# # 8. Save column info
# column_info = {
#     "numerical_cols": numerical_cols,
#     "categorical_cols": categorical_cols,
#     "nom_cols": nom_cols
# }
# with open(f"{output_dir}/column_info.pkl", "wb") as f:
#     pickle.dump(column_info, f)
# print("  ✓ column_info.pkl")

# print(f"\n✅ All files saved to: {output_dir}/")

import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score
from xgboost import XGBClassifier

# ==========================================================
# OUTPUT DIRECTORY
# ==========================================================

output_dir = r"C:\Users\ritik\Desktop\deployment_package\backend"
os.makedirs(output_dir, exist_ok=True)

# ==========================================================
# LOAD DATA
# ==========================================================

print("Loading dataset...")

df = pd.read_csv(r"C:\Users\ritik\Downloads\loan_approval_data.csv")
df = df.dropna(subset=["Loan_Approved"])
print(df.shape)


#df = pd.read_csv(r"C:\Users\ritik\Downloads\loan_approval_data.csv")
print(df["DTI_Ratio"].describe())
print(df["Credit_Score"].describe())
print(df["Applicant_Income"].describe())
# ==========================================================
# HANDLE MISSING VALUES
# ==========================================================

numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

# Remove target column
if "Loan_Approved" in categorical_cols:
    categorical_cols.remove("Loan_Approved")

# Remove Applicant_ID
if "Applicant_ID" in numerical_cols:
    numerical_cols.remove("Applicant_ID")

if "Applicant_ID" in df.columns:
    df.drop(columns=["Applicant_ID"], inplace=True)

num_imputer = SimpleImputer(strategy="mean")
cat_imputer = SimpleImputer(strategy="most_frequent")

df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])
df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2

# ==========================================================
# LABEL ENCODERS
# ==========================================================

education_encoder = LabelEncoder()
loan_encoder = LabelEncoder()

df["Education_Level"] = education_encoder.fit_transform(
    df["Education_Level"]
)

print("\nLoan Approved values")
print(df["Loan_Approved"].value_counts())

df["Loan_Approved"] = loan_encoder.fit_transform(
    df["Loan_Approved"]
)

print("\nLoan classes")
print(loan_encoder.classes_)

# ==========================================================
# ONE HOT ENCODING
# ==========================================================

nom_cols = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category"
]

ohe = OneHotEncoder(
    drop="first",
    sparse_output=False,
    handle_unknown="ignore"
)

encoded = ohe.fit_transform(df[nom_cols])

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(nom_cols),
    index=df.index
)

df_processed = pd.concat(
    [df.drop(columns=nom_cols), encoded_df],
    axis=1
)

# ==========================================================
# FEATURES / TARGET
# ==========================================================

X = df_processed.drop(
    columns=[
        "Loan_Approved",
        "DTI_Ratio",
        "Credit_Score"
    ]
)

y = df_processed["Loan_Approved"]

feature_names = X.columns.tolist()

# ==========================================================
# SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================================================
# SCALE
# ==========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================================
# TRAIN MODEL
# ==========================================================

print("\nTraining model...")

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# ==========================================================
# EVALUATE
# ==========================================================

pred = model.predict(X_test)

print("\nPerformance")

print("Accuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, average="weighted"))
print("Recall   :", recall_score(y_test, pred, average="weighted"))

# ==========================================================
# SAVE FILES
# ==========================================================

print("\nSaving files...")

pickle.dump(model, open(os.path.join(output_dir, "model.pkl"), "wb"))

pickle.dump(scaler, open(os.path.join(output_dir, "scaler.pkl"), "wb"))

pickle.dump(ohe, open(os.path.join(output_dir, "ohe_encoder.pkl"), "wb"))

pickle.dump(
    education_encoder,
    open(os.path.join(output_dir, "education_encoder.pkl"), "wb")
)

pickle.dump(
    loan_encoder,
    open(os.path.join(output_dir, "loan_encoder.pkl"), "wb")
)

pickle.dump(
    num_imputer,
    open(os.path.join(output_dir, "numerical_imputer.pkl"), "wb")
)

pickle.dump(
    cat_imputer,
    open(os.path.join(output_dir, "categorical_imputer.pkl"), "wb")
)

pickle.dump(
    feature_names,
    open(os.path.join(output_dir, "feature_names.pkl"), "wb")
)

column_info = {
    "numerical_cols": numerical_cols,
    "categorical_cols": categorical_cols,
    "nom_cols": nom_cols
}

pickle.dump(
    column_info,
    open(os.path.join(output_dir, "column_info.pkl"), "wb")
)

print("\nAll deployment files saved successfully!")