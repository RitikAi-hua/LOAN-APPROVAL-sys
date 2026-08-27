import pandas as pd
df = pd.read_csv(r"C:\Users\ritik\Downloads\loan_approval_data.csv")
print(df["DTI_Ratio"].describe())
print(df["Credit_Score"].describe())
print(df["Applicant_Income"].describe())