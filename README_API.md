# Loan Approval Prediction API

FastAPI-based REST API for predicting loan approval.

## Local Development

### Installation

```bash
pip install -r requirements.txt
```

### Running Locally

```bash
python app.py
```

The API will start on `http://localhost:8000`

## Deploy to Render

### Option 1: Deploy from GitHub

1. **Push your code to GitHub:**
   - Create a new repository on GitHub
   - Push the `deployment_package` folder contents (or entire project)

2. **Deploy to Render:**
   - Go to https://dashboard.render.com/
   - Click "New +" → "Web Service"
   - Connect your GitHub repository
   - Configure:
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - Click "Create Web Service"

### Option 2: Deploy from CLI

```bash
# Install Render CLI
npm install -g render-cli

# Login
render login

# Deploy
render deploy --prod --path ./deployment_package
```

## API Documentation

Once running, visit:
- Swagger UI: `http://localhost:8000/docs` (or your Render URL)
- ReDoc: `http://localhost:8000/redoc`

## Endpoints

### GET /
API information

### GET /health
Health check endpoint

### POST /predict
Predict loan approval

**Request Body:**
```json
{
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
```

**Response:**
```json
{
  "prediction": "Approved",
  "approved_probability": 85.5,
  "rejected_probability": 14.5
}
```

## Example Usage with curl

```bash
curl -X POST https://your-render-url.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

## Files for Deployment

| File | Description |
|------|-------------|
| `app.py` | FastAPI application |
| `requirements.txt` | Python dependencies |
| `Procfile` | Render startup command |
| `runtime.txt` | Python version |
| `model.pkl` | Trained model |
| `*.pkl` | Preprocessing components |

