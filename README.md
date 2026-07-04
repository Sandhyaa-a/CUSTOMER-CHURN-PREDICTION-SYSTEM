# Customer Churn Prediction & Analytics Platform

A modern Machine Learning web application that predicts customer churn and provides an interactive analytics dashboard for exploring customer behavior and business insights. The application combines a trained Scikit-learn model with a Flask backend and a responsive frontend to deliver real-time predictions, bulk analysis, historical records, and visual analytics.

## Features

### Customer Churn Prediction
- Predict whether a customer is likely to churn or remain with the company.
- Real-time prediction using a trained Machine Learning pipeline.
- Displays churn probability and risk level for each prediction.

### Single Customer Prediction
- Interactive form for entering customer information.
- Instant prediction with confidence score.
- Visual risk assessment for quick interpretation.

### Bulk Prediction
- Upload customer datasets in CSV format.
- Predict churn for multiple customers simultaneously.
- Displays summary statistics and prediction results.
- Supports downloading processed results.

### Dashboard
- Enterprise-style dashboard with key business metrics.
- Quick overview of prediction statistics.
- Navigation between prediction, analytics, history, and bulk upload.

### Prediction History
- Stores previous predictions for future reference.
- View customer details, prediction results, probabilities, and timestamps.
- Search and review historical prediction records.

### Analytics
- Interactive charts and visualizations.
- Churn distribution analysis.
- Customer segmentation.
- Feature impact visualization.
- Business insights derived from prediction history.

---

## Machine Learning Pipeline

The model is built using Scikit-learn and includes an automated preprocessing pipeline consisting of:

- Missing value imputation
- Feature scaling
- Categorical encoding
- Feature engineering
- Classification model

Multiple machine learning algorithms are evaluated, and the best-performing model is selected for deployment.

---

## Feature Engineering

Additional features are generated to improve prediction accuracy, including:

- Balance Per Product
- Salary Balance Ratio
- Age Group
- Tenure Bucket
- High Balance Indicator

These engineered features help the model capture customer behavior more effectively.

---

## Dataset

The project uses a customer banking dataset containing approximately **10,000 customer records**.

### Input Features

- Customer ID
- Credit Score
- Country
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Credit Card Ownership
- Active Membership
- Estimated Salary

### Target Variable

- **Churn**
  - `0` → Customer Retained
  - `1` → Customer Churned

---

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── Analysis.py
├── Analysis_backup.ipynb
├── best_model_pipeline.pkl
├── customer_data.csv
├── requirements.txt
├── README.md
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
└── .temp/
    └── prediction_history.json
```

---

## Technologies Used

### Backend
- Python
- Flask

### Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Joblib

### Machine Learning Algorithms
- Logistic Regression
- Random Forest
- Gradient Boosting
- AdaBoost
- Support Vector Machine (SVM)

### Frontend
- HTML5
- CSS3
- JavaScript

### Data Visualization
- Matplotlib
- Seaborn
- Chart.js

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Home page |
| `/predict` | POST | Predict churn for a single customer |
| `/predict_bulk` | POST | Predict churn for multiple customers |
| `/history` | GET | Retrieve previous prediction history |
| `/analytics_stats` | GET | Retrieve dashboard analytics data |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction
```

Create a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open the application in your browser:

```
http://127.0.0.1:5000
```

## Screenshots

### Dashboard
<img width="1366" height="605" alt="DASHOARD PG" src="https://github.com/user-attachments/assets/69755189-b667-4d2e-bf2e-980154751560" />


### Single Prediction
<img width="1366" height="607" alt="SINGLE CUSTOMER" src="https://github.com/user-attachments/assets/8f1a4865-75ca-474f-9dd7-38caa6ba1267" />


### Bulk Prediction
<img width="1366" height="610" alt="BULK UPLOAD" src="https://github.com/user-attachments/assets/b0317ef6-9075-4793-a98c-6cd8cec0b134" />


### Analytics
<img width="1366" height="601" alt="ANALYTICS" src="https://github.com/user-attachments/assets/6aa1522d-19da-4d3a-aeec-98a9fe735d4e" />


### History
<img width="1366" height="585" alt="HISTORY" src="https://github.com/user-attachments/assets/4a12dc89-a568-4857-b78a-1549a6219e62" />


---
