# Industrial Machine Failure Prediction Using Machine Learning

## Project Overview

This project focuses on predicting potential industrial machine failures using Machine Learning techniques.

The project uses the AI4I 2020 Predictive Maintenance Dataset to analyse machine operating conditions and predict whether a machine is likely to experience a failure.

A Random Forest classification model is deployed through a Streamlit web application, allowing users to enter machine operating parameters and obtain failure predictions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Streamlit
- Joblib

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

The dataset contains industrial machine operating parameters, including:

- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

## Project Workflow

1. Data Understanding and Exploration
2. Data Preprocessing
3. Exploratory Data Analysis
4. Feature Engineering
5. Handling Class Imbalance using SMOTENC
6. Machine Learning Model Training
7. Hyperparameter Tuning using GridSearchCV
8. Model Evaluation
9. Streamlit Application Development

## Machine Learning

The project explores three classification models and deploys a trained Random Forest model for machine failure prediction.

Additional feature engineering includes:

- Power
- Temperature Difference
- Stress Index

## Streamlit Application

The application allows users to:

- Enter machine operating parameters.
- Predict potential machine failure.
- View the processed machine features.
- Obtain the prediction result through an interactive interface.

## Project Structure

```text
machine-failure-prediction/
│
├── app.py
├── machine_failure_prediction.ipynb
├── ai4i2020.csv
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    ├── feature_columns.pkl
    ├── random_forest_model.pkl
    └── type_encoder.pkl
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd machine-failure-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

## Project Objective

The objective is to demonstrate how Machine Learning can be applied to industrial machine failure prediction as part of a predictive maintenance approach.