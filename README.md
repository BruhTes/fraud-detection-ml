# Fraud Detection ML Project

## Overview
This project focuses on improving fraud detection for e-commerce and banking transactions using advanced machine learning techniques. The goal is to create accurate and robust fraud detection models that can handle the unique challenges of both transaction types while balancing security and user experience.

## Business Context
- **Company**: Adey Innovations Inc. (Financial Technology Sector)
- **Focus**: E-commerce and banking transaction security
- **Challenge**: Balance between fraud detection accuracy and user experience

## Project Structure
```
fraud-detection-ml/
├── data/                   # Raw and processed data files
│   ├── raw/               # Original CSV files
│   └── processed/         # Cleaned and processed data
├── notebooks/             # Jupyter notebooks for analysis
├── src/                   # Source code
│   ├── data/             # Data processing modules
│   ├── models/           # Model training and evaluation
│   ├── features/         # Feature engineering
│   └── utils/            # Utility functions
├── models/               # Trained model files
├── reports/              # Generated reports and visualizations
├── config/               # Configuration files
└── requirements.txt      # Python dependencies
```

## Tasks Overview

### Task 1: Data Analysis and Preprocessing
- Handle missing values and data cleaning
- Exploratory Data Analysis (EDA)
- Merge datasets for geolocation analysis
- Feature engineering (transaction frequency, time-based features)
- Handle class imbalance using appropriate sampling techniques
- Data transformation and encoding

### Task 2: Model Building and Training
- Data preparation and train-test split
- Build and compare two models:
  - Logistic Regression (baseline)
  - Ensemble model (Random Forest or Gradient Boosting)
- Model evaluation using appropriate metrics for imbalanced data

### Task 3: Model Explainability
- Use SHAP for model interpretation
- Generate and interpret SHAP plots
- Understand key drivers of fraud

## Datasets
1. **Fraud_Data.csv**: E-commerce transaction data
2. **IpAddress_to_Country.csv**: IP address to country mapping
3. **creditcard.csv**: Bank transaction data

## Setup Instructions
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Place CSV files in `data/raw/` directory
4. Run notebooks in order or execute scripts from `src/`

## Key Challenges
- **Class Imbalance**: Both datasets are highly imbalanced
- **Feature Engineering**: Creating meaningful features from transaction data
- **Model Selection**: Balancing accuracy with interpretability
- **Real-time Considerations**: Models should work in production environments

## Evaluation Metrics
- AUC-PR (Area Under Precision-Recall Curve)
- F1-Score
- Confusion Matrix
- Model interpretability using SHAP 