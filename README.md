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

## Quick Start

### Running the Complete Pipeline

1. **Task 1 - Data Analysis and Preprocessing:**
   ```bash
   python task1_data_analysis_preprocessing.py
   ```

2. **Task 2 - Model Building and Training:**
   ```bash
   python task2_model_building_training.py
   ```

3. **Task 3 - Model Explainability:**
   ```bash
   python task3_model_explainability.py
   ```

### Using Jupyter Notebooks

For interactive analysis, use the Jupyter notebooks in the `notebooks/` directory:
- `Task1_Data_Analysis_Preprocessing.ipynb`

## Project Features

### Data Processing
- Comprehensive data cleaning and preprocessing
- Feature engineering with time-based and transaction features
- Geolocation analysis using IP address mapping
- Class imbalance handling with SMOTE

### Model Development
- Logistic Regression baseline model
- Random Forest ensemble model
- SMOTE oversampling for balanced training
- Comprehensive evaluation metrics

### Model Explainability
- SHAP-based model interpretation
- Multiple visualization types (Summary, Force, Waterfall plots)
- Feature importance analysis
- Fraud driver identification

## Output Files

### Generated Reports
- Model comparison visualizations
- Feature importance plots
- SHAP analysis reports
- Comprehensive explainability summaries

### Saved Models
- Trained models saved in `models/` directory
- Preprocessing pipelines
- Configuration files

## Technical Stack

- **Python**: Core programming language
- **Pandas & NumPy**: Data manipulation and analysis
- **Scikit-learn**: Machine learning algorithms
- **SHAP**: Model explainability
- **Matplotlib & Seaborn**: Data visualization
- **Imbalanced-learn**: Class imbalance handling

## Contributing

This project follows standard Python development practices:
- Modular code structure
- Comprehensive documentation
- Configuration management
- Reproducible results

## License

This project is developed for educational and research purposes in fraud detection. 