#!/usr/bin/env python3
"""
Task 1: Data Analysis and Preprocessing
Fraud Detection ML Project

This script performs:
1. Data loading and initial analysis
2. Data cleaning and preprocessing
3. Feature engineering
4. Exploratory Data Analysis (EDA)
5. Data transformation and encoding
6. Handling class imbalance
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add src to path
sys.path.append('src')

from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from features.feature_engineer import FeatureEngineer
from utils.config import load_config

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')


class Task1Processor:
    """Main processor for Task 1: Data Analysis and Preprocessing."""
    
    def __init__(self):
        """Initialize Task1Processor."""
        self.config = load_config()
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        
        # Store processed data
        self.fraud_data_processed = None
        self.creditcard_data_processed = None
        
    def run_complete_pipeline(self):
        """Run the complete Task 1 pipeline."""
        print("🚀 Starting Task 1: Data Analysis and Preprocessing")
        print("=" * 80)
        
        # Step 1: Load Data
        self._load_data()
        
        # Step 2: Data Cleaning and Preprocessing
        self._clean_and_preprocess_data()
        
        # Step 3: Feature Engineering
        self._engineer_features()
        
        # Step 4: Exploratory Data Analysis
        self._perform_eda()
        
        # Step 5: Data Transformation
        self._transform_data()
        
        # Step 6: Save Processed Data
        self._save_processed_data()
        
        print("\n✅ Task 1 completed successfully!")
        
    def _load_data(self):
        """Load all datasets."""
        print("\n📊 STEP 1: Loading Data")
        print("-" * 40)
        
        # Load all datasets
        fraud_data, ip_country_data, creditcard_data = self.data_loader.load_all_data()
        
        # Print data summary
        self.data_loader.print_data_summary()
        
        # Store raw data for processing
        self.fraud_data_raw = fraud_data
        self.ip_country_data_raw = ip_country_data
        self.creditcard_data_raw = creditcard_data
        
    def _clean_and_preprocess_data(self):
        """Clean and preprocess all datasets."""
        print("\n🧹 STEP 2: Data Cleaning and Preprocessing")
        print("-" * 40)
        
        # Clean fraud data
        fraud_data_clean = self.preprocessor.clean_fraud_data(self.fraud_data_raw)
        
        # Clean IP country data
        ip_country_data_clean = self.preprocessor.clean_ip_country_data(self.ip_country_data_raw)
        
        # Clean credit card data
        creditcard_data_clean = self.preprocessor.clean_creditcard_data(self.creditcard_data_raw)
        
        # Merge fraud data with IP country data
        fraud_data_merged = self.preprocessor.merge_fraud_with_ip_data(
            fraud_data_clean, ip_country_data_clean
        )
        
        # Store cleaned data
        self.fraud_data_clean = fraud_data_merged
        self.creditcard_data_clean = creditcard_data_clean
        
        # Print preprocessing summary
        self.preprocessor.print_preprocessing_summary()
        
    def _engineer_features(self):
        """Engineer features for both datasets."""
        print("\n🔧 STEP 3: Feature Engineering")
        print("-" * 40)
        
        # Engineer features for fraud data
        self.fraud_data_processed = self.feature_engineer.engineer_fraud_data_features(
            self.fraud_data_clean
        )
        
        # Engineer features for credit card data
        self.creditcard_data_processed = self.feature_engineer.engineer_creditcard_features(
            self.creditcard_data_clean
        )
        
        # Print feature engineering summary
        self.feature_engineer.print_feature_summary()
        
    def _perform_eda(self):
        """Perform Exploratory Data Analysis."""
        print("\n📈 STEP 4: Exploratory Data Analysis")
        print("-" * 40)
        
        # Create reports directory if it doesn't exist
        os.makedirs('reports', exist_ok=True)
        
        # EDA for Fraud Data
        self._eda_fraud_data()
        
        # EDA for Credit Card Data
        self._eda_creditcard_data()
        
    def _eda_fraud_data(self):
        """Perform EDA on fraud data."""
        print("📊 Performing EDA on Fraud Data...")
        
        df = self.fraud_data_processed
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Fraud Data - Exploratory Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Class distribution
        class_counts = df['class'].value_counts()
        axes[0, 0].pie(class_counts.values, labels=['Legitimate', 'Fraud'], autopct='%1.1f%%')
        axes[0, 0].set_title('Class Distribution')
        
        # 2. Purchase value distribution
        axes[0, 1].hist(df['purchase_value'], bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Purchase Value Distribution')
        axes[0, 1].set_xlabel('Purchase Value ($)')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. Age distribution
        axes[0, 2].hist(df['age'], bins=30, alpha=0.7, edgecolor='black')
        axes[0, 2].set_title('Age Distribution')
        axes[0, 2].set_xlabel('Age')
        axes[0, 2].set_ylabel('Frequency')
        
        # 4. Hour of day distribution
        hour_counts = df['hour_of_day'].value_counts().sort_index()
        axes[1, 0].bar(hour_counts.index, hour_counts.values)
        axes[1, 0].set_title('Transactions by Hour of Day')
        axes[1, 0].set_xlabel('Hour')
        axes[1, 0].set_ylabel('Number of Transactions')
        
        # 5. Day of week distribution
        day_counts = df['day_of_week'].value_counts().sort_index()
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        axes[1, 1].bar(range(len(day_counts)), day_counts.values)
        axes[1, 1].set_title('Transactions by Day of Week')
        axes[1, 1].set_xlabel('Day of Week')
        axes[1, 1].set_ylabel('Number of Transactions')
        axes[1, 1].set_xticks(range(len(day_names)))
        axes[1, 1].set_xticklabels(day_names, rotation=45)
        
        # 6. Browser distribution (top 10)
        browser_counts = df['browser'].value_counts().head(10)
        axes[1, 2].barh(range(len(browser_counts)), browser_counts.values)
        axes[1, 2].set_title('Top 10 Browsers')
        axes[1, 2].set_xlabel('Number of Transactions')
        axes[1, 2].set_yticks(range(len(browser_counts)))
        axes[1, 2].set_yticklabels(browser_counts.index)
        
        plt.tight_layout()
        plt.savefig('reports/fraud_data_eda.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print key statistics
        print(f"📈 Fraud Data Statistics:")
        print(f"   Total transactions: {len(df):,}")
        print(f"   Fraud rate: {(df['class'] == 1).mean()*100:.2f}%")
        print(f"   Average purchase value: ${df['purchase_value'].mean():.2f}")
        print(f"   Average age: {df['age'].mean():.1f} years")
        
    def _eda_creditcard_data(self):
        """Perform EDA on credit card data."""
        print("📊 Performing EDA on Credit Card Data...")
        
        df = self.creditcard_data_processed
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Credit Card Data - Exploratory Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Class distribution
        class_counts = df['Class'].value_counts()
        axes[0, 0].pie(class_counts.values, labels=['Legitimate', 'Fraud'], autopct='%1.1f%%')
        axes[0, 0].set_title('Class Distribution')
        
        # 2. Amount distribution (log scale)
        axes[0, 1].hist(df['Amount'], bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Transaction Amount Distribution')
        axes[0, 1].set_xlabel('Amount ($)')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. Time distribution
        axes[0, 2].hist(df['Time'], bins=50, alpha=0.7, edgecolor='black')
        axes[0, 2].set_title('Transaction Time Distribution')
        axes[0, 2].set_xlabel('Time (seconds)')
        axes[0, 2].set_ylabel('Frequency')
        
        # 4. Hour of day distribution
        hour_counts = df['time_hour'].value_counts().sort_index()
        axes[1, 0].bar(hour_counts.index, hour_counts.values)
        axes[1, 0].set_title('Transactions by Hour of Day')
        axes[1, 0].set_xlabel('Hour')
        axes[1, 0].set_ylabel('Number of Transactions')
        
        # 5. Day of week distribution
        day_counts = df['time_day'].value_counts().sort_index()
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        axes[1, 1].bar(range(len(day_counts)), day_counts.values)
        axes[1, 1].set_title('Transactions by Day of Week')
        axes[1, 1].set_xlabel('Day of Week')
        axes[1, 1].set_ylabel('Number of Transactions')
        axes[1, 1].set_xticks(range(len(day_names)))
        axes[1, 1].set_xticklabels(day_names, rotation=45)
        
        # 6. V1 distribution (example of PCA features)
        if 'V1' in df.columns:
            axes[1, 2].hist(df['V1'], bins=50, alpha=0.7, edgecolor='black')
            axes[1, 2].set_title('V1 Feature Distribution')
            axes[1, 2].set_xlabel('V1 Value')
            axes[1, 2].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('reports/creditcard_data_eda.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print key statistics
        print(f"📈 Credit Card Data Statistics:")
        print(f"   Total transactions: {len(df):,}")
        print(f"   Fraud rate: {(df['Class'] == 1).mean()*100:.2f}%")
        print(f"   Average amount: ${df['Amount'].mean():.2f}")
        print(f"   Total time span: {df['Time'].max() - df['Time'].min():.0f} seconds")
        
    def _transform_data(self):
        """Transform data for modeling."""
        print("\n🔄 STEP 5: Data Transformation")
        print("-" * 40)
        
        # Handle class imbalance
        self._handle_class_imbalance()
        
        # Prepare data for modeling
        self._prepare_modeling_data()
        
    def _handle_class_imbalance(self):
        """Analyze and handle class imbalance."""
        print("⚖️ Analyzing Class Imbalance...")
        
        # Fraud data class distribution
        fraud_class_dist = self.fraud_data_processed['class'].value_counts()
        print(f"📊 Fraud Data Class Distribution:")
        print(f"   Legitimate: {fraud_class_dist[0]:,} ({fraud_class_dist[0]/len(self.fraud_data_processed)*100:.2f}%)")
        print(f"   Fraud: {fraud_class_dist[1]:,} ({fraud_class_dist[1]/len(self.fraud_data_processed)*100:.2f}%)")
        print(f"   Imbalance ratio: {fraud_class_dist[0]/fraud_class_dist[1]:.1f}:1")
        
        # Credit card data class distribution
        cc_class_dist = self.creditcard_data_processed['Class'].value_counts()
        print(f"\n📊 Credit Card Data Class Distribution:")
        print(f"   Legitimate: {cc_class_dist[0]:,} ({cc_class_dist[0]/len(self.creditcard_data_processed)*100:.2f}%)")
        print(f"   Fraud: {cc_class_dist[1]:,} ({cc_class_dist[1]/len(self.creditcard_data_processed)*100:.2f}%)")
        print(f"   Imbalance ratio: {cc_class_dist[0]/cc_class_dist[1]:.1f}:1")
        
        print("\n💡 Class Imbalance Strategy:")
        print("   - Both datasets are highly imbalanced")
        print("   - Will use SMOTE for oversampling during training")
        print("   - Will focus on precision, recall, and F1-score for evaluation")
        
    def _prepare_modeling_data(self):
        """Prepare data for modeling."""
        print("🔧 Preparing Data for Modeling...")
        
        # For now, just identify categorical and numerical columns
        # Actual encoding will be done during model training
        
        # Fraud data column types
        fraud_categorical = self.fraud_data_processed.select_dtypes(include=['category', 'object']).columns.tolist()
        fraud_numerical = self.fraud_data_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Remove target variable from numerical
        if 'class' in fraud_numerical:
            fraud_numerical.remove('class')
        
        print(f"📊 Fraud Data Column Types:")
        print(f"   Categorical: {len(fraud_categorical)} columns")
        print(f"   Numerical: {len(fraud_numerical)} columns")
        
        # Credit card data column types
        cc_categorical = self.creditcard_data_processed.select_dtypes(include=['category', 'object']).columns.tolist()
        cc_numerical = self.creditcard_data_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Remove target variable from numerical
        if 'Class' in cc_numerical:
            cc_numerical.remove('Class')
        
        print(f"📊 Credit Card Data Column Types:")
        print(f"   Categorical: {len(cc_categorical)} columns")
        print(f"   Numerical: {len(cc_numerical)} columns")
        
        # Store column information for later use
        self.fraud_column_info = {
            'categorical': fraud_categorical,
            'numerical': fraud_numerical,
            'target': 'class'
        }
        
        self.creditcard_column_info = {
            'categorical': cc_categorical,
            'numerical': cc_numerical,
            'target': 'Class'
        }
        
    def _save_processed_data(self):
        """Save processed data for later use."""
        print("\n💾 STEP 6: Saving Processed Data")
        print("-" * 40)
        
        # Create processed data directory
        os.makedirs('data/processed', exist_ok=True)
        
        # Save processed fraud data
        fraud_output_path = 'data/processed/fraud_data_processed.csv'
        self.fraud_data_processed.to_csv(fraud_output_path, index=False)
        print(f"✅ Saved processed fraud data: {fraud_output_path}")
        
        # Save processed credit card data
        cc_output_path = 'data/processed/creditcard_data_processed.csv'
        self.creditcard_data_processed.to_csv(cc_output_path, index=False)
        print(f"✅ Saved processed credit card data: {cc_output_path}")
        
        # Save column information
        import json
        column_info = {
            'fraud_data': self.fraud_column_info,
            'creditcard_data': self.creditcard_column_info
        }
        
        with open('data/processed/column_info.json', 'w') as f:
            json.dump(column_info, f, indent=2)
        print("✅ Saved column information: data/processed/column_info.json")
        
        print(f"\n📊 Final Data Summary:")
        print(f"   Fraud Data: {self.fraud_data_processed.shape}")
        print(f"   Credit Card Data: {self.creditcard_data_processed.shape}")


def main():
    """Main function to run Task 1."""
    processor = Task1Processor()
    processor.run_complete_pipeline()


if __name__ == "__main__":
    main() 