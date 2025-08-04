#!/usr/bin/env python3
"""
Task 2: Model Building and Training
Fraud Detection ML Project

This script performs:
1. Data preparation (feature-target separation, train-test split)
2. Model training (Logistic Regression and Random Forest)
3. Model evaluation with appropriate metrics for imbalanced data
4. Model comparison and selection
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
from models.data_preparation import DataPreparation
from models.model_trainer import ModelTrainer
from utils.config import load_config

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')


class Task2Processor:
    """Main processor for Task 2: Model Building and Training."""
    
    def __init__(self):
        """Initialize Task2Processor."""
        self.config = load_config()
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.data_preparation = DataPreparation()
        self.model_trainer = ModelTrainer()
        
        # Store processed data
        self.fraud_data_processed = None
        self.creditcard_data_processed = None
        
    def run_complete_pipeline(self):
        """Run the complete Task 2 pipeline."""
        print("🚀 Starting Task 2: Model Building and Training")
        print("=" * 80)
        
        # Step 1: Load and Process Data (if not already done)
        self._load_and_process_data()
        
        # Step 2: Prepare Data for Modeling
        self._prepare_data_for_modeling()
        
        # Step 3: Train Models
        self._train_models()
        
        # Step 4: Evaluate and Compare Models
        self._evaluate_models()
        
        # Step 5: Save Models and Results
        self._save_models_and_results()
        
        print("\n✅ Task 2 completed successfully!")
        
    def _load_and_process_data(self):
        """Load and process data if not already done."""
        print("\n📊 STEP 1: Loading and Processing Data")
        print("-" * 40)
        
        # Check if processed data exists
        fraud_processed_path = 'data/processed/fraud_data_processed.csv'
        creditcard_processed_path = 'data/processed/creditcard_data_processed.csv'
        
        if os.path.exists(fraud_processed_path) and os.path.exists(creditcard_processed_path):
            print("📁 Loading preprocessed data...")
            self.fraud_data_processed = pd.read_csv(fraud_processed_path)
            self.creditcard_data_processed = pd.read_csv(creditcard_processed_path)
            print(f"✅ Loaded processed data:")
            print(f"   Fraud Data: {self.fraud_data_processed.shape}")
            print(f"   Credit Card Data: {self.creditcard_data_processed.shape}")
        else:
            print("🔄 Processing data from scratch...")
            self._process_data_from_scratch()
    
    def _process_data_from_scratch(self):
        """Process data from raw files."""
        # Load raw data
        fraud_data, ip_country_data, creditcard_data = self.data_loader.load_all_data()
        
        # Clean and preprocess
        fraud_data_clean = self.preprocessor.clean_fraud_data(fraud_data)
        ip_country_data_clean = self.preprocessor.clean_ip_country_data(ip_country_data)
        creditcard_data_clean = self.preprocessor.clean_creditcard_data(creditcard_data)
        
        # Merge fraud data with IP country data
        fraud_data_merged = self.preprocessor.merge_fraud_with_ip_data(fraud_data_clean, ip_country_data_clean)
        
        # Engineer features
        self.fraud_data_processed = self.feature_engineer.engineer_fraud_data_features(fraud_data_merged)
        self.creditcard_data_processed = self.feature_engineer.engineer_creditcard_features(creditcard_data_clean)
        
        # Save processed data
        os.makedirs('data/processed', exist_ok=True)
        self.fraud_data_processed.to_csv('data/processed/fraud_data_processed.csv', index=False)
        self.creditcard_data_processed.to_csv('data/processed/creditcard_data_processed.csv', index=False)
        
    def _prepare_data_for_modeling(self):
        """Prepare data for modeling."""
        print("\n🔧 STEP 2: Preparing Data for Modeling")
        print("-" * 40)
        
        # Prepare fraud data
        (self.fraud_X_train, self.fraud_X_test, 
         self.fraud_y_train, self.fraud_y_test, 
         self.fraud_feature_names) = self.data_preparation.prepare_fraud_data(
            self.fraud_data_processed
        )
        
        # Prepare credit card data
        (self.creditcard_X_train, self.creditcard_X_test, 
         self.creditcard_y_train, self.creditcard_y_test, 
         self.creditcard_feature_names) = self.data_preparation.prepare_creditcard_data(
            self.creditcard_data_processed
        )
        
        print(f"\n📊 Data Preparation Summary:")
        print(f"   Fraud Data - Train: {self.fraud_X_train.shape}, Test: {self.fraud_X_test.shape}")
        print(f"   Credit Card Data - Train: {self.creditcard_X_train.shape}, Test: {self.creditcard_X_test.shape}")
        
    def _train_models(self):
        """Train models on both datasets."""
        print("\n🤖 STEP 3: Training Models")
        print("-" * 40)
        
        # Train models on fraud data
        print("📊 Training models on Fraud Data...")
        self.fraud_results = self.model_trainer.train_models(
            self.fraud_X_train, self.fraud_X_test,
            self.fraud_y_train, self.fraud_y_test,
            'fraud'
        )
        
        # Train models on credit card data
        print("\n📊 Training models on Credit Card Data...")
        self.creditcard_results = self.model_trainer.train_models(
            self.creditcard_X_train, self.creditcard_X_test,
            self.creditcard_y_train, self.creditcard_y_test,
            'creditcard'
        )
        
    def _evaluate_models(self):
        """Evaluate and compare models."""
        print("\n📈 STEP 4: Model Evaluation and Comparison")
        print("-" * 40)
        
        # Print results summary for both datasets
        self.model_trainer.print_results_summary('fraud')
        self.model_trainer.print_results_summary('creditcard')
        
        # Create comparison visualizations
        self._create_comparison_visualizations()
        
        # Analyze feature importance
        self._analyze_feature_importance()
        
    def _create_comparison_visualizations(self):
        """Create comparison visualizations."""
        print("\n📊 Creating Model Comparison Visualizations...")
        
        # Create reports directory
        os.makedirs('reports', exist_ok=True)
        
        # Compare F1 scores
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Fraud data comparison
        fraud_models = list(self.fraud_results.keys())
        fraud_f1_scores = [self.fraud_results[model]['metrics']['f1_score'] for model in fraud_models]
        
        ax1.bar(fraud_models, fraud_f1_scores, color=['skyblue', 'lightcoral'])
        ax1.set_title('Fraud Data - F1 Score Comparison')
        ax1.set_ylabel('F1 Score')
        ax1.set_ylim(0, 1)
        for i, v in enumerate(fraud_f1_scores):
            ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # Credit card data comparison
        cc_models = list(self.creditcard_results.keys())
        cc_f1_scores = [self.creditcard_results[model]['metrics']['f1_score'] for model in cc_models]
        
        ax2.bar(cc_models, cc_f1_scores, color=['skyblue', 'lightcoral'])
        ax2.set_title('Credit Card Data - F1 Score Comparison')
        ax2.set_ylabel('F1 Score')
        ax2.set_ylim(0, 1)
        for i, v in enumerate(cc_f1_scores):
            ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('reports/model_comparison_f1.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Compare AUC-PR scores
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Fraud data AUC-PR
        fraud_auc_pr = [self.fraud_results[model]['metrics']['auc_pr'] for model in fraud_models]
        
        ax1.bar(fraud_models, fraud_auc_pr, color=['lightgreen', 'orange'])
        ax1.set_title('Fraud Data - AUC-PR Comparison')
        ax1.set_ylabel('AUC-PR')
        ax1.set_ylim(0, 1)
        for i, v in enumerate(fraud_auc_pr):
            ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # Credit card data AUC-PR
        cc_auc_pr = [self.creditcard_results[model]['metrics']['auc_pr'] for model in cc_models]
        
        ax2.bar(cc_models, cc_auc_pr, color=['lightgreen', 'orange'])
        ax2.set_title('Credit Card Data - AUC-PR Comparison')
        ax2.set_ylabel('AUC-PR')
        ax2.set_ylim(0, 1)
        for i, v in enumerate(cc_auc_pr):
            ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('reports/model_comparison_auc_pr.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def _analyze_feature_importance(self):
        """Analyze feature importance for the best models."""
        print("\n🔍 Analyzing Feature Importance...")
        
        # Get feature importance for fraud data
        fraud_importance = self.model_trainer.get_feature_importance('fraud', self.fraud_feature_names)
        
        if fraud_importance:
            # Plot top features for Random Forest
            if 'random_forest' in fraud_importance:
                plt.figure(figsize=(12, 8))
                top_features = fraud_importance['random_forest'].head(15)
                plt.barh(range(len(top_features)), top_features['importance'])
                plt.yticks(range(len(top_features)), top_features['feature'])
                plt.xlabel('Feature Importance')
                plt.title('Fraud Data - Top 15 Features (Random Forest)')
                plt.gca().invert_yaxis()
                plt.tight_layout()
                plt.savefig('reports/fraud_feature_importance.png', dpi=300, bbox_inches='tight')
                plt.show()
        
        # Get feature importance for credit card data
        creditcard_importance = self.model_trainer.get_feature_importance('creditcard', self.creditcard_feature_names)
        
        if creditcard_importance:
            # Plot top features for Random Forest
            if 'random_forest' in creditcard_importance:
                plt.figure(figsize=(12, 8))
                top_features = creditcard_importance['random_forest'].head(15)
                plt.barh(range(len(top_features)), top_features['importance'])
                plt.yticks(range(len(top_features)), top_features['feature'])
                plt.xlabel('Feature Importance')
                plt.title('Credit Card Data - Top 15 Features (Random Forest)')
                plt.gca().invert_yaxis()
                plt.tight_layout()
                plt.savefig('reports/creditcard_feature_importance.png', dpi=300, bbox_inches='tight')
                plt.show()
        
    def _save_models_and_results(self):
        """Save models and results."""
        print("\n💾 STEP 5: Saving Models and Results")
        print("-" * 40)
        
        # Save models
        self.model_trainer.save_models('fraud')
        self.model_trainer.save_models('creditcard')
        
        # Save results summary
        self._save_results_summary()
        
        print("✅ Models and results saved successfully!")
        
    def _save_results_summary(self):
        """Save results summary to file."""
        import json
        
        summary = {
            'fraud_data': {
                'best_model': self.model_trainer.get_best_model('fraud')[0],
                'metrics': self.model_trainer.get_best_model('fraud')[2]
            },
            'creditcard_data': {
                'best_model': self.model_trainer.get_best_model('creditcard')[0],
                'metrics': self.model_trainer.get_best_model('creditcard')[2]
            }
        }
        
        with open('reports/model_results_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("💾 Saved results summary: reports/model_results_summary.json")


def main():
    """Main function to run Task 2."""
    processor = Task2Processor()
    processor.run_complete_pipeline()


if __name__ == "__main__":
    main() 