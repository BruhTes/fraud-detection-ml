#!/usr/bin/env python3
"""
Task 3: Model Explainability
Fraud Detection ML Project

This script performs:
1. Load best-performing models from Task 2
2. Create SHAP explainers for model interpretation
3. Generate SHAP visualizations (Summary, Force, Waterfall plots)
4. Analyze key drivers of fraud
5. Generate comprehensive explainability reports
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

# Add src to path
sys.path.append('src')

from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from features.feature_engineer import FeatureEngineer
from models.data_preparation import DataPreparation
from models.model_trainer import ModelTrainer
from models.explainability import ModelExplainability
from utils.config import load_config

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')


class Task3Processor:
    """Main processor for Task 3: Model Explainability."""
    
    def __init__(self):
        """Initialize Task3Processor."""
        self.config = load_config()
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.data_preparation = DataPreparation()
        self.model_trainer = ModelTrainer()
        self.explainability = ModelExplainability()
        
        # Store data and models
        self.fraud_data_processed = None
        self.creditcard_data_processed = None
        self.best_models = {}
        
    def run_complete_pipeline(self):
        """Run the complete Task 3 pipeline."""
        print("🚀 Starting Task 3: Model Explainability")
        print("=" * 80)
        
        # Step 1: Load Data and Models
        self._load_data_and_models()
        
        # Step 2: Prepare Data for Explainability
        self._prepare_data_for_explainability()
        
        # Step 3: Create SHAP Explainers
        self._create_shap_explainers()
        
        # Step 4: Generate SHAP Visualizations
        self._generate_shap_visualizations()
        
        # Step 5: Analyze Fraud Drivers
        self._analyze_fraud_drivers()
        
        # Step 6: Generate Comprehensive Report
        self._generate_comprehensive_report()
        
        print("\n✅ Task 3 completed successfully!")
        
    def _load_data_and_models(self):
        """Load processed data and best models."""
        print("\n📊 STEP 1: Loading Data and Models")
        print("-" * 40)
        
        # Load processed data
        fraud_processed_path = 'data/processed/fraud_data_processed.csv'
        creditcard_processed_path = 'data/processed/creditcard_data_processed.csv'
        
        if os.path.exists(fraud_processed_path) and os.path.exists(creditcard_processed_path):
            print("📁 Loading processed data...")
            self.fraud_data_processed = pd.read_csv(fraud_processed_path)
            self.creditcard_data_processed = pd.read_csv(creditcard_processed_path)
            print(f"✅ Loaded processed data:")
            print(f"   Fraud Data: {self.fraud_data_processed.shape}")
            print(f"   Credit Card Data: {self.creditcard_data_processed.shape}")
        else:
            print("❌ Processed data not found. Please run Task 1 first.")
            return
        
        # Load best models
        models_path = 'models/'
        if os.path.exists(models_path):
            print("🤖 Loading best models...")
            
            # Load fraud models
            fraud_rf_path = os.path.join(models_path, 'fraud_random_forest.joblib')
            fraud_lr_path = os.path.join(models_path, 'fraud_logistic_regression.joblib')
            
            if os.path.exists(fraud_rf_path):
                self.best_models['fraud'] = joblib.load(fraud_rf_path)
                print("   ✅ Loaded fraud Random Forest model")
            elif os.path.exists(fraud_lr_path):
                self.best_models['fraud'] = joblib.load(fraud_lr_path)
                print("   ✅ Loaded fraud Logistic Regression model")
            
            # Load credit card models
            cc_rf_path = os.path.join(models_path, 'creditcard_random_forest.joblib')
            cc_lr_path = os.path.join(models_path, 'creditcard_logistic_regression.joblib')
            
            if os.path.exists(cc_rf_path):
                self.best_models['creditcard'] = joblib.load(cc_rf_path)
                print("   ✅ Loaded credit card Random Forest model")
            elif os.path.exists(cc_lr_path):
                self.best_models['creditcard'] = joblib.load(cc_lr_path)
                print("   ✅ Loaded credit card Logistic Regression model")
        else:
            print("❌ Models not found. Please run Task 2 first.")
            return
        
        # Check if we have models
        if not self.best_models:
            print("❌ No models found. Please run Task 2 first.")
            return
        
    def _prepare_data_for_explainability(self):
        """Prepare data for explainability analysis."""
        print("\n🔧 STEP 2: Preparing Data for Explainability")
        print("-" * 40)
        
        # Prepare fraud data
        if 'fraud' in self.best_models:
            (self.fraud_X_train, self.fraud_X_test, 
             self.fraud_y_train, self.fraud_y_test, 
             self.fraud_feature_names) = self.data_preparation.prepare_fraud_data(
                self.fraud_data_processed
            )
            print(f"✅ Prepared fraud data for explainability")
        
        # Prepare credit card data
        if 'creditcard' in self.best_models:
            (self.creditcard_X_train, self.creditcard_X_test, 
             self.creditcard_y_train, self.creditcard_y_test, 
             self.creditcard_feature_names) = self.data_preparation.prepare_creditcard_data(
                self.creditcard_data_processed
            )
            print(f"✅ Prepared credit card data for explainability")
        
    def _create_shap_explainers(self):
        """Create SHAP explainers for best models."""
        print("\n🔍 STEP 3: Creating SHAP Explainers")
        print("-" * 40)
        
        # Create explainer for fraud model
        if 'fraud' in self.best_models:
            self.explainability.explain_model(
                self.best_models['fraud'],
                self.fraud_X_train,
                self.fraud_X_test,
                self.fraud_feature_names,
                'fraud'
            )
        
        # Create explainer for credit card model
        if 'creditcard' in self.best_models:
            self.explainability.explain_model(
                self.best_models['creditcard'],
                self.creditcard_X_train,
                self.creditcard_X_test,
                self.creditcard_feature_names,
                'creditcard'
            )
        
    def _generate_shap_visualizations(self):
        """Generate comprehensive SHAP visualizations."""
        print("\n📊 STEP 4: Generating SHAP Visualizations")
        print("-" * 40)
        
        # Create reports directory
        os.makedirs('reports', exist_ok=True)
        
        # Generate visualizations for fraud data
        if 'fraud' in self.best_models:
            print("\n📊 Generating visualizations for Fraud Data...")
            
            # Summary plot
            self.explainability.generate_summary_plot('fraud', max_display=20)
            
            # Force plot for first sample
            self.explainability.generate_force_plot('fraud', sample_index=0)
            
            # Waterfall plot for first sample
            self.explainability.generate_waterfall_plot('fraud', sample_index=0)
            
            # Dependence plots for top features
            self.explainability.generate_dependence_plots('fraud', top_features=5)
            
            # Feature importance comparison
            self.explainability.generate_feature_importance_comparison('fraud')
        
        # Generate visualizations for credit card data
        if 'creditcard' in self.best_models:
            print("\n📊 Generating visualizations for Credit Card Data...")
            
            # Summary plot
            self.explainability.generate_summary_plot('creditcard', max_display=20)
            
            # Force plot for first sample
            self.explainability.generate_force_plot('creditcard', sample_index=0)
            
            # Waterfall plot for first sample
            self.explainability.generate_waterfall_plot('creditcard', sample_index=0)
            
            # Dependence plots for top features
            self.explainability.generate_dependence_plots('creditcard', top_features=5)
            
            # Feature importance comparison
            self.explainability.generate_feature_importance_comparison('creditcard')
        
    def _analyze_fraud_drivers(self):
        """Analyze key drivers of fraud."""
        print("\n🔍 STEP 5: Analyzing Fraud Drivers")
        print("-" * 40)
        
        self.fraud_analysis = {}
        
        # Analyze fraud data
        if 'fraud' in self.best_models:
            print("\n🔍 Analyzing Fraud Data drivers...")
            self.fraud_analysis['fraud'] = self.explainability.analyze_fraud_drivers('fraud')
            
            # Print summary
            if self.fraud_analysis['fraud']:
                print(self.fraud_analysis['fraud']['summary'])
        
        # Analyze credit card data
        if 'creditcard' in self.best_models:
            print("\n🔍 Analyzing Credit Card Data drivers...")
            self.fraud_analysis['creditcard'] = self.explainability.analyze_fraud_drivers('creditcard')
            
            # Print summary
            if self.fraud_analysis['creditcard']:
                print(self.fraud_analysis['creditcard']['summary'])
        
    def _generate_comprehensive_report(self):
        """Generate comprehensive explainability report."""
        print("\n📝 STEP 6: Generating Comprehensive Report")
        print("-" * 40)
        
        # Save analysis reports
        if 'fraud' in self.fraud_analysis:
            self.explainability.save_explainability_report('fraud', self.fraud_analysis['fraud'])
        
        if 'creditcard' in self.fraud_analysis:
            self.explainability.save_explainability_report('creditcard', self.fraud_analysis['creditcard'])
        
        # Generate comprehensive summary
        self._generate_comprehensive_summary()
        
        print("✅ Comprehensive explainability report generated!")
        
    def _generate_comprehensive_summary(self):
        """Generate comprehensive summary of explainability analysis."""
        summary_file = 'reports/comprehensive_explainability_summary.txt'
        
        with open(summary_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("COMPREHENSIVE MODEL EXPLAINABILITY SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("Task 3: Model Explainability - Fraud Detection ML Project\n")
            f.write("This report provides comprehensive analysis of model explainability\n")
            f.write("using SHAP (Shapley Additive exPlanations) for fraud detection.\n\n")
            
            # Fraud Data Analysis
            if 'fraud' in self.fraud_analysis:
                f.write("=" * 60 + "\n")
                f.write("FRAUD DATA ANALYSIS\n")
                f.write("=" * 60 + "\n\n")
                f.write(self.fraud_analysis['fraud']['summary'])
                f.write("\n")
            
            # Credit Card Data Analysis
            if 'creditcard' in self.fraud_analysis:
                f.write("=" * 60 + "\n")
                f.write("CREDIT CARD DATA ANALYSIS\n")
                f.write("=" * 60 + "\n\n")
                f.write(self.fraud_analysis['creditcard']['summary'])
                f.write("\n")
            
            # Key Insights
            f.write("=" * 60 + "\n")
            f.write("KEY INSIGHTS AND RECOMMENDATIONS\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("1. SHAP Analysis Benefits:\n")
            f.write("   - Provides interpretable explanations for model predictions\n")
            f.write("   - Identifies key features driving fraud detection\n")
            f.write("   - Helps understand feature interactions and effects\n")
            f.write("   - Enables model transparency and trust\n\n")
            
            f.write("2. Visualization Types Generated:\n")
            f.write("   - Summary Plot: Global feature importance overview\n")
            f.write("   - Force Plot: Individual prediction explanations\n")
            f.write("   - Waterfall Plot: Detailed feature contribution breakdown\n")
            f.write("   - Dependence Plot: Feature interaction analysis\n")
            f.write("   - Feature Importance: SHAP-based importance ranking\n\n")
            
            f.write("3. Business Applications:\n")
            f.write("   - Risk assessment and fraud prevention strategies\n")
            f.write("   - Feature engineering insights for model improvement\n")
            f.write("   - Regulatory compliance and model interpretability\n")
            f.write("   - Stakeholder communication and decision support\n\n")
            
            f.write("4. Next Steps:\n")
            f.write("   - Use insights to improve feature engineering\n")
            f.write("   - Implement real-time fraud detection systems\n")
            f.write("   - Monitor model performance and drift\n")
            f.write("   - Continuously update models with new data\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("End of Report\n")
            f.write("=" * 80 + "\n")
        
        print(f"💾 Saved comprehensive summary: {summary_file}")


def main():
    """Main function to run Task 3."""
    processor = Task3Processor()
    processor.run_complete_pipeline()


if __name__ == "__main__":
    main() 