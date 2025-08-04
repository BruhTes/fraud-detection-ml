"""
Model trainer module for Task 2: Model Building and Training.
Handles Logistic Regression and ensemble models with class imbalance handling.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """Model trainer class for fraud detection."""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize ModelTrainer.
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        
    def train_models(self, X_train: np.ndarray, X_test: np.ndarray, 
                    y_train: np.ndarray, y_test: np.ndarray,
                    dataset_name: str) -> Dict[str, Any]:
        """
        Train Logistic Regression and Random Forest models.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training targets
            y_test: Test targets
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with model results
        """
        print(f"🤖 Training Models for {dataset_name}...")
        
        # Initialize models
        models = {
            'logistic_regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=self.random_state,
                class_weight='balanced'
            )
        }
        
        # Train and evaluate each model
        results = {}
        
        for model_name, model in models.items():
            print(f"   Training {model_name}...")
            
            # Handle class imbalance with SMOTE
            smote = SMOTE(random_state=self.random_state)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            
            # Train model
            model.fit(X_train_balanced, y_train_balanced)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
            
            # Store results
            results[model_name] = {
                'model': model,
                'metrics': metrics,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"   ✅ {model_name} trained - F1: {metrics['f1_score']:.4f}, AUC-PR: {metrics['auc_pr']:.4f}")
        
        # Store models and results
        self.models[dataset_name] = models
        self.results[dataset_name] = results
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                          y_pred_proba: np.ndarray) -> Dict[str, float]:
        """
        Calculate evaluation metrics for imbalanced data.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dictionary with metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'auc_pr': average_precision_score(y_true, y_pred_proba)
        }
        
        return metrics
    
    def get_best_model(self, dataset_name: str, metric: str = 'f1_score') -> Tuple[str, Any, Dict[str, float]]:
        """
        Get the best performing model based on specified metric.
        
        Args:
            dataset_name: Name of the dataset
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (best_model_name, best_model, best_metrics)
        """
        if dataset_name not in self.results:
            raise ValueError(f"No results found for dataset: {dataset_name}")
        
        results = self.results[dataset_name]
        best_model_name = None
        best_score = -1
        best_metrics = None
        
        for model_name, result in results.items():
            score = result['metrics'][metric]
            if score > best_score:
                best_score = score
                best_model_name = model_name
                best_metrics = result['metrics']
        
        best_model = self.models[dataset_name][best_model_name]
        
        return best_model_name, best_model, best_metrics
    
    def print_results_summary(self, dataset_name: str):
        """Print summary of model results."""
        if dataset_name not in self.results:
            print(f"No results found for dataset: {dataset_name}")
            return
        
        results = self.results[dataset_name]
        
        print(f"\n📊 Model Results Summary - {dataset_name}")
        print("=" * 60)
        
        # Create comparison table
        metrics_df = pd.DataFrame()
        
        for model_name, result in results.items():
            metrics = result['metrics']
            metrics_df[model_name] = pd.Series(metrics)
        
        # Display metrics
        print(metrics_df.round(4))
        
        # Get best model
        best_model_name, best_model, best_metrics = self.get_best_model(dataset_name)
        
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   F1 Score: {best_metrics['f1_score']:.4f}")
        print(f"   AUC-PR: {best_metrics['auc_pr']:.4f}")
        print(f"   Precision: {best_metrics['precision']:.4f}")
        print(f"   Recall: {best_metrics['recall']:.4f}")
        
        print("\n" + "=" * 60)
    
    def get_confusion_matrices(self, dataset_name: str) -> Dict[str, np.ndarray]:
        """
        Get confusion matrices for all models.
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with confusion matrices
        """
        if dataset_name not in self.results:
            return {}
        
        confusion_matrices = {}
        results = self.results[dataset_name]
        
        for model_name, result in results.items():
            y_pred = result['predictions']
            # We need y_test from the training process
            # This will be handled in the main script
            
        return confusion_matrices
    
    def save_models(self, dataset_name: str, save_path: str = "models/"):
        """
        Save trained models.
        
        Args:
            dataset_name: Name of the dataset
            save_path: Path to save models
        """
        import joblib
        import os
        
        os.makedirs(save_path, exist_ok=True)
        
        if dataset_name in self.models:
            for model_name, model in self.models[dataset_name].items():
                model_file = os.path.join(save_path, f"{dataset_name}_{model_name}.joblib")
                joblib.dump(model, model_file)
                print(f"💾 Saved {model_name} model: {model_file}")
    
    def get_feature_importance(self, dataset_name: str, feature_names: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Get feature importance for models that support it.
        
        Args:
            dataset_name: Name of the dataset
            feature_names: List of feature names
            
        Returns:
            Dictionary with feature importance DataFrames
        """
        if dataset_name not in self.models:
            return {}
        
        feature_importance = {}
        models = self.models[dataset_name]
        
        for model_name, model in models.items():
            if hasattr(model, 'feature_importances_'):
                # Random Forest
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                feature_importance[model_name] = importance_df
                
            elif hasattr(model, 'coef_'):
                # Logistic Regression
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'coefficient': model.coef_[0]
                }).sort_values('coefficient', key=abs, ascending=False)
                
                feature_importance[model_name] = importance_df
        
        return feature_importance 