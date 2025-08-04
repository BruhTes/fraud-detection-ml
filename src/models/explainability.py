"""
Model explainability module for Task 3: Model Explainability.
Uses SHAP to interpret best-performing models and generate visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class ModelExplainability:
    """Model explainability class using SHAP."""
    
    def __init__(self):
        """Initialize ModelExplainability."""
        self.explainers = {}
        self.shap_values = {}
        self.feature_names = {}
        
    def explain_model(self, model, X_train: np.ndarray, X_test: np.ndarray, 
                     feature_names: List[str], dataset_name: str):
        """
        Create SHAP explainer for a model.
        
        Args:
            model: Trained model
            X_train: Training features
            X_test: Test features
            feature_names: List of feature names
            dataset_name: Name of the dataset
        """
        print(f"🔍 Creating SHAP explainer for {dataset_name}...")
        
        # Create SHAP explainer based on model type
        if hasattr(model, 'feature_importances_'):
            # Tree-based model (Random Forest)
            explainer = shap.TreeExplainer(model)
        else:
            # Linear model (Logistic Regression)
            explainer = shap.LinearExplainer(model, X_train)
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(X_test)
        
        # For tree-based models, shap_values might be a list
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Use positive class values
        
        # Store explainer and values
        self.explainers[dataset_name] = explainer
        self.shap_values[dataset_name] = shap_values
        self.feature_names[dataset_name] = feature_names
        
        print(f"✅ SHAP explainer created for {dataset_name}")
        
    def generate_summary_plot(self, dataset_name: str, max_display: int = 20):
        """
        Generate SHAP summary plot.
        
        Args:
            dataset_name: Name of the dataset
            max_display: Maximum number of features to display
        """
        if dataset_name not in self.shap_values:
            print(f"No SHAP values found for {dataset_name}")
            return
        
        print(f"📊 Generating SHAP Summary Plot for {dataset_name}...")
        
        shap_values = self.shap_values[dataset_name]
        feature_names = self.feature_names[dataset_name]
        
        # Create summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values, 
            feature_names=feature_names,
            max_display=max_display,
            show=False
        )
        plt.title(f'SHAP Summary Plot - {dataset_name.replace("_", " ").title()}')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(f'reports/{dataset_name}_shap_summary.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Saved summary plot: reports/{dataset_name}_shap_summary.png")
        
    def generate_force_plot(self, dataset_name: str, sample_index: int = 0):
        """
        Generate SHAP force plot for a specific sample.
        
        Args:
            dataset_name: Name of the dataset
            sample_index: Index of the sample to explain
        """
        if dataset_name not in self.shap_values:
            print(f"No SHAP values found for {dataset_name}")
            return
        
        print(f"🔍 Generating SHAP Force Plot for {dataset_name} (sample {sample_index})...")
        
        shap_values = self.shap_values[dataset_name]
        feature_names = self.feature_names[dataset_name]
        
        # Create force plot
        plt.figure(figsize=(12, 6))
        shap.force_plot(
            shap_values[sample_index],
            feature_names=feature_names,
            show=False
        )
        plt.title(f'SHAP Force Plot - {dataset_name.replace("_", " ").title()} (Sample {sample_index})')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(f'reports/{dataset_name}_shap_force_sample_{sample_index}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Saved force plot: reports/{dataset_name}_shap_force_sample_{sample_index}.png")
        
    def generate_waterfall_plot(self, dataset_name: str, sample_index: int = 0):
        """
        Generate SHAP waterfall plot for a specific sample.
        
        Args:
            dataset_name: Name of the dataset
            sample_index: Index of the sample to explain
        """
        if dataset_name not in self.shap_values:
            print(f"No SHAP values found for {dataset_name}")
            return
        
        print(f"🌊 Generating SHAP Waterfall Plot for {dataset_name} (sample {sample_index})...")
        
        shap_values = self.shap_values[dataset_name]
        feature_names = self.feature_names[dataset_name]
        
        # Create waterfall plot
        plt.figure(figsize=(12, 8))
        shap.waterfall_plot(
            shap_values[sample_index],
            feature_names=feature_names,
            show=False
        )
        plt.title(f'SHAP Waterfall Plot - {dataset_name.replace("_", " ").title()} (Sample {sample_index})')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(f'reports/{dataset_name}_shap_waterfall_sample_{sample_index}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Saved waterfall plot: reports/{dataset_name}_shap_waterfall_sample_{sample_index}.png")
        
    def generate_dependence_plots(self, dataset_name: str, top_features: int = 5):
        """
        Generate SHAP dependence plots for top features.
        
        Args:
            dataset_name: Name of the dataset
            top_features: Number of top features to plot
        """
        if dataset_name not in self.shap_values:
            print(f"No SHAP values found for {dataset_name}")
            return
        
        print(f"📈 Generating SHAP Dependence Plots for {dataset_name}...")
        
        shap_values = self.shap_values[dataset_name]
        feature_names = self.feature_names[dataset_name]
        
        # Get top features by mean absolute SHAP value
        mean_shap_values = np.abs(shap_values).mean(0)
        top_feature_indices = np.argsort(mean_shap_values)[-top_features:]
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, feature_idx in enumerate(top_feature_indices):
            if i < len(axes):
                shap.dependence_plot(
                    feature_idx,
                    shap_values,
                    feature_names=feature_names,
                    ax=axes[i],
                    show=False
                )
                axes[i].set_title(f'Dependence Plot: {feature_names[feature_idx]}')
        
        # Hide unused subplots
        for i in range(len(top_feature_indices), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(f'SHAP Dependence Plots - {dataset_name.replace("_", " ").title()}')
        plt.tight_layout()
        
        # Save plot
        plt.savefig(f'reports/{dataset_name}_shap_dependence.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Saved dependence plots: reports/{dataset_name}_shap_dependence.png")
        
    def generate_feature_importance_comparison(self, dataset_name: str):
        """
        Compare SHAP feature importance with model feature importance.
        
        Args:
            dataset_name: Name of the dataset
        """
        if dataset_name not in self.shap_values:
            print(f"No SHAP values found for {dataset_name}")
            return
        
        print(f"⚖️ Generating Feature Importance Comparison for {dataset_name}...")
        
        shap_values = self.shap_values[dataset_name]
        feature_names = self.feature_names[dataset_name]
        
        # Calculate SHAP feature importance
        shap_importance = np.abs(shap_values).mean(0)
        
        # Create comparison plot
        plt.figure(figsize=(12, 8))
        
        # Get top 15 features
        top_indices = np.argsort(shap_importance)[-15:]
        top_features = [feature_names[i] for i in top_indices]
        top_importance = shap_importance[top_indices]
        
        # Create horizontal bar plot
        y_pos = np.arange(len(top_features))
        plt.barh(y_pos, top_importance)
        plt.yticks(y_pos, top_features)
        plt.xlabel('Mean |SHAP Value|')
        plt.title(f'SHAP Feature Importance - {dataset_name.replace("_", " ").title()}')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, v in enumerate(top_importance):
            plt.text(v + 0.001, i, f'{v:.3f}', va='center')
        
        plt.tight_layout()
        
        # Save plot
        plt.savefig(f'reports/{dataset_name}_shap_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Saved importance comparison: reports/{dataset_name}_shap_importance.png")
        
        return pd.DataFrame({
            'feature': top_features,
            'shap_importance': top_importance
        }).sort_values('shap_importance', ascending=False)
        
    def analyze_fraud_drivers(self, dataset_name: str) -> Dict[str, Any]:
        """
        Analyze key drivers of fraud based on SHAP values.
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with fraud driver analysis
        """
        if dataset_name not in self.shap_values:
            print(f"No SHAP values found for {dataset_name}")
            return {}
        
        print(f"🔍 Analyzing Fraud Drivers for {dataset_name}...")
        
        shap_values = self.shap_values[dataset_name]
        feature_names = self.feature_names[dataset_name]
        
        # Calculate feature importance
        mean_shap_values = np.abs(shap_values).mean(0)
        
        # Get top 10 features
        top_indices = np.argsort(mean_shap_values)[-10:]
        top_features = [feature_names[i] for i in top_indices]
        top_importance = mean_shap_values[top_indices]
        
        # Analyze feature effects (positive vs negative)
        feature_effects = {}
        for i, feature_idx in enumerate(top_indices):
            feature_name = feature_names[feature_idx]
            shap_values_for_feature = shap_values[:, feature_idx]
            
            # Calculate positive and negative effects
            positive_effect = np.mean(shap_values_for_feature[shap_values_for_feature > 0])
            negative_effect = np.mean(shap_values_for_feature[shap_values_for_feature < 0])
            
            feature_effects[feature_name] = {
                'importance': top_importance[i],
                'positive_effect': positive_effect,
                'negative_effect': negative_effect,
                'overall_effect': np.mean(shap_values_for_feature)
            }
        
        # Create analysis summary
        analysis = {
            'top_features': top_features,
            'feature_importance': top_importance,
            'feature_effects': feature_effects,
            'summary': self._generate_fraud_driver_summary(feature_effects)
        }
        
        return analysis
    
    def _generate_fraud_driver_summary(self, feature_effects: Dict[str, Any]) -> str:
        """
        Generate summary of fraud drivers.
        
        Args:
            feature_effects: Dictionary with feature effects
            
        Returns:
            Summary string
        """
        summary = "🔍 Key Fraud Drivers Analysis:\n\n"
        
        # Sort features by importance
        sorted_features = sorted(feature_effects.items(), 
                               key=lambda x: x[1]['importance'], 
                               reverse=True)
        
        for i, (feature, effects) in enumerate(sorted_features[:5]):
            summary += f"{i+1}. **{feature}** (Importance: {effects['importance']:.3f})\n"
            summary += f"   - Overall Effect: {effects['overall_effect']:.3f}\n"
            summary += f"   - Positive Effect: {effects['positive_effect']:.3f}\n"
            summary += f"   - Negative Effect: {effects['negative_effect']:.3f}\n\n"
        
        return summary
    
    def save_explainability_report(self, dataset_name: str, analysis: Dict[str, Any]):
        """
        Save explainability analysis report.
        
        Args:
            dataset_name: Name of the dataset
            analysis: Analysis results
        """
        import json
        
        # Save analysis to JSON
        report_file = f'reports/{dataset_name}_shap_analysis.json'
        with open(report_file, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        print(f"💾 Saved explainability report: {report_file}")
        
        # Save summary to text file
        summary_file = f'reports/{dataset_name}_fraud_drivers_summary.txt'
        with open(summary_file, 'w') as f:
            f.write(analysis['summary'])
        
        print(f"💾 Saved fraud drivers summary: {summary_file}") 