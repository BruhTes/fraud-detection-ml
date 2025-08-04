"""
Feature engineering module for fraud detection project.
Creates time-based features, transaction frequency, and other engineered features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Feature engineer class for fraud detection datasets."""
    
    def __init__(self):
        """Initialize FeatureEngineer."""
        self.feature_info = {}
    
    def engineer_fraud_data_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features for e-commerce fraud data.
        
        Args:
            df: Cleaned fraud data DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        print("🔧 Engineering features for Fraud Data...")
        
        df_features = df.copy()
        
        # Time-based features
        df_features = self._add_time_features(df_features)
        
        # Transaction features
        df_features = self._add_transaction_features(df_features)
        
        # User behavior features
        df_features = self._add_user_behavior_features(df_features)
        
        # Device and browser features
        df_features = self._add_device_browser_features(df_features)
        
        # Geographic features
        df_features = self._add_geographic_features(df_features)
        
        print(f"Features engineered for Fraud Data. Shape: {df_features.shape}")
        return df_features
    
    def engineer_creditcard_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features for credit card fraud data.
        
        Args:
            df: Cleaned credit card data DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        print("🔧 Engineering features for Credit Card Data...")
        
        df_features = df.copy()
        
        # Time-based features
        df_features = self._add_creditcard_time_features(df_features)
        
        # Amount-based features
        df_features = self._add_amount_features(df_features)
        
        # Statistical features from V1-V28
        df_features = self._add_statistical_features(df_features)
        
        print(f"Features engineered for Credit Card Data. Shape: {df_features.shape}")
        return df_features
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features to fraud data."""
        # Extract time components
        df['hour_of_day'] = df['purchase_time'].dt.hour
        df['day_of_week'] = df['purchase_time'].dt.dayofweek
        df['day_of_month'] = df['purchase_time'].dt.day
        df['month'] = df['purchase_time'].dt.month
        df['year'] = df['purchase_time'].dt.year
        
        # Time since signup
        df['time_since_signup'] = (df['purchase_time'] - df['signup_time']).dt.total_seconds() / 3600  # hours
        
        # Time of day categories
        df['is_night'] = (df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)
        df['is_weekend'] = df['day_of_week'].isin([5, 6])  # Saturday, Sunday
        
        # Rush hour indicator
        df['is_rush_hour'] = df['hour_of_day'].isin([7, 8, 9, 17, 18, 19])
        
        return df
    
    def _add_transaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add transaction-based features."""
        # Purchase value categories
        df['purchase_value_category'] = pd.cut(
            df['purchase_value'], 
            bins=[0, 10, 50, 100, 500, 1000, float('inf')],
            labels=['Very Low', 'Low', 'Medium', 'High', 'Very High', 'Extreme']
        )
        
        # High value transaction flag
        df['is_high_value'] = df['purchase_value'] > 100
        
        # Round amount indicator (potential fraud indicator)
        df['is_round_amount'] = (df['purchase_value'] % 100 == 0) | (df['purchase_value'] % 50 == 0)
        
        return df
    
    def _add_user_behavior_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add user behavior features."""
        # Age categories
        df['age_category'] = pd.cut(
            df['age'],
            bins=[0, 18, 25, 35, 50, 65, float('inf')],
            labels=['Teen', 'Young Adult', 'Adult', 'Middle Age', 'Senior', 'Elderly']
        )
        
        # Gender-specific features
        df['is_male'] = (df['sex'] == 'M').astype(int)
        
        return df
    
    def _add_device_browser_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add device and browser features."""
        # Browser popularity
        browser_counts = df['browser'].value_counts()
        df['browser_popularity'] = df['browser'].map(browser_counts)
        
        # Source popularity
        source_counts = df['source'].value_counts()
        df['source_popularity'] = df['source'].map(source_counts)
        
        # Device uniqueness (how many transactions per device)
        device_counts = df['device_id'].value_counts()
        df['device_transaction_count'] = df['device_id'].map(device_counts)
        
        # Rare browser indicator
        df['is_rare_browser'] = (df['browser_popularity'] < 100).astype(int)
        
        return df
    
    def _add_geographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add geographic features."""
        if 'country' in df.columns:
            # Country popularity
            country_counts = df['country'].value_counts()
            df['country_popularity'] = df['country'].map(country_counts)
            
            # Rare country indicator
            df['is_rare_country'] = (df['country_popularity'] < 50).astype(int)
            
            # Unknown country indicator
            df['is_unknown_country'] = (df['country'] == 'Unknown').astype(int)
        
        return df
    
    def _add_creditcard_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features for credit card data."""
        # Convert time to datetime-like features
        df['time_hour'] = (df['Time'] // 3600) % 24
        df['time_day'] = (df['Time'] // 86400) % 7  # 0=Monday, 6=Sunday
        
        # Time of day categories
        df['is_night'] = (df['time_hour'] >= 22) | (df['time_hour'] <= 6)
        df['is_weekend'] = df['time_day'].isin([5, 6])  # Saturday, Sunday
        df['is_rush_hour'] = df['time_hour'].isin([7, 8, 9, 17, 18, 19])
        
        return df
    
    def _add_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add amount-based features for credit card data."""
        # Amount categories
        df['amount_category'] = pd.cut(
            df['Amount'],
            bins=[0, 10, 50, 100, 500, 1000, float('inf')],
            labels=['Very Low', 'Low', 'Medium', 'High', 'Very High', 'Extreme']
        )
        
        # High value transaction flag
        df['is_high_value'] = df['Amount'] > 100
        
        # Round amount indicator
        df['is_round_amount'] = (df['Amount'] % 100 == 0) | (df['Amount'] % 50 == 0)
        
        # Amount statistics
        df['amount_log'] = np.log1p(df['Amount'])
        
        return df
    
    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add statistical features from V1-V28 columns."""
        v_columns = [f'V{i}' for i in range(1, 29)]
        
        # Check if V columns exist
        existing_v_columns = [col for col in v_columns if col in df.columns]
        
        if existing_v_columns:
            # Statistical aggregations
            df['v_mean'] = df[existing_v_columns].mean(axis=1)
            df['v_std'] = df[existing_v_columns].std(axis=1)
            df['v_max'] = df[existing_v_columns].max(axis=1)
            df['v_min'] = df[existing_v_columns].min(axis=1)
            df['v_range'] = df['v_max'] - df['v_min']
            
            # Count of extreme values
            df['v_extreme_count'] = (df[existing_v_columns].abs() > 3).sum(axis=1)
            
            # Sum of absolute values
            df['v_abs_sum'] = df[existing_v_columns].abs().sum(axis=1)
        
        return df
    
    def get_feature_summary(self) -> Dict[str, Any]:
        """
        Get summary of engineered features.
        
        Returns:
            Dictionary with feature engineering summary
        """
        return self.feature_info
    
    def print_feature_summary(self):
        """Print summary of engineered features."""
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING SUMMARY")
        print("=" * 60)
        
        for dataset_name, info in self.feature_info.items():
            print(f"\n🔧 {dataset_name.upper().replace('_', ' ')}:")
            print(f"   Original features: {info['original_features']}")
            print(f"   New features added: {info['new_features']}")
            print(f"   Total features: {info['total_features']}")
            
            if info['feature_categories']:
                print("   Feature categories:")
                for category, count in info['feature_categories'].items():
                    print(f"     {category}: {count}")
        
        print("\n" + "=" * 60) 