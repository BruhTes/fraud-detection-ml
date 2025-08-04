"""
Data preprocessing module for fraud detection project.
Handles data cleaning, missing values, and data type corrections.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Data preprocessor class for fraud detection datasets."""
    
    def __init__(self):
        """Initialize DataPreprocessor."""
        self.preprocessing_info = {}
    
    def clean_fraud_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean e-commerce fraud data.
        
        Args:
            df: Raw fraud data DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("🧹 Cleaning Fraud Data...")
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Convert datetime columns
        df_clean['signup_time'] = pd.to_datetime(df_clean['signup_time'])
        df_clean['purchase_time'] = pd.to_datetime(df_clean['purchase_time'])
        
        # Convert categorical columns
        df_clean['sex'] = df_clean['sex'].astype('category')
        df_clean['source'] = df_clean['source'].astype('category')
        df_clean['browser'] = df_clean['browser'].astype('category')
        
        # Convert numeric columns
        df_clean['age'] = pd.to_numeric(df_clean['age'], errors='coerce')
        df_clean['purchase_value'] = pd.to_numeric(df_clean['purchase_value'], errors='coerce')
        
        # Remove duplicates
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        removed_duplicates = initial_rows - len(df_clean)
        
        # Handle missing values
        missing_info = self._handle_missing_values(df_clean)
        
        # Store preprocessing info
        self.preprocessing_info['fraud_data'] = {
            'initial_shape': df.shape,
            'final_shape': df_clean.shape,
            'removed_duplicates': removed_duplicates,
            'missing_values_handled': missing_info
        }
        
        print(f"Fraud data cleaned: {df.shape} → {df_clean.shape}")
        return df_clean
    
    def clean_ip_country_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean IP address to country mapping data.
        
        Args:
            df: Raw IP country data DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("Cleaning IP Country Data...")
        
        df_clean = df.copy()
        
        # Convert IP addresses to numeric
        df_clean['lower_bound_ip_address'] = pd.to_numeric(df_clean['lower_bound_ip_address'], errors='coerce')
        df_clean['upper_bound_ip_address'] = pd.to_numeric(df_clean['upper_bound_ip_address'], errors='coerce')
        
        # Convert country to category
        df_clean['country'] = df_clean['country'].astype('category')
        
        # Remove duplicates
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        removed_duplicates = initial_rows - len(df_clean)
        
        # Handle missing values
        missing_info = self._handle_missing_values(df_clean)
        
        # Store preprocessing info
        self.preprocessing_info['ip_country_data'] = {
            'initial_shape': df.shape,
            'final_shape': df_clean.shape,
            'removed_duplicates': removed_duplicates,
            'missing_values_handled': missing_info
        }
        
        print(f"IP country data cleaned: {df.shape} → {df_clean.shape}")
        return df_clean
    
    def clean_creditcard_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean credit card fraud data.
        
        Args:
            df: Raw credit card data DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("🧹 Cleaning Credit Card Data...")
        
        df_clean = df.copy()
        
        # Convert numeric columns
        numeric_columns = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
        for col in numeric_columns:
            if col in df_clean.columns:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        # Convert class to category
        df_clean['Class'] = df_clean['Class'].astype('category')
        
        # Remove duplicates
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        removed_duplicates = initial_rows - len(df_clean)
        
        # Handle missing values
        missing_info = self._handle_missing_values(df_clean)
        
        # Store preprocessing info
        self.preprocessing_info['creditcard_data'] = {
            'initial_shape': df.shape,
            'final_shape': df_clean.shape,
            'removed_duplicates': removed_duplicates,
            'missing_values_handled': missing_info
        }
        
        print(f"Credit card data cleaned: {df.shape} → {df_clean.shape}")
        return df_clean
    
    def _handle_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Handle missing values in DataFrame.
        
        Args:
            df: DataFrame to process
            
        Returns:
            Dictionary with missing value handling information
        """
        missing_info = {}
        
        for column in df.columns:
            missing_count = df[column].isnull().sum()
            if missing_count > 0:
                missing_percentage = (missing_count / len(df)) * 100
                missing_info[column] = {
                    'count': missing_count,
                    'percentage': missing_percentage
                }
                
                # Handle missing values based on data type
                if df[column].dtype == 'object' or df[column].dtype.name == 'category':
                    # For categorical data, fill with mode
                    mode_value = df[column].mode()[0] if not df[column].mode().empty else 'Unknown'
                    df[column] = df[column].fillna(mode_value)
                elif df[column].dtype in ['int64', 'float64']:
                    # For numeric data, fill with median
                    median_value = df[column].median()
                    df[column] = df[column].fillna(median_value)
        
        return missing_info
    
    def merge_fraud_with_ip_data(self, fraud_df: pd.DataFrame, ip_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge fraud data with IP country data.
        
        Args:
            fraud_df: Cleaned fraud data
            ip_df: Cleaned IP country data
            
        Returns:
            Merged DataFrame
        """
        print("Merging Fraud Data with IP Country Data...")
        
        # Convert IP addresses to integer for matching
        fraud_df['ip_address_int'] = fraud_df['ip_address'].apply(self._ip_to_int)
        
        # Create a copy for merging
        merged_df = fraud_df.copy()
        
        # Add country column
        merged_df['country'] = merged_df['ip_address_int'].apply(
            lambda ip: self._find_country_for_ip(ip, ip_df)
        )
        
        # Convert country to category
        merged_df['country'] = merged_df['country'].astype('category')
        
        # Drop the temporary IP integer column
        merged_df = merged_df.drop('ip_address_int', axis=1)
        
        print(f"Data merged successfully. Added country information.")
        return merged_df
    
    def _ip_to_int(self, ip_address: str) -> int:
        """
        Convert IP address string to integer.
        
        Args:
            ip_address: IP address string
            
        Returns:
            Integer representation of IP address
        """
        try:
            parts = ip_address.split('.')
            return sum(int(part) << (24 - 8 * i) for i, part in enumerate(parts))
        except:
            return 0
    
    def _find_country_for_ip(self, ip_int: int, ip_df: pd.DataFrame) -> str:
        """
        Find country for given IP address.
        
        Args:
            ip_int: Integer representation of IP address
            ip_df: IP country mapping DataFrame
            
        Returns:
            Country name or 'Unknown'
        """
        try:
            # Find the range that contains the IP
            mask = (ip_df['lower_bound_ip_address'] <= ip_int) & (ip_df['upper_bound_ip_address'] >= ip_int)
            matching_countries = ip_df.loc[mask, 'country']
            
            if not matching_countries.empty:
                return matching_countries.iloc[0]
            else:
                return 'Unknown'
        except:
            return 'Unknown'
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """
        Get summary of preprocessing operations.
        
        Returns:
            Dictionary with preprocessing summary
        """
        return self.preprocessing_info
    
    def print_preprocessing_summary(self):
        """Print summary of preprocessing operations."""
        print("\n" + "=" * 60)
        print("PREPROCESSING SUMMARY")
        print("=" * 60)
        
        for dataset_name, info in self.preprocessing_info.items():
            print(f"\n{dataset_name.upper().replace('_', ' ')}:")
            print(f"   Initial shape: {info['initial_shape']}")
            print(f"   Final shape: {info['final_shape']}")
            print(f"   Removed duplicates: {info['removed_duplicates']}")
            
            if info['missing_values_handled']:
                print("   Missing values handled:")
                for col, missing_info in info['missing_values_handled'].items():
                    print(f"     {col}: {missing_info['count']} ({missing_info['percentage']:.2f}%)")
        
        print("\n" + "=" * 60) 