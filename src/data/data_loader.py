"""
Data loader module for fraud detection project.
Handles loading and initial preprocessing of datasets.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """Data loader class for fraud detection datasets."""
    
    def __init__(self, data_path: str = "data/raw/"):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to raw data directory
        """
        self.data_path = data_path
        self.fraud_data = None
        self.ip_country_data = None
        self.creditcard_data = None
        
    def load_fraud_data(self) -> pd.DataFrame:
        """
        Load e-commerce fraud data.
        
        Returns:
            DataFrame containing fraud data
        """
        file_path = os.path.join(self.data_path, "Fraud_Data.csv")
        try:
            self.fraud_data = pd.read_csv(file_path)
            print(f"Loaded Fraud_Data.csv: {self.fraud_data.shape}")
            return self.fraud_data
        except FileNotFoundError:
            raise FileNotFoundError(f"Fraud_Data.csv not found at {file_path}")
    
    def load_ip_country_data(self) -> pd.DataFrame:
        """
        Load IP address to country mapping data.
        
        Returns:
            DataFrame containing IP to country mapping
        """
        file_path = os.path.join(self.data_path, "IpAddress_to_Country.csv")
        try:
            self.ip_country_data = pd.read_csv(file_path)
            print(f"Loaded IpAddress_to_Country.csv: {self.ip_country_data.shape}")
            return self.ip_country_data
        except FileNotFoundError:
            raise FileNotFoundError(f"IpAddress_to_Country.csv not found at {file_path}")
    
    def load_creditcard_data(self) -> pd.DataFrame:
        """
        Load credit card fraud data.
        
        Returns:
            DataFrame containing credit card data
        """
        file_path = os.path.join(self.data_path, "creditcard.csv")
        try:
            self.creditcard_data = pd.read_csv(file_path)
            print(f"Loaded creditcard.csv: {self.creditcard_data.shape}")
            return self.creditcard_data
        except FileNotFoundError:
            raise FileNotFoundError(f"creditcard.csv not found at {file_path}")
    
    def load_all_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all datasets.
        
        Returns:
            Tuple of (fraud_data, ip_country_data, creditcard_data)
        """
        fraud_data = self.load_fraud_data()
        ip_country_data = self.load_ip_country_data()
        creditcard_data = self.load_creditcard_data()
        
        return fraud_data, ip_country_data, creditcard_data
    
    def get_data_info(self) -> Dict[str, Any]:
        """
        Get information about loaded datasets.
        
        Returns:
            Dictionary containing dataset information
        """
        info = {}
        
        if self.fraud_data is not None:
            info['fraud_data'] = {
                'shape': self.fraud_data.shape,
                'columns': list(self.fraud_data.columns),
                'dtypes': self.fraud_data.dtypes.to_dict(),
                'missing_values': self.fraud_data.isnull().sum().to_dict(),
                'duplicates': self.fraud_data.duplicated().sum()
            }
        
        if self.ip_country_data is not None:
            info['ip_country_data'] = {
                'shape': self.ip_country_data.shape,
                'columns': list(self.ip_country_data.columns),
                'dtypes': self.ip_country_data.dtypes.to_dict(),
                'missing_values': self.ip_country_data.isnull().sum().to_dict(),
                'duplicates': self.ip_country_data.duplicated().sum()
            }
        
        if self.creditcard_data is not None:
            info['creditcard_data'] = {
                'shape': self.creditcard_data.shape,
                'columns': list(self.creditcard_data.columns),
                'dtypes': self.creditcard_data.dtypes.to_dict(),
                'missing_values': self.creditcard_data.isnull().sum().to_dict(),
                'duplicates': self.creditcard_data.duplicated().sum()
            }
        
        return info
    
    def print_data_summary(self):
        """Print summary information about loaded datasets."""
        info = self.get_data_info()
        
        print("=" * 60)
        print("DATASET SUMMARY")
        print("=" * 60)
        
        for dataset_name, dataset_info in info.items():
            print(f"\n{dataset_name.upper().replace('_', ' ')}:")
            print(f"   Shape: {dataset_info['shape']}")
            print(f"   Columns: {len(dataset_info['columns'])}")
            print(f"   Missing values: {sum(dataset_info['missing_values'].values())}")
            print(f"   Duplicates: {dataset_info['duplicates']}")
            
            if dataset_info['missing_values']:
                print("   Missing values by column:")
                for col, missing in dataset_info['missing_values'].items():
                    if missing > 0:
                        print(f"     {col}: {missing}")
        
        print("\n" + "=" * 60) 