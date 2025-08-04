"""
Data preparation module for Task 2: Model Building and Training.
Handles feature-target separation, train-test split, and data encoding.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class DataPreparation:
    """Data preparation class for model training."""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize DataPreparation.
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.preprocessors = {}
        self.feature_names = {}
        
    def prepare_fraud_data(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Prepare fraud data for modeling.
        
        Args:
            df: Processed fraud data DataFrame
            test_size: Proportion of data for testing
            
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        print("🔧 Preparing Fraud Data for Modeling...")
        
        # Separate features and target
        target_col = 'class'
        feature_cols = [col for col in df.columns if col != target_col]
        
        X = df[feature_cols]
        y = df[target_col]
        
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['category', 'object']).columns.tolist()
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        print(f"   Features: {len(feature_cols)} total")
        print(f"   Categorical: {len(categorical_cols)}")
        print(f"   Numerical: {len(numerical_cols)}")
        
        # Create preprocessing pipeline
        preprocessor = self._create_preprocessor(categorical_cols, numerical_cols)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Fit and transform training data
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        # Get feature names after preprocessing
        feature_names = self._get_feature_names(preprocessor, categorical_cols, numerical_cols)
        
        # Store preprocessor for later use
        self.preprocessors['fraud'] = preprocessor
        self.feature_names['fraud'] = feature_names
        
        print(f"✅ Fraud data prepared: {X_train_processed.shape[0]} train, {X_test_processed.shape[0]} test")
        print(f"   Final features: {X_train_processed.shape[1]}")
        
        return X_train_processed, X_test_processed, y_train, y_test, feature_names
    
    def prepare_creditcard_data(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Prepare credit card data for modeling.
        
        Args:
            df: Processed credit card data DataFrame
            test_size: Proportion of data for testing
            
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        print("🔧 Preparing Credit Card Data for Modeling...")
        
        # Separate features and target
        target_col = 'Class'
        feature_cols = [col for col in df.columns if col != target_col]
        
        X = df[feature_cols]
        y = df[target_col]
        
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['category', 'object']).columns.tolist()
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        print(f"   Features: {len(feature_cols)} total")
        print(f"   Categorical: {len(categorical_cols)}")
        print(f"   Numerical: {len(numerical_cols)}")
        
        # Create preprocessing pipeline
        preprocessor = self._create_preprocessor(categorical_cols, numerical_cols)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Fit and transform training data
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        # Get feature names after preprocessing
        feature_names = self._get_feature_names(preprocessor, categorical_cols, numerical_cols)
        
        # Store preprocessor for later use
        self.preprocessors['creditcard'] = preprocessor
        self.feature_names['creditcard'] = feature_names
        
        print(f"✅ Credit card data prepared: {X_train_processed.shape[0]} train, {X_test_processed.shape[0]} test")
        print(f"   Final features: {X_train_processed.shape[1]}")
        
        return X_train_processed, X_test_processed, y_train, y_test, feature_names
    
    def _create_preprocessor(self, categorical_cols: List[str], numerical_cols: List[str]) -> ColumnTransformer:
        """
        Create preprocessing pipeline.
        
        Args:
            categorical_cols: List of categorical column names
            numerical_cols: List of numerical column names
            
        Returns:
            ColumnTransformer with preprocessing steps
        """
        # Numerical preprocessing
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical preprocessing
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('encoder', LabelEncoder())
        ])
        
        # Combine transformers
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_cols),
                ('cat', categorical_transformer, categorical_cols)
            ],
            remainder='drop'
        )
        
        return preprocessor
    
    def _get_feature_names(self, preprocessor: ColumnTransformer, categorical_cols: List[str], numerical_cols: List[str]) -> List[str]:
        """
        Get feature names after preprocessing.
        
        Args:
            preprocessor: Fitted ColumnTransformer
            categorical_cols: Original categorical column names
            numerical_cols: Original numerical column names
            
        Returns:
            List of feature names after preprocessing
        """
        feature_names = []
        
        # Add numerical features
        feature_names.extend(numerical_cols)
        
        # Add categorical features (after encoding)
        for col in categorical_cols:
            feature_names.append(f"{col}_encoded")
        
        return feature_names
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """
        Get summary of preprocessing operations.
        
        Returns:
            Dictionary with preprocessing summary
        """
        summary = {}
        
        for dataset_name, preprocessor in self.preprocessors.items():
            summary[dataset_name] = {
                'preprocessor': preprocessor,
                'feature_names': self.feature_names.get(dataset_name, [])
            }
        
        return summary 