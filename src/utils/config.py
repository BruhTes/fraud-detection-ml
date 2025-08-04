"""
Configuration utility module for the fraud detection project.
Handles loading and managing project settings from YAML files.
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration class to manage project settings."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to the configuration YAML file
        """
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing configuration file: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports nested keys with dots)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_data_path(self, dataset_type: str) -> str:
        """
        Get data path for specific dataset type.
        
        Args:
            dataset_type: Type of dataset ('raw' or 'processed')
            
        Returns:
            Path to the dataset directory
        """
        base_path = self.get('data.raw_data_path' if dataset_type == 'raw' else 'data.processed_data_path')
        return os.path.join(os.getcwd(), base_path)
    
    def get_model_params(self, model_name: str) -> Dict[str, Any]:
        """
        Get model parameters for specific model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary of model parameters
        """
        return self.get(f'models.{model_name}', {})
    
    def get_training_params(self) -> Dict[str, Any]:
        """Get training parameters."""
        return self.get('training', {})
    
    def get_sampling_params(self) -> Dict[str, Any]:
        """Get sampling parameters for handling class imbalance."""
        return self.get('sampling', {})
    
    def get_evaluation_metrics(self) -> list:
        """Get list of evaluation metrics."""
        return self.get('evaluation.metrics', [])
    
    def get_output_paths(self) -> Dict[str, str]:
        """Get output paths for models and reports."""
        return {
            'models': self.get('output.models_path', 'models/'),
            'reports': self.get('output.reports_path', 'reports/')
        }


def load_config(config_path: str = "config/config.yaml") -> Config:
    """
    Load configuration from file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Config object
    """
    return Config(config_path) 