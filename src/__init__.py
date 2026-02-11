"""
Package initialization for fraud detection system.

This makes our src folder a proper Python package.
"""

# Version info
__version__ = "1.0.0"
__author__ = "Fraud Detection Team"

# Make key classes easily importable
from .data_generator import DataGenerator
from .feature_engineer import FeatureEngineer
from .model_trainer import AnomalyDetector
from .evaluator import Evaluator

__all__ = ['DataGenerator', 'FeatureEngineer', 'AnomalyDetector', 'Evaluator']
