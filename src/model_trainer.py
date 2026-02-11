"""
Model Training Module

This is where the actual machine learning happens. We train models to
spot fraudulent transactions without needing labeled fraud examples in training.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.pipeline import Pipeline


class AnomalyDetector:
    """
    Trains unsupervised anomaly detection models.
    
    We use two different algorithms:
    1. IsolationForest - Think of it like a "weirdo detector" using decision trees
    2. One-Class SVM - Draws a boundary around "normal" data
    
    Both learn what "normal" looks like, then flag anything that doesn't fit.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the detector.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.best_if_model = None
        self.best_svm_model = None
        print("[AnomalyDetector] Initialized with random_state={}".format(random_state))
        
    def train_isolation_forest(self, X_train, tune_hyperparameters=True):
        """
        Train an Isolation Forest model.
        
        This algorithm works by randomly splitting the data many times.
        Anomalies are easier to "isolate" than normal points, so they end up
        with shorter paths through the random trees.
        
        Args:
            X_train: Training features (normal transactions only)
            tune_hyperparameters: Whether to try different parameter combinations
            
        Returns:
            Trained pipeline (scaler + model)
        """
        print("\n" + "="*60)
        print("TRAINING ISOLATION FOREST")
        print("="*60)
        
        if tune_hyperparameters:
            print("Testing different parameter combinations...")
            print("(This is like trying different 'flavors' of the model to see what works best)\n")
            
            best_pipeline = None
            best_score = -np.inf
            best_params = {}
            
            # Parameter grid - things we want to test
            param_grid = {
                'contamination': [0.03, 0.05, 0.07],  # Expected fraud rate
                'n_estimators': [100, 150],            # Number of trees
                'max_samples': [256, 'auto']           # Samples per tree
            }
            
            n_tested = 0
            print("Testing combinations:")
            
            # Try all combinations
            for contamination in param_grid['contamination']:
                for n_estimators in param_grid['n_estimators']:
                    for max_samples in param_grid['max_samples']:
                        # Build pipeline: scaling + model
                        # RobustScaler handles outliers better than StandardScaler
                        pipeline = Pipeline([
                            ('scaler', RobustScaler()),
                            ('model', IsolationForest(
                                contamination=contamination,
                                n_estimators=n_estimators,
                                max_samples=max_samples,
                                random_state=self.random_state,
                                n_jobs=-1  # Use all CPU cores
                            ))
                        ])
                        
                        # Train it
                        pipeline.fit(X_train)
                        
                        # Evaluate based on score variance
                        # (Higher variance = model is more decisive about anomalies)
                        scores = pipeline.decision_function(X_train)
                        score_var = np.var(scores)
                        
                        if score_var > best_score:
                            best_score = score_var
                            best_pipeline = pipeline
                            best_params = {
                                'contamination': contamination,
                                'n_estimators': n_estimators,
                                'max_samples': max_samples
                            }
                            print(f"  -> New best! contamination={contamination}, n_estimators={n_estimators}, max_samples={max_samples}")
                        
                        n_tested += 1
            
            self.best_if_model = best_pipeline
            print(f"\nDone: Tested {n_tested} combinations")
            print(f"Done: Best parameters: {best_params}")
        else:
            # Just use default settings
            print("Using default parameters (skipping hyperparameter tuning)...")
            pipeline = Pipeline([
                ('scaler', RobustScaler()),
                ('model', IsolationForest(
                    contamination=0.05,
                    n_estimators=100,
                    random_state=self.random_state,
                    n_jobs=-1
                ))
            ])
            
            pipeline.fit(X_train)
            self.best_if_model = pipeline
        
        print(f"Done: Model trained on {len(X_train):,} samples")
        print("="*60 + "\n")
        
        return self.best_if_model
    
    def train_ocsvm(self, X_train, tune_hyperparameters=True):
        """
        Train a One-Class SVM model.
        
        This draws a boundary around the "normal" data in feature space.
        Anything outside that boundary is flagged as anomalous.
        
        Args:
            X_train: Training features (normal transactions only)
            tune_hyperparameters: Whether to try different parameter combinations
            
        Returns:
            Trained pipeline (scaler + model)
        """
        print("\n" + "="*60)
        print("TRAINING ONE-CLASS SVM")
        print("="*60)
        
        if tune_hyperparameters:
            print("Testing different parameter combinations...\n")
            
            best_pipeline = None
            best_score = -np.inf
            best_params = {}
            
            # Parameter grid
            param_grid = {
                'nu': [0.03, 0.05, 0.07],           # Upper bound on fraction of anomalies
                'gamma': ['scale', 0.01, 0.1]       # Kernel coefficient
            }
            
            n_tested = 0
            print("Testing combinations:")
            
            for nu in param_grid['nu']:
                for gamma in param_grid['gamma']:
                    pipeline = Pipeline([
                        ('scaler', RobustScaler()),
                        ('model', OneClassSVM(
                            kernel='rbf',  # Radial basis function kernel
                            nu=nu,
                            gamma=gamma
                        ))
                    ])
                    
                    pipeline.fit(X_train)
                    
                    # Evaluate
                    scores = pipeline.decision_function(X_train)
                    score_var = np.var(scores)
                    
                    if score_var > best_score:
                        best_score = score_var
                        best_pipeline = pipeline
                        best_params = {'nu': nu, 'gamma': gamma}
                        print(f"  -> New best! nu={nu}, gamma={gamma}")
                    
                    n_tested += 1
            
            self.best_svm_model = best_pipeline
            print(f"\nDone: Tested {n_tested} combinations")
            print(f"Done: Best parameters: {best_params}")
        else:
            print("Using default parameters...")
            pipeline = Pipeline([
                ('scaler', RobustScaler()),
                ('model', OneClassSVM(kernel='rbf', nu=0.05))
            ])
            
            pipeline.fit(X_train)
            self.best_svm_model = pipeline
        
        print(f"Done: Model trained on {len(X_train):,} samples")
        print("="*60 + "\n")
        
        return self.best_svm_model


if __name__ == "__main__":
    print("Testing AnomalyDetector...\n")
    
    # Create some dummy data for testing
    X_train = pd.DataFrame(np.random.randn(1000, 10))
    
    detector = AnomalyDetector()
    model = detector.train_isolation_forest(X_train, tune_hyperparameters=False)
    
    print("Done: Model training test successful!")
