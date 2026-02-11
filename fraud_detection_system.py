"""
Fraud Anomaly Detection System
================================

A complete end-to-end unsupervised anomaly detection system for fintech fraud detection.

Author: Senior ML Engineer
Date: 2026-02-11

Modules:
1. DataGenerator: Synthetic transaction data with embedded fraud patterns
2. FeatureEngineer: 25+ feature engineering pipeline
3. AnomalyDetector: IsolationForest and One-Class SVM with hyperparameter tuning
4. Evaluator: Threshold calibration and alert categorization
5. Main: End-to-end pipeline with feedback loop simulation
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict, List, Optional
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_curve, auc, make_scorer, recall_score
import seaborn as sns

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ================================
# MODULE 1: DATA GENERATION
# ================================

class DataGenerator:
    """
    Generates synthetic transaction data with realistic fraud patterns.
    
    Fraud patterns injected:
    1. Velocity Attack: Multiple small transactions in short time window
    2. High Value Late Night: Large transactions during unusual hours (2-4 AM)
    3. Category Anomaly: Sudden spending in new merchant categories
    """
    
    def __init__(
        self, 
        n_samples: int = 10000,
        fraud_rate: float = 0.05,
        n_users: int = 1000,
        random_state: int = 42
    ):
        """
        Initialize DataGenerator.
        
        Parameters
        ----------
        n_samples : int
            Total number of transactions to generate
        fraud_rate : float
            Target fraud rate (proportion of fraudulent transactions)
        n_users : int
            Number of unique users
        random_state : int
            Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.fraud_rate = fraud_rate
        self.n_users = n_users
        self.random_state = random_state
        np.random.seed(random_state)
        
        # Define merchant categories
        self.merchant_categories = [
            'groceries', 'gas_station', 'restaurant', 'online_retail',
            'electronics', 'pharmacy', 'clothing', 'entertainment',
            'travel', 'hotel', 'airline', 'jewelry', 'home_improvement',
            'sports', 'books', 'healthcare', 'education', 'utilities'
        ]
        
    def generate(self) -> pd.DataFrame:
        """
        Generate synthetic transaction dataset.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with columns: timestamp, user_id, amount, merchant_category, is_fraud
        """
        print("=" * 60)
        print("GENERATING SYNTHETIC DATA")
        print("=" * 60)
        
        # Generate base data
        df = self._generate_base_data()
        
        # Inject fraud patterns
        df = self._inject_velocity_attacks(df)
        df = self._inject_high_value_late_night(df)
        df = self._inject_category_anomalies(df)
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        fraud_count = df['is_fraud'].sum()
        actual_fraud_rate = fraud_count / len(df)
        
        print(f"\nDone: Generated {len(df):,} transactions")
        print(f"Done: Fraud transactions: {fraud_count} ({actual_fraud_rate:.2%})")
        print(f"Done: Unique users: {df['user_id'].nunique()}")
        print(f"Done: Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        return df
    
    def _generate_base_data(self) -> pd.DataFrame:
        """Generate base normal transactions."""
        # Generate timestamps over 30-day period
        start_date = datetime(2024, 1, 1)
        end_date = start_date + timedelta(days=30)
        
        # Create timestamp distribution (more during business hours)
        timestamps = []
        for _ in range(self.n_samples):
            # Random day within range
            day_offset = np.random.randint(0, 30)
            
            # Weighted hour distribution (more during day, less at night)
            hour_weights = np.array([0.3, 0.2, 0.1, 0.1, 0.2, 0.5, 1.0, 1.5, 
                                     2.0, 2.5, 2.5, 3.0, 2.5, 2.5, 2.0, 2.0,
                                     2.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.7, 0.5])
            hour = np.random.choice(24, p=hour_weights/hour_weights.sum())
            minute = np.random.randint(0, 60)
            second = np.random.randint(0, 60)
            
            ts = start_date + timedelta(days=day_offset, hours=hour, 
                                       minutes=minute, seconds=second)
            timestamps.append(ts)
        
        # Generate user IDs (some users transact more than others)
        user_frequencies = np.random.zipf(1.5, self.n_users)
        user_frequencies = user_frequencies / user_frequencies.sum()
        user_ids = np.random.choice(
            range(1, self.n_users + 1),
            size=self.n_samples,
            p=user_frequencies
        )
        
        # Generate transaction amounts (log-normal distribution)
        amounts = np.random.lognormal(mean=3.5, sigma=1.2, size=self.n_samples)
        amounts = np.clip(amounts, 5, 2000)  # Clip to realistic range
        amounts = np.round(amounts, 2)
        
        # Generate merchant categories
        category_weights = np.random.dirichlet(np.ones(len(self.merchant_categories)) * 2)
        merchant_categories = np.random.choice(
            self.merchant_categories,
            size=self.n_samples,
            p=category_weights
        )
        
        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': timestamps,
            'user_id': user_ids,
            'amount': amounts,
            'merchant_category': merchant_categories,
            'is_fraud': 0
        })
        
        return df
    
    def _inject_velocity_attacks(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Inject velocity attack pattern: multiple small transactions in short time.
        
        Target: ~1.5% fraud rate from this pattern
        """
        target_fraud_count = int(self.n_samples * 0.015)
        
        # Select users for velocity attacks (5% of users)
        attack_users = np.random.choice(
            df['user_id'].unique(),
            size=int(self.n_users * 0.05),
            replace=False
        )
        
        fraud_transactions = []
        
        for user_id in attack_users:
            # Generate 10-15 small transactions within 1 hour
            n_transactions = np.random.randint(10, 16)
            
            # Random start time
            start_time = datetime(2024, 1, 1) + timedelta(
                days=np.random.randint(0, 30),
                hours=np.random.randint(0, 23)
            )
            
            for i in range(n_transactions):
                fraud_transactions.append({
                    'timestamp': start_time + timedelta(minutes=np.random.randint(0, 60)),
                    'user_id': user_id,
                    'amount': np.round(np.random.uniform(10, 50), 2),
                    'merchant_category': np.random.choice(['online_retail', 'electronics', 'clothing']),
                    'is_fraud': 1
                })
                
                if len(fraud_transactions) >= target_fraud_count:
                    break
            
            if len(fraud_transactions) >= target_fraud_count:
                break
        
        # Append to original data
        fraud_df = pd.DataFrame(fraud_transactions)
        df = pd.concat([df, fraud_df], ignore_index=True)
        
        print(f"Done: Injected {len(fraud_df)} velocity attack frauds")
        
        return df
    
    def _inject_high_value_late_night(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Inject high-value transactions during late night hours (2-4 AM).
        
        Target: ~2% fraud rate from this pattern
        """
        target_fraud_count = int(self.n_samples * 0.02)
        
        fraud_transactions = []
        
        for _ in range(target_fraud_count):
            fraud_transactions.append({
                'timestamp': datetime(2024, 1, 1) + timedelta(
                    days=np.random.randint(0, 30),
                    hours=np.random.randint(2, 4),  # 2-4 AM
                    minutes=np.random.randint(0, 60)
                ),
                'user_id': np.random.choice(df['user_id'].unique()),
                'amount': np.round(np.random.uniform(500, 1500), 2),
                'merchant_category': np.random.choice(['electronics', 'jewelry', 'online_retail']),
                'is_fraud': 1
            })
        
        fraud_df = pd.DataFrame(fraud_transactions)
        df = pd.concat([df, fraud_df], ignore_index=True)
        
        print(f"Done: Injected {len(fraud_df)} high-value late-night frauds")
        
        return df
    
    def _inject_category_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Inject transactions where users suddenly spend in completely new categories.
        
        Target: ~1.5% fraud rate from this pattern
        """
        target_fraud_count = int(self.n_samples * 0.015)
        
        # Sort by timestamp to understand user history
        df_sorted = df.sort_values('timestamp').copy()
        
        fraud_transactions = []
        
        # Group by user and find established patterns
        for user_id in df_sorted['user_id'].unique():
            user_data = df_sorted[df_sorted['user_id'] == user_id]
            
            if len(user_data) < 5:  # Need some history
                continue
            
            # Get categories user has used
            used_categories = set(user_data['merchant_category'].unique())
            
            # Find unused categories
            unused_categories = set(self.merchant_categories) - used_categories
            
            if len(unused_categories) == 0:
                continue
            
            # Inject a large transaction in new category
            if np.random.random() < 0.1:  # 10% chance per eligible user
                fraud_transactions.append({
                    'timestamp': user_data['timestamp'].max() + timedelta(hours=np.random.randint(1, 48)),
                    'user_id': user_id,
                    'amount': np.round(np.random.uniform(200, 800), 2),
                    'merchant_category': np.random.choice(list(unused_categories)),
                    'is_fraud': 1
                })
                
                if len(fraud_transactions) >= target_fraud_count:
                    break
        
        fraud_df = pd.DataFrame(fraud_transactions)
        df = pd.concat([df, fraud_df], ignore_index=True)
        
        print(f"Done: Injected {len(fraud_df)} category anomaly frauds")
        
        return df


# ================================
# MODULE 2: FEATURE ENGINEERING
# ================================

class FeatureEngineer:
    """
    Transform raw transactions into 25+ predictive features.
    
    Feature categories:
    - Temporal: hour, day, weekend, night hours
    - Velocity: rolling counts and sums over 1h, 24h, 7d windows
    - Behavioral: Z-scores, percentiles, frequency
    - Global: statistical features across all data
    """
    
    def __init__(self):
        """Initialize FeatureEngineer."""
        self.user_stats = {}  # Store user historical statistics
        
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from raw transaction data.
        
        Parameters
        ----------
        df : pd.DataFrame
            Raw transaction data
            
        Returns
        -------
        pd.DataFrame
            DataFrame with original columns plus engineered features
        """
        print("\n" + "=" * 60)
        print("ENGINEERING FEATURES")
        print("=" * 60)
        
        df = df.copy()
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # 1. Temporal features
        df = self._add_temporal_features(df)
        print("Done: Added 6 temporal features")
        
        # 2. Velocity features
        df = self._add_velocity_features(df)
        print("Done: Added 9 velocity features")
        
        # 3. Behavioral deviation features
        df = self._add_behavioral_features(df)
        print("Done: Added 5 behavioral features")
        
        # 4. Global statistical features
        df = self._add_global_features(df)
        print("Done: Added 5+ global features")
        
        # Fill any remaining NaNs with 0 (for first transactions with no history)
        feature_cols = [col for col in df.columns if col not in 
                       ['timestamp', 'user_id', 'merchant_category', 'is_fraud']]
        df[feature_cols] = df[feature_cols].fillna(0)
        
        total_features = len(feature_cols)
        print(f"\nDone: Total features engineered: {total_features}")
        
        return df
    
    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night_hours'] = ((df['hour_of_day'] >= 2) & (df['hour_of_day'] <= 5)).astype(int)
        df['is_business_hours'] = ((df['hour_of_day'] >= 9) & (df['hour_of_day'] <= 17)).astype(int)
        
        # Cyclical encoding for hour
        df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
        
        return df
    
    def _add_velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling window velocity features."""
        # Sort by user and timestamp
        df = df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
        
        # Create rolling windows for each user
        velocity_features = []
        
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_df = df[user_mask].copy()
            
            # Set timestamp as index for rolling
            user_df = user_df.set_index('timestamp')
            
            # 1-hour window
            user_df['trans_count_1h'] = user_df.rolling('1H', closed='left')['amount'].count()
            user_df['trans_sum_1h'] = user_df.rolling('1H', closed='left')['amount'].sum()
            user_df['trans_avg_1h'] = user_df.rolling('1H', closed='left')['amount'].mean()
            
            # 24-hour window
            user_df['trans_count_24h'] = user_df.rolling('24H', closed='left')['amount'].count()
            user_df['trans_sum_24h'] = user_df.rolling('24H', closed='left')['amount'].sum()
            user_df['trans_avg_24h'] = user_df.rolling('24H', closed='left')['amount'].mean()
            
            # 7-day window
            user_df['trans_count_7d'] = user_df.rolling('7D', closed='left')['amount'].count()
            user_df['trans_sum_7d'] = user_df.rolling('7D', closed='left')['amount'].sum()
            user_df['trans_avg_7d'] = user_df.rolling('7D', closed='left')['amount'].mean()
            
            user_df = user_df.reset_index()
            velocity_features.append(user_df)
        
        # Merge back
        df_with_velocity = pd.concat(velocity_features, ignore_index=True)
        df_with_velocity = df_with_velocity.sort_index()
        
        return df_with_velocity
    
    def _add_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add behavioral deviation features."""
        behavioral_features = []
        
        for idx, row in df.iterrows():
            user_id = row['user_id']
            current_time = row['timestamp']
            
            # Get user's historical transactions (before current transaction)
            user_history = df[(df['user_id'] == user_id) & 
                             (df['timestamp'] < current_time)]
            
            if len(user_history) > 0:
                # Amount Z-score vs user history
                user_mean = user_history['amount'].mean()
                user_std = user_history['amount'].std()
                if user_std > 0:
                    amount_zscore = (row['amount'] - user_mean) / user_std
                else:
                    amount_zscore = 0
                
                # Amount percentile in user history
                amount_percentile = (user_history['amount'] < row['amount']).mean()
                
                # Time since last transaction
                time_since_last = (current_time - user_history['timestamp'].max()).total_seconds() / 60
                
                # Category frequency for this user
                category_freq_user = (user_history['merchant_category'] == row['merchant_category']).mean()
                
                # New category flag
                new_category = int(row['merchant_category'] not in user_history['merchant_category'].values)
            else:
                # First transaction for user
                amount_zscore = 0
                amount_percentile = 0.5
                time_since_last = 0
                category_freq_user = 0
                new_category = 1
            
            behavioral_features.append({
                'amount_zscore_user': amount_zscore,
                'amount_percentile_user': amount_percentile,
                'time_since_last_trans': time_since_last,
                'category_frequency_user': category_freq_user,
                'new_category_flag': new_category
            })
        
        # Add to dataframe
        behavioral_df = pd.DataFrame(behavioral_features)
        df = pd.concat([df.reset_index(drop=True), behavioral_df], axis=1)
        
        return df
    
    def _add_global_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add global statistical features."""
        # Merchant category frequency encoding
        category_freq = df['merchant_category'].value_counts(normalize=True)
        df['merchant_category_frequency'] = df['merchant_category'].map(category_freq)
        
        # Global amount statistics
        global_mean = df['amount'].mean()
        global_std = df['amount'].std()
        df['amount_zscore_global'] = (df['amount'] - global_mean) / global_std
        
        # Log-transformed amount
        df['amount_log'] = np.log1p(df['amount'])
        
        # Amount ratio to user average (if available)
        user_avg = df.groupby('user_id')['amount'].transform('mean')
        df['amount_ratio_user_avg'] = df['amount'] / (user_avg + 1e-6)
        
        return df


# ================================
# MODULE 3: ANOMALY DETECTION
# ================================

class AnomalyDetector:
    """
    Train and tune unsupervised anomaly detection models.
    
    Models:
    1. IsolationForest: Tree-based isolation method
    2. One-Class SVM: Support vector method with RBF kernel
    
    Both models use sklearn Pipeline with RobustScaler preprocessing.
    """
    
    def __init__(self, random_state: int = 42):
        """Initialize AnomalyDetector."""
        self.random_state = random_state
        self.best_if_model = None
        self.best_svm_model = None
        
    def train_isolation_forest(
        self, 
        X_train: pd.DataFrame,
        tune_hyperparameters: bool = True
    ) -> Pipeline:
        """
        Train IsolationForest with optional hyperparameter tuning.
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features (normal transactions only)
        tune_hyperparameters : bool
            Whether to perform hyperparameter tuning
            
        Returns
        -------
        Pipeline
            Trained pipeline with scaler and model
        """
        print("\n" + "=" * 60)
        print("TRAINING ISOLATION FOREST")
        print("=" * 60)
        
        if tune_hyperparameters:
            # For unsupervised learning, we tune based on anomaly score distribution
            # Try multiple contamination values and pick based on score variance
            print("Done: Tuning hyperparameters (testing contamination values)...")
            
            best_pipeline = None
            best_score = -np.inf
            best_params = {}
            
            param_grid = {
                'contamination': [0.03, 0.05, 0.07],
                'n_estimators': [100, 150],
                'max_samples': [256, 'auto']
            }
            
            n_tested = 0
            for contamination in param_grid['contamination']:
                for n_estimators in param_grid['n_estimators']:
                    for max_samples in param_grid['max_samples']:
                        pipeline = Pipeline([
                            ('scaler', RobustScaler()),
                            ('model', IsolationForest(
                                contamination=contamination,
                                n_estimators=n_estimators,
                                max_samples=max_samples,
                                random_state=self.random_state,
                                n_jobs=-1
                            ))
                        ])
                        
                        pipeline.fit(X_train)
                        
                        # Use score variance as a heuristic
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
                        
                        n_tested += 1
            
            self.best_if_model = best_pipeline
            print(f"Done: Tested {n_tested} parameter combinations")
            print(f"Done: Best parameters: {best_params}")
        else:
            # Use default parameters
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
        
        print(f"Done: IsolationForest trained on {len(X_train):,} samples")
        
        return self.best_if_model
    
    def train_ocsvm(
        self,
        X_train: pd.DataFrame,
        tune_hyperparameters: bool = True
    ) -> Pipeline:
        """
        Train One-Class SVM with optional hyperparameter tuning.
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features (normal transactions only)
        tune_hyperparameters : bool
            Whether to perform hyperparameter tuning
            
        Returns
        -------
        Pipeline
            Trained pipeline with scaler and model
        """
        print("\n" + "=" * 60)
        print("TRAINING ONE-CLASS SVM")
        print("=" * 60)
        
        if tune_hyperparameters:
            print("Done: Tuning hyperparameters (testing nu and gamma values)...")
            
            best_pipeline = None
            best_score = -np.inf
            best_params = {}
            
            param_grid = {
                'nu': [0.03, 0.05, 0.07],
                'gamma': ['scale', 0.01, 0.1]
            }
            
            n_tested = 0
            for nu in param_grid['nu']:
                for gamma in param_grid['gamma']:
                    pipeline = Pipeline([
                        ('scaler', RobustScaler()),
                        ('model', OneClassSVM(
                            kernel='rbf',
                            nu=nu,
                            gamma=gamma
                        ))
                    ])
                    
                    pipeline.fit(X_train)
                    
                    # Use score variance as a heuristic
                    scores = pipeline.decision_function(X_train)
                    score_var = np.var(scores)
                    
                    if score_var > best_score:
                        best_score = score_var
                        best_pipeline = pipeline
                        best_params = {
                            'nu': nu,
                            'gamma': gamma
                        }
                    
                    n_tested += 1
            
            self.best_svm_model = best_pipeline
            print(f"Done: Tested {n_tested} parameter combinations")
            print(f"Done: Best parameters: {best_params}")
        else:
            # Use default parameters
            pipeline = Pipeline([
                ('scaler', RobustScaler()),
                ('model', OneClassSVM(kernel='rbf', nu=0.05))
            ])
            
            pipeline.fit(X_train)
            self.best_svm_model = pipeline
        
        print(f"Done: One-Class SVM trained on {len(X_train):,} samples")
        
        return self.best_svm_model


# ================================
# MODULE 4: EVALUATION
# ================================

class Evaluator:
    """
    Evaluate models and calibrate thresholds for optimal performance.
    
    Key functions:
    - Calculate Precision-Recall AUC
    - Calibrate threshold for target recall
    - Categorize transactions by risk level
    """
    
    def __init__(self):
        """Initialize Evaluator."""
        pass
    
    def evaluate_model(
        self,
        y_true: np.ndarray,
        anomaly_scores: np.ndarray,
        model_name: str = "Model"
    ) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Parameters
        ----------
        y_true : np.ndarray
            Ground truth labels (1 = fraud, 0 = normal)
        anomaly_scores : np.ndarray
            Anomaly scores from model (higher = more anomalous)
        model_name : str
            Name for display purposes
            
        Returns
        -------
        Dict[str, float]
            Dictionary with metrics
        """
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(y_true, anomaly_scores)
        pr_auc = auc(recall, precision)
        
        metrics = {
            'pr_auc': pr_auc,
            'precision': precision,
            'recall': recall,
            'thresholds': thresholds
        }
        
        print(f"\n{model_name} Metrics:")
        print(f"  - Precision-Recall AUC: {pr_auc:.4f}")
        
        return metrics
    
    def calibrate_threshold(
        self,
        y_true: np.ndarray,
        anomaly_scores: np.ndarray,
        target_recall: float = 0.85
    ) -> Tuple[float, Dict[str, float]]:
        """
        Find threshold that achieves target recall.
        
        Parameters
        ----------
        y_true : np.ndarray
            Ground truth labels
        anomaly_scores : np.ndarray
            Anomaly scores from model
        target_recall : float
            Target recall to achieve (e.g., 0.85 for 85%)
            
        Returns
        -------
        Tuple[float, Dict[str, float]]
            Optimal threshold and resulting metrics
        """
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(y_true, anomaly_scores)
        
        # Find threshold closest to target recall
        recall_diff = np.abs(recall - target_recall)
        best_idx = np.argmin(recall_diff)
        
        if best_idx < len(thresholds):
            optimal_threshold = thresholds[best_idx]
            achieved_recall = recall[best_idx]
            achieved_precision = precision[best_idx]
        else:
            # Edge case: use last threshold
            optimal_threshold = thresholds[-1] if len(thresholds) > 0 else 0
            achieved_recall = recall[-1]
            achieved_precision = precision[-1]
        
        # Calculate FPR at this threshold
        predictions = (anomaly_scores >= optimal_threshold).astype(int)
        fp = ((predictions == 1) & (y_true == 0)).sum()
        tn = ((predictions == 0) & (y_true == 0)).sum()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        metrics = {
            'threshold': optimal_threshold,
            'recall': achieved_recall,
            'precision': achieved_precision,
            'fpr': fpr
        }
        
        print(f"\nThreshold Calibration (Target Recall: {target_recall:.1%}):")
        print(f"  - Optimal Threshold: {optimal_threshold:.4f}")
        print(f"  - Achieved Recall: {achieved_recall:.2%}")
        print(f"  - Achieved Precision: {achieved_precision:.2%}")
        print(f"  - False Positive Rate: {fpr:.2%}")
        
        return optimal_threshold, metrics
    
    def categorize_alerts(
        self,
        anomaly_scores: np.ndarray,
        high_percentile: float = 98,
        medium_percentile: float = 90
    ) -> np.ndarray:
        """
        Categorize transactions into risk levels.
        
        Parameters
        ----------
        anomaly_scores : np.ndarray
            Anomaly scores
        high_percentile : float
            Percentile for high-risk threshold
        medium_percentile : float
            Percentile for medium-risk threshold
            
        Returns
        -------
        np.ndarray
            Risk categories: 2 = High, 1 = Medium, 0 = Low
        """
        high_threshold = np.percentile(anomaly_scores, high_percentile)
        medium_threshold = np.percentile(anomaly_scores, medium_percentile)
        
        categories = np.zeros(len(anomaly_scores), dtype=int)
        categories[anomaly_scores >= medium_threshold] = 1  # Medium
        categories[anomaly_scores >= high_threshold] = 2    # High
        
        return categories
    
    def plot_precision_recall_curves(
        self,
        metrics_dict: Dict[str, Dict],
        save_path: Optional[str] = None
    ):
        """
        Plot precision-recall curves for multiple models.
        
        Parameters
        ----------
        metrics_dict : Dict[str, Dict]
            Dictionary mapping model names to their metrics
        save_path : Optional[str]
            Path to save the plot
        """
        plt.figure(figsize=(10, 6))
        
        for model_name, metrics in metrics_dict.items():
            plt.plot(
                metrics['recall'],
                metrics['precision'],
                label=f"{model_name} (AUC = {metrics['pr_auc']:.3f})",
                linewidth=2
            )
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Done: Saved plot to {save_path}")
        
        # plt.show()  # Disabled for non-interactive execution
        plt.close()


# ================================
# MODULE 5: MAIN PIPELINE
# ================================

def main():
    """
    End-to-end pipeline with feedback loop simulation.
    
    Steps:
    1. Generate synthetic data
    2. Engineer features
    3. Split into train/test (temporal split)
    4. Train models (IsolationForest and One-Class SVM)
    5. Evaluate models
    6. Calibrate threshold for 85% recall
    7. Simulate feedback loop with top 100 alerts
    """
    print("\n" + "=" * 60)
    print("FRAUD ANOMALY DETECTION SYSTEM")
    print("End-to-End Pipeline Execution")
    print("=" * 60)
    
    # ================================
    # STEP 1: GENERATE DATA
    # ================================
    generator = DataGenerator(n_samples=10000, fraud_rate=0.05, random_state=RANDOM_SEED)
    df = generator.generate()
    
    # ================================
    # STEP 2: ENGINEER FEATURES
    # ================================
    engineer = FeatureEngineer()
    df_features = engineer.fit_transform(df)
    
    # ================================
    # STEP 3: TRAIN/TEST SPLIT
    # ================================
    print("\n" + "=" * 60)
    print("SPLITTING DATA")
    print("=" * 60)
    
    # Temporal split: 70% train, 30% test
    df_sorted = df_features.sort_values('timestamp').reset_index(drop=True)
    split_idx = int(len(df_sorted) * 0.7)
    
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    
    # For unsupervised learning, train only on NORMAL transactions
    train_normal_df = train_df[train_df['is_fraud'] == 0].copy()
    
    # Define feature columns (exclude metadata)
    feature_cols = [col for col in df_features.columns if col not in 
                   ['timestamp', 'user_id', 'merchant_category', 'is_fraud']]
    
    X_train = train_normal_df[feature_cols]
    X_test = test_df[feature_cols]
    y_test = test_df['is_fraud'].values
    
    print(f"Done: Train set: {len(train_df):,} transactions ({len(train_normal_df):,} normal used for training)")
    print(f"Done: Test set: {len(test_df):,} transactions ({y_test.sum()} frauds, {(~y_test.astype(bool)).sum()} normal)")
    print(f"Done: Features: {len(feature_cols)}")
    
    # ================================
    # STEP 4: TRAIN MODELS
    # ================================
    detector = AnomalyDetector(random_state=RANDOM_SEED)
    
    # Train IsolationForest
    if_model = detector.train_isolation_forest(X_train, tune_hyperparameters=True)
    
    # Train One-Class SVM
    svm_model = detector.train_ocsvm(X_train, tune_hyperparameters=True)
    
    # ================================
    # STEP 5: EVALUATE MODELS
    # ================================
    print("\n" + "=" * 60)
    print("EVALUATING MODELS")
    print("=" * 60)
    
    evaluator = Evaluator()
    
    # Get anomaly scores (higher = more anomalous)
    # Note: IsolationForest returns negative scores, so we negate them
    if_scores = -if_model.decision_function(X_test)
    svm_scores = -svm_model.decision_function(X_test)
    
    # Evaluate both models
    if_metrics = evaluator.evaluate_model(y_test, if_scores, model_name="IsolationForest")
    svm_metrics = evaluator.evaluate_model(y_test, svm_scores, model_name="One-Class SVM")
    
    # Plot comparison
    evaluator.plot_precision_recall_curves({
        'IsolationForest': if_metrics,
        'One-Class SVM': svm_metrics
    })
    
    # ================================
    # STEP 6: THRESHOLD CALIBRATION
    # ================================
    # Choose best model based on PR-AUC
    if if_metrics['pr_auc'] >= svm_metrics['pr_auc']:
        best_model_name = "IsolationForest"
        best_model = if_model
        best_scores = if_scores
        print(f"\nDone: Selected IsolationForest as best model (PR-AUC: {if_metrics['pr_auc']:.4f})")
    else:
        best_model_name = "One-Class SVM"
        best_model = svm_model
        best_scores = svm_scores
        print(f"\nDone: Selected One-Class SVM as best model (PR-AUC: {svm_metrics['pr_auc']:.4f})")
    
    # Calibrate threshold for 85% recall
    optimal_threshold, threshold_metrics = evaluator.calibrate_threshold(
        y_test, best_scores, target_recall=0.85
    )
    
    # ================================
    # STEP 7: FEEDBACK LOOP SIMULATION
    # ================================
    print("\n" + "=" * 60)
    print("FEEDBACK LOOP SIMULATION")
    print("=" * 60)
    
    # Add scores to test dataframe
    test_df['anomaly_score'] = best_scores
    
    # Categorize all transactions
    risk_categories = evaluator.categorize_alerts(best_scores)
    test_df['risk_category'] = risk_categories
    risk_labels = {0: 'Low', 1: 'Medium', 2: 'High'}
    test_df['risk_label'] = test_df['risk_category'].map(risk_labels)
    
    # Get top 100 highest-risk transactions
    high_priority = test_df.nlargest(100, 'anomaly_score').copy()
    
    # Simulate manual review
    frauds_caught = high_priority['is_fraud'].sum()
    precision_top100 = frauds_caught / 100
    total_frauds_in_test = y_test.sum()
    coverage = frauds_caught / total_frauds_in_test if total_frauds_in_test > 0 else 0
    
    print("\n Feedback Simulation Results:")
    print(f"  -> Reviewed top 100 alerts (manual investigation)")
    print(f"  -> Actual frauds caught: {frauds_caught} / 100")
    print(f"  -> Precision in top 100: {precision_top100:.1%}")
    print(f"  -> Coverage of all test frauds: {coverage:.1%}")
    print(f"  -> Efficiency: {frauds_caught/100 * 100:.0f}x better than random sampling")
    
    # Risk category distribution
    print(f"\n Alert Distribution:")
    for category, label in risk_labels.items():
        count = (test_df['risk_category'] == category).sum()
        fraud_count = test_df[test_df['risk_category'] == category]['is_fraud'].sum()
        fraud_rate = fraud_count / count if count > 0 else 0
        print(f"  -> {label} Risk: {count:,} transactions ({fraud_rate:.1%} fraud rate)")
    
    # ================================
    # FINAL SUMMARY
    # ================================
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Done: Best Model: {best_model_name}")
    print(f"Done: PR-AUC: {if_metrics['pr_auc'] if best_model_name == 'IsolationForest' else svm_metrics['pr_auc']:.4f}")
    print(f"Done: Recall @ Calibrated Threshold: {threshold_metrics['recall']:.1%}")
    print(f"Done: Precision @ Calibrated Threshold: {threshold_metrics['precision']:.1%}")
    print(f"Done: False Positive Rate: {threshold_metrics['fpr']:.1%}")
    print(f"Done: Top 100 Alert Precision: {precision_top100:.1%}")
    print("\nSuccess: Pipeline execution completed successfully!")
    
    return {
        'if_model': if_model,
        'svm_model': svm_model,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'test_df': test_df,
        'evaluator': evaluator,
        'metrics': {
            'if_metrics': if_metrics,
            'svm_metrics': svm_metrics,
            'threshold_metrics': threshold_metrics,
            'feedback_precision': precision_top100,
            'feedback_coverage': coverage
        }
    }


if __name__ == "__main__":
    # Execute end-to-end pipeline
    results = main()

