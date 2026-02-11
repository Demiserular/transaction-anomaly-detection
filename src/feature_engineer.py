"""
Feature Engineering Module

This is where we transform raw transaction data into useful ML features.
Think of it as extracting "signals" from the noise.
"""

import numpy as np
import pandas as pd
from datetime import timedelta


class FeatureEngineer:
    """
    Builds predictive features from raw transaction data.
    
    We're looking for patterns like:
    - Is this transaction at a weird time?
    - Has this user been super active lately?
    - Is this amount way different from their normal?
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.user_stats = {}  # We'll store some stats about each user here
        print("[FeatureEngineer] Initialized and ready to create features")
        
    def fit_transform(self, df):
        """
        Main method to engineer all features.
        
        Args:
            df: Raw transaction dataframe
            
        Returns:
            DataFrame with all the engineered features added
        """
        print("\n" + "="*60)
        print("STARTING FEATURE ENGINEERING")
        print("="*60)
        print("Extracting patterns from transaction data...\n")
        
        # Make a copy so we don't mess up the original
        df = df.copy()
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        initial_cols = len(df.columns)
        
        # Build different types of features
        print("[1/4] Adding temporal features (time-based patterns)...")
        df = self._add_temporal_features(df)
        print(f"  Done: Added {len(df.columns) - initial_cols} temporal features")
        
        temp_cols = len(df.columns)
        print("\n[2/4] Adding velocity features (transaction frequency patterns)...")
        print("  -> This might take a minute, we're doing rolling window calculations...")
        df = self._add_velocity_features(df)
        print(f"  Done: Added {len(df.columns) - temp_cols} velocity features")
        
        temp_cols = len(df.columns)
        print("\n[3/4] Adding behavioral features (user-specific patterns)...")
        print("  -> Analyzing each user's historical behavior...")
        df = self._add_behavioral_features(df)
        print(f"  Done: Added {len(df.columns) - temp_cols} behavioral features")
        
        temp_cols = len(df.columns)
        print("\n[4/4] Adding global statistical features...")
        df = self._add_global_features(df)
        print(f"  Done: Added {len(df.columns) - temp_cols} global features")
        
        # Handle any leftover NaN values (happens for first transactions with no history)
        feature_cols = [col for col in df.columns if col not in 
                       ['timestamp', 'user_id', 'merchant_category', 'is_fraud']]
        df[feature_cols] = df[feature_cols].fillna(0)
        
        total_features = len(feature_cols)
        print("\n" + "="*60)
        print("FEATURE ENGINEERING COMPLETE!")
        print("="*60)
        print(f"Total features created: {total_features}")
        print(f"Ready for model training!")
        print("="*60 + "\n")
        
        return df
    
    def _add_temporal_features(self, df):
        """Extract time-based features."""
        # Basic time components
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek  # 0=Monday
        df['day_of_month'] = df['timestamp'].dt.day
        
        # Derived time features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)  # Sat/Sun
        df['is_night_hours'] = ((df['hour_of_day'] >= 2) & (df['hour_of_day'] <= 5)).astype(int)
        df['is_business_hours'] = ((df['hour_of_day'] >= 9) & (df['hour_of_day'] <= 17)).astype(int)
        
        # Cyclical encoding for hour (because 23:00 and 00:00 are close!)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
        
        return df
    
    def _add_velocity_features(self, df):
        """
        Add rolling window velocity features.
        
        These track how active a user has been recently. Fraudsters often
        go on "shopping sprees" before the card gets blocked.
        """
        # Sort by user and timestamp for rolling calculations
        df = df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
        
        velocity_features = []
        
        # Process each user separately
        for user_id in df['user_id'].unique():
            user_mask = df['user_id'] == user_id
            user_df = df[user_mask].copy()
            
            # Set timestamp as index for rolling window magic
            user_df = user_df.set_index('timestamp')
            
            # Count and sum of transactions in different time windows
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
        
        # Combine all users back together
        df_with_velocity = pd.concat(velocity_features, ignore_index=True)
        df_with_velocity = df_with_velocity.sort_index()
        
        return df_with_velocity
    
    def _add_behavioral_features(self, df):
        """
        Add user behavior deviation features.
        
        The idea: everyone has their own "normal". A $500 transaction might be
        normal for one person but super weird for another.
        """
        behavioral_features = []
        
        for idx, row in df.iterrows():
            user_id = row['user_id']
            current_time = row['timestamp']
            
            # Get this user's history (everything before this transaction)
            user_history = df[(df['user_id'] == user_id) & 
                             (df['timestamp'] < current_time)]
            
            if len(user_history) > 0:
                # How weird is this amount compared to their usual?
                user_mean = user_history['amount'].mean()
                user_std = user_history['amount'].std()
                
                if user_std > 0:
                    # Z-score tells us how many standard deviations away this is
                    amount_zscore = (row['amount'] - user_mean) / user_std
                else:
                    amount_zscore = 0
                
                # Where does this amount rank in their history?
                amount_percentile = (user_history['amount'] < row['amount']).mean()
                
                # How long since their last transaction?
                time_since_last = (current_time - user_history['timestamp'].max()).total_seconds() / 60
                
                # How often do they use this category?
                category_freq_user = (user_history['merchant_category'] == row['merchant_category']).mean()
                
                # Is this a completely new category for them?
                new_category = int(row['merchant_category'] not in user_history['merchant_category'].values)
            else:
                # First transaction for this user - no history to compare to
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
    
    def _add_global_features(self, df):
        """Add features based on global statistics across all users."""
        # How common is this merchant category overall?
        category_freq = df['merchant_category'].value_counts(normalize=True)
        df['merchant_category_frequency'] = df['merchant_category'].map(category_freq)
        
        # How weird is this amount compared to ALL transactions?
        global_mean = df['amount'].mean()
        global_std = df['amount'].std()
        df['amount_zscore_global'] = (df['amount'] - global_mean) / global_std
        
        # Log transform helps with skewed distributions
        df['amount_log'] = np.log1p(df['amount'])
        
        # How does this compare to the user's average?
        user_avg = df.groupby('user_id')['amount'].transform('mean')
        df['amount_ratio_user_avg'] = df['amount'] / (user_avg + 1e-6)  # Avoid divide by zero
        
        return df


if __name__ == "__main__":
    # Quick test with some dummy data
    print("Testing FeatureEngineer...\n")
    
    # Need to import DataGenerator for test
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    from data_generator import DataGenerator
    
    # Generate some test data
    generator = DataGenerator(n_samples=1000, fraud_rate=0.05)
    df = generator.generate()
    
    # Engineer features
    engineer = FeatureEngineer()
    df_features = engineer.fit_transform(df)
    
    print(f"\nResulting dataframe shape: {df_features.shape}")
    print(f"Feature columns: {[col for col in df_features.columns if col not in ['timestamp', 'user_id', 'merchant_category', 'is_fraud']]}")
