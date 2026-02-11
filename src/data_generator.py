"""
Data Generator Module

This module handles all the synthetic transaction data generation.
We're creating fake payment data that looks real, with some fraud mixed in.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List

# Set up random seed so we get the same results each time
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


class DataGenerator:
    """
    Generates fake transaction data with realistic fraud patterns.
    
    Think of this as our "data factory" - it creates transactions that look
    like real credit card payments, and then sprinkles in some fraudulent ones
    based on common fraud patterns we see in the wild.
    """
    
    def __init__(self, n_samples=10000, fraud_rate=0.05, n_users=1000, random_state=42):
        """
        Set up the data generator.
        
        Args:
            n_samples: How many transactions to create
            fraud_rate: What % should be fraud (0.05 = 5%)
            n_users: How many different users/cardholders
            random_state: Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.fraud_rate = fraud_rate
        self.n_users = n_users
        self.random_state = random_state
        np.random.seed(random_state)
        
        # Real-world merchant categories you'd see on your credit card statement
        self.merchant_categories = [
            'groceries', 'gas_station', 'restaurant', 'online_retail',
            'electronics', 'pharmacy', 'clothing', 'entertainment',
            'travel', 'hotel', 'airline', 'jewelry', 'home_improvement',
            'sports', 'books', 'healthcare', 'education', 'utilities'
        ]
        
        print(f"[DataGenerator] Initialized with {n_samples} samples, targeting {fraud_rate*100}% fraud")
        
    def generate(self):
        """
        Main method to generate all the transaction data.
        
        Returns:
            DataFrame with transaction records
        """
        print("\n" + "="*60)
        print("STARTING DATA GENERATION")
        print("="*60)
        print("Creating synthetic payment transactions...")
        
        # Step 1: Make normal transactions
        print("\n[Step 1/4] Generating base transactions...")
        df = self._generate_base_data()
        print(f"  Done: Created {len(df):,} normal transactions")
        
        # Step 2-4: Inject different fraud patterns
        print("\n[Step 2/4] Injecting velocity attack frauds...")
        df = self._inject_velocity_attacks(df)
        
        print("\n[Step 3/4] Injecting late-night high-value frauds...")
        df = self._inject_high_value_late_night(df)
        
        print("\n[Step 4/4] Injecting category anomaly frauds...")
        df = self._inject_category_anomalies(df)
        
        # Sort by time (important for time-based features later)
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Print summary stats
        fraud_count = df['is_fraud'].sum()
        actual_fraud_rate = fraud_count / len(df)
        
        print("\n" + "="*60)
        print("DATA GENERATION COMPLETE!")
        print("="*60)
        print(f"Total transactions:  {len(df):,}")
        print(f"Fraudulent:          {fraud_count} ({actual_fraud_rate:.2%})")
        print(f"Normal:              {len(df) - fraud_count}")
        print(f"Unique users:        {df['user_id'].nunique()}")
        print(f"Date range:          {df['timestamp'].min()} to {df['timestamp'].max()}")
        print("="*60)
        
        return df
    
    def _generate_base_data(self):
        """Create the baseline normal transactions."""
        # Generate timestamps over 30 days
        start_date = datetime(2024, 1, 1)
        
        timestamps = []
        for _ in range(self.n_samples):
            # Random day in our 30-day window
            day_offset = np.random.randint(0, 30)
            
            # Weight hours to be more realistic (more during day, less at night)
            # Real people don't shop at 3am as much as 3pm!
            hour_weights = np.array([
                0.3, 0.2, 0.1, 0.1, 0.2, 0.5, 1.0, 1.5,  # 12am-7am (low activity)
                2.0, 2.5, 2.5, 3.0, 2.5, 2.5, 2.0, 2.0,  # 8am-3pm (business hours)
                2.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.7, 0.5   # 4pm-11pm (evening)
            ])
            hour = np.random.choice(24, p=hour_weights/hour_weights.sum())
            minute = np.random.randint(0, 60)
            second = np.random.randint(0, 60)
            
            ts = start_date + timedelta(days=day_offset, hours=hour, 
                                       minutes=minute, seconds=second)
            timestamps.append(ts)
        
        # Generate user IDs (some users transact way more than others - Zipf distribution)
        user_frequencies = np.random.zipf(1.5, self.n_users)
        user_frequencies = user_frequencies / user_frequencies.sum()
        user_ids = np.random.choice(
            range(1, self.n_users + 1),
            size=self.n_samples,
            p=user_frequencies
        )
        
        # Generate transaction amounts (log-normal = realistic skew)
        # Most transactions are small, some are large
        amounts = np.random.lognormal(mean=3.5, sigma=1.2, size=self.n_samples)
        amounts = np.clip(amounts, 5, 2000)  # Between $5 and $2000
        amounts = np.round(amounts, 2)
        
        # Pick random merchant categories
        category_weights = np.random.dirichlet(np.ones(len(self.merchant_categories)) * 2)
        merchant_categories = np.random.choice(
            self.merchant_categories,
            size=self.n_samples,
            p=category_weights
        )
        
        # Build the dataframe
        df = pd.DataFrame({
            'timestamp': timestamps,
            'user_id': user_ids,
            'amount': amounts,
            'merchant_category': merchant_categories,
            'is_fraud': 0  # All normal for now
        })
        
        return df
    
    def _inject_velocity_attacks(self, df):
        """
        Inject velocity attack fraud pattern.
        
        This is when fraudsters make a bunch of small purchases really quickly
        before the card gets blocked. Think: buying 15 $20 items in an hour.
        """
        target_fraud_count = int(self.n_samples * 0.015)  # About 1.5% of total
        
        # Pick some random users to be "victims"
        attack_users = np.random.choice(
            df['user_id'].unique(),
            size=int(self.n_users * 0.05),  # Hit 5% of users
            replace=False
        )
        
        fraud_transactions = []
        
        for user_id in attack_users:
            # Create 10-15 rapid-fire transactions
            n_transactions = np.random.randint(10, 16)
            
            # Pick a random time for the attack to start
            start_time = datetime(2024, 1, 1) + timedelta(
                days=np.random.randint(0, 30),
                hours=np.random.randint(0, 23)
            )
            
            # Rapid fire!
            for i in range(n_transactions):
                fraud_transactions.append({
                    'timestamp': start_time + timedelta(minutes=np.random.randint(0, 60)),
                    'user_id': user_id,
                    'amount': np.round(np.random.uniform(10, 50), 2),  # Small amounts
                    'merchant_category': np.random.choice(['online_retail', 'electronics', 'clothing']),
                    'is_fraud': 1
                })
                
                if len(fraud_transactions) >= target_fraud_count:
                    break
            
            if len(fraud_transactions) >= target_fraud_count:
                break
        
        fraud_df = pd.DataFrame(fraud_transactions)
        print(f"  Done: Added {len(fraud_df)} velocity attack transactions")
        
        return pd.concat([df, fraud_df], ignore_index=True)
    
    def _inject_high_value_late_night(self, df):
        """
        Inject late-night high-value fraud pattern.
        
        Legitimate users rarely buy expensive stuff at 3am. Fraudsters do!
        """
        target_fraud_count = int(self.n_samples * 0.02)  # About 2%
        
        fraud_transactions = []
        
        for _ in range(target_fraud_count):
            fraud_transactions.append({
                'timestamp': datetime(2024, 1, 1) + timedelta(
                    days=np.random.randint(0, 30),
                    hours=np.random.randint(2, 4),  # 2-4 AM only
                    minutes=np.random.randint(0, 60)
                ),
                'user_id': np.random.choice(df['user_id'].unique()),
                'amount': np.round(np.random.uniform(500, 1500), 2),  # High value!
                'merchant_category': np.random.choice(['electronics', 'jewelry', 'online_retail']),
                'is_fraud': 1
            })
        
        fraud_df = pd.DataFrame(fraud_transactions)
        print(f"  Done: Added {len(fraud_df)} late-night high-value transactions")
        
        return pd.concat([df, fraud_df], ignore_index=True)
    
    def _inject_category_anomalies(self, df):
        """
        Inject category anomaly fraud pattern.
        
        If you always buy groceries and gas, then suddenly there's a $600 jewelry
        purchase... that's suspicious!
        """
        target_fraud_count = int(self.n_samples * 0.015)
        
        df_sorted = df.sort_values('timestamp').copy()
        fraud_transactions = []
        
        # Look through users to find ones with established patterns
        for user_id in df_sorted['user_id'].unique():
            user_data = df_sorted[df_sorted['user_id'] == user_id]
            
            if len(user_data) < 5:  # Need some transaction history
                continue
            
            # What categories does this user normally use?
            used_categories = set(user_data['merchant_category'].unique())
            
            # What categories are "new" for them?
            unused_categories = set(self.merchant_categories) - used_categories
            
            if len(unused_categories) == 0:
                continue
            
            # 10% chance this user gets hit with category fraud
            if np.random.random() < 0.1:
                fraud_transactions.append({
                    'timestamp': user_data['timestamp'].max() + timedelta(hours=np.random.randint(1, 48)),
                    'user_id': user_id,
                    'amount': np.round(np.random.uniform(200, 800), 2),
                    'merchant_category': np.random.choice(list(unused_categories)),
                    'is_fraud': 1
                })
                
                if len(fraud_transactions) >= target_fraud_count:
                    break
        
        if fraud_transactions:
            fraud_df = pd.DataFrame(fraud_transactions)
            print(f"  Done: Added {len(fraud_df)} category anomaly transactions")
            return pd.concat([df, fraud_df], ignore_index=True)
        else:
            print(f"  Info: Could not generate category anomalies (users too diverse)")
            return df


if __name__ == "__main__":
    # Quick test
    print("Testing DataGenerator...\n")
    generator = DataGenerator(n_samples=1000, fraud_rate=0.05)
    df = generator.generate()
    print(f"\nGenerated dataframe shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
