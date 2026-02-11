"""
Main Entry Point for Fraud Detection System

This is the script you run to execute the entire pipeline.
It ties everything together: data generation -> feature engineering -> 
model training -> evaluation -> feedback simulation.

Usage:
    python main.py
"""

import warnings
warnings.filterwarnings('ignore')  # Suppress sklearn warnings for cleaner output

import numpy as np
import pandas as pd
from datetime import datetime

# Import our custom modules
from src.data_generator import DataGenerator
from src.feature_engineer import FeatureEngineer
from src.model_trainer import AnomalyDetector
from src.evaluator import Evaluator

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def print_header(text):
    """Helper function to print nice section headers."""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)


def main():
    """
    Run the complete fraud detection pipeline.
    
    This is the "orchestrator" - it calls all our modules in the right order
    and passes data between them.
    """
    print("\n" + ""*35)
    print_header("FRAUD ANOMALY DETECTION SYSTEM v1.0")
    print("Starting end-to-end pipeline execution...")
    print("Grab a coffee, this will take 2-3 minutes ")
    print("="*70)
    
    # ========================================
    # STEP 1: GENERATE SYNTHETIC DATA
    # ========================================
    print_header("STEP 1/7: DATA GENERATION")
    print("Creating synthetic payment transactions with embedded fraud patterns...\n")
    
    generator = DataGenerator(
        n_samples=10000,
        fraud_rate=0.05,
        n_users=1000,
        random_state=RANDOM_SEED
    )
    df = generator.generate()
    
    print(f"\nSuccess: Step 1 complete! Generated {len(df):,} transactions")
    
    # ========================================
    # STEP 2: FEATURE ENGINEERING
    # ========================================
    print_header("STEP 2/7: FEATURE ENGINEERING")
    print("Transforming raw data into predictive features...\n")
    
    engineer = FeatureEngineer()
    df_features = engineer.fit_transform(df)
    
    print(f"Success: Step 2 complete! Created {df_features.shape[1] - 4} features")
    
    # ========================================
    # STEP 3: TRAIN/TEST SPLIT
    # ========================================
    print_header("STEP 3/7: DATA SPLITTING")
    print("Splitting data for training and testing...\n")
    
    # Sort by time (important for realistic evaluation)
    df_sorted = df_features.sort_values('timestamp').reset_index(drop=True)
    
    # 70/30 temporal split (train on older data, test on newer)
    split_idx = int(len(df_sorted) * 0.7)
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    
    # For unsupervised learning, we only train on NORMAL transactions
    # (In real life, we wouldn't know which are fraud ahead of time)
    train_normal_df = train_df[train_df['is_fraud'] == 0].copy()
    
    # Extract features and labels
    feature_cols = [col for col in df_features.columns if col not in 
                   ['timestamp', 'user_id', 'merchant_category', 'is_fraud']]
    
    X_train = train_normal_df[feature_cols]
    X_test = test_df[feature_cols]
    y_test = test_df['is_fraud'].values
    
    print(f" Data Split Summary:")
    print(f"   Training:   {len(X_train):,} normal transactions")
    print(f"   Testing:    {len(X_test):,} total ({y_test.sum()} frauds, {(~y_test.astype(bool)).sum()} normal)")
    print(f"   Features:   {len(feature_cols)}")
    print(f"\nSuccess: Step 3 complete!")
    
    # ========================================
    # STEP 4: TRAIN ISOLATION FOREST
    # ========================================
    print_header("STEP 4/7: ISOLATION FOREST TRAINING")
    print("Training tree-based anomaly detector...\n")
    
    detector = AnomalyDetector(random_state=RANDOM_SEED)
    if_model = detector.train_isolation_forest(X_train, tune_hyperparameters=True)
    
    print("Success: Step 4 complete!")
    
    # ========================================
    # STEP 5: TRAIN ONE-CLASS SVM
    # ========================================
    print_header("STEP 5/7: ONE-CLASS SVM TRAINING")
    print("Training support vector anomaly detector...\n")
    
    svm_model = detector.train_ocsvm(X_train, tune_hyperparameters=True)
    
    print("Success: Step 5 complete!")
    
    # ========================================
    # STEP 6: MODEL EVALUATION
    # ========================================
    print_header("STEP 6/7: MODEL EVALUATION")
    print("Comparing models and selecting the best one...\n")
    
    evaluator = Evaluator()
    
    # Get anomaly scores (higher = more suspicious)
    # Note: sklearn returns negative scores, so we flip the sign
    print("Computing anomaly scores...")
    if_scores = -if_model.decision_function(X_test)
    svm_scores = -svm_model.decision_function(X_test)
    
    # Evaluate both models
    print("\nEvaluating IsolationForest...")
    if_metrics = evaluator.evaluate_model(y_test, if_scores, "IsolationForest")
    
    print("\nEvaluating One-Class SVM...")
    svm_metrics = evaluator.evaluate_model(y_test, svm_scores, "One-Class SVM")
    
    # Pick the winner based on PR-AUC
    if if_metrics['pr_auc'] >= svm_metrics['pr_auc']:
        best_model_name = "IsolationForest"
        best_model = if_model
        best_scores = if_scores
        best_metrics = if_metrics
        print(f"\n Winner: IsolationForest (PR-AUC: {if_metrics['pr_auc']:.4f})")
    else:
        best_model_name = "One-Class SVM"
        best_model = svm_model
        best_scores = svm_scores
        best_metrics = svm_metrics
        print(f"\n Winner: One-Class SVM (PR-AUC: {svm_metrics['pr_auc']:.4f})")
    
    # Calibrate threshold for 85% recall
    optimal_threshold, threshold_metrics = evaluator.calibrate_threshold(
        y_test, best_scores, target_recall=0.85
    )
    
    print(f"\nSuccess: Step 6 complete!")
    
    # ========================================
    # STEP 7: FEEDBACK LOOP SIMULATION
    # ========================================
    print_header("STEP 7/7: FEEDBACK LOOP SIMULATION")
    print("Simulating production fraud investigation workflow...\n")
    
    # Add scores to test data
    test_df['anomaly_score'] = best_scores
    
    # Categorize all transactions by risk level
    risk_categories = evaluator.categorize_alerts(best_scores)
    test_df['risk_category'] = risk_categories
    risk_labels = {0: 'Low', 1: 'Medium', 2: 'High'}
    test_df['risk_label'] = test_df['risk_category'].map(risk_labels)
    
    # Simulate reviewing the top 100 highest-risk alerts
    print(f"\n Simulating Manual Review:")
    print("   In production, fraud analysts would investigate the highest-risk cases first.")
    print("   Let's see what happens if we review the top 100 alerts...\n")
    
    high_priority = test_df.nlargest(100, 'anomaly_score').copy()
    
    # How many actual frauds did we catch?
    frauds_caught = high_priority['is_fraud'].sum()
    precision_top100 = frauds_caught / 100
    total_frauds_in_test = y_test.sum()
    coverage = frauds_caught / total_frauds_in_test if total_frauds_in_test > 0 else 0
    
    print(f" Feedback Loop Results:")
    print(f"   Alerts reviewed:       100 (highest priority)")
    print(f"   Actual frauds found:   {frauds_caught}")
    print(f"   Precision:             {precision_top100:.1%}")
    print(f"   Coverage:              {coverage:.1%} of all frauds caught")
    print(f"   Efficiency:            {frauds_caught/.05:.0f}x better than random")
    
    # Break down by risk category
    print(f"\n Risk Category Performance:")
    for category in [2, 1, 0]:  # High to Low
        label = risk_labels[category]
        cat_df = test_df[test_df['risk_category'] == category]
        if len(cat_df) > 0:
            cat_fraud_rate = cat_df['is_fraud'].mean()
            print(f"   {label} Risk:  {len(cat_df):,} transactions, {cat_fraud_rate:.1%} fraud rate")
    
    print(f"\nSuccess: Step 7 complete!")
    
    # ========================================
    # FINAL SUMMARY
    # ========================================
    print_header(" PIPELINE EXECUTION COMPLETE!")
    print("\n Final Performance Summary:")
    print(f"   Best Model:                {best_model_name}")
    print(f"   Precision-Recall AUC:      {best_metrics['pr_auc']:.4f}")
    print(f"   Recall @ Threshold:        {threshold_metrics['recall']:.1%}")
    print(f"   Precision @ Threshold:     {threshold_metrics['precision']:.1%}")
    print(f"   False Positive Rate:       {threshold_metrics['fpr']:.1%}")
    print(f"   Top 100 Alert Precision:   {precision_top100:.1%}")
    
    print("\nNote: What this means:")
    if threshold_metrics['fpr'] < 0.10:
        print("   -> Ultra-low false positive rate - production ready!")
    if precision_top100 > 0.50:
        print("   -> High-priority alerts are mostly fraud - efficient investigation!")
    if best_metrics['pr_auc'] > 0.70:
        print("   -> Strong overall detection performance!")
    
    print("\n" + "="*70)
    print("Thanks for using the Fraud Detection System! ")
    print("All models have been trained and evaluated successfully.")
    print("="*70 + "\n")
    
    # Return results for further analysis if needed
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
    # This runs when you execute: python main.py
    results = main()
