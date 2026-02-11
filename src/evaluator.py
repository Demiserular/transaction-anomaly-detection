"""
Model Evaluation Module

This module handles all the evaluation and threshold tuning logic.
We measure how good our models are and calibrate them for production use.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc
from typing import Dict, Tuple, Optional


class Evaluator:
    """
    Evaluates fraud detection models and calibrates decision thresholds.
    
    The main challenge: we need to catch as many frauds as possible (high recall)
    without drowning our fraud team in false alarms (low false positive rate).
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        print("[Evaluator] Ready to measure model performance")
        
    def evaluate_model(self, y_true, anomaly_scores, model_name="Model"):
        """
        Calculate how well a model performs.
        
        Args:
            y_true: Actual fraud labels (1=fraud, 0=normal)
            anomaly_scores: Model's predicted anomaly scores (higher = more suspicious)
            model_name: Name for display
            
        Returns:
            Dictionary with all the metrics
        """
        # Calculate precision-recall curve
        # (Better than ROC for imbalanced data like fraud detection)
        precision, recall, thresholds = precision_recall_curve(y_true, anomaly_scores)
        pr_auc = auc(recall, precision)
        
        metrics = {
            'pr_auc': pr_auc,
            'precision': precision,
            'recall': recall,
            'thresholds': thresholds
        }
        
        print(f"\n {model_name} Performance:")
        print(f"   Precision-Recall AUC: {pr_auc:.4f}")
        if pr_auc >= 0.75:
            print("   -> Excellent performance! ")
        elif pr_auc >= 0.60:
            print("   -> Good performance Done:")
        else:
            print("   -> Needs improvement...")
        
        return metrics
    
    def calibrate_threshold(self, y_true, anomaly_scores, target_recall=0.85):
        """
        Find the optimal threshold to achieve a target recall.
        
        Why calibration matters: In production, we might want to catch 85% of frauds
        even if it means some false positives. This finds the right cutoff score.
        
        Args:
            y_true: Actual labels
            anomaly_scores: Model scores
            target_recall: What % of frauds we want to catch (e.g., 0.85 = 85%)
            
        Returns:
            Tuple of (threshold, metrics dict)
        """
        print(f"\n Calibrating threshold for {target_recall:.0%} recall...")
        
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(y_true, anomaly_scores)
        
        # Find the threshold closest to our target recall
        recall_diff = np.abs(recall - target_recall)
        best_idx = np.argmin(recall_diff)
        
        if best_idx < len(thresholds):
            optimal_threshold = thresholds[best_idx]
            achieved_recall = recall[best_idx]
            achieved_precision = precision[best_idx]
        else:
            # Edge case handling
            optimal_threshold = thresholds[-1] if len(thresholds) > 0 else 0
            achieved_recall = recall[-1]
            achieved_precision = precision[-1]
        
        # Calculate false positive rate at this threshold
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
        
        # Print results
        print(f"\n   Optimal Threshold: {optimal_threshold:.4f}")
        print(f"   Achieved Recall:   {achieved_recall:.2%} (target: {target_recall:.0%})")
        print(f"   Precision:         {achieved_precision:.2%}")
        print(f"   False Positive Rate: {fpr:.2%}")
        
        if fpr < 0.10:
            print("   -> Excellent FPR! Minimal alert fatigue ")
        elif fpr < 0.20:
            print("   -> Acceptable FPR Done:")
        else:
            print("   -> High FPR - might overwhelm fraud team (Warning)")
        
        return optimal_threshold, metrics
    
    def categorize_alerts(self, anomaly_scores, high_percentile=98, medium_percentile=90):
        """
        Split transactions into risk levels for prioritization.
        
        In production, fraud analysts can't review everything. This helps them
        focus on the highest risk cases first.
        
        Args:
            anomaly_scores: Model scores
            high_percentile: Cutoff for "high risk" (default: top 2%)
            medium_percentile: Cutoff for "medium risk" (default: top 10%)
            
        Returns:
            Array of risk categories (2=High, 1=Medium, 0=Low)
        """
        print(f"\n Categorizing alerts into risk levels...")
        
        high_threshold = np.percentile(anomaly_scores, high_percentile)
        medium_threshold = np.percentile(anomaly_scores, medium_percentile)
        
        categories = np.zeros(len(anomaly_scores), dtype=int)
        categories[anomaly_scores >= medium_threshold] = 1  # Medium
        categories[anomaly_scores >= high_threshold] = 2    # High
        
        # Count transactions in each category
        high_count = (categories == 2).sum()
        medium_count = (categories == 1).sum()
        low_count = (categories == 0).sum()
        
        print(f"   High Risk:   {high_count:,} transactions ({100*high_count/len(categories):.1f}%)")
        print(f"   Medium Risk: {medium_count:,} transactions ({100*medium_count/len(categories):.1f}%)")
        print(f"   Low Risk:    {low_count:,} transactions ({100*low_count/len(categories):.1f}%)")
        
        return categories
    
    def plot_precision_recall_curves(self, metrics_dict, save_path=None):
        """
        Plot PR curves for model comparison.
        
        Args:
            metrics_dict: Dictionary mapping model names to their metrics
            save_path: Optional path to save the plot
        """
        print(f"\n Generating precision-recall curves...")
        
        plt.figure(figsize=(10, 6))
        
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        
        for idx, (model_name, metrics) in enumerate(metrics_dict.items()):
            color = colors[idx % len(colors)]
            plt.plot(
                metrics['recall'],
                metrics['precision'],
                label=f"{model_name} (AUC = {metrics['pr_auc']:.3f})",
                linewidth=2.5,
                color=color
            )
        
        plt.xlabel('Recall (Fraud Detection Rate)', fontsize=12)
        plt.ylabel('Precision (Alert Accuracy)', fontsize=12)
        plt.title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   Done: Saved plot to: {save_path}")
        
        # Don't show interactively in automated runs
        plt.close()
        print("   Done: Plot generated successfully")


if __name__ == "__main__":
    print("Testing Evaluator...\n")
    
    # Create some dummy data
    np.random.seed(42)
    y_true = np.array([0]*950 + [1]*50)  # 5% fraud
    anomaly_scores = np.random.randn(1000)
    anomaly_scores[y_true == 1] += 2  # Make frauds score higher
    
    evaluator = Evaluator()
    metrics = evaluator.evaluate_model(y_true, anomaly_scores, "Test Model")
    threshold, calib_metrics = evaluator.calibrate_threshold(y_true, anomaly_scores, target_recall=0.85)
    
    print("\nDone: Evaluator test successful!")
