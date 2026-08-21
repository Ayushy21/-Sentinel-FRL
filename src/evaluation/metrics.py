"""
Evaluation Metrics for Anomaly Detection
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    f1_score, precision_score, recall_score, 
    roc_auc_score, confusion_matrix, roc_curve
)
from dataclasses import dataclass


@dataclass
class AnomalyDetectionMetrics:
    """Container for anomaly detection metrics"""
    f1_score: float
    precision: float
    recall: float
    roc_auc: float
    fpr: float
    tpr: float
    accuracy: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary"""
        return {
            "f1_score": self.f1_score,
            "precision": self.precision,
            "recall": self.recall,
            "roc_auc": self.roc_auc,
            "fpr": self.fpr,
            "tpr": self.tpr,
            "accuracy": self.accuracy,
            "tp": self.true_positives,
            "fp": self.false_positives,
            "tn": self.true_negatives,
            "fn": self.false_negatives,
        }


def compute_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    prediction_scores: Optional[np.ndarray] = None,
) -> AnomalyDetectionMetrics:
    """
    Compute comprehensive metrics for anomaly detection
    
    Args:
        true_labels: Ground truth labels (0=benign, 1=attack)
        predicted_labels: Predicted labels (0=benign, 1=attack)
        prediction_scores: Optional prediction scores for ROC-AUC
    
    Returns:
        AnomalyDetectionMetrics object
    """
    # Confusion matrix (handle cases with only one class)
    cm = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    elif cm.shape == (1, 1):
        # Only one class present
        if true_labels[0] == 0:  # All benign
            tn, fp, fn, tp = cm[0, 0], 0, 0, 0
        else:  # All attacks
            tn, fp, fn, tp = 0, 0, 0, cm[0, 0]
    else:
        # Fallback
        tn, fp, fn, tp = 0, 0, 0, 0
    
    # Basic metrics
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, zero_division=0)
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    
    # FPR and TPR
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # ROC-AUC
    if prediction_scores is not None and len(np.unique(true_labels)) > 1:
        try:
            roc_auc = roc_auc_score(true_labels, prediction_scores)
        except ValueError:
            roc_auc = 0.5  # Random guess
    else:
        roc_auc = 0.5
    
    return AnomalyDetectionMetrics(
        f1_score=f1,
        precision=precision,
        recall=recall,
        roc_auc=roc_auc,
        fpr=fpr,
        tpr=tpr,
        accuracy=accuracy,
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
    )


def compute_fpr_at_tpr(
    true_labels: np.ndarray,
    prediction_scores: np.ndarray,
    target_tpr: float = 0.95,
) -> float:
    """
    Compute FPR at a specific TPR threshold
    
    Args:
        true_labels: Ground truth labels
        prediction_scores: Prediction scores
        target_tpr: Target true positive rate
    
    Returns:
        FPR at target TPR
    """
    fpr_vals, tpr_vals, thresholds = roc_curve(true_labels, prediction_scores)
    
    # Find FPR at target TPR
    idx = np.argmin(np.abs(tpr_vals - target_tpr))
    return fpr_vals[idx]


def compute_convergence_metrics(
    rewards_history: List[float],
    window_size: int = 100,
    convergence_threshold: float = 0.01,
) -> Dict[str, any]:
    """
    Compute convergence metrics from training history
    
    Args:
        rewards_history: List of rewards over training
        window_size: Window for moving average
        convergence_threshold: Threshold for convergence detection
    
    Returns:
        Dictionary of convergence metrics
    """
    if len(rewards_history) < window_size:
        return {
            "converged": False,
            "convergence_round": None,
            "final_reward": rewards_history[-1] if rewards_history else 0,
            "stability": 0.0,
        }
    
    # Compute moving average
    moving_avg = np.convolve(
        rewards_history, np.ones(window_size) / window_size, mode='valid'
    )
    
    # Detect convergence (when moving average stabilizes)
    convergence_round = None
    for i in range(window_size, len(moving_avg)):
        recent_var = np.var(moving_avg[i-window_size:i])
        if recent_var < convergence_threshold:
            convergence_round = i
            break
    
    # Stability: inverse of variance in last window
    stability = 1.0 / (np.var(moving_avg[-window_size:]) + 1e-8)
    
    return {
        "converged": convergence_round is not None,
        "convergence_round": convergence_round,
        "final_reward": moving_avg[-1],
        "stability": stability,
        "moving_average": moving_avg,
    }


class MetricsAggregator:
    """Aggregates metrics across multiple runs/sites"""
    
    def __init__(self):
        """Initialize aggregator"""
        self.site_metrics = {}
    
    def add_site_metrics(
        self, site_id: str, metrics: AnomalyDetectionMetrics
    ):
        """Add metrics for a site"""
        self.site_metrics[site_id] = metrics
    
    def get_aggregate_metrics(self) -> AnomalyDetectionMetrics:
        """
        Compute aggregate metrics across all sites
        
        Returns:
            Averaged metrics
        """
        if not self.site_metrics:
            raise ValueError("No metrics to aggregate")
        
        # Average metrics
        metrics_list = list(self.site_metrics.values())
        
        # Compute totals for confusion matrix
        total_tp = sum(m.true_positives for m in metrics_list)
        total_fp = sum(m.false_positives for m in metrics_list)
        total_tn = sum(m.true_negatives for m in metrics_list)
        total_fn = sum(m.false_negatives for m in metrics_list)
        
        # Recompute metrics from aggregated confusion matrix
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn)
        fpr = total_fp / (total_fp + total_tn) if (total_fp + total_tn) > 0 else 0
        tpr = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        
        # Average ROC-AUC
        avg_roc_auc = np.mean([m.roc_auc for m in metrics_list])
        
        return AnomalyDetectionMetrics(
            f1_score=f1,
            precision=precision,
            recall=recall,
            roc_auc=avg_roc_auc,
            fpr=fpr,
            tpr=tpr,
            accuracy=accuracy,
            true_positives=total_tp,
            false_positives=total_fp,
            true_negatives=total_tn,
            false_negatives=total_fn,
        )
    
    def get_per_site_summary(self) -> Dict[str, Dict]:
        """Get summary for each site"""
        return {
            site_id: metrics.to_dict()
            for site_id, metrics in self.site_metrics.items()
        }
