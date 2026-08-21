"""
Visualization utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


def plot_training_curves(
    training_history: Dict[str, List],
    save_path: Optional[str] = None,
    title: str = "Training Progress"
):
    """
    Plot training curves (rewards, losses, etc.)
    
    Args:
        training_history: Dictionary with training metrics
        save_path: Path to save figure
        title: Plot title
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(title, fontsize=16)
    
    # Rewards
    if 'rewards' in training_history:
        axes[0, 0].plot(training_history['rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
    
    # Losses
    if 'policy_loss' in training_history:
        axes[0, 1].plot(training_history['policy_loss'], label='Policy Loss')
        if 'value_loss' in training_history:
            axes[0, 1].plot(training_history['value_loss'], label='Value Loss')
        axes[0, 1].set_title('Training Losses')
        axes[0, 1].set_xlabel('Update')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
    
    # Episode lengths
    if 'episode_lengths' in training_history:
        axes[1, 0].plot(training_history['episode_lengths'])
        axes[1, 0].set_title('Episode Lengths')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
    
    # Learning rate or entropy
    if 'entropy' in training_history:
        axes[1, 1].plot(training_history['entropy'])
        axes[1, 1].set_title('Policy Entropy')
        axes[1, 1].set_xlabel('Update')
        axes[1, 1].set_ylabel('Entropy')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_utility_privacy_curve(
    epsilon_values: List[float],
    metric_values: List[float],
    metric_name: str = "F1 Score",
    save_path: Optional[str] = None,
):
    """
    Plot utility-privacy trade-off curve
    
    Args:
        epsilon_values: List of epsilon values
        metric_values: Corresponding performance metric values
        metric_name: Name of the metric
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 6))
    
    plt.plot(epsilon_values, metric_values, 'b-o', linewidth=2, markersize=8)
    
    plt.xlabel('Privacy Budget (ε)', fontsize=12)
    plt.ylabel(metric_name, fontsize=12)
    plt.title(f'Utility-Privacy Trade-off: {metric_name} vs ε', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add annotations for key points
    if len(epsilon_values) >= 3:
        # Annotate min, max, and middle epsilon
        indices = [0, len(epsilon_values)//2, -1]
        for idx in indices:
            plt.annotate(
                f'ε={epsilon_values[idx]:.1f}\n{metric_name}={metric_values[idx]:.3f}',
                xy=(epsilon_values[idx], metric_values[idx]),
                xytext=(10, -10),
                textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
            )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_convergence(
    rewards_per_site: Dict[str, List[float]],
    save_path: Optional[str] = None,
):
    """
    Plot convergence comparison across sites
    
    Args:
        rewards_per_site: Dictionary mapping site_id to reward history
        save_path: Path to save figure
    """
    plt.figure(figsize=(12, 6))
    
    for site_id, rewards in rewards_per_site.items():
        # Compute moving average
        window = min(50, len(rewards) // 10)
        if window > 0:
            moving_avg = np.convolve(
                rewards, np.ones(window)/window, mode='valid'
            )
            plt.plot(moving_avg, label=site_id, linewidth=2)
        else:
            plt.plot(rewards, label=site_id, linewidth=2)
    
    plt.xlabel('Training Round', fontsize=12)
    plt.ylabel('Average Reward', fontsize=12)
    plt.title('Convergence Across Sites', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = ['Benign', 'Attack'],
    save_path: Optional[str] = None,
):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: Names of classes
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    save_path: Optional[str] = None,
):
    """
    Plot ROC curve
    
    Args:
        fpr: False positive rates
        tpr: True positive rates
        auc: Area under curve
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random')
    
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
