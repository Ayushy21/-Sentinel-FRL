"""
Comprehensive Model Evaluation Script
Evaluates trained federated RL models on anomaly detection tasks
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import yaml
import argparse
import json
from datetime import datetime
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from src.environment.gateway_env import GatewayAnomalyEnv
from src.agents.ppo_agent import PPOAgent
from src.agents.a2c_agent import A2CAgent
from src.evaluation.metrics import compute_metrics, AnomalyDetectionMetrics


def load_model(checkpoint_path: str, config: Dict, device: str = 'cpu'):
    """Load trained model from checkpoint"""
    print(f"Loading model from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get state and action dimensions from config or checkpoint
    state_dim = checkpoint.get('state_dim', 15)
    action_dim = checkpoint.get('action_dim', 5)
    
    # Create agent based on algorithm
    algorithm = config['agent']['algorithm'].lower()
    
    if algorithm == 'ppo':
        agent = PPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            config=config['agent'],
            device=device
        )
    elif algorithm == 'a2c':
        agent = A2CAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            config=config['agent'],
            device=device
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    # Load model parameters (try different possible keys)
    if 'model_state' in checkpoint:
        agent.network.load_state_dict(checkpoint['model_state'])
    elif 'model_state_dict' in checkpoint:
        agent.network.load_state_dict(checkpoint['model_state_dict'])
    elif 'global_model' in checkpoint:
        agent.network.load_state_dict(checkpoint['global_model'])
    else:
        available_keys = list(checkpoint.keys())
        raise ValueError(f"Checkpoint doesn't contain model parameters. Available keys: {available_keys}")
    
    agent.network.eval()
    print(f"✓ Model loaded successfully ({algorithm.upper()} agent)")
    
    return agent


def evaluate_on_pattern(
    agent,
    pattern: str,
    num_episodes: int = 50,
    episode_length: int = 1000,
    seed: int = 42,
    device: str = 'cpu'
) -> Dict:
    """Evaluate agent on a specific traffic pattern"""
    
    env = GatewayAnomalyEnv(
        pattern=pattern,
        episode_length=episode_length,
        seed=seed
    )
    
    episode_rewards = []
    episode_lengths = []
    all_predictions = []
    all_labels = []
    action_counts = defaultdict(int)
    
    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed + episode)
        episode_reward = 0
        episode_len = 0
        done = False
        
        while not done:
            # Select action (deterministic for evaluation)
            action, _ = agent.select_action(state, deterministic=True)
            
            # Take action
            next_state, reward, done, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_len += 1
            action_counts[action] += 1
            
            # Collect predictions and labels for metrics
            if 'is_attack' in info:
                all_labels.append(1 if info['is_attack'] else 0)
                # Actions: 0=no_action, 1=light_throttle, 2=medium_throttle, 3=heavy_throttle, 4=block
                # Predict attack if action >= 3 (heavy throttle or block)
                # This matches environment's definition of "attack blocked" (gateway_env.py line 168)
                all_predictions.append(1 if action >= 3 else 0)
            
            state = next_state
            done = done or truncated
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_len)
    
    # Compute metrics
    metrics = {}
    if len(all_labels) > 0 and len(all_predictions) > 0:
        detection_metrics = compute_metrics(
            np.array(all_labels),        # Ground truth (true_labels)
            np.array(all_predictions)    # Model predictions (predicted_labels)
        )
        # Convert AnomalyDetectionMetrics object to dictionary
        metrics.update(detection_metrics.to_dict())
    
    # Add episode statistics
    metrics['avg_reward'] = float(np.mean(episode_rewards))
    metrics['std_reward'] = float(np.std(episode_rewards))
    metrics['avg_episode_length'] = float(np.mean(episode_lengths))
    metrics['action_distribution'] = {k: int(v) for k, v in action_counts.items()}
    
    return metrics


def generate_evaluation_report(
    results: Dict,
    output_dir: Path,
    model_name: str
):
    """Generate comprehensive evaluation report with visualizations"""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save JSON report
    report_path = output_dir / f"evaluation_report_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ JSON report saved to {report_path}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # 1. Reward comparison across patterns
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Subplot 1: Average Rewards
    patterns = list(results['pattern_results'].keys())
    avg_rewards = [results['pattern_results'][p]['avg_reward'] for p in patterns]
    std_rewards = [results['pattern_results'][p]['std_reward'] for p in patterns]
    
    axes[0, 0].bar(patterns, avg_rewards, yerr=std_rewards, capsize=5, alpha=0.7, color='skyblue')
    axes[0, 0].set_xlabel('Traffic Pattern')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].set_title('Average Reward by Traffic Pattern')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Subplot 2: Detection Metrics (F1, Precision, Recall)
    metrics_to_plot = ['f1_score', 'precision', 'recall']
    x = np.arange(len(patterns))
    width = 0.25
    
    for i, metric in enumerate(metrics_to_plot):
        values = [results['pattern_results'][p].get(metric, 0) for p in patterns]
        axes[0, 1].bar(x + i*width, values, width, label=metric.replace('_', ' ').title(), alpha=0.8)
    
    axes[0, 1].set_xlabel('Traffic Pattern')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_title('Detection Performance Metrics')
    axes[0, 1].set_xticks(x + width)
    axes[0, 1].set_xticklabels(patterns, rotation=45, ha='right')
    axes[0, 1].legend()
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # Subplot 3: Action Distribution
    all_actions = defaultdict(int)
    for pattern in patterns:
        action_dist = results['pattern_results'][pattern]['action_distribution']
        for action, count in action_dist.items():
            all_actions[int(action)] += count
    
    action_labels = ['No Action', 'Light Throttle', 'Medium Throttle', 'Heavy Throttle', 'Block']
    action_counts_list = [all_actions.get(i, 0) for i in range(5)]
    
    axes[1, 0].pie(action_counts_list, labels=action_labels, autopct='%1.1f%%', startangle=90)
    axes[1, 0].set_title('Overall Action Distribution')
    
    # Subplot 4: ROC-AUC scores
    roc_aucs = [results['pattern_results'][p].get('roc_auc', 0) for p in patterns]
    colors = ['green' if auc >= 0.8 else 'orange' if auc >= 0.6 else 'red' for auc in roc_aucs]
    
    axes[1, 1].barh(patterns, roc_aucs, color=colors, alpha=0.7)
    axes[1, 1].set_xlabel('ROC-AUC Score')
    axes[1, 1].set_title('Detection ROC-AUC by Pattern')
    axes[1, 1].axvline(x=0.8, color='green', linestyle='--', alpha=0.5, label='Good (≥0.8)')
    axes[1, 1].axvline(x=0.6, color='orange', linestyle='--', alpha=0.5, label='Fair (≥0.6)')
    axes[1, 1].legend()
    axes[1, 1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plot_path = output_dir / f"evaluation_plots_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Plots saved to {plot_path}")
    plt.close()
    
    # Generate text summary
    summary_path = output_dir / f"evaluation_summary_{timestamp}.txt"
    with open(summary_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write(f"EVALUATION REPORT - {model_name}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*70 + "\n\n")
        
        # Overall statistics
        f.write("OVERALL STATISTICS\n")
        f.write("-"*70 + "\n")
        all_rewards = [r['avg_reward'] for r in results['pattern_results'].values()]
        f.write(f"Average Reward (all patterns): {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}\n")
        
        all_f1 = [r.get('f1_score', 0) for r in results['pattern_results'].values()]
        f.write(f"Average F1 Score: {np.mean(all_f1):.4f}\n")
        
        all_precision = [r.get('precision', 0) for r in results['pattern_results'].values()]
        f.write(f"Average Precision: {np.mean(all_precision):.4f}\n")
        
        all_recall = [r.get('recall', 0) for r in results['pattern_results'].values()]
        f.write(f"Average Recall: {np.mean(all_recall):.4f}\n\n")
        
        # Per-pattern results
        f.write("PER-PATTERN RESULTS\n")
        f.write("-"*70 + "\n")
        for pattern, metrics in results['pattern_results'].items():
            f.write(f"\n{pattern.upper()}\n")
            f.write(f"  Reward: {metrics['avg_reward']:.2f} ± {metrics['std_reward']:.2f}\n")
            f.write(f"  F1 Score: {metrics.get('f1_score', 0):.4f}\n")
            f.write(f"  Precision: {metrics.get('precision', 0):.4f}\n")
            f.write(f"  Recall: {metrics.get('recall', 0):.4f}\n")
            f.write(f"  ROC-AUC: {metrics.get('roc_auc', 0):.4f}\n")
            f.write(f"  Episode Length: {metrics['avg_episode_length']:.1f}\n")
    
    print(f"✓ Summary saved to {summary_path}")
    
    return report_path, plot_path, summary_path


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained federated RL model')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint (e.g., checkpoints/final_model.pt)')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file used for training')
    parser.add_argument('--num-episodes', type=int, default=50,
                        help='Number of episodes per pattern (default: 50)')
    parser.add_argument('--output-dir', type=str, default='results/evaluation',
                        help='Output directory for evaluation results')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--patterns', nargs='+', 
                        default=['normal_light', 'normal_moderate', 'normal_heavy',
                                'mixed_light_attack', 'mixed_heavy_attack'],
                        help='Traffic patterns to evaluate on')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print("="*70)
    print("FEDERATED RL MODEL EVALUATION")
    print("="*70)
    print(f"Model: {args.model}")
    print(f"Config: {args.config}")
    print(f"Device: {device}")
    print(f"Episodes per pattern: {args.num_episodes}")
    print("="*70)
    print()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Merge with defaults if needed
    if 'environment' not in config:
        config['environment'] = {'episode_length': 1000}
    if 'agent' not in config or 'network' not in config['agent']:
        if 'agent' not in config:
            config['agent'] = {}
        config['agent']['network'] = {'hidden_layers': [256, 128, 64], 'activation': 'relu'}
    
    # Load model
    agent = load_model(args.model, config, device)
    
    # Evaluate on each pattern
    print("\nEvaluating on different traffic patterns...")
    print("-"*70)
    
    results = {
        'model_path': args.model,
        'config_path': args.config,
        'timestamp': datetime.now().isoformat(),
        'num_episodes': args.num_episodes,
        'device': device,
        'pattern_results': {}
    }
    
    for pattern in args.patterns:
        print(f"\nPattern: {pattern}")
        print("  Running episodes...", end='', flush=True)
        
        pattern_metrics = evaluate_on_pattern(
            agent=agent,
            pattern=pattern,
            num_episodes=args.num_episodes,
            episode_length=config['environment']['episode_length'],
            device=device
        )
        
        results['pattern_results'][pattern] = pattern_metrics
        
        print(f" ✓")
        print(f"  Reward: {pattern_metrics['avg_reward']:.2f} ± {pattern_metrics['std_reward']:.2f}")
        if 'f1_score' in pattern_metrics:
            print(f"  F1 Score: {pattern_metrics['f1_score']:.4f}")
            print(f"  Precision: {pattern_metrics['precision']:.4f}")
            print(f"  Recall: {pattern_metrics['recall']:.4f}")
    
    print("\n" + "="*70)
    print("GENERATING EVALUATION REPORT")
    print("="*70)
    
    # Generate report
    output_dir = Path(args.output_dir)
    model_name = Path(args.model).stem
    
    report_path, plot_path, summary_path = generate_evaluation_report(
        results=results,
        output_dir=output_dir,
        model_name=model_name
    )
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)
    print(f"Results saved to: {output_dir}")
    print(f"  - JSON Report: {report_path.name}")
    print(f"  - Visualizations: {plot_path.name}")
    print(f"  - Text Summary: {summary_path.name}")
    print("="*70)


if __name__ == "__main__":
    main()
