import argparse
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_results(result_dirs):
    """Load results from multiple directories"""
    all_results = {}
    
    for result_dir in result_dirs:
        name = os.path.basename(result_dir)
        
        # Load aggregated metrics
        agg_file = os.path.join(result_dir, 'aggregated_metrics.json')
        full_file = os.path.join(result_dir, 'full_results.json')
        
        if os.path.exists(agg_file):
            with open(agg_file, 'r') as f:
                aggregated = json.load(f)
        else:
            aggregated = {}
        
        if os.path.exists(full_file):
            with open(full_file, 'r') as f:
                full = json.load(f)
        else:
            full = {}
        
        all_results[name] = {
            'aggregated': aggregated,
            'rewards': full.get('rewards', []),
            'lengths': full.get('lengths', []),
            'mean_reward': full.get('mean_reward', 0),
            'std_reward': full.get('std_reward', 0)
        }
    
    return all_results


def plot_reward_comparison(results, output_path):
    """Compare reward distributions"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Box plot
    data = []
    labels = []
    for name, result in results.items():
        data.append(result['rewards'])
        labels.append(name.replace('_', '\n'))
    
    axes[0].boxplot(data, labels=labels)
    axes[0].set_ylabel('Episode Reward')
    axes[0].set_title('Reward Distribution Comparison')
    axes[0].grid(True, alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Bar plot of mean rewards
    means = [result['mean_reward'] for result in results.values()]
    stds = [result['std_reward'] for result in results.values()]
    x = np.arange(len(results))
    
    axes[1].bar(x, means, yerr=stds, capsize=5, alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45, ha='right')
    axes[1].set_ylabel('Mean Reward')
    axes[1].set_title('Mean Reward ± Std Dev')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved reward comparison to {output_path}")


def plot_metric_comparison(results, metrics, output_path, app_type='password'):
    """Compare specific metrics across models"""
    
    n_metrics = len(metrics)
    fig, axes = plt.subplots((n_metrics + 1) // 2, 2, figsize=(15, 4 * ((n_metrics + 1) // 2)))
    axes = axes.flatten() if n_metrics > 1 else [axes]
    
    for idx, metric in enumerate(metrics):
        values = []
        labels = []
        
        for name, result in results.items():
            if metric in result['aggregated']:
                values.append(result['aggregated'][metric])
                labels.append(name.replace('_', '\n'))
        
        if values:
            axes[idx].bar(range(len(values)), values, alpha=0.7)
            axes[idx].set_xticks(range(len(values)))
            axes[idx].set_xticklabels(labels, rotation=45, ha='right')
            axes[idx].set_ylabel(metric.replace('_', ' ').title())
            axes[idx].set_title(f'{metric.replace("_", " ").title()}')
            axes[idx].grid(True, alpha=0.3, axis='y')
    
    # Hide empty subplots
    for idx in range(len(metrics), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved metric comparison to {output_path}")


def plot_learning_curves(log_dirs, output_path):
    """Plot learning curves from training logs"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    for log_dir in log_dirs:
        name = os.path.basename(log_dir)
        metrics_file = os.path.join(log_dir, 'training_metrics.json')
        
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
            
            rewards = metrics.get('episode_rewards', [])
            lengths = metrics.get('episode_lengths', [])
            
            if rewards:
                # Plot rewards
                axes[0].plot(rewards, alpha=0.6, label=name, linewidth=0.8)
                
                # Moving average
                window = min(10, len(rewards) // 10)
                if window > 1:
                    ma = pd.Series(rewards).rolling(window=window).mean()
                    axes[0].plot(ma, linewidth=2)
            
            if lengths:
                # Plot lengths
                axes[1].plot(lengths, alpha=0.6, label=name, linewidth=0.8)
    
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Learning Curves - Rewards')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Length')
    axes[1].set_title('Learning Curves - Episode Lengths')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved learning curves to {output_path}")


def generate_comparison_table(results, output_path):
    """Generate comparison table"""
    
    data = []
    for name, result in results.items():
        row = {
            'Model': name,
            'Mean Reward': f"{result['mean_reward']:.2f} ± {result['std_reward']:.2f}",
        }
        
        # Add key metrics
        for key, value in result['aggregated'].items():
            if isinstance(value, (int, float)):
                row[key.replace('_', ' ').title()] = f"{value:.3f}" if isinstance(value, float) else str(value)
        
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Save as CSV
    csv_path = output_path.replace('.txt', '.csv')
    df.to_csv(csv_path, index=False)
    
    # Save as formatted text
    with open(output_path, 'w') as f:
        f.write("="*100 + "\n")
        f.write("MODEL COMPARISON TABLE\n")
        f.write("="*100 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\n" + "="*100 + "\n")
    
    print(f"Saved comparison table to {output_path}")
    print(f"Saved comparison CSV to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare multiple trained models')
    parser.add_argument('-r', '--results', nargs='+', required=True,
                       help='Result directories to compare')
    parser.add_argument('-l', '--logs', nargs='+',
                       help='Log directories for learning curves')
    parser.add_argument('-o', '--output', type=str, default='comparison',
                       help='Output directory')
    parser.add_argument('--app', type=str, choices=['password', 'wordle'],
                       required=True, help='Application type')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("Loading results...")
    results = load_results(args.results)
    print(f"Loaded {len(results)} models")
    print(f"{'='*60}\n")
    
    # Generate comparison plots
    print("Generating comparison plots...")
    
    # Reward comparison
    plot_reward_comparison(
        results,
        os.path.join(args.output, 'reward_comparison.png')
    )
    
    # App-specific metrics
    if args.app == 'password':
        metrics = [
            'success_rate',
            'honeypot_triggers',
            'session_timeouts',
            'race_conditions',
            'total_validation_errors',
            'avg_pages_visited'
        ]
    else:  # wordle
        metrics = [
            'win_rate',
            'avg_guesses_per_game',
            'total_unique_words_explored'
        ]
    
    plot_metric_comparison(
        results,
        metrics,
        os.path.join(args.output, 'metrics_comparison.png'),
        app_type=args.app
    )
    
    # Learning curves
    if args.logs:
        plot_learning_curves(
            args.logs,
            os.path.join(args.output, 'learning_curves.png')
        )
    
    # Comparison table
    generate_comparison_table(
        results,
        os.path.join(args.output, 'comparison_table.txt')
    )
    
    print(f"\n{'='*60}")
    print(f"Comparison complete. Results saved to: {args.output}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()