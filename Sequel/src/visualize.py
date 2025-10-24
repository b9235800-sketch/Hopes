import argparse
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 9


def load_data(result_dir):
    """Load all data from result directory"""
    data = {}
    
    # Load aggregated metrics
    agg_file = os.path.join(result_dir, 'aggregated_metrics.json')
    if os.path.exists(agg_file):
        with open(agg_file, 'r') as f:
            data['aggregated'] = json.load(f)
    
    # Load full results
    full_file = os.path.join(result_dir, 'full_results.json')
    if os.path.exists(full_file):
        with open(full_file, 'r') as f:
            data['full'] = json.load(f)
    
    # Load episode metrics
    csv_file = os.path.join(result_dir, 'episode_metrics.csv')
    if os.path.exists(csv_file):
        data['df'] = pd.read_csv(csv_file)
    
    return data


def create_dashboard(data, output_path, app_name, model_name):
    """Create comprehensive dashboard visualization"""
    
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
    
    rewards = data['full']['rewards']
    lengths = data['full']['lengths']
    agg = data['aggregated']
    
    # 1. Reward over time with moving average
    ax1 = fig.add_subplot(gs[0, :2])
    episodes = range(len(rewards))
    ax1.plot(episodes, rewards, alpha=0.4, linewidth=0.5, color='steelblue')
    
    # Moving averages
    for window in [10, 50]:
        ma = pd.Series(rewards).rolling(window=window).mean()
        ax1.plot(episodes, ma, linewidth=2, label=f'{window}-episode MA')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Learning Curve with Moving Averages')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Reward distribution with statistics
    ax2 = fig.add_subplot(gs[0, 2:])
    ax2.hist(rewards, bins=40, edgecolor='black', alpha=0.7, color='steelblue')
    ax2.axvline(np.mean(rewards), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(rewards):.1f}')
    ax2.axvline(np.median(rewards), color='green', linestyle='--', linewidth=2,
                label=f'Median: {np.median(rewards):.1f}')
    ax2.set_xlabel('Reward')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Reward Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Episode length over time
    ax3 = fig.add_subplot(gs[1, :2])
    ax3.plot(episodes, lengths, alpha=0.4, linewidth=0.5, color='darkorange')
    ma_length = pd.Series(lengths).rolling(window=20).mean()
    ax3.plot(episodes, ma_length, linewidth=2, color='darkred', label='20-episode MA')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Length')
    ax3.set_title('Episode Length Over Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Reward vs Length scatter
    ax4 = fig.add_subplot(gs[1, 2:])
    scatter = ax4.scatter(lengths, rewards, alpha=0.5, s=20, c=episodes, cmap='viridis')
    ax4.set_xlabel('Episode Length')
    ax4.set_ylabel('Reward')
    ax4.set_title('Reward vs Episode Length')
    plt.colorbar(scatter, ax=ax4, label='Episode')
    ax4.grid(True, alpha=0.3)
    
    # 5-8. App-specific metrics
    if app_name == 'password':
        # Success rate
        ax5 = fig.add_subplot(gs[2, 0])
        success_rate = agg.get('success_rate', 0)
        ax5.bar(['Success\nRate'], [success_rate], color='green', alpha=0.7)
        ax5.set_ylim([0, 1])
        ax5.set_ylabel('Rate')
        ax5.set_title('Success Rate')
        ax5.text(0, success_rate + 0.05, f'{success_rate:.2%}', 
                ha='center', fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='y')
        
        # Issues found
        ax6 = fig.add_subplot(gs[2, 1])
        issues = {
            'Honeypot': agg.get('honeypot_triggers', 0),
            'Timeouts': agg.get('session_timeouts', 0),
            'Race\nCond.': agg.get('race_conditions', 0)
        }
        bars = ax6.bar(issues.keys(), issues.values(), alpha=0.7, 
                      color=['red', 'orange', 'purple'])
        ax6.set_ylabel('Count')
        ax6.set_title('Issues Detected')
        ax6.tick_params(axis='x', rotation=0)
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        ax6.grid(True, alpha=0.3, axis='y')
        
        # Validation errors
        ax7 = fig.add_subplot(gs[2, 2])
        errors = {
            'Unique': agg.get('unique_validation_errors', 0),
            'Total': agg.get('total_validation_errors', 0)
        }
        bars = ax7.bar(errors.keys(), errors.values(), alpha=0.7, 
                      color=['skyblue', 'navy'])
        ax7.set_ylabel('Count')
        ax7.set_title('Validation Errors')
        for bar in bars:
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        ax7.grid(True, alpha=0.3, axis='y')
        
        # Coverage metrics
        ax8 = fig.add_subplot(gs[2, 3])
        coverage = {
            'Pages': agg.get('avg_pages_visited', 0),
            'Fields': agg.get('avg_fields_interacted', 0)
        }
        bars = ax8.bar(coverage.keys(), coverage.values(), alpha=0.7,
                      color=['teal', 'olive'])
        ax8.set_ylabel('Average Count')
        ax8.set_title('Coverage Metrics')
        for bar in bars:
            height = bar.get_height()
            ax8.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom')
        ax8.grid(True, alpha=0.3, axis='y')
        
    else:  # wordle
        # Win rate
        ax5 = fig.add_subplot(gs[2, 0])
        win_rate = agg.get('win_rate', 0)
        ax5.bar(['Win\nRate'], [win_rate], color='green', alpha=0.7)
        ax5.set_ylim([0, 1])
        ax5.set_ylabel('Rate')
        ax5.set_title('Win Rate')
        ax5.text(0, win_rate + 0.05, f'{win_rate:.2%}', 
                ha='center', fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='y')
        
        # Wins vs Losses
        ax6 = fig.add_subplot(gs[2, 1])
        outcomes = {
            'Wins': agg.get('total_wins', 0),
            'Losses': agg.get('total_losses', 0)
        }
        colors = ['green', 'red']
        bars = ax6.bar(outcomes.keys(), outcomes.values(), alpha=0.7, color=colors)
        ax6.set_ylabel('Count')
        ax6.set_title('Game Outcomes')
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        ax6.grid(True, alpha=0.3, axis='y')
        
        # Average guesses
        ax7 = fig.add_subplot(gs[2, 2])
        avg_guesses = agg.get('avg_guesses_per_game', 0)
        ax7.bar(['Avg\nGuesses'], [avg_guesses], alpha=0.7, color='navy')
        ax7.set_ylabel('Guesses')
        ax7.set_title('Average Guesses')
        ax7.text(0, avg_guesses + 0.2, f'{avg_guesses:.2f}', 
                ha='center', fontweight='bold')
        ax7.grid(True, alpha=0.3, axis='y')
        
        # Unique words
        ax8 = fig.add_subplot(gs[2, 3])
        unique_words = agg.get('total_unique_words_explored', 0)
        ax8.bar(['Unique\nWords'], [unique_words], alpha=0.7, color='purple')
        ax8.set_ylabel('Count')
        ax8.set_title('Words Explored')
        ax8.text(0, unique_words + 20, f'{int(unique_words)}', 
                ha='center', fontweight='bold')
        ax8.grid(True, alpha=0.3, axis='y')
    
    # Overall title
    fig.suptitle(f'DRL Testing Dashboard: {model_name}', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved dashboard to {output_path}")


def create_heatmap(multiple_results, output_path, metric_keys):
    """Create heatmap comparing metrics across models"""
    
    # Prepare data
    model_names = []
    metric_data = {key: [] for key in metric_keys}
    
    for name, data in multiple_results.items():
        model_names.append(name.replace('_', '\n'))
        agg = data['aggregated']
        
        for key in metric_keys:
            value = agg.get(key, 0)
            metric_data[key].append(value)
    
    # Create DataFrame
    df = pd.DataFrame(metric_data, index=model_names)
    
    # Normalize for better visualization
    df_norm = (df - df.min()) / (df.max() - df.min())
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(df_norm.T, annot=df.T, fmt='.2f', cmap='RdYlGn', 
                cbar_kws={'label': 'Normalized Score'}, ax=ax,
                linewidths=0.5, linecolor='gray')
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Metric')
    ax.set_title('Metric Comparison Heatmap', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved heatmap to {output_path}")


def create_radar_chart(data_dict, output_path, metrics):
    """Create radar chart comparing personas"""
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Number of variables
    num_vars = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    # Plot each persona
    colors = ['red', 'blue', 'green', 'orange']
    for idx, (name, data) in enumerate(data_dict.items()):
        agg = data['aggregated']
        
        # Get normalized values
        values = []
        for metric in metrics:
            value = agg.get(metric, 0)
            values.append(value)
        
        # Normalize to 0-1 scale
        max_vals = [max(data_dict[n]['aggregated'].get(m, 0) 
                       for n in data_dict.keys()) for m in metrics]
        normalized = [v / (max_val if max_val > 0 else 1) 
                     for v, max_val in zip(values, max_vals)]
        normalized += normalized[:1]
        
        # Plot
        ax.plot(angles, normalized, 'o-', linewidth=2, 
               label=name, color=colors[idx % len(colors)])
        ax.fill(angles, normalized, alpha=0.15, color=colors[idx % len(colors)])
    
    # Fix axis labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'])
    ax.grid(True)
    
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title('Persona Comparison (Normalized)', 
             size=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved radar chart to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Create visualizations for DRL results')
    parser.add_argument('-r', '--results', nargs='+', required=True,
                       help='Result directories')
    parser.add_argument('--app', type=str, required=True,
                       choices=['password', 'wordle'],
                       help='Application type')
    parser.add_argument('-o', '--output', type=str, default='visualizations',
                       help='Output directory')
    parser.add_argument('--dashboard', action='store_true',
                       help='Create dashboards for each result')
    parser.add_argument('--heatmap', action='store_true',
                       help='Create comparison heatmap')
    parser.add_argument('--radar', action='store_true',
                       help='Create radar chart')
    
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    # Load all data
    all_data = {}
    for result_dir in args.results:
        name = os.path.basename(result_dir)
        all_data[name] = load_data(result_dir)
    
    print(f"\nLoaded {len(all_data)} results")
    
    # Create dashboards
    if args.dashboard or len(args.results) == 1:
        for name, data in all_data.items():
            output_path = os.path.join(args.output, f'dashboard_{name}.png')
            create_dashboard(data, output_path, args.app, name)
    
    # Create heatmap
    if args.heatmap and len(all_data) > 1:
        if args.app == 'password':
            metrics = ['success_rate', 'honeypot_triggers', 'session_timeouts',
                      'race_conditions', 'total_validation_errors']
        else:
            metrics = ['win_rate', 'avg_guesses_per_game', 
                      'total_unique_words_explored']
        
        output_path = os.path.join(args.output, 'heatmap_comparison.png')
        create_heatmap(all_data, output_path, metrics)
    
    # Create radar chart
    if args.radar and len(all_data) > 1:
        if args.app == 'password':
            metrics = ['success_rate', 'honeypot_triggers', 'session_timeouts',
                      'race_conditions', 'unique_validation_errors']
        else:
            metrics = ['win_rate', 'total_wins', 'total_unique_words_explored']
        
        output_path = os.path.join(args.output, 'radar_comparison.png')
        create_radar_chart(all_data, output_path, metrics)
    
    print(f"\n✓ All visualizations saved to {args.output}/")


if __name__ == '__main__':
    main()
