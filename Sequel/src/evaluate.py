import argparse
import yaml
import os
import sys
import numpy as np
import pandas as pd
import json
from stable_baselines3 import PPO, A2C, DQN
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../envs/password_app'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../envs/wordle_app'))

from password_env import PasswordAppEnv
from wordle_env import WordleEnv


def load_model(model_path, algo_name):
    """Load trained model"""
    if algo_name == 'ppo':
        return PPO.load(model_path)
    elif algo_name == 'a2c':
        return A2C.load(model_path)
    elif algo_name == 'dqn':
        return DQN.load(model_path)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")


def evaluate_agent(env, model, n_episodes=100, render=False, deterministic=True):
    """Evaluate agent for n episodes"""
    
    episode_metrics = []
    episode_rewards = []
    episode_lengths = []
    
    for episode in tqdm(range(n_episodes), desc="Evaluating"):
        obs, _ = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            
            if render:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        if 'metrics' in info:
            episode_metrics.append(info['metrics'])
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'metrics': episode_metrics,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths)
    }


def aggregate_password_metrics(episode_metrics):
    """Aggregate metrics for password app"""
    df = pd.DataFrame(episode_metrics)
    
    # Convert sets to counts
    if 'pages_visited' in df.columns:
        df['num_pages_visited'] = df['pages_visited'].apply(lambda x: len(x) if isinstance(x, set) else 0)
    if 'fields_interacted' in df.columns:
        df['num_fields_interacted'] = df['fields_interacted'].apply(lambda x: len(x) if isinstance(x, set) else 0)
    
    aggregated = {
        'total_episodes': len(df),
        'success_rate': df['success_count'].sum() / len(df) if 'success_count' in df.columns else 0,
        'avg_pages_visited': df['num_pages_visited'].mean() if 'num_pages_visited' in df.columns else 0,
        'avg_fields_interacted': df['num_fields_interacted'].mean() if 'num_fields_interacted' in df.columns else 0,
        'honeypot_triggers': df['honeypot_triggered'].sum() if 'honeypot_triggered' in df.columns else 0,
        'rate_limits': df['rate_limited'].sum() if 'rate_limited' in df.columns else 0,
        'session_timeouts': df['session_timeouts'].sum() if 'session_timeouts' in df.columns else 0,
        'race_conditions': df['race_conditions'].sum() if 'race_conditions' in df.columns else 0,
        'forms_submitted': df['forms_submitted'].sum() if 'forms_submitted' in df.columns else 0,
        'avg_time_per_episode': df['total_time'].mean() if 'total_time' in df.columns else 0,
    }
    
    # Count unique validation errors
    all_errors = []
    for metrics in episode_metrics:
        if 'validation_errors' in metrics:
            all_errors.extend(metrics['validation_errors'])
    
    aggregated['unique_validation_errors'] = len(set(str(e) for e in all_errors))
    aggregated['total_validation_errors'] = len(all_errors)
    
    return aggregated, df


def aggregate_wordle_metrics(episode_metrics):
    """Aggregate metrics for wordle app"""
    
    # Extract numeric data
    numeric_metrics = []
    for m in episode_metrics:
        numeric_metrics.append({
            'wins': m.get('wins', 0),
            'losses': m.get('losses', 0),
            'total_guesses': m.get('total_guesses', 0),
            'average_guesses': m.get('average_guesses', 0)
        })
    
    df = pd.DataFrame(numeric_metrics)
    
    aggregated = {
        'total_episodes': len(df),
        'win_rate': df['wins'].sum() / len(df),
        'avg_guesses_per_game': df['total_guesses'].mean(),
        'total_wins': df['wins'].sum(),
        'total_losses': df['losses'].sum(),
    }
    
    # Unique words tried (across all episodes)
    all_unique_words = set()
    for m in episode_metrics:
        if 'unique_words_tried' in m:
            # Already a set or convert from list
            if isinstance(m['unique_words_tried'], set):
                all_unique_words.update(m['unique_words_tried'])
    
    aggregated['total_unique_words_explored'] = len(all_unique_words)
    
    return aggregated, df


def plot_evaluation_results(results, output_dir, app_name):
    """Generate plots for evaluation results"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Reward distribution
    plt.figure(figsize=(10, 6))
    plt.hist(results['rewards'], bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Episode Reward')
    plt.ylabel('Frequency')
    plt.title(f'Reward Distribution - {app_name}')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'reward_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Episode length distribution
    plt.figure(figsize=(10, 6))
    plt.hist(results['lengths'], bins=30, edgecolor='black', alpha=0.7, color='orange')
    plt.xlabel('Episode Length')
    plt.ylabel('Frequency')
    plt.title(f'Episode Length Distribution - {app_name}')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'length_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Rewards over episodes
    plt.figure(figsize=(12, 6))
    plt.plot(results['rewards'], alpha=0.6, linewidth=0.8)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'Rewards Over Episodes - {app_name}')
    plt.grid(True, alpha=0.3)
    
    # Add moving average
    window = min(10, len(results['rewards']) // 10)
    if window > 1:
        moving_avg = pd.Series(results['rewards']).rolling(window=window).mean()
        plt.plot(moving_avg, color='red', linewidth=2, label=f'{window}-episode MA')
        plt.legend()
    
    plt.savefig(os.path.join(output_dir, 'rewards_over_time.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved plots to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained DRL agent')
    parser.add_argument('-m', '--model', type=str, required=True,
                       help='Path to trained model (.zip)')
    parser.add_argument('-c', '--config', type=str, required=True,
                       help='Path to training config')
    parser.add_argument('-n', '--n-episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render environment during evaluation')
    parser.add_argument('--deterministic', action='store_true', default=True,
                       help='Use deterministic policy')
    parser.add_argument('-o', '--output', type=str, default='results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    app_name = config['app']
    algo_name = config['algorithm']
    persona = config['persona']
    seed = config.get('seed', 42)
    
    print(f"\n{'='*60}")
    print(f"Evaluation Configuration:")
    print(f"  Model: {args.model}")
    print(f"  App: {app_name}")
    print(f"  Algorithm: {algo_name}")
    print(f"  Persona: {persona}")
    print(f"  Episodes: {args.n_episodes}")
    print(f"{'='*60}\n")
    
    # Create environment
    if app_name == 'password':
        env = PasswordAppEnv(
            base_url="http://localhost:8000",
            persona=persona,
            headless=True
        )
    elif app_name == 'wordle':
        env = WordleEnv(
            word_size=5,
            persona=persona,
            max_guesses=6
        )
    else:
        raise ValueError(f"Unknown app: {app_name}")
    
    # Load model
    print("Loading model...")
    model = load_model(args.model, algo_name)
    
    # Evaluate
    print(f"\nEvaluating for {args.n_episodes} episodes...")
    results = evaluate_agent(
        env, model, 
        n_episodes=args.n_episodes,
        render=args.render,
        deterministic=args.deterministic
    )
    
    # Aggregate metrics
    print("\nAggregating metrics...")
    if app_name == 'password':
        aggregated, df = aggregate_password_metrics(results['metrics'])
    elif app_name == 'wordle':
        aggregated, df = aggregate_wordle_metrics(results['metrics'])
    
    # Print summary
    print(f"\n{'='*60}")
    print("Evaluation Results:")
    print(f"  Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"  Mean Length: {results['mean_length']:.2f} ± {results['std_length']:.2f}")
    print(f"\nApp-Specific Metrics:")
    for key, value in aggregated.items():
        print(f"  {key}: {value}")
    print(f"{'='*60}\n")
    
    # Save results
    output_dir = os.path.join(args.output, f"{app_name}_{algo_name}_{persona}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save metrics to CSV
    df.to_csv(os.path.join(output_dir, 'episode_metrics.csv'), index=False)
    
    # Save aggregated metrics
    with open(os.path.join(output_dir, 'aggregated_metrics.json'), 'w') as f:
        json.dump(aggregated, f, indent=2, default=str)
    
    # Save full results
    results_save = {
        'rewards': results['rewards'],
        'lengths': results['lengths'],
        'mean_reward': results['mean_reward'],
        'std_reward': results['std_reward'],
        'mean_length': results['mean_length'],
        'std_length': results['std_length'],
        'aggregated': aggregated
    }
    with open(os.path.join(output_dir, 'full_results.json'), 'w') as f:
        json.dump(results_save, f, indent=2, default=str)
    
    # Generate plots
    plot_evaluation_results(results, output_dir, app_name)
    
    print(f"Results saved to: {output_dir}")
    
    # Cleanup
    env.close()


if __name__ == '__main__':
    main()
