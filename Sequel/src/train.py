import argparse
import yaml
import os
import sys
import numpy as np
from datetime import datetime
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
import json

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../envs/password_app'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../envs/wordle_app'))

from password_env import PasswordAppEnv
from wordle_env import WordleEnv


class MetricsCallback(BaseCallback):
    """Custom callback for logging metrics"""
    
    def __init__(self, log_dir, verbose=0):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_metrics = []
        
    def _on_step(self):
        # Check if episode is done
        if self.locals.get('dones')[0]:
            info = self.locals.get('infos')[0]
            
            # Log episode metrics
            if 'metrics' in info:
                self.episode_metrics.append(info['metrics'])
            
            # Log rewards and lengths
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])
        
        return True
    
    def _on_training_end(self):
        """Save metrics to file"""
        metrics_file = os.path.join(self.log_dir, 'training_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump({
                'episode_rewards': self.episode_rewards,
                'episode_lengths': self.episode_lengths,
                'episode_metrics': self.episode_metrics
            }, f, indent=2, default=str)
        print(f"Saved metrics to {metrics_file}")


def make_env(app_name, persona, rank, seed=0):
    """Create environment factory"""
    def _init():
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
        
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def train(config):
    """Main training function"""
    
    # Extract config
    app_name = config['app']
    algo_name = config['algorithm']
    persona = config['persona']
    total_timesteps = config['total_timesteps']
    n_envs = config.get('n_envs', 1)
    seed = config['seed']
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"{app_name}_{algo_name}_{persona}_seed{seed}_{timestamp}"
    log_dir = os.path.join('logs', exp_name)
    model_dir = os.path.join('models', exp_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Training Configuration:")
    print(f"  App: {app_name}")
    print(f"  Algorithm: {algo_name}")
    print(f"  Persona: {persona}")
    print(f"  Total Timesteps: {total_timesteps}")
    print(f"  Seed: {seed}")
    print(f"  Log Dir: {log_dir}")
    print(f"{'='*60}\n")
    
    # Save config
    config_file = os.path.join(log_dir, 'config.yaml')
    with open(config_file, 'w') as f:
        yaml.dump(config, f)
    
    # Set seeds
    np.random.seed(seed)
    
    # Create vectorized environment
    if n_envs > 1:
        env = SubprocVecEnv([make_env(app_name, persona, i, seed) for i in range(n_envs)])
    else:
        env = DummyVecEnv([make_env(app_name, persona, 0, seed)])
    
    # Algorithm-specific hyperparameters
    algo_params = config.get('algo_params', {})
    
    # Create model
    if algo_name == 'ppo':
        model = PPO(
            'MlpPolicy',
            env,
            verbose=1,
            tensorboard_log=log_dir,
            seed=seed,
            **algo_params
        )
    elif algo_name == 'a2c':
        model = A2C(
            'MlpPolicy',
            env,
            verbose=1,
            tensorboard_log=log_dir,
            seed=seed,
            **algo_params
        )
    elif algo_name == 'dqn':
        model = DQN(
            'MlpPolicy',
            env,
            verbose=1,
            tensorboard_log=log_dir,
            seed=seed,
            **algo_params
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")
    
    # Custom buffer clearing callback
    class BufferClearCallback(BaseCallback):
        def __init__(self, verbose=0):
            super().__init__(verbose)
            self.last_clear = 0
            self.clear_freq = 10000  # Clear buffer every 10k steps
            
        def _on_step(self):
            if self.num_timesteps - self.last_clear >= self.clear_freq:
                if hasattr(self.model, 'replay_buffer'):
                    # Save a portion of experiences
                    buffer = self.model.replay_buffer
                    size = len(buffer)
                    indices = np.random.choice(size, size=min(1000, size), replace=False)
                    
                    experiences = [buffer.observations[i] for i in indices]
                    new_observations = [buffer.next_observations[i] for i in indices]
                    actions = [buffer.actions[i] for i in indices]
                    rewards = [buffer.rewards[i] for i in indices]
                    dones = [buffer.dones[i] for i in indices]
                    
                    # Clear buffer
                    self.model.replay_buffer.reset()
                    
                    # Add back sampled experiences
                    for i in range(len(indices)):
                        self.model.replay_buffer.add(
                            experiences[i],
                            new_observations[i],
                            actions[i],
                            rewards[i],
                            dones[i]
                        )
                    
                    self.last_clear = self.num_timesteps
            return True

    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=max(10000, total_timesteps // 10),
        save_path=model_dir,
        name_prefix='checkpoint'
    )
    
    metrics_callback = MetricsCallback(log_dir=log_dir)
    buffer_callback = BufferClearCallback()
    
    # Train
    print(f"\nStarting training for {total_timesteps} timesteps...")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_callback, metrics_callback, buffer_callback],
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    # Save final model
    final_model_path = os.path.join(model_dir, 'final_model.zip')
    model.save(final_model_path)
    print(f"\nSaved final model to: {final_model_path}")
    
    # Close environment
    env.close()
    
    return exp_name


def main():
    parser = argparse.ArgumentParser(description='Train DRL agent for automated testing')
    parser.add_argument('-c', '--config', type=str, required=True,
                       help='Path to config YAML file')
    parser.add_argument('--app', type=str, choices=['password', 'wordle'],
                       help='Override app name')
    parser.add_argument('--algo', type=str, choices=['ppo', 'a2c', 'dqn'],
                       help='Override algorithm')
    parser.add_argument('--persona', type=str, 
                       choices=['explorer', 'speedrunner', 'validator', 'survivor'],
                       help='Override persona')
    parser.add_argument('--seed', type=int, help='Override random seed')
    parser.add_argument('--timesteps', type=int, help='Override total timesteps')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with CLI arguments
    if args.app:
        config['app'] = args.app
    if args.algo:
        config['algorithm'] = args.algo
    if args.persona:
        config['persona'] = args.persona
    if args.seed is not None:
        config['seed'] = args.seed
    if args.timesteps:
        config['total_timesteps'] = args.timesteps
    
    # Train
    exp_name = train(config)
    print(f"\n{'='*60}")
    print(f"Training completed: {exp_name}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()