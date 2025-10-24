import sys
import os

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'envs/password_app'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'envs/wordle_app'))

def test_wordle_env():
    """Test Wordle environment"""
    print("\n" + "="*60)
    print("Testing Wordle Environment")
    print("="*60)
    
    from wordle_env import WordleEnv
    
    env = WordleEnv(word_size=5, persona="explorer")
    
    # Test reset
    obs, info = env.reset(seed=42)
    print(f"✓ Reset successful")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Observation: {obs}")
    
    # Test a few steps
    for i in range(5):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"\nStep {i+1}:")
        print(f"  Action: {action}")
        print(f"  Reward: {reward:.2f}")
        print(f"  Done: {done}")
        print(f"  Guess: {info.get('guess', 'N/A')}")
        
        if done:
            print(f"  Won: {info.get('won', False)}")
            break
    
    env.close()
    print("\n✓ Wordle environment test passed!")
    return True


def test_password_env():
    """Test Password environment (requires Flask app running)"""
    print("\n" + "="*60)
    print("Testing Password Environment")
    print("="*60)
    print("NOTE: This requires Flask app running on localhost:8000")
    
    try:
        import requests
        response = requests.get("http://localhost:8000", timeout=2)
        if response.status_code != 200:
            print("⚠ Flask app not responding correctly")
            return False
    except:
        print("⚠ Flask app not running. Skipping password env test.")
        print("  Start with: cd 'Original apps/Password' && python app.py")
        return False
    
    from password_env import PasswordAppEnv
    
    env = PasswordAppEnv(
        base_url="http://localhost:8000",
        persona="explorer",
        headless=True
    )
    
    # Test reset
    obs, info = env.reset(seed=42)
    print(f"✓ Reset successful")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Observation: {obs}")
    
    # Test a few actions
    test_actions = [0, 1, 2, 3]  # Fill fields and navigate
    
    for i, action in enumerate(test_actions):
        obs, reward, done, truncated, info = env.step(action)
        print(f"\nStep {i+1} (action {action}):")
        print(f"  Reward: {reward:.2f}")
        print(f"  Done: {done}")
        print(f"  Current step: {obs[0]}")
        
        if done:
            break
    
    env.close()
    print("\n✓ Password environment test passed!")
    return True


def test_training_imports():
    """Test that all training dependencies can be imported"""
    print("\n" + "="*60)
    print("Testing Training Dependencies")
    print("="*60)
    
    try:
        import gymnasium
        print("✓ gymnasium")
    except ImportError as e:
        print(f"✗ gymnasium: {e}")
        return False
    
    try:
        from stable_baselines3 import PPO, A2C, DQN
        print("✓ stable_baselines3 (PPO, A2C, DQN)")
    except ImportError as e:
        print(f"✗ stable_baselines3: {e}")
        return False
    
    try:
        import torch
        print(f"✓ torch (version {torch.__version__})")
        print(f"  CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"✗ torch: {e}")
        return False
    
    try:
        import numpy
        import pandas
        import matplotlib
        print("✓ numpy, pandas, matplotlib")
    except ImportError as e:
        print(f"✗ data/plotting libraries: {e}")
        return False
    
    try:
        import yaml
        print("✓ yaml")
    except ImportError as e:
        print(f"✗ yaml: {e}")
        return False
    
    try:
        from playwright.sync_api import sync_playwright
        print("✓ playwright")
    except ImportError as e:
        print(f"✗ playwright: {e}")
        return False
    
    print("\n✓ All training dependencies available!")
    return True


def test_config_files():
    """Test that config files exist and are valid"""
    print("\n" + "="*60)
    print("Testing Configuration Files")
    print("="*60)
    
    import yaml
    
    config_files = [
        "configs/password_ppo_explorer.yaml",
        "configs/password_ppo_speedrunner.yaml",
        "configs/password_a2c_explorer.yaml",
        "configs/wordle_ppo_explorer.yaml",
        "configs/wordle_ppo_speedrunner.yaml",
        "configs/wordle_a2c_validator.yaml",
        "configs/wordle_dqn_survivor.yaml"
    ]
    
    all_valid = True
    for config_file in config_files:
        if not os.path.exists(config_file):
            print(f"✗ Missing: {config_file}")
            all_valid = False
            continue
        
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            
            # Check required fields
            required = ['app', 'algorithm', 'persona', 'seed', 'total_timesteps']
            missing = [k for k in required if k not in config]
            
            if missing:
                print(f"✗ {config_file}: missing {missing}")
                all_valid = False
            else:
                print(f"✓ {config_file}")
        except Exception as e:
            print(f"✗ {config_file}: {e}")
            all_valid = False
    
    if all_valid:
        print("\n✓ All config files valid!")
    return all_valid


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("DRL AUTOMATED TESTING - ENVIRONMENT TESTS")
    print("="*60)
    
    results = {}
    
    # Test imports first
    results['imports'] = test_training_imports()
    
    # Test config files
    results['configs'] = test_config_files()
    
    # Test environments
    results['wordle'] = test_wordle_env()
    results['password'] = test_password_env()
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:.<30} {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*60)
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("You can now run: python src/train.py -c configs/wordle_ppo_explorer.yaml")
    else:
        print("⚠ SOME TESTS FAILED")
        print("Fix the issues above before training")
    print("="*60 + "\n")
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())