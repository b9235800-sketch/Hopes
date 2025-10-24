import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sys
import os

# Add the Wordle app directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../Original apps/Wordle'))
import words_api

class WordleEnv(gym.Env):
    """
    Gymnasium environment for Wordle game testing.
    
    Actions: 
    - Discrete action space representing all possible 5-letter words (or subset)
    - For simplicity: action is an index into valid word list
    
    Observations:
    - Current guess count
    - Letter feedback from previous guesses (encoded)
    - Remaining valid words estimate
    """
    
    metadata = {'render_modes': ['human']}
    render_mode = 'human'
    
    def get_wrapper_attr(self, name):
        return getattr(self, name)
    
    def __init__(self, word_size=5, persona="explorer", max_guesses=6):
        super().__init__()
        
        self.word_size = word_size
        self.persona = persona
        self.max_guesses = max_guesses
        
        # Initialize word API
        self.word_api = words_api.Words(word_size)
        
        # Action space: index into valid words
        self.action_space = spaces.Discrete(len(self.word_api.words_list))
        
        # Observation space: [guess_count, letters_correct, letters_wrong_pos, unique_letters_tried]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0], dtype=np.float32),
            high=np.array([self.max_guesses, self.word_size, self.word_size*2, 26], dtype=np.float32),
            dtype=np.float32
        )
        
        # Episode state
        self.guess_count = 0
        self.won = False
        self.guesses_made = []
        self.letters_tried = set()
        self.correct_positions = 0
        self.wrong_position_letters = 0
        
        # Metrics
        self.metrics = {
            'total_guesses': 0,
            'wins': 0,
            'losses': 0,
            'average_guesses': 0,
            'unique_words_tried': set(),
            'letter_frequency_strategy': [],
            'first_guess_diversity': [],
            'guess_sequence': [],
            'time_per_guess': [],
            'letters_revealed_per_guess': []
        }
        
        self.episode_start_time = 0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
            self.word_api.set_seed(seed)
        
        # Select new word
        self.word_api.select_word()
        
        # Reset state
        self.guess_count = 0
        self.won = False
        self.guesses_made = []
        self.letters_tried = set()
        self.correct_positions = 0
        self.wrong_position_letters = 0
        
        import time
        self.episode_start_time = time.time()
        
        return self._get_observation(), {}
    
    def _get_observation(self):
        """Get current state observation"""
        return np.array([
            self.guess_count,
            self.correct_positions,
            self.wrong_position_letters,
            len(self.letters_tried)
        ], dtype=np.float32)
    
    def _calculate_feedback(self, guess):
        """Calculate feedback for a guess"""
        correct_pos = 0
        wrong_pos = 0
        letters_revealed = 0
        
        target_letters = list(self.word_api.word)
        guess_letters = list(guess.upper())
        
        # Check correct positions first
        for i in range(self.word_size):
            if self.word_api.is_at_right_position(i, guess_letters[i]):
                correct_pos += 1
                letters_revealed += 1
                target_letters[i] = None
                guess_letters[i] = None
        
        # Check wrong positions
        for i in range(self.word_size):
            if guess_letters[i] is not None:
                if guess_letters[i] in target_letters:
                    wrong_pos += 1
                    letters_revealed += 1
                    idx = target_letters.index(guess_letters[i])
                    target_letters[idx] = None
        
        return correct_pos, wrong_pos, letters_revealed
    
    def step(self, action):
        reward = 0
        done = False
        truncated = False
        
        import time
        guess_start = time.time()
        
        # Convert action to word
        if action >= len(self.word_api.words_list):
            action = action % len(self.word_api.words_list)
        
        guess = self.word_api.words_list[action].upper()
        
        # Track metrics
        self.guess_count += 1
        self.guesses_made.append(guess)
        self.metrics['unique_words_tried'].add(guess)
        self.metrics['guess_sequence'].append(guess)
        
        for letter in guess:
            self.letters_tried.add(letter)
        
        # Calculate feedback
        prev_correct = self.correct_positions
        prev_wrong = self.wrong_position_letters
        
        self.correct_positions, self.wrong_position_letters, letters_revealed = self._calculate_feedback(guess)
        
        self.metrics['letters_revealed_per_guess'].append(letters_revealed)
        
        # Reward calculation based on persona
        if self.word_api.is_valid_guess(guess):
            # Win!
            self.won = True
            self.metrics['wins'] += 1
            self.metrics['total_guesses'] += self.guess_count
            reward += self._get_persona_reward('win', self.guess_count)
            done = True
        else:
            # Not correct yet
            # Reward for progress
            if self.correct_positions > prev_correct:
                reward += self._get_persona_reward('correct_letter', 
                                                   self.correct_positions - prev_correct)
            
            if self.wrong_position_letters > prev_wrong:
                reward += self._get_persona_reward('wrong_position', 
                                                   self.wrong_position_letters - prev_wrong)
            
            # New letters discovered
            reward += self._get_persona_reward('new_letter', letters_revealed)
            
            # Penalty for guess
            reward += self._get_persona_reward('guess_made', 1)
            
            if self.guess_count >= self.max_guesses:
                # Loss
                self.metrics['losses'] += 1
                self.metrics['total_guesses'] += self.guess_count
                reward += self._get_persona_reward('loss', 0)
                done = True
        
        # Track time
        guess_time = time.time() - guess_start
        self.metrics['time_per_guess'].append(guess_time)
        
        # Calculate average
        if self.metrics['wins'] + self.metrics['losses'] > 0:
            self.metrics['average_guesses'] = (
                self.metrics['total_guesses'] / 
                (self.metrics['wins'] + self.metrics['losses'])
            )
        
        info = {
            'guess': guess,
            'target': self.word_api.word,
            'won': self.won,
            'correct_positions': self.correct_positions,
            'wrong_positions': self.wrong_position_letters,
            'metrics': {k: v for k, v in self.metrics.items() if not isinstance(v, set)}
        }
        
        return self._get_observation(), reward, done, truncated, info
    
    def _get_persona_reward(self, event_type, value):
        """Calculate reward based on persona"""
        if self.persona == "explorer":
            # Rewards discovering new information
            rewards = {
                'win': lambda v: 100 - v * 5,  # Win fast or slow, still good
                'loss': lambda v: -20,
                'correct_letter': lambda v: 15 * v,
                'wrong_position': lambda v: 8 * v,
                'new_letter': lambda v: 3 * v,
                'guess_made': lambda v: -1
            }
        elif self.persona == "speedrunner":
            # Rewards winning quickly
            rewards = {
                'win': lambda v: 200 - v * 30,  # Heavy penalty for slow wins
                'loss': lambda v: -50,
                'correct_letter': lambda v: 10 * v,
                'wrong_position': lambda v: 5 * v,
                'new_letter': lambda v: 2 * v,
                'guess_made': lambda v: -3
            }
        elif self.persona == "validator":
            # Rewards systematic exploration
            rewards = {
                'win': lambda v: 80,  # Consistent reward
                'loss': lambda v: -10,
                'correct_letter': lambda v: 20 * v,
                'wrong_position': lambda v: 12 * v,
                'new_letter': lambda v: 5 * v,
                'guess_made': lambda v: -0.5
            }
        else:  # survivor
            # Rewards not losing
            rewards = {
                'win': lambda v: 150 - v * 10,
                'loss': lambda v: -100,
                'correct_letter': lambda v: 12 * v,
                'wrong_position': lambda v: 6 * v,
                'new_letter': lambda v: 4 * v,
                'guess_made': lambda v: -2
            }
        
        reward_func = rewards.get(event_type, lambda v: 0)
        return reward_func(value)
    
    def render(self):
        """Render current state"""
        if len(self.guesses_made) > 0:
            print(f"\nGuess {self.guess_count}: {self.guesses_made[-1]}")
            print(f"Correct positions: {self.correct_positions}")
            print(f"Wrong positions: {self.wrong_position_letters}")
            print(f"Letters tried: {len(self.letters_tried)}")
    
    def close(self):
        """Cleanup"""
        pass