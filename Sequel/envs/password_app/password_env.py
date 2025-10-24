import gymnasium as gym
from gymnasium import spaces
import numpy as np
import time
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
import random
import string

class PasswordAppEnv(gym.Env):
    """
    Gymnasium environment for testing a multi-step password signup flow.
    
    Actions:
    0: Fill name field
    1: Fill email field  
    2: Fill display_name field
    3: Click next to credentials
    4: Fill password field
    5: Fill confirm_password field
    6: Select recovery word 1
    7: Select recovery word 2
    8: Select recovery word 3
    9: Complete captcha
    10: Click review
    11: Click submit
    12: Wait/idle
    13: Clear field (strategic backspace)
    14: Trigger honeypot (intentional)
    15: Submit too fast (race condition)
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self, base_url="http://localhost:8000", persona="explorer", headless=True):
        super().__init__()
        
        self.base_url = base_url
        self.persona = persona
        self.headless = headless
        
        # Action space: 16 discrete actions
        self.action_space = spaces.Discrete(16)
        
        # Observation space: [step, fields_filled, errors_count, session_time, attempts]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([3, 10, 10, 120, 20], dtype=np.float32),
            dtype=np.float32
        )
        
        # Playwright browser
        self.playwright = None
        self.browser = None
        self.page = None
        
        # Episode state
        self.current_step = 0
        self.fields_filled = 0
        self.errors_encountered = []
        self.start_time = 0
        self.attempts = 0
        self.session_expired = False
        self.success = False
        
        # Metrics
        self.metrics = {
            'pages_visited': set(),
            'validation_errors': [],
            'fields_interacted': set(),
            'honeypot_triggered': 0,
            'rate_limited': 0,
            'session_timeouts': 0,
            'race_conditions': 0,
            'captcha_completed': 0,
            'forms_submitted': 0,
            'success_count': 0,
            'total_time': 0,
            'action_sequence': []
        }
        
    def _init_browser(self):
        """Initialize Playwright browser"""
        if self.playwright is None:
            self.playwright = sync_playwright().start()
            self.browser = self.playwright.chromium.launch(headless=self.headless)
            self.page = self.browser.new_page()
            
    def _close_browser(self):
        """Close browser and cleanup"""
        if self.page:
            self.page.close()
        if self.browser:
            self.browser.close()
        if self.playwright:
            self.playwright.stop()
        self.playwright = None
        self.browser = None
        self.page = None
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Close existing browser
        self._close_browser()
        
        # Initialize new browser
        self._init_browser()
        
        # Reset state
        self.current_step = 0
        self.fields_filled = 0
        self.errors_encountered = []
        self.start_time = time.time()
        self.attempts = 0
        self.session_expired = False
        self.success = False
        
        # Reset metrics
        for key in self.metrics:
            if isinstance(self.metrics[key], set):
                self.metrics[key] = set()
            elif isinstance(self.metrics[key], list):
                self.metrics[key] = []
            else:
                self.metrics[key] = 0
        
        # Navigate to start
        try:
            self.page.goto(self.base_url)
            self.metrics['pages_visited'].add('index')
            self.page.wait_for_selector('button[type="submit"]', timeout=5000)
            self.page.click('button[type="submit"]')
            self.metrics['pages_visited'].add('user_info')
        except Exception as e:
            print(f"Reset error: {e}")
        
        return self._get_observation(), {}
    
    def _get_observation(self):
        """Get current state observation"""
        session_time = time.time() - self.start_time
        return np.array([
            self.current_step,
            self.fields_filled,
            len(self.errors_encountered),
            session_time,
            self.attempts
        ], dtype=np.float32)
    
    def _generate_random_data(self, field_type):
        """Generate random valid data for fields"""
        if field_type == 'name':
            return ''.join(random.choices(string.ascii_lowercase, k=random.randint(4, 15)))
        elif field_type == 'email':
            name = ''.join(random.choices(string.ascii_lowercase, k=8))
            domain = random.choice(['gmail.com', 'yahoo.com', 'test.com'])
            return f"{name}@{domain}"
        elif field_type == 'display_name':
            return ''.join(random.choices(string.ascii_lowercase + string.digits, k=random.randint(4, 12)))
        elif field_type == 'password':
            letters = ''.join(random.choices(string.ascii_letters, k=6))
            digits = ''.join(random.choices(string.digits, k=3))
            return letters + digits
        return ""
    
    def step(self, action):
        reward = 0
        done = False
        truncated = False
        info = {}
        
        self.attempts += 1
        self.metrics['action_sequence'].append(action)
        
        try:
            # Action execution
            if action == 0:  # Fill name
                self._fill_field('#name', self._generate_random_data('name'))
                reward += self._get_persona_reward('field_filled', 1)
                
            elif action == 1:  # Fill email
                self._fill_field('#email', self._generate_random_data('email'))
                reward += self._get_persona_reward('field_filled', 1)
                
            elif action == 2:  # Fill display_name
                self._fill_field('#display_name', self._generate_random_data('display_name'))
                time.sleep(0.5)  # Wait for async check
                status = self.page.locator('#display_name_status').text_content()
                if 'taken' in status:
                    self.errors_encountered.append('display_name_taken')
                    reward += self._get_persona_reward('error_found', 5)
                reward += self._get_persona_reward('field_filled', 1)
                
            elif action == 3:  # Next to credentials
                if self.current_step == 0:
                    self.page.click('#toCreds')
                    time.sleep(0.5)
                    if 'credentials' in self.page.url:
                        self.current_step = 1
                        self.metrics['pages_visited'].add('credentials')
                        reward += self._get_persona_reward('progress', 10)
                        
            elif action == 4:  # Fill password
                if self.current_step >= 1:
                    pwd = self._generate_random_data('password')
                    self._fill_field('#password', pwd)
                    self._fill_field('#confirm_password', pwd)  # Auto-fill confirm
                    reward += self._get_persona_reward('field_filled', 2)
                    
            elif action == 5:  # Fill confirm_password separately
                if self.current_step >= 1:
                    # Intentionally mismatch sometimes
                    if random.random() < 0.2:
                        self._fill_field('#confirm_password', 'mismatch123')
                        reward += self._get_persona_reward('error_found', 3)
                    
            elif action == 6:  # Select recovery 1
                if self.current_step >= 1:
                    self._select_recovery('#r1')
                    reward += self._get_persona_reward('field_filled', 1)
                    
            elif action == 7:  # Select recovery 2
                if self.current_step >= 1:
                    self._select_recovery('#r2')
                    reward += self._get_persona_reward('field_filled', 1)
                    
            elif action == 8:  # Select recovery 3
                if self.current_step >= 1:
                    self._select_recovery('#r3')
                    reward += self._get_persona_reward('field_filled', 1)
                    
            elif action == 9:  # Complete captcha
                if self.current_step >= 1:
                    try:
                        slider = self.page.locator('#captcha_slider')
                        slider.fill('100')
                        self.metrics['captcha_completed'] += 1
                        reward += self._get_persona_reward('captcha', 5)
                    except:
                        pass
                        
            elif action == 10:  # Click review
                if self.current_step == 1:
                    self.page.click('#toReview')
                    time.sleep(0.5)
                    if 'review' in self.page.url:
                        self.current_step = 2
                        self.metrics['pages_visited'].add('review')
                        reward += self._get_persona_reward('progress', 10)
                        
            elif action == 11:  # Submit
                if self.current_step == 2:
                    self.page.click('#submitBtn')
                    time.sleep(1)
                    self.metrics['forms_submitted'] += 1
                    
                    # Check result
                    if 'success' in self.page.url:
                        self.success = True
                        self.metrics['success_count'] += 1
                        reward += self._get_persona_reward('success', 50)
                        done = True
                    elif 'failed' in self.page.url:
                        # Parse errors
                        self._parse_errors()
                        reward += self._get_persona_reward('error_found', 10)
                        done = True
                    elif 'session_expired' in self.page.url:
                        self.session_expired = True
                        self.metrics['session_timeouts'] += 1
                        reward += self._get_persona_reward('error_found', 15)
                        done = True
                        
            elif action == 12:  # Wait/idle
                time.sleep(1)
                reward += self._get_persona_reward('idle', -2)
                
            elif action == 13:  # Clear field
                if random.random() < 0.5:
                    self.page.keyboard.press('Backspace')
                    
            elif action == 14:  # Trigger honeypot
                self._fill_field('#middle_initial', 'X')
                self.metrics['honeypot_triggered'] += 1
                reward += self._get_persona_reward('error_found', 8)
                
            elif action == 15:  # Submit too fast (race condition)
                # Try to submit before display_name check completes
                if self.current_step == 0:
                    self._fill_field('#display_name', self._generate_random_data('display_name'))
                    self.page.click('#toCreds')  # Immediately click
                    time.sleep(0.3)
                    if '409' in self.page.content() or 'inconsistent' in self.page.content():
                        self.metrics['race_conditions'] += 1
                        reward += self._get_persona_reward('error_found', 20)
            
            # Check for session timeout
            if 'session_expired' in self.page.url and not self.session_expired:
                self.session_expired = True
                self.metrics['session_timeouts'] += 1
                reward += self._get_persona_reward('error_found', 15)
                done = True
            
            # Time-based truncation
            elapsed = time.time() - self.start_time
            if elapsed > 120:
                truncated = True
                reward += self._get_persona_reward('timeout', -10)
                
        except PlaywrightTimeout:
            reward += self._get_persona_reward('error_found', 5)
            self.errors_encountered.append('timeout')
        except Exception as e:
            reward += self._get_persona_reward('error_found', 3)
            self.errors_encountered.append(str(e)[:50])
        
        # Update metrics
        self.metrics['total_time'] = time.time() - self.start_time
        
        info = {
            'metrics': self.metrics.copy(),
            'success': self.success,
            'session_expired': self.session_expired,
            'errors': self.errors_encountered.copy()
        }
        
        return self._get_observation(), reward, done, truncated, info
    
    def _fill_field(self, selector, value):
        """Fill a form field"""
        try:
            self.page.locator(selector).fill(value)
            self.fields_filled += 1
            self.metrics['fields_interacted'].add(selector)
        except Exception as e:
            print(f"Fill field error {selector}: {e}")
    
    def _select_recovery(self, selector):
        """Select a recovery word"""
        try:
            options = self.page.locator(f'{selector} option').all()
            if len(options) > 0:
                idx = random.randint(0, min(len(options)-1, 14))
                self.page.locator(selector).select_option(index=idx)
                self.fields_filled += 1
                self.metrics['fields_interacted'].add(selector)
        except Exception as e:
            print(f"Select recovery error: {e}")
    
    def _parse_errors(self):
        """Parse validation errors from failed page"""
        try:
            # Check sessionStorage for errors
            errors = self.page.evaluate("() => sessionStorage.getItem('last_errors')")
            if errors:
                import json
                error_data = json.loads(errors)
                if 'errors' in error_data:
                    for err in error_data['errors']:
                        self.metrics['validation_errors'].append(err)
                        self.errors_encountered.append(err.get('msg', 'unknown'))
        except Exception as e:
            print(f"Parse errors: {e}")
    
    def _get_persona_reward(self, event_type, base_reward):
        """Calculate reward based on persona"""
        if self.persona == "explorer":
            # Rewards exploration and finding issues
            rewards = {
                'field_filled': 1,
                'progress': 10,
                'error_found': 15,
                'success': 30,
                'captcha': 5,
                'idle': -3,
                'timeout': -5
            }
        elif self.persona == "speedrunner":
            # Rewards fast completion
            rewards = {
                'field_filled': 0.5,
                'progress': 20,
                'error_found': 5,
                'success': 100,
                'captcha': 3,
                'idle': -5,
                'timeout': -20
            }
        elif self.persona == "validator":
            # Rewards finding validation errors
            rewards = {
                'field_filled': 0.5,
                'progress': 5,
                'error_found': 25,
                'success': 10,
                'captcha': 2,
                'idle': -1,
                'timeout': -5
            }
        else:  # survivor
            # Rewards avoiding errors and completing
            rewards = {
                'field_filled': 2,
                'progress': 15,
                'error_found': -5,
                'success': 80,
                'captcha': 8,
                'idle': -2,
                'timeout': -10
            }
        
        return rewards.get(event_type, base_reward)
    
    def close(self):
        """Cleanup environment"""
        self._close_browser()
    
    def render(self):
        """Render the environment (already visual via browser)"""
        pass