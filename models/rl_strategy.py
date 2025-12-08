"""
Reinforcement Learning Strategy Module for KL8 Lottery
强化学习选号策略模块

Implements RL-based number selection optimization:
- State: Current feature vector + historical context
- Action: Select which 10 numbers to pick
- Reward: Match count (weighted for jackpot)
- Policy: Q-learning / Policy Gradient approach
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import random
import config


class RLNumberSelector:
    """
    Reinforcement learning based number selection
    Uses tabular Q-learning with function approximation
    """
    
    def __init__(self, learning_rate: float = 0.1, 
                 discount_factor: float = 0.95,
                 epsilon: float = 0.1):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        
        # Q-table: state -> {action: value}
        # State is discretized feature vector
        # Action is number selection (represented as index into action space)
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # Value function for each number
        self.number_values = np.zeros(81)  # Value of selecting each number
        
        # Historical rewards
        self.reward_history = []
        
        # Action statistics
        self.action_counts = defaultdict(int)
        
        self.is_trained = False
    
    def _discretize_state(self, features: np.ndarray) -> tuple:
        """
        Convert continuous features to discrete state
        """
        # Discretize into bins
        if len(features) > 20:
            # Use first 20 features
            features = features[:20]
        
        # Bin each feature into 5 levels
        bins = np.digitize(features, [-2, -1, 0, 1, 2])
        return tuple(bins)
    
    def _get_state_from_draw(self, draw: np.ndarray, 
                              prev_draw: np.ndarray = None) -> tuple:
        """
        Create state representation from a draw
        """
        features = []
        
        # Sum feature
        features.append(np.sum(draw) / 1000)  # Normalized sum
        
        # Odd/even ratio
        odds = sum(1 for n in draw if n % 2 == 1)
        features.append(odds / 20)
        
        # Zone distribution
        for zone in range(8):
            count = sum(1 for n in draw if (n-1)//10 == zone)
            features.append(count / 20)
        
        # Tail distribution (top 5 tails)
        tail_counts = [sum(1 for n in draw if n % 10 == t) for t in range(5)]
        features.extend([c / 20 for c in tail_counts])
        
        # Consecutive count
        sorted_draw = sorted(draw)
        consec = sum(1 for i in range(1, len(sorted_draw)) 
                    if sorted_draw[i] == sorted_draw[i-1] + 1)
        features.append(consec / 10)
        
        return self._discretize_state(np.array(features))
    
    def _calculate_reward(self, selected: List[int], actual: List[int]) -> float:
        """
        Calculate reward based on match count
        Heavily weighted towards higher matches
        """
        selected_set = set(selected)
        actual_set = set(actual)
        hits = len(selected_set & actual_set)
        
        # Exponential reward for higher hits
        reward_table = {
            0: -10, 1: -8, 2: -5, 3: -2, 4: 0,
            5: 2, 6: 5, 7: 15, 8: 50, 9: 200, 10: 1000
        }
        
        return reward_table.get(hits, 0)
    
    def train(self, df: pd.DataFrame, n_episodes: int = 800):
        """
        Train the RL agent on historical data
        Enhanced with more episodes and better epsilon decay
        """
        print("Training RL Number Selector...")
        
        all_numbers = df[config.NUMBER_COLUMNS].values
        n_draws = len(all_numbers)
        
        if n_draws < 100:
            print("  Insufficient data for RL training")
            return
        
        # Initialize number values based on frequency
        freq = np.zeros(81)
        for draw in all_numbers:
            for num in draw:
                freq[num] += 1
        freq[1:] /= freq[1:].max()  # Normalize
        self.number_values = freq.copy()
        
        # Adaptive learning rate
        base_lr = self.lr
        
        # Training loop with improved exploration
        for episode in range(n_episodes):
            # Adaptive learning rate decay
            current_lr = base_lr * (1 - episode / n_episodes * 0.5)
            
            # Random starting point
            start_idx = random.randint(50, n_draws - 2)
            
            state = self._get_state_from_draw(all_numbers[start_idx])
            
            # Epsilon-greedy with improved decay
            current_epsilon = max(0.05, self.epsilon * (0.995 ** episode))
            
            # Select action (numbers to pick)
            if random.random() < current_epsilon:
                # Exploration: random selection
                selected = list(np.random.choice(range(1, 81), size=10, replace=False))
            else:
                # Exploitation: use current value estimates
                probs = self.number_values[1:].copy()
                probs = np.maximum(probs, 0.01)  # Minimum probability
                probs /= probs.sum()
                selected = list(np.random.choice(range(1, 81), size=10, replace=False, p=probs))
            
            # Get actual next draw
            actual = list(all_numbers[start_idx + 1])
            
            # Calculate reward
            reward = self._calculate_reward(selected, actual)
            self.reward_history.append(reward)
            
            # Update number values with adaptive learning rate
            for num in selected:
                if num in actual:
                    self.number_values[num] += current_lr * (1 - self.number_values[num])
                else:
                    self.number_values[num] -= current_lr * 0.05 * self.number_values[num]
            
            # Ensure positive values
            self.number_values = np.maximum(self.number_values, 0.01)
        
        # Normalize final values
        self.number_values[1:] /= self.number_values[1:].max()
        
        self.is_trained = True
        avg_reward = np.mean(self.reward_history[-100:]) if self.reward_history else 0
        print(f"  Training complete. Episodes: {n_episodes}, Avg reward (last 100): {avg_reward:.2f}")
    
    def select_numbers(self, n: int = 10, temperature: float = 1.0) -> List[int]:
        """
        Select numbers using learned policy
        
        Args:
            n: Number of numbers to select
            temperature: Higher = more exploration
        """
        if not self.is_trained:
            # Fall back to random
            return list(np.random.choice(range(1, 81), size=n, replace=False))
        
        # Use softmax with temperature
        values = self.number_values[1:].copy()
        
        # Apply temperature
        if temperature != 1.0:
            values = np.power(values, 1.0 / temperature)
        
        # Normalize to probabilities
        probs = values / values.sum()
        
        # Sample without replacement
        selected = list(np.random.choice(range(1, 81), size=n, replace=False, p=probs))
        
        return sorted(selected)
    
    def get_number_rankings(self) -> List[Tuple[int, float]]:
        """
        Get all numbers ranked by learned value
        """
        rankings = [(i, self.number_values[i]) for i in range(1, 81)]
        rankings.sort(key=lambda x: -x[1])
        return rankings
    
    def get_recommendation(self, df: pd.DataFrame, n_picks: int = 10) -> Dict:
        """
        Get RL-based recommendation
        """
        # Train if not already
        if not self.is_trained:
            self.train(df)
        
        # Get selection
        rl_selection = self.select_numbers(n_picks, temperature=1.0)
        
        # Also get greedy selection (temperature=0.5)
        greedy_selection = self.select_numbers(n_picks, temperature=0.5)
        
        # Get rankings
        rankings = self.get_number_rankings()
        
        return {
            'rl_pick10': rl_selection,
            'greedy_pick10': greedy_selection,
            'top_20_by_value': [num for num, _ in rankings[:20]],
            'number_values': {num: float(val) for num, val in rankings[:30]},
            'training_stats': {
                'episodes': len(self.reward_history),
                'avg_reward': float(np.mean(self.reward_history[-100:])) if self.reward_history else 0
            }
        }


class PolicyGradientSelector:
    """
    Simple policy gradient approach for number selection
    """
    
    def __init__(self, learning_rate: float = 0.01):
        self.lr = learning_rate
        self.policy_params = np.ones(80) / 80  # Initial uniform policy
        self.baseline = 0  # Reward baseline for variance reduction
        
    def train(self, df: pd.DataFrame, n_episodes: int = 300):
        """
        Train using REINFORCE algorithm
        """
        all_numbers = df[config.NUMBER_COLUMNS].values
        n_draws = len(all_numbers)
        
        if n_draws < 100:
            return
        
        print("Training Policy Gradient Selector...")
        
        rewards = []
        
        for episode in range(n_episodes):
            # Sample selection based on current policy
            probs = np.maximum(self.policy_params, 0.01)
            probs /= probs.sum()
            
            selected_idx = np.random.choice(80, size=10, replace=False, p=probs)
            selected = [i + 1 for i in selected_idx]
            
            # Get random actual draw
            draw_idx = random.randint(0, n_draws - 1)
            actual = list(all_numbers[draw_idx])
            
            # Calculate reward
            hits = len(set(selected) & set(actual))
            reward = hits - 2.5  # Baseline around expected hits
            rewards.append(reward)
            
            # Update policy (REINFORCE update)
            advantage = reward - self.baseline
            
            for idx in selected_idx:
                # Increase probability of selected numbers if positive advantage
                self.policy_params[idx] *= (1 + self.lr * advantage)
            
            # Update baseline
            self.baseline = 0.99 * self.baseline + 0.01 * reward
            
            # Normalize policy
            self.policy_params = np.maximum(self.policy_params, 0.01)
            self.policy_params /= self.policy_params.sum()
        
        print(f"  Policy gradient training complete. Avg reward: {np.mean(rewards):.3f}")
    
    def select_numbers(self, n: int = 10) -> List[int]:
        """
        Select numbers using learned policy
        """
        probs = self.policy_params.copy()
        probs /= probs.sum()
        
        selected_idx = np.random.choice(80, size=n, replace=False, p=probs)
        return sorted([i + 1 for i in selected_idx])


if __name__ == "__main__":
    from data_processor import DataProcessor
    
    print("=== RL Strategy Test ===\n")
    
    processor = DataProcessor()
    processor.load_data()
    
    # Test Q-learning selector
    rl_selector = RLNumberSelector()
    result = rl_selector.get_recommendation(processor.df)
    
    print(f"RL Pick 10: {result['rl_pick10']}")
    print(f"Greedy Pick 10: {result['greedy_pick10']}")
    print(f"Training stats: {result['training_stats']}")
    
    print("\nTop 10 by value:")
    for num, val in list(result['number_values'].items())[:10]:
        print(f"  {num}: {val:.3f}")
    
    # Test Policy Gradient
    print("\n--- Policy Gradient ---")
    pg_selector = PolicyGradientSelector()
    pg_selector.train(processor.df)
    pg_selection = pg_selector.select_numbers(10)
    print(f"PG Pick 10: {pg_selection}")
