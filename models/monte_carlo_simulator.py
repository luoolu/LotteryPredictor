"""
Monte Carlo Simulation Module for KL8 Lottery
蒙特卡洛模拟模块

Simulate thousands of scenarios to find optimal number selections:
- Historical distribution-based sampling
- Expected hit rate calculation
- Coverage probability optimization
- Risk assessment
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set
from collections import Counter
from itertools import combinations
import config


class MonteCarloSimulator:
    """
    Monte Carlo simulation for lottery number selection optimization
    """
    
    def __init__(self, n_simulations: int = 10000, random_seed: int = 42):
        self.n_simulations = n_simulations
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Learned distributions
        self.number_distribution = None  # Probability for each number 1-80
        self.zone_distribution = None    # Zone transition probabilities
        self.consecutive_distribution = None  # Consecutive count distribution
        self.sum_distribution = None     # Sum distribution
        
    def learn_distributions(self, df: pd.DataFrame):
        """
        Learn historical distributions from data
        """
        all_numbers = df[config.NUMBER_COLUMNS].values
        n_draws = len(all_numbers)
        
        # 1. Number frequency distribution
        freq = Counter()
        for draw in all_numbers:
            for num in draw:
                freq[num] += 1
        
        total_appearances = sum(freq.values())
        self.number_distribution = np.zeros(81)
        for num in range(1, 81):
            self.number_distribution[num] = freq.get(num, 0) / total_appearances
        
        # Normalize
        self.number_distribution[1:] /= self.number_distribution[1:].sum()
        
        # 2. Zone distribution
        zone_freq = Counter()
        for draw in all_numbers:
            for num in draw:
                zone = (num - 1) // 10
                zone_freq[zone] += 1
        
        self.zone_distribution = np.zeros(8)
        for zone in range(8):
            self.zone_distribution[zone] = zone_freq.get(zone, 0)
        self.zone_distribution /= self.zone_distribution.sum()
        
        # 3. Consecutive count distribution
        consec_counts = []
        for draw in all_numbers:
            sorted_draw = sorted(draw)
            count = sum(1 for i in range(1, len(sorted_draw)) 
                       if sorted_draw[i] == sorted_draw[i-1] + 1)
            consec_counts.append(count)
        
        consec_freq = Counter(consec_counts)
        max_consec = max(consec_counts) + 1
        self.consecutive_distribution = np.zeros(max_consec + 1)
        for c, freq in consec_freq.items():
            self.consecutive_distribution[c] = freq
        self.consecutive_distribution /= self.consecutive_distribution.sum()
        
        # 4. Sum distribution
        sums = [sum(draw) for draw in all_numbers]
        self.sum_mean = np.mean(sums)
        self.sum_std = np.std(sums)
        
        # 5. Recent trend weighting (last 30 draws weighted more)
        recent_draws = all_numbers[-30:] if len(all_numbers) >= 30 else all_numbers
        recent_freq = Counter()
        for draw in recent_draws:
            for num in draw:
                recent_freq[num] += 1
        
        self.recent_distribution = np.zeros(81)
        for num in range(1, 81):
            self.recent_distribution[num] = recent_freq.get(num, 0)
        if self.recent_distribution[1:].sum() > 0:
            self.recent_distribution[1:] /= self.recent_distribution[1:].sum()
        
        # Blend historical and recent (60% historical, 40% recent)
        self.blended_distribution = 0.6 * self.number_distribution + 0.4 * self.recent_distribution
        self.blended_distribution[1:] /= self.blended_distribution[1:].sum()
        
        print(f"Learned distributions from {n_draws} historical draws")
    
    def simulate_draw(self, use_uniform: bool = False) -> np.ndarray:
        """
        Simulate a single lottery draw
        
        Args:
            use_uniform: If True, use uniform distribution (for fair evaluation)
                        If False, use learned historical distribution
        """
        if use_uniform:
            # Fair simulation: uniform random (true lottery simulation)
            selected = np.random.choice(np.arange(1, 81), size=20, replace=False)
            return np.array(sorted(selected))
        
        # Biased simulation: use learned distribution for candidate generation
        probs = self.blended_distribution[1:].copy()
        
        selected = []
        for _ in range(20):
            # Normalize remaining probabilities
            if probs.sum() == 0:
                probs = np.ones(80) / 80
            else:
                probs /= probs.sum()
            
            # Sample one number
            num = np.random.choice(np.arange(1, 81), p=probs)
            selected.append(num)
            
            # Zero out the selected number
            probs[num - 1] = 0
        
        return np.array(sorted(selected))
    
    def simulate_draws(self, n: int = None, use_uniform: bool = False) -> np.ndarray:
        """
        Simulate multiple draws
        
        Args:
            n: Number of simulations
            use_uniform: Use uniform distribution for fair evaluation
            
        Returns: array of shape (n, 20)
        """
        if n is None:
            n = self.n_simulations
        
        simulated = []
        for _ in range(n):
            draw = self.simulate_draw(use_uniform=use_uniform)
            simulated.append(draw)
        
        return np.array(simulated)
    
    def evaluate_selection(self, selection: List[int], simulated_draws: np.ndarray = None) -> Dict:
        """
        Evaluate a selection of numbers against simulated draws
        
        Args:
            selection: List of 10 selected numbers
            simulated_draws: Pre-computed simulated draws (optional)
            
        Returns:
            Dictionary with hit statistics
        """
        if simulated_draws is None:
            simulated_draws = self.simulate_draws()
        
        selection_set = set(selection)
        
        hit_counts = []
        for simulated in simulated_draws:
            hits = len(selection_set & set(simulated))
            hit_counts.append(hits)
        
        hit_counts = np.array(hit_counts)
        
        return {
            'selection': list(selection),
            'mean_hits': np.mean(hit_counts),
            'std_hits': np.std(hit_counts),
            'min_hits': np.min(hit_counts),
            'max_hits': np.max(hit_counts),
            'hit_10_prob': (hit_counts >= 10).mean(),  # Jackpot probability
            'hit_9_prob': (hit_counts >= 9).mean(),
            'hit_8_prob': (hit_counts >= 8).mean(),
            'hit_7_prob': (hit_counts >= 7).mean(),
            'hit_6_prob': (hit_counts >= 6).mean(),
            'hit_5_prob': (hit_counts >= 5).mean(),
            'expected_hits': np.mean(hit_counts),
            'hit_distribution': dict(Counter(hit_counts))
        }
    
    def optimize_selection(self, candidate_pool: List[int], n_picks: int = 10,
                          simulated_draws: np.ndarray = None,
                          n_iterations: int = 1000) -> Dict:
        """
        Find optimal selection from candidate pool using Monte Carlo optimization
        
        Args:
            candidate_pool: Pool of candidate numbers to select from
            n_picks: Number of numbers to select
            simulated_draws: Pre-computed simulated draws
            n_iterations: Number of random selections to try
            
        Returns:
            Best selection found and its statistics
        """
        if simulated_draws is None:
            simulated_draws = self.simulate_draws()
        
        if len(candidate_pool) <= n_picks:
            return self.evaluate_selection(candidate_pool[:n_picks], simulated_draws)
        
        best_selection = None
        best_score = -1
        
        for _ in range(n_iterations):
            # Random selection from pool
            selection = np.random.choice(candidate_pool, size=n_picks, replace=False)
            
            # Evaluate
            result = self.evaluate_selection(selection, simulated_draws)
            
            # Score: weighted combination of hit probabilities
            score = (
                result['hit_10_prob'] * 100 +  # Jackpot heavily weighted
                result['hit_9_prob'] * 20 +
                result['hit_8_prob'] * 5 +
                result['mean_hits'] * 2
            )
            
            if score > best_score:
                best_score = score
                best_selection = result
        
        return best_selection
    
    def find_optimal_numbers(self, n_picks: int = 10, 
                             top_candidate_count: int = 30) -> Dict:
        """
        Find optimal numbers using full Monte Carlo analysis
        """
        # Generate simulated draws
        print(f"Running {self.n_simulations} Monte Carlo simulations...")
        simulated_draws = self.simulate_draws()
        
        # Get top candidates from distribution
        probs = self.blended_distribution[1:].copy()
        top_candidates = np.argsort(probs)[-top_candidate_count:][::-1] + 1
        
        # Optimize selection
        print(f"Optimizing selection from {len(top_candidates)} candidates...")
        best_result = self.optimize_selection(
            list(top_candidates), 
            n_picks=n_picks,
            simulated_draws=simulated_draws,
            n_iterations=2000
        )
        
        # Also evaluate just top N by probability
        top_n_by_prob = list(top_candidates[:n_picks])
        prob_based = self.evaluate_selection(top_n_by_prob, simulated_draws)
        
        return {
            'optimized_selection': best_result,
            'probability_based': prob_based,
            'candidate_pool': list(top_candidates),
            'n_simulations': self.n_simulations
        }
    
    def compute_number_scores(self, simulated_draws: np.ndarray = None) -> Dict[int, float]:
        """
        Compute a score for each number 1-80 based on simulation coverage
        """
        if simulated_draws is None:
            simulated_draws = self.simulate_draws()
        
        # Count appearances in simulated draws
        appearance_counts = Counter()
        for draw in simulated_draws:
            for num in draw:
                appearance_counts[num] += 1
        
        total = len(simulated_draws) * 20
        scores = {}
        for num in range(1, 81):
            # Score = appearance rate in simulations
            rate = appearance_counts.get(num, 0) / (len(simulated_draws))
            scores[num] = rate
        
        return scores
    
    def get_final_recommendation(self, df: pd.DataFrame) -> Dict:
        """
        Get final Monte Carlo based recommendation
        """
        # Learn from data
        self.learn_distributions(df)
        
        # Run optimization
        result = self.find_optimal_numbers(n_picks=10)
        
        # Compute all number scores
        simulated = self.simulate_draws()
        scores = self.compute_number_scores(simulated)
        
        # Top 20 by score
        sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
        top_20 = [num for num, _ in sorted_scores[:20]]
        
        return {
            'monte_carlo_pick10': sorted(result['optimized_selection']['selection']),
            'expected_hits': result['optimized_selection']['expected_hits'],
            'hit_probabilities': {
                '10/10': result['optimized_selection']['hit_10_prob'],
                '9/10': result['optimized_selection']['hit_9_prob'],
                '8/10': result['optimized_selection']['hit_8_prob'],
                '7/10': result['optimized_selection']['hit_7_prob'],
            },
            'top_20_numbers': top_20,
            'number_scores': scores,
            'n_simulations': self.n_simulations
        }


if __name__ == "__main__":
    from data_processor import DataProcessor
    
    print("=== Monte Carlo Simulator Test ===\n")
    
    processor = DataProcessor()
    processor.load_data()
    
    simulator = MonteCarloSimulator(n_simulations=5000)
    
    # Get recommendation
    result = simulator.get_final_recommendation(processor.df)
    
    print(f"\nMonte Carlo Pick 10: {result['monte_carlo_pick10']}")
    print(f"Expected hits: {result['expected_hits']:.2f}")
    print(f"\nHit probabilities:")
    for hits, prob in result['hit_probabilities'].items():
        print(f"  {hits}: {prob:.4%}")
    print(f"\nTop 20 numbers: {result['top_20_numbers']}")
