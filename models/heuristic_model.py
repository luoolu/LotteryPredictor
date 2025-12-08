"""
Heuristic Model for KL8 Lottery Prediction
Implements Omission Analysis, Tail Analysis, and Rotation Matrix Logic
"""

import numpy as np
import pandas as pd
from collections import Counter
import itertools
from typing import Dict, List, Tuple
import config

class HeuristicModel:
    """
    Heuristic-based prediction model using:
    - Omission Analysis (Hot follow / Cold recovery)
    - Tail (Last Digit) Analysis
    - Rotation Matrix (Wheel System) for set generation
    """

    def __init__(self, data_processor):
        self.data_processor = data_processor
        self.omission_stats = {}
        self.tail_stats = {}

    def calculate_omission(self) -> np.ndarray:
        """
        Calculate current omission (draws since last appearance) for all 80 numbers
        Returns:
            np.array: array of length 81 (index 0 unused), value = draws since partial hit
        """
        if self.data_processor.df is None:
            self.data_processor.load_data()
        
        df = self.data_processor.df
        n_draws = len(df)
        all_numbers = df[config.NUMBER_COLUMNS].values
        
        current_omission = np.zeros(81, dtype=int)
        
        # We only need the latest state, so we can scan backwards or maintain state
        # Scanning backwards is easier for "current" omission
        for num in range(1, 81):
            for i in range(n_draws - 1, -1, -1):
                if num in all_numbers[i]:
                    current_omission[num] = (n_draws - 1) - i
                    break
            else:
                current_omission[num] = n_draws  # Never appeared
                
        return current_omission

    def analyze_omission(self) -> Dict[str, List[int]]:
        """
        Analyze omission to find:
        - Hot Follow: Numbers that appeared recently (omission <= 1) and often repeat
        - Cold Recovery: Numbers with high omission that are due
        """
        current_omission = self.calculate_omission()
        
        # Simple heuristic:
        # Hot: 0-2 omission
        # Cold: > 10 omission (roughly)
        
        hot_candidates = []
        cold_candidates = []
        
        for num in range(1, 81):
            miss = current_omission[num]
            if miss <= 2:
                hot_candidates.append(num)
            elif miss >= 10:
                cold_candidates.append(num)
                
        return {
            'hot_follow': hot_candidates,
            'cold_recovery': cold_candidates,
            'current_omission': current_omission
        }

    def analyze_tails(self, window=10) -> List[int]:
        """
        Analyze the frequency of last digits (0-9) in the last `window` draws.
        Returns:
            List[int]: Top 3 trending tail digits
        """
        if self.data_processor.df is None:
            self.data_processor.load_data()
            
        df = self.data_processor.df
        recent_draws = df[config.NUMBER_COLUMNS].tail(window).values
        
        tail_counts = Counter()
        for draw in recent_draws:
            for num in draw:
                tail = num % 10
                tail_counts[tail] += 1
                
        # Return most common tails
        return [t for t, _ in tail_counts.most_common(3)]

    def generate_rotation_matrix(self, candidate_numbers: List[int], pick_n: int = 10, num_combinations: int = 3) -> List[List[int]]:
        """
        Simplified Rotation Matrix (Wheel System) generator.
        Takes a set of candidate numbers (e.g., 14 numbers) and generates `num_combinations` of `pick_n` length
        that maximize coverage.
        """
        if len(candidate_numbers) < pick_n:
            return [candidate_numbers]
        
        if len(candidate_numbers) == pick_n:
            return [candidate_numbers]

        # If pool is small (< 18), we can use itertools to find best coverage, 
        # but full combinations is too large C(18,10) = 43758.
        # We use a randomized greedy approach for "Smart Rotation".
        
        combinations = []
        pool = sorted(candidate_numbers)
        
        # Strategy: Shuffle and slice, ensuring even distribution if possible
        # For a simple demo:
        # 1. Random shuffle
        # 2. Slice
        # Repeat `num_combinations` times unique
        
        seen_combos = set()
        attempts = 0
        while len(combinations) < num_combinations and attempts < 100:
            attempts += 1
            np.random.shuffle(pool)
            combo = tuple(sorted(pool[:pick_n]))
            
            if combo not in seen_combos:
                seen_combos.add(combo)
                combinations.append(list(combo))
                
        # Sort combinations for display
        return [sorted(c) for c in combinations]

    def get_heuristic_recommendation(self, base_candidates: List[int]) -> Dict:
        """
        Combine all heuristics to refine recommendations
        Args:
            base_candidates: Top numbers (e.g. 20) from other models
        """
        omission_data = self.analyze_omission()
        hot_tails = self.analyze_tails()
        
        # Score candidates
        # Score = Base(1.0) + HotTail(0.5) + HotFollow(0.3) + ColdRecovery(0.2)
        scores = {}
        for num in base_candidates:
            score = 1.0
            tail = num % 10
            
            if tail in hot_tails:
                score += 0.5
            
            if num in omission_data['hot_follow']:
                score += 0.3
            elif num in omission_data['cold_recovery']:
                score += 0.2
                
            scores[num] = score
            
        # Sort by score
        sorted_candidates = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        # Select best 15 for rotation
        rotation_pool = sorted_candidates[:15]
        
        # Generate rotation matrix
        matrices = self.generate_rotation_matrix(rotation_pool, pick_n=10, num_combinations=3)
        
        return {
            'scores': scores,
            'hot_tails': hot_tails,
            'rotation_matrix': matrices,
            'top_10': sorted(sorted_candidates[:10])
        }

if __name__ == "__main__":
    from data_processor import DataProcessor
    dp = DataProcessor()
    hm = HeuristicModel(dp)
    
    # Test
    print("Omission:", hm.analyze_omission()['hot_follow'][:5])
    print("Tails:", hm.analyze_tails())
    
    candidates = list(range(1, 21)) # Fake candidates
    rec = hm.get_heuristic_recommendation(candidates)
    print("Rotation:", rec['rotation_matrix'])
