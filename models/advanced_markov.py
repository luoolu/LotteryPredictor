"""
Advanced Markov Chain Module for KL8 Lottery
高阶马尔可夫链预测模块

Features:
- 2nd/3rd order state transitions
- Zone-level Markov chain
- Tail-level Markov chain  
- Conditional transition probabilities
- Multi-scale pattern capture
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set
from collections import Counter, defaultdict
import config


class AdvancedMarkovChain:
    """
    Advanced Markov Chain model with multi-order transitions
    """
    
    def __init__(self, max_order: int = 3):
        self.max_order = max_order
        
        # Number-level chains
        self.order1_transitions = {}  # num -> Counter of next nums
        self.order2_transitions = {}  # (num1, num2) -> Counter of next nums
        self.order3_transitions = {}  # (num1, num2, num3) -> Counter of next nums
        
        # Zone-level chains (zones 1-8)
        self.zone_order1 = {}
        self.zone_order2 = {}
        
        # Tail-level chains (tails 0-9)
        self.tail_order1 = {}
        self.tail_order2 = {}
        
        # Sum-level chain
        self.sum_transitions = {}  # sum_bucket -> Counter of next sum buckets
        
        self.is_fitted = False
        
    def fit(self, df: pd.DataFrame):
        """
        Fit Markov chains from historical data
        """
        print("Fitting Advanced Markov Chain models...")
        
        all_numbers = df[config.NUMBER_COLUMNS].values
        n_draws = len(all_numbers)
        
        # Initialize
        self.order1_transitions = defaultdict(Counter)
        self.order2_transitions = defaultdict(Counter)
        self.order3_transitions = defaultdict(Counter)
        self.zone_order1 = defaultdict(Counter)
        self.zone_order2 = defaultdict(Counter)
        self.tail_order1 = defaultdict(Counter)
        self.tail_order2 = defaultdict(Counter)
        self.sum_transitions = defaultdict(Counter)
        
        # Build transition matrices
        for i in range(n_draws - 1):
            current_draw = set(all_numbers[i])
            next_draw = set(all_numbers[i + 1])
            
            # Order 1: Each number in current draw -> numbers in next draw
            for curr_num in current_draw:
                for next_num in next_draw:
                    self.order1_transitions[curr_num][next_num] += 1
            
            # Zone transitions
            current_zones = set((n - 1) // 10 for n in current_draw)
            next_zones = set((n - 1) // 10 for n in next_draw)
            for curr_z in current_zones:
                for next_z in next_zones:
                    self.zone_order1[curr_z][next_z] += 1
            
            # Tail transitions
            current_tails = set(n % 10 for n in current_draw)
            next_tails = set(n % 10 for n in next_draw)
            for curr_t in current_tails:
                for next_t in next_tails:
                    self.tail_order1[curr_t][next_t] += 1
            
            # Sum transitions (bucket by 50s)
            curr_sum = sum(current_draw) // 50
            next_sum = sum(next_draw) // 50
            self.sum_transitions[curr_sum][next_sum] += 1
        
        # Order 2 transitions
        for i in range(n_draws - 2):
            draw1 = tuple(sorted(all_numbers[i]))
            draw2 = tuple(sorted(all_numbers[i + 1]))
            next_draw = set(all_numbers[i + 2])
            
            # Use hash of pairs for memory efficiency
            for num1 in set(all_numbers[i]):
                for num2 in set(all_numbers[i + 1]):
                    key = (num1, num2)
                    for next_num in next_draw:
                        self.order2_transitions[key][next_num] += 1
        
        # Order 3 transitions (for last 500 draws to limit memory)
        recent_start = max(0, n_draws - 500)
        for i in range(recent_start, n_draws - 3):
            key = tuple(sorted(set(all_numbers[i]) | set(all_numbers[i+1]) | set(all_numbers[i+2])))[:10]
            next_draw = set(all_numbers[i + 3])
            for next_num in next_draw:
                self.order3_transitions[key][next_num] += 1
        
        # Zone order 2
        for i in range(n_draws - 2):
            zones1 = tuple(sorted(set((n-1)//10 for n in all_numbers[i])))
            zones2 = tuple(sorted(set((n-1)//10 for n in all_numbers[i+1])))
            next_zones = set((n-1)//10 for n in all_numbers[i+2])
            key = (zones1[:3], zones2[:3])  # Use top 3 zones
            for z in next_zones:
                self.zone_order2[key][z] += 1
        
        self.is_fitted = True
        print(f"  Built {len(self.order1_transitions)} order-1 transitions")
        print(f"  Built {len(self.order2_transitions)} order-2 transitions")
        print(f"  Built {len(self.zone_order1)} zone-1 transitions")
        
    def predict_next_numbers(self, current_draw: List[int], 
                              prev_draw: List[int] = None,
                              top_n: int = 20) -> List[Tuple[int, float]]:
        """
        Predict likely next numbers using multi-order Markov chains
        """
        if not self.is_fitted:
            return []
        
        scores = Counter()
        
        # Order 1 predictions (weight: 0.35) - increased for stability
        current_set = set(current_draw)
        for num in current_set:
            if num in self.order1_transitions:
                total = sum(self.order1_transitions[num].values())
                for next_num, count in self.order1_transitions[num].items():
                    scores[next_num] += 0.35 * count / total
        
        # Order 2 predictions (weight: 0.35) - reduced from 0.5 for less overfitting
        if prev_draw:
            prev_set = set(prev_draw)
            for num1 in prev_set:
                for num2 in current_set:
                    key = (num1, num2)
                    if key in self.order2_transitions:
                        total = sum(self.order2_transitions[key].values())
                        for next_num, count in self.order2_transitions[key].items():
                            scores[next_num] += 0.35 * count / total
        
        # Zone predictions (weight: 0.2)
        current_zones = set((n-1)//10 for n in current_set)
        likely_zones = Counter()
        for zone in current_zones:
            if zone in self.zone_order1:
                for next_zone, count in self.zone_order1[zone].items():
                    likely_zones[next_zone] += count
        
        # Boost numbers in likely zones
        for num in range(1, 81):
            zone = (num - 1) // 10
            if zone in likely_zones:
                scores[num] += 0.2 * likely_zones[zone] / (sum(likely_zones.values()) or 1)
        
        # Normalize and rank
        total_score = sum(scores.values()) or 1
        ranked = [(num, score / total_score) for num, score in scores.most_common(top_n)]
        
        return ranked
    
    def get_zone_predictions(self, current_zones: Set[int]) -> List[Tuple[int, float]]:
        """
        Predict likely zones for next draw
        """
        zone_scores = Counter()
        
        for zone in current_zones:
            if zone in self.zone_order1:
                for next_zone, count in self.zone_order1[zone].items():
                    zone_scores[next_zone] += count
        
        total = sum(zone_scores.values()) or 1
        return [(z, c/total) for z, c in zone_scores.most_common()]
    
    def get_tail_predictions(self, current_tails: Set[int]) -> List[Tuple[int, float]]:
        """
        Predict likely tails for next draw
        """
        tail_scores = Counter()
        
        for tail in current_tails:
            if tail in self.tail_order1:
                for next_tail, count in self.tail_order1[tail].items():
                    tail_scores[next_tail] += count
        
        total = sum(tail_scores.values()) or 1
        return [(t, c/total) for t, c in tail_scores.most_common()]
    
    def get_comprehensive_prediction(self, df: pd.DataFrame, top_n: int = 20) -> Dict:
        """
        Get comprehensive Markov-based predictions
        """
        all_numbers = df[config.NUMBER_COLUMNS].values
        
        if len(all_numbers) < 2:
            return {}
        
        current_draw = list(all_numbers[-1])
        prev_draw = list(all_numbers[-2]) if len(all_numbers) >= 2 else None
        
        # Number predictions
        number_preds = self.predict_next_numbers(current_draw, prev_draw, top_n)
        
        # Zone predictions
        current_zones = set((n-1)//10 for n in current_draw)
        zone_preds = self.get_zone_predictions(current_zones)
        
        # Tail predictions
        current_tails = set(n % 10 for n in current_draw)
        tail_preds = self.get_tail_predictions(current_tails)
        
        # Combine for final recommendation
        recommended_numbers = []
        for num, score in number_preds:
            zone = (num - 1) // 10
            tail = num % 10
            
            # Boost if in likely zone/tail
            zone_boost = 1.0
            for z, z_score in zone_preds[:3]:
                if zone == z:
                    zone_boost = 1.3
                    break
            
            tail_boost = 1.0
            for t, t_score in tail_preds[:3]:
                if tail == t:
                    tail_boost = 1.2
                    break
            
            final_score = score * zone_boost * tail_boost
            recommended_numbers.append((num, final_score))
        
        # Re-rank
        recommended_numbers.sort(key=lambda x: -x[1])
        
        return {
            'number_predictions': recommended_numbers[:top_n],
            'zone_predictions': zone_preds,
            'tail_predictions': tail_preds,
            'markov_pick10': [num for num, _ in recommended_numbers[:10]],
            'likely_zones': [z for z, _ in zone_preds[:4]],
            'likely_tails': [t for t, _ in tail_preds[:5]]
        }


if __name__ == "__main__":
    from data_processor import DataProcessor
    
    print("=== Advanced Markov Chain Test ===\n")
    
    processor = DataProcessor()
    processor.load_data()
    
    markov = AdvancedMarkovChain(max_order=3)
    markov.fit(processor.df)
    
    result = markov.get_comprehensive_prediction(processor.df)
    
    print(f"\nMarkov Pick 10: {result['markov_pick10']}")
    print(f"Likely zones: {result['likely_zones']}")
    print(f"Likely tails: {result['likely_tails']}")
    
    print("\nTop 10 predictions with scores:")
    for num, score in result['number_predictions'][:10]:
        print(f"  {num}: {score:.4f}")
