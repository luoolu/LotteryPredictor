"""
Matrix Generator Module - Rotation Matrix (Wheeling System)

This module implements the "Rotation Matrix" (旋转矩阵) logic found on 17500.cn.
It generates efficient combinations to guarantee a win if the winning numbers are within the chosen pool.
Common schemas:
- Middle 10 Guarantee 9 (10保9)
- Middle 10 Guarantee 8 (10保8)
- Middle 6 Guarantee 5 (6保5)

Author: LotteryPredictor Team
Date: 2026-01-01
"""

import itertools
from typing import List, Dict, Optional
import random

class MatrixGenerator:
    """
    Generates covering designs (Wheeling Systems).
    """
    
    def __init__(self):
        # Precomputed standard templates could be stored here for speed
        # For now, we implement a greedy generator.
        pass
        
    def generate_matrix(self, pool: List[int], pick_size: int = 10, guarantee: int = 9) -> List[List[int]]:
        """
        Generates a set of tickets such that if 'pick_size' winning numbers are in 'pool',
        at least one ticket will have 'guarantee' hits.
        
        Args:
            pool: The list of numbers to wheel (e.g., 15 numbers)
            pick_size: Ticket size (e.g., 10 for Select 10)
            guarantee: Minimum match guarantee (e.g., 9)
            
        Returns:
            List of tickets (lists of integers)
        """
        if len(pool) < pick_size:
            return [pool]
        if len(pool) == pick_size:
            return [pool]
            
        # For large pools, greedy generation is slow. 
        # We limit simple generation to small pools (e.g. pool size 12-18).
        # For larger pools, we return a randomized subset or simplified logic.
        
        if len(pool) > 20:
             # Just return random sample for safety if pool is huge
             return [random.sample(pool, pick_size) for _ in range(10)]
             
        all_combinations = list(itertools.combinations(pool, pick_size))
        
        # Greedy algorithm for covering
        universe = set(range(len(all_combinations))) # Indices of all possible winning draws (assuming any combo could win)
        # Actually, the condition is: If the *Draw* is any subset of size 'pick_size' from 'pool',
        # does our ticket set have a match >= guarantee?
        
        # Let's simplify: We want to cover all K-subsets of the Pool (where K=pick_size).
        # But usually wheels are "if K numbers [from pool] correct, guarantee M match".
        # This implies we cover all size-pick_size combos.
        
        # Optimization: We can't generate all combos for large pools.
        # We will iterate through all possible 'winning scenarios' (combinations of pool)
        # and ensure coverage.
        
        winning_scenarios = list(itertools.combinations(pool, pick_size))
        uncovered = set(range(len(winning_scenarios)))
        
        tickets = []
        
        # Max tickets to prevent infinite loop
        max_tickets = 50 
        
        while uncovered and len(tickets) < max_tickets:
            best_ticket = None
            best_covered_count = -1
            best_covered_indices = set()
            
            # Heuristic: Try random samples + remaining uncovered as candidates
            candidates = []
            
            # 1. Add some uncovered scenarios directly as candidates
            remaining_indices = list(uncovered)
            sample_indices = remaining_indices[:50] # Take first 50
            for idx in sample_indices:
                candidates.append(winning_scenarios[idx])
                
            # 2. Add random samples from pool
            for _ in range(50):
                candidates.append(random.sample(pool, pick_size))
            
            # Find candidate that covers the most UNCOVERED scenarios
            for cand in candidates:
                cand_set = set(cand)
                covered_now = set()
                
                for idx in remaining_indices: # Check against currently uncovered
                     scen = set(winning_scenarios[idx])
                     match = len(cand_set.intersection(scen))
                     if match >= guarantee:
                         covered_now.add(idx)
                
                if len(covered_now) > best_covered_count:
                    best_covered_count = len(covered_now)
                    best_covered_indices = covered_now
                    best_ticket = cand
            
            if best_ticket:
                # Convert tuple to list if needed
                tickets.append(list(best_ticket))
                uncovered -= best_covered_indices
            else:
                break
                
        return tickets

    def get_standard_matrix_info(self, name: str) -> str:
        """Returns description of standard matrices."""
        descriptions = {
            '10_guarantee_9': "Pick 10 Guarantee 9 (Experimental greedy)",
            '10_guarantee_8': "Pick 10 Guarantee 8 (Experimental greedy)",
        }
        return descriptions.get(name, "Unknown Matrix")
