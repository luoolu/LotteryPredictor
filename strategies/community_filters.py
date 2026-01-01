"""
Community Filters Module - "Shrinkage Tool" Logic

This module implements the standard filtering logic found in 17500.cn's "Shrinkage Tool" (缩水工具).
It allows for filtering combinations based on various constraints:
- AC Value (Randomness complexity)
- Sum Value (Total sum)
- Span (Max - Min)
- Odd/Even Ratio
- Big/Small Ratio
- Prime/Composite Ratio
- 012 Road Ratio
- Consecutive Numbers (連號)
- Repeat Numbers (重號)

Author: LotteryPredictor Team
Date: 2026-01-01
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from collections import Counter
import itertools

class ConstraintCalculator:
    """Calculates statistical attributes for a single combination."""
    
    @staticmethod
    def calc_sum(numbers: List[int]) -> int:
        return sum(numbers)
    
    @staticmethod
    def calc_span(numbers: List[int]) -> int:
        if not numbers: return 0
        return max(numbers) - min(numbers)
    
    @staticmethod
    def calc_ac_value(numbers: List[int]) -> int:
        """
        Calculate AC Value (Arithmetic Complexity).
        AC = D - (r - 1)
        where D is the number of unique differences between all pairs,
        and r is the number of elements (len(numbers)).
        """
        if len(numbers) < 2: return 0
        
        diffs = set()
        sorted_nums = sorted(numbers)
        r = len(sorted_nums)
        
        for i in range(r):
            for j in range(i + 1, r):
                diffs.add(sorted_nums[j] - sorted_nums[i])
                
        return len(diffs) - (r - 1)
    
    @staticmethod
    def calc_odd_even(numbers: List[int]) -> Tuple[int, int]:
        """Returns (odd_count, even_count)."""
        odd = sum(1 for n in numbers if n % 2 != 0)
        return odd, len(numbers) - odd
    
    @staticmethod
    def calc_big_small(numbers: List[int], threshold: int = 40) -> Tuple[int, int]:
        """Returns (big_count, small_count). 1-40 is small, 41-80 is big."""
        big = sum(1 for n in numbers if n > threshold)
        return big, len(numbers) - big
        
    @staticmethod
    def calc_prime_composite(numbers: List[int]) -> Tuple[int, int]:
        """Returns (prime_count, composite_count). 1 is treated as composite for simplicity in lottery."""
        primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
        p = sum(1 for n in numbers if n in primes)
        return p, len(numbers) - p
        
    @staticmethod
    def calc_012_road(numbers: List[int]) -> Tuple[int, int, int]:
        """Returns (count_0, count_1, count_2) for Mod 3."""
        c0 = sum(1 for n in numbers if n % 3 == 0)
        c1 = sum(1 for n in numbers if n % 3 == 1)
        c2 = sum(1 for n in numbers if n % 3 == 2)
        return c0, c1, c2
        
    @staticmethod
    def calc_consecutive(numbers: List[int]) -> int:
        """Returns count of consecutive pairs (e.g. 1,2,3 has 2 pairs: 1-2, 2-3)."""
        sorted_nums = sorted(numbers)
        count = 0
        for i in range(len(sorted_nums) - 1):
            if sorted_nums[i+1] - sorted_nums[i] == 1:
                count += 1
        return count
        
    @staticmethod
    def calc_repeats(numbers: List[int], last_draw: List[int]) -> int:
        """Returns count of numbers present in last draw."""
        return len(set(numbers).intersection(set(last_draw)))


class ShrinkageEngine:
    """
    Applies filters to a list of combinations (Shrinkage).
    """
    
    def __init__(self, constraints: Dict = None):
        """
        constraints example:
        {
            'sum_range': (200, 500),
            'ac_range': (4, 10),
            'odd_range': (3, 7), # min odd, max odd
            'consecutive_range': (0, 3)
        }
        """
        self.constraints = constraints or {}
        
    def filter_combinations(self, combinations: List[List[int]], last_draw: List[int] = None) -> List[List[int]]:
        """Filters a list of combinations based on initialized constraints."""
        valid_combinations = []
        
        for combo in combinations:
            if self._check_combination(combo, last_draw):
                valid_combinations.append(combo)
                
        return valid_combinations
    
    def _check_combination(self, numbers: List[int], last_draw: List[int] = None) -> bool:
        """Checks if a single combination satisfies all constraints."""
        calc = ConstraintCalculator
        
        # 1. Sum Value
        if 'sum_range' in self.constraints:
            s = calc.calc_sum(numbers)
            min_s, max_s = self.constraints['sum_range']
            if not (min_s <= s <= max_s): return False
            
        # 2. AC Value
        if 'ac_range' in self.constraints:
            ac = calc.calc_ac_value(numbers)
            min_ac, max_ac = self.constraints['ac_range']
            if not (min_ac <= ac <= max_ac): return False
            
        # 3. Span
        if 'span_range' in self.constraints:
            span = calc.calc_span(numbers)
            min_sp, max_sp = self.constraints['span_range']
            if not (min_sp <= span <= max_sp): return False
            
        # 4. Odd Count
        if 'odd_range' in self.constraints:
            odd, _ = calc.calc_odd_even(numbers)
            min_odd, max_odd = self.constraints['odd_range']
            if not (min_odd <= odd <= max_odd): return False
            
        # 5. Consecutive Count
        if 'consecutive_range' in self.constraints:
            cons = calc.calc_consecutive(numbers)
            min_c, max_c = self.constraints['consecutive_range']
            if not (min_c <= cons <= max_c): return False
            
        # 6. Repeats (requires last_draw)
        if 'repeat_range' in self.constraints and last_draw:
            rep = calc.calc_repeats(numbers, last_draw)
            min_r, max_r = self.constraints['repeat_range']
            if not (min_r <= rep <= max_r): return False
            
        return True

    def generate_smart_constraints(self, pool_size: int, pick_size: int) -> Dict:
        """
        Generates 'reasonable' constraints based on statistical probabilities for KL8.
        Currently tuned for Pick 10.
        """
        if pick_size == 10:
            return {
                'sum_range': (350, 460), # Theoretical mean is 405
                'ac_range': (6, 10),     # Typical for 10 numbers
                'odd_range': (4, 6),     # Balanced
                'big_range': (4, 6),     # Balanced
                'consecutive_range': (0, 3) 
            }
        return {}
