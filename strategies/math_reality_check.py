import numpy as np
from typing import List, Dict, Tuple
from collections import Counter
import math

class MathRealityFilter:
    """
    Implements 'Mathematical Reality Checks' to filter out lottery combinations
    that are statistically valid but practically 'unrealistic' or 'dumb' bets
    (e.g., 1-2-3-4-5, all evens, etc.), based on insights from Quora math discussions.
    
    While every combination has an equal theoretical probability, 'random' draws
    exhibit certain properties (Entropy, spacing, balance) that we can check.
    """
    
    def __init__(self):
        self.total_numbers = 80
    
    def calculate_entropy(self, combination: List[int]) -> float:
        """
        Calculate the Shannon entropy of the combination's distribution across 
        decades (0-9, 10-19, etc.) to measure 'spread'.
        """
        if not combination:
            return 0.0
            
        decades = [(n - 1) // 10 for n in combination]
        counts = Counter(decades)
        total = len(combination)
        
        entropy = 0.0
        for count in counts.values():
            p = count / total
            entropy -= p * math.log2(p)
            
        return entropy

    def check_consecutive(self, combination: List[int]) -> int:
        """
        Return the max length of consecutive sequence.
        """
        sorted_nums = sorted(combination)
        max_consecutive = 1
        current_consecutive = 1
        
        for i in range(1, len(sorted_nums)):
            if sorted_nums[i] == sorted_nums[i-1] + 1:
                current_consecutive += 1
            else:
                max_consecutive = max(max_consecutive, current_consecutive)
                current_consecutive = 1
                
        return max(max_consecutive, current_consecutive)

    def check_arithmetic_complexity(self, combination: List[int]) -> Dict:
        """
        Check for simple arithmetic patterns.
        Returns a dict of boolean flags for 'suspicious' simple patterns.
        """
        n = len(combination)
        if n == 0:
            return {}
            
        return {
            "all_even": all(x % 2 == 0 for x in combination),
            "all_odd": all(x % 2 != 0 for x in combination),
            "all_small": all(x <= 40 for x in combination), # For KL8 1-80
            "all_large": all(x > 40 for x in combination),
            "multiple_of_5": all(x % 5 == 0 for x in combination),
            "multiple_of_10": all(x % 10 == 0 for x in combination),
            "same_last_digit": len(set(x % 10 for x in combination)) == 1
        }
    
    def assess_reasonability(self, combination: List[int]) -> Tuple[float, List[str]]:
        """
        Score a combination on how 'reasonable' it looks as a random draw.
        Score 0.0 - 1.0 (1.0 = very reasonable random-looking set).
        """
        if not combination:
            return 0.0, ["Empty set"]
            
        warnings = []
        score = 1.0
        
        # 1. Consecutive limit (Soft limit)
        # In 20 numbers (KL8), catching 4-5 consecutive is possible but rare.
        # In a 10-number pick, >3 consecutive is suspicious.
        max_cons = self.check_consecutive(combination)
        if len(combination) <= 10 and max_cons > 3:
            score -= 0.3
            warnings.append(f"High consecutive sequence ({max_cons})")
        elif len(combination) > 10 and max_cons > 5:
            score -= 0.2
            warnings.append(f"High consecutive sequence ({max_cons})")

        # 2. Entropy Check
        # 8 Decades. Max entropy ~ log2(8) = 3.0.
        # If numbers are all in one decade, entropy is 0.
        entropy = self.calculate_entropy(combination)
        if entropy < 1.0 and len(combination) >= 5:
            score -= 0.4
            warnings.append(f"Low entropy ({entropy:.2f}), poor spread")
            
        # 3. Arithmetic Patterns
        patterns = self.check_arithmetic_complexity(combination)
        if patterns["all_even"]:
            score -= 0.2
            warnings.append("All Even numbers")
        if patterns["all_odd"]:
            score -= 0.2
            warnings.append("All Odd numbers")
        if patterns["all_small"]:
            score -= 0.1
            warnings.append("All Small numbers (<=40)")
        if patterns["all_large"]:
            score -= 0.1
            warnings.append("All Large numbers (>40)")
        if patterns["same_last_digit"]:
            score -= 0.5 # Very unlikely
            warnings.append("Same last digit")
            
        return max(0.0, score), warnings

    def filter_combinations(self, combinations: List[List[int]], min_score: float = 0.6) -> List[List[int]]:
        """
        Filter a list of combinations, returning only those passing the score threshold.
        """
        valid = []
        for comb in combinations:
            s, _ = self.assess_reasonability(comb)
            if s >= min_score:
                valid.append(comb)
        return valid
