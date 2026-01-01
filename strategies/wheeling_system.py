"""
Wheeling System Module - 组合保证系统

Implements covering designs for guaranteed minimum prizes.
Uses abbreviated wheels to maximize coverage with minimal tickets.

Author: LotteryPredictor Team
Date: 2025-12-10
"""

import numpy as np
from typing import List, Dict, Tuple, Set
from itertools import combinations
from collections import Counter
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class WheelingSystem:
    """
    组合保证系统 - 使用覆盖设计确保最低中奖层级
    
    核心思想：从候选号码池中生成多组号码，确保如果k个正确号码
    在池中，则至少有一组命中m个号码。
    """
    
    def __init__(self, pool_size: int = 20, pick_size: int = 10):
        """
        Initialize wheeling system.
        
        Args:
            pool_size: Number of candidate numbers in pool
            pick_size: Number of numbers per ticket (10 for KL8)
        """
        self.pool_size = pool_size
        self.pick_size = pick_size
    
    def generate_full_wheel(self, candidates: List[int]) -> List[List[int]]:
        """
        生成完全轮 - 所有可能的组合
        
        Args:
            candidates: Candidate numbers pool
            
        Returns:
            List of all possible combinations
        """
        if len(candidates) <= self.pick_size:
            return [sorted(candidates)]
        
        all_combos = list(combinations(candidates, self.pick_size))
        return [sorted(list(c)) for c in all_combos]
    
    def generate_abbreviated_wheel(self, candidates: List[int], 
                                   guarantee: Tuple[int, int] = (6, 5)) -> List[List[int]]:
        """
        生成缩水轮 - 保证最小匹配的最优组合子集
        
        Args:
            candidates: Candidate numbers pool
            guarantee: (k, m) - if k numbers hit, guarantee at least m match in one combination
            
        Returns:
            List of optimized combinations
        """
        k, m = guarantee
        n = len(candidates)
        
        if n <= self.pick_size:
            return [sorted(candidates)]
        
        # Use greedy covering algorithm
        combos = []
        uncovered = set(combinations(candidates, m))  # All m-subsets to cover
        
        all_picks = list(combinations(candidates, self.pick_size))
        
        while uncovered:
            # Find pick that covers most uncovered m-subsets
            best_pick = None
            best_coverage = 0
            
            for pick in all_picks:
                pick_msubsets = set(combinations(pick, m))
                coverage = len(pick_msubsets & uncovered)
                
                if coverage > best_coverage:
                    best_coverage = coverage
                    best_pick = pick
            
            if best_pick is None:
                break
            
            combos.append(sorted(list(best_pick)))
            
            # Remove covered subsets
            pick_msubsets = set(combinations(best_pick, m))
            uncovered -= pick_msubsets
            all_picks.remove(best_pick)
            
            # Limit maximum combinations
            if len(combos) >= 50:
                break
        
        return combos
    
    def generate_key_wheel(self, candidates: List[int], 
                           key_numbers: List[int]) -> List[List[int]]:
        """
        生成关键号轮 - 关键号码出现在所有组合中
        
        Args:
            candidates: Candidate numbers pool
            key_numbers: Key numbers that must appear in all combinations
            
        Returns:
            List of combinations containing all key numbers
        """
        non_key = [n for n in candidates if n not in key_numbers]
        remaining_picks = self.pick_size - len(key_numbers)
        
        if remaining_picks <= 0:
            return [sorted(key_numbers[:self.pick_size])]
        
        if len(non_key) <= remaining_picks:
            return [sorted(key_numbers + non_key)]
        
        combos = []
        for combo in combinations(non_key, remaining_picks):
            full_combo = sorted(list(key_numbers) + list(combo))
            combos.append(full_combo)
            
            if len(combos) >= 20:  # Limit combinations
                break
        
        return combos
    
    def calculate_coverage(self, wheels: List[List[int]], 
                          actual_draw: List[int]) -> Dict:
        """
        计算覆盖效果
        
        Args:
            wheels: Generated wheel combinations
            actual_draw: Actual lottery draw numbers
            
        Returns:
            Coverage statistics
        """
        draw_set = set(actual_draw)
        
        max_hits = 0
        best_wheel_idx = 0
        all_hits = []
        
        for idx, wheel in enumerate(wheels):
            hits = len(set(wheel) & draw_set)
            all_hits.append(hits)
            
            if hits > max_hits:
                max_hits = hits
                best_wheel_idx = idx
        
        return {
            'max_hits': max_hits,
            'best_wheel_idx': best_wheel_idx,
            'best_wheel': wheels[best_wheel_idx],
            'all_hits': all_hits,
            'avg_hits': np.mean(all_hits),
            'total_wheels': len(wheels)
        }
    
    def get_optimal_pool(self, scores: Dict[int, float], 
                         pool_size: int = 20) -> List[int]:
        """
        根据评分获取最优候选池
        
        Args:
            scores: Number scores (1-80)
            pool_size: Size of candidate pool
            
        Returns:
            Top scoring numbers as pool
        """
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return sorted_nums[:pool_size]


class CoveringDesign:
    """
    覆盖设计优化器 - 用于生成高效的号码组合
    """
    
    @staticmethod
    def analyze_historical_coverage(all_numbers: np.ndarray, 
                                   pool_size: int = 20,
                                   window: int = 30) -> Dict:
        """
        分析历史覆盖情况
        
        Args:
            all_numbers: Historical draw data
            pool_size: Candidate pool size
            window: Analysis window
            
        Returns:
            Coverage analysis results
        """
        # Count frequency in recent window
        freq = Counter()
        for draw in all_numbers[-window:]:
            for num in draw:
                freq[num] += 1
        
        # Get top pool_size numbers
        top_nums = [n for n, _ in freq.most_common(pool_size)]
        
        # Calculate historical coverage
        coverage_stats = []
        for draw in all_numbers[-window:]:
            hits = len(set(draw) & set(top_nums))
            coverage_stats.append(hits)
        
        return {
            'top_pool': top_nums,
            'avg_coverage': np.mean(coverage_stats),
            'min_coverage': min(coverage_stats),
            'max_coverage': max(coverage_stats),
            'coverage_history': coverage_stats
        }
    
    @staticmethod
    def find_optimal_pool_size(all_numbers: np.ndarray, 
                               target_coverage: int = 15) -> int:
        """
        找到达到目标覆盖所需的最小池大小
        
        Args:
            all_numbers: Historical draw data
            target_coverage: Target minimum coverage
            
        Returns:
            Optimal pool size
        """
        for pool_size in range(20, 45, 5):
            analysis = CoveringDesign.analyze_historical_coverage(
                all_numbers, pool_size, window=30
            )
            if analysis['min_coverage'] >= target_coverage:
                return pool_size
        
        return 40  # Default


if __name__ == "__main__":
    # Test wheeling system
    wheel = WheelingSystem(pool_size=20, pick_size=10)
    
    # Example candidates
    candidates = list(range(1, 21))
    
    print("=== Full Wheel ===")
    full = wheel.generate_full_wheel(candidates[:12])
    print(f"Full wheel with 12 numbers: {len(full)} combinations")
    
    print("\n=== Abbreviated Wheel ===")
    abbrev = wheel.generate_abbreviated_wheel(candidates, guarantee=(6, 5))
    print(f"Abbreviated wheel (6->5 guarantee): {len(abbrev)} combinations")
    for i, combo in enumerate(abbrev[:5]):
        print(f"  {i+1}: {combo}")
    
    print("\n=== Key Number Wheel ===")
    key_wheel = wheel.generate_key_wheel(candidates, key_numbers=[1, 5, 10])
    print(f"Key wheel with 3 keys: {len(key_wheel)} combinations")
