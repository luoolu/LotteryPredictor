"""
PSO Optimizer Module - 粒子群优化

Particle Swarm Optimization for lottery number selection:
- Optimizes number combinations
- Fitness function based on historical hit rate
- Constraint satisfaction (odd/even, sum value, zone balance)

Author: LotteryPredictor Team
Date: 2025-12-10
"""

import numpy as np
from typing import List, Dict, Tuple, Callable
from collections import Counter
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class Particle:
    """粒子类 - 表示一个号码组合"""
    
    def __init__(self, n_picks: int = 10, n_candidates: int = 80):
        self.n_picks = n_picks
        self.n_candidates = n_candidates
        
        # Position: probability-like weights for each number
        self.position = np.random.random(n_candidates)
        self.velocity = np.random.random(n_candidates) * 0.1 - 0.05
        
        # Best position
        self.best_position = self.position.copy()
        self.best_fitness = -np.inf
    
    def get_numbers(self) -> List[int]:
        """Get selected numbers from position"""
        indices = np.argsort(self.position)[-self.n_picks:]
        return sorted([i + 1 for i in indices])
    
    def update_velocity(self, global_best: np.ndarray, 
                       w: float = 0.7, c1: float = 1.5, c2: float = 1.5):
        """Update velocity based on PSO formula"""
        r1, r2 = random.random(), random.random()
        
        cognitive = c1 * r1 * (self.best_position - self.position)
        social = c2 * r2 * (global_best - self.position)
        
        self.velocity = w * self.velocity + cognitive + social
        
        # Clamp velocity
        self.velocity = np.clip(self.velocity, -0.5, 0.5)
    
    def update_position(self):
        """Update position based on velocity"""
        self.position += self.velocity
        
        # Clamp position
        self.position = np.clip(self.position, 0, 1)


class PSOOptimizer:
    """
    粒子群优化器 - 优化号码组合
    
    使用PSO算法搜索最优号码组合，考虑历史命中率、
    奇偶比、和值范围、区间分布等约束条件。
    """
    
    def __init__(self, data_processor=None):
        """Initialize PSO optimizer"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        # PSO parameters
        self.n_particles = 30
        self.n_iterations = 50
        self.n_picks = 10
        
        # Historical statistics for constraints
        self._compute_historical_stats()
    
    def _compute_historical_stats(self):
        """Compute historical statistics for fitness evaluation"""
        # Sum value statistics
        sum_values = []
        for draw in self.all_numbers[-100:]:
            sum_values.append(sum(draw))
        
        self.sum_mean = np.mean(sum_values)
        self.sum_std = np.std(sum_values)
        
        # Odd/even ratio
        odd_ratios = []
        for draw in self.all_numbers[-100:]:
            odds = sum(1 for n in draw if n % 2 == 1)
            odd_ratios.append(odds / 20)
        
        self.odd_ratio_mean = np.mean(odd_ratios)
        
        # Zone distribution (4 zones)
        zone_dist = [0, 0, 0, 0]
        for draw in self.all_numbers[-100:]:
            for n in draw:
                zone_dist[(n - 1) // 20] += 1
        
        total = sum(zone_dist)
        self.zone_ratio = [z / total for z in zone_dist]
        
        # Number frequency
        self.number_freq = Counter()
        for draw in self.all_numbers[-30:]:
            for n in draw:
                self.number_freq[n] += 1
    
    def fitness_function(self, numbers: List[int], 
                        base_scores: Dict[int, float] = None) -> float:
        """
        适应度函数
        
        Args:
            numbers: Selected numbers (10)
            base_scores: Optional base scores from other models
            
        Returns:
            Fitness value (higher is better)
        """
        fitness = 0.0
        
        # 1. Base score contribution (if provided)
        if base_scores:
            for n in numbers:
                fitness += base_scores.get(n, 0) * 10
        
        # 2. Historical frequency bonus
        for n in numbers:
            fitness += self.number_freq.get(n, 0) * 0.5
        
        # 3. Sum value constraint (penalty for deviation)
        sum_val = sum(numbers)
        sum_penalty = abs(sum_val - self.sum_mean) / (self.sum_std + 1)
        fitness -= sum_penalty * 2
        
        # 4. Odd/even ratio constraint
        odd_count = sum(1 for n in numbers if n % 2 == 1)
        odd_ratio = odd_count / 10
        odd_penalty = abs(odd_ratio - self.odd_ratio_mean) * 10
        fitness -= odd_penalty
        
        # 5. Zone balance constraint
        zone_counts = [0, 0, 0, 0]
        for n in numbers:
            zone_counts[(n - 1) // 20] += 1
        
        # Penalize if any zone has 0 or >5
        for zc in zone_counts:
            if zc == 0:
                fitness -= 5
            elif zc > 5:
                fitness -= 3
        
        # 6. Diversity bonus (avoid too many consecutive)
        sorted_nums = sorted(numbers)
        consecutive_count = sum(1 for i in range(len(sorted_nums) - 1) 
                               if sorted_nums[i + 1] - sorted_nums[i] == 1)
        if consecutive_count > 3:
            fitness -= (consecutive_count - 3) * 2
        
        # 7. Tail diversity bonus
        tails = set(n % 10 for n in numbers)
        if len(tails) >= 7:
            fitness += 3
        elif len(tails) >= 5:
            fitness += 1
        
        return fitness
    
    def optimize(self, base_scores: Dict[int, float] = None, 
                n_results: int = 3) -> List[Tuple[List[int], float]]:
        """
        运行PSO优化
        
        Args:
            base_scores: Base scores from other models
            n_results: Number of results to return
            
        Returns:
            List of (numbers, fitness) tuples
        """
        # Initialize particles
        particles = [Particle(self.n_picks, 80) for _ in range(self.n_particles)]
        
        # Global best
        global_best_position = particles[0].position.copy()
        global_best_fitness = -np.inf
        
        # Initialize fitness
        for p in particles:
            fitness = self.fitness_function(p.get_numbers(), base_scores)
            if fitness > p.best_fitness:
                p.best_fitness = fitness
                p.best_position = p.position.copy()
            
            if fitness > global_best_fitness:
                global_best_fitness = fitness
                global_best_position = p.position.copy()
        
        # Optimization loop
        for iteration in range(self.n_iterations):
            # Update inertia weight (decreasing)
            w = 0.9 - 0.5 * (iteration / self.n_iterations)
            
            for p in particles:
                # Update velocity and position
                p.update_velocity(global_best_position, w=w)
                p.update_position()
                
                # Evaluate fitness
                fitness = self.fitness_function(p.get_numbers(), base_scores)
                
                if fitness > p.best_fitness:
                    p.best_fitness = fitness
                    p.best_position = p.position.copy()
                
                if fitness > global_best_fitness:
                    global_best_fitness = fitness
                    global_best_position = p.position.copy()
        
        # Collect best results
        results = []
        seen = set()
        
        # Sort particles by fitness
        particles.sort(key=lambda p: p.best_fitness, reverse=True)
        
        for p in particles:
            nums = tuple(sorted(p.get_numbers()))
            if nums not in seen:
                seen.add(nums)
                results.append((list(nums), p.best_fitness))
                
                if len(results) >= n_results:
                    break
        
        return results
    
    def get_optimized_recommendation(self, base_scores: Dict[int, float] = None) -> List[int]:
        """获取PSO优化后的推荐号码"""
        results = self.optimize(base_scores, n_results=1)
        if results:
            return results[0][0]
        return list(range(1, 11))
    
    def backtest(self, test_periods: int = 30) -> Dict:
        """回测PSO优化效果"""
        n_draws = len(self.all_numbers)
        hits_list = []
        
        for start_idx in range(n_draws - test_periods - 1, n_draws - 1):
            # Create optimizer with past data only
            past_data = self.all_numbers[:start_idx + 1]
            
            # Simple frequency-based scores
            freq = Counter()
            for draw in past_data[-30:]:
                for n in draw:
                    freq[n] += 1
            
            max_freq = max(freq.values()) if freq else 1
            base_scores = {n: freq.get(n, 0) / max_freq for n in range(1, 81)}
            
            # Get prediction
            results = self.optimize(base_scores, n_results=1)
            predicted = set(results[0][0])
            
            # Evaluate
            actual = set(self.all_numbers[start_idx + 1])
            hits = len(predicted & actual)
            hits_list.append(hits)
        
        return {
            'avg_hits': np.mean(hits_list),
            'max_hits': max(hits_list),
            'min_hits': min(hits_list),
            'hit_distribution': Counter(hits_list)
        }


class ConstraintChecker:
    """约束检查器 - 验证号码组合是否满足约束"""
    
    @staticmethod
    def check_sum_value(numbers: List[int], 
                       min_sum: int = 750, max_sum: int = 870) -> bool:
        """检查和值范围"""
        return min_sum <= sum(numbers) <= max_sum
    
    @staticmethod
    def check_odd_even(numbers: List[int], 
                       min_odd: int = 8, max_odd: int = 12) -> bool:
        """检查奇偶比"""
        odd_count = sum(1 for n in numbers if n % 2 == 1)
        return min_odd <= odd_count <= max_odd
    
    @staticmethod
    def check_zone_balance(numbers: List[int], min_per_zone: int = 2) -> bool:
        """检查区间平衡"""
        zone_counts = [0, 0, 0, 0]
        for n in numbers:
            zone_counts[(n - 1) // 20] += 1
        return all(zc >= min_per_zone for zc in zone_counts)
    
    @staticmethod
    def check_all(numbers: List[int]) -> Dict[str, bool]:
        """检查所有约束"""
        return {
            'sum_value': ConstraintChecker.check_sum_value(numbers),
            'odd_even': ConstraintChecker.check_odd_even(numbers),
            'zone_balance': ConstraintChecker.check_zone_balance(numbers)
        }


if __name__ == "__main__":
    print("=== PSO Optimizer Test ===")
    
    optimizer = PSOOptimizer()
    
    # Simple frequency scores
    freq = Counter()
    for draw in optimizer.all_numbers[-30:]:
        for n in draw:
            freq[n] += 1
    max_freq = max(freq.values())
    base_scores = {n: freq.get(n, 0) / max_freq for n in range(1, 81)}
    
    results = optimizer.optimize(base_scores, n_results=3)
    
    print("\nPSO Optimized Results:")
    for i, (nums, fitness) in enumerate(results):
        print(f"  {i+1}. {nums} (fitness: {fitness:.2f})")
        constraints = ConstraintChecker.check_all(nums)
        print(f"      Sum={sum(nums)}, Constraints: {constraints}")
