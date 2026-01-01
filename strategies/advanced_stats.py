"""
Advanced Statistical Analysis Module - 高级统计分析

Implements advanced lottery analysis factors:
- Sum value analysis (和值分析)
- Odd/even ratio optimization (奇偶比)
- Big/small ratio (大小比)
- Consecutive patterns (连号分析)
- Adjacent number analysis (邻号分析)
- AC value (复杂度指标)
- Tail number balance (尾数平衡)
- Historical pattern matching (历史模式匹配)
- Gap Variance (间隔方差)
- Law of Large Numbers (大数定律回归)
- VWAP & CPR Analysis (成交量加权平均价与中枢价格分析)
- Extended Zonal Balance (扩展区间平衡)

Author: LotteryPredictor Team
Date: 2025-12-19
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from dataclasses import dataclass
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class DrawPattern:
    """开奖模式"""
    sum_value: int
    odd_count: int
    big_count: int  # Numbers > 40
    consecutive_groups: int
    ac_value: int
    zone_counts: List[int]
    tail_counts: List[int]


class AdvancedStatisticalAnalyzer:
    """
    高级统计分析器
    
    实现多种专业彩票分析方法，用于提高预测准确性。
    """
    
    def __init__(self, data_processor=None):
        """Initialize analyzer"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        # Precompute historical patterns
        self._compute_historical_patterns()
    
    def _compute_historical_patterns(self):
        """Compute historical draw patterns"""
        self.patterns = []
        
        for draw in self.all_numbers:
            pattern = self._analyze_draw(draw)
            self.patterns.append(pattern)
        
        # Compute statistics
        self.sum_values = [p.sum_value for p in self.patterns]
        self.sum_mean = np.mean(self.sum_values)
        self.sum_std = np.std(self.sum_values)
        self.sum_min = min(self.sum_values)
        self.sum_max = max(self.sum_values)
        
        self.odd_counts = [p.odd_count for p in self.patterns]
        self.odd_mean = np.mean(self.odd_counts)
        
        self.big_counts = [p.big_count for p in self.patterns]
        self.big_mean = np.mean(self.big_counts)
    
    def _analyze_draw(self, draw: np.ndarray) -> DrawPattern:
        """Analyze a single draw"""
        sorted_draw = sorted(draw)
        
        # Sum value
        sum_value = sum(sorted_draw)
        
        # Odd count
        odd_count = sum(1 for n in sorted_draw if n % 2 == 1)
        
        # Big count (> 40)
        big_count = sum(1 for n in sorted_draw if n > 40)
        
        # Consecutive groups
        consecutive_groups = self._count_consecutive_groups(sorted_draw)
        
        # AC value
        ac_value = self._calculate_ac_value(sorted_draw)
        
        # Zone counts (4 zones)
        zone_counts = [0, 0, 0, 0]
        for n in sorted_draw:
            zone_counts[(n - 1) // 20] += 1
        
        # Tail counts (0-9)
        tail_counts = [0] * 10
        for n in sorted_draw:
            tail_counts[n % 10] += 1
        
        return DrawPattern(
            sum_value=sum_value,
            odd_count=odd_count,
            big_count=big_count,
            consecutive_groups=consecutive_groups,
            ac_value=ac_value,
            zone_counts=zone_counts,
            tail_counts=tail_counts
        )
    
    def _count_consecutive_groups(self, sorted_draw: List[int]) -> int:
        """Count consecutive number groups"""
        groups = 0
        in_group = False
        
        for i in range(len(sorted_draw) - 1):
            if sorted_draw[i + 1] - sorted_draw[i] == 1:
                if not in_group:
                    groups += 1
                    in_group = True
            else:
                in_group = False
        
        return groups
    
    def _calculate_ac_value(self, sorted_draw: List[int]) -> int:
        """
        计算AC值 (号码复杂度)
        AC值 = 不同差值的个数 - (号码个数 - 1)
        """
        differences = set()
        n = len(sorted_draw)
        
        for i in range(n):
            for j in range(i + 1, n):
                diff = sorted_draw[j] - sorted_draw[i]
                differences.add(diff)
        
        return len(differences) - (n - 1)
    
    def analyze_sum_value(self, window: int = 30) -> Dict:
        """
        和值分析
        
        Returns:
            Sum value statistics and predictions
        """
        recent_sums = self.sum_values[-window:]
        
        # Trend analysis
        if len(recent_sums) >= 10:
            recent_mean = np.mean(recent_sums[-10:])
            older_mean = np.mean(recent_sums[-20:-10])
            trend = "上升" if recent_mean > older_mean else "下降" if recent_mean < older_mean else "平稳"
        else:
            trend = "数据不足"
        
        # Predicted range (within 1 std dev)
        predicted_min = int(self.sum_mean - self.sum_std)
        predicted_max = int(self.sum_mean + self.sum_std)
        
        return {
            'mean': self.sum_mean,
            'std': self.sum_std,
            'min': self.sum_min,
            'max': self.sum_max,
            'recent_mean': np.mean(recent_sums),
            'trend': trend,
            'predicted_range': (predicted_min, predicted_max),
            'optimal_target': int(self.sum_mean)
        }
    
    def analyze_odd_even(self, window: int = 30) -> Dict:
        """
        奇偶比分析
        
        Returns:
            Odd/even ratio statistics
        """
        recent_odds = self.odd_counts[-window:]
        
        # Distribution
        odd_dist = Counter(recent_odds)
        
        # Most common ratio
        most_common = odd_dist.most_common(3)
        
        return {
            'mean_odd': self.odd_mean,
            'recent_mean': np.mean(recent_odds),
            'distribution': dict(odd_dist),
            'most_common': most_common,
            'recommended_odd': int(round(self.odd_mean)),
            'recommended_even': 20 - int(round(self.odd_mean))
        }
    
    def analyze_big_small(self, window: int = 30) -> Dict:
        """
        大小比分析 (1-40 小, 41-80 大)
        
        Returns:
            Big/small ratio statistics
        """
        recent_bigs = self.big_counts[-window:]
        
        big_dist = Counter(recent_bigs)
        
        return {
            'mean_big': self.big_mean,
            'recent_mean': np.mean(recent_bigs),
            'distribution': dict(big_dist),
            'recommended_big': int(round(self.big_mean)),
            'recommended_small': 20 - int(round(self.big_mean))
        }
    
    def analyze_consecutive(self, window: int = 50) -> Dict:
        """
        连号分析
        
        Returns:
            Consecutive number pattern analysis
        """
        recent_consec = [p.consecutive_groups for p in self.patterns[-window:]]
        
        consec_dist = Counter(recent_consec)
        avg_groups = np.mean(recent_consec)
        
        return {
            'avg_consecutive_groups': avg_groups,
            'distribution': dict(consec_dist),
            'most_common': consec_dist.most_common(3),
            'recommended_groups': int(round(avg_groups))
        }
    
    def analyze_zones(self, window: int = 30) -> Dict:
        """
        区间分析 (4区: 1-20, 21-40, 41-60, 61-80)
        
        Returns:
            Zone distribution analysis
        """
        zone_sums = [0, 0, 0, 0]
        
        for pattern in self.patterns[-window:]:
            for i, count in enumerate(pattern.zone_counts):
                zone_sums[i] += count
        
        total = sum(zone_sums)
        zone_ratios = [z / total for z in zone_sums]
        
        return {
            'zone_totals': zone_sums,
            'zone_ratios': zone_ratios,
            'recommended_per_zone': [int(r * 20) for r in zone_ratios] # Fixed: Should be 20 for KL8
        }

    def analyze_zonal_balance_extended(self, window: int = 50) -> Dict:
        """
        扩展区间分析 (8区: 1-10, 11-20, ..., 71-80)
        更加精细的分布分析。
        """
        zone_counts = [0] * 8
        for draw in self.all_numbers[-window:]:
            for num in draw:
                idx = min(7, (num - 1) // 10)
                zone_counts[idx] += 1
        
        total = sum(zone_counts)
        ratios = [c / total for c in zone_counts]
        expected = 0.125
        
        # Favor under-represented zones
        scores = {}
        for num in range(1, 81):
            idx = min(7, (num - 1) // 10)
            deviation = expected - ratios[idx]
            scores[num] = max(0, deviation * 5)
            
        return {
            'zone_counts': zone_counts,
            'zone_ratios': ratios,
            'zone_scores': scores
        }
    
    def analyze_tails(self, window: int = 30) -> Dict:
        """
        尾数分析 (0-9)
        
        Returns:
            Tail number distribution
        """
        tail_sums = [0] * 10
        
        for pattern in self.patterns[-window:]:
            for i, count in enumerate(pattern.tail_counts):
                tail_sums[i] += count
        
        total = sum(tail_sums)
        tail_ratios = [t / total for t in tail_sums]
        
        # Find underrepresented tails
        expected = 0.1
        cold_tails = [i for i, r in enumerate(tail_ratios) if r < expected * 0.8]
        hot_tails = [i for i, r in enumerate(tail_ratios) if r > expected * 1.2]
        
        return {
            'tail_totals': tail_sums,
            'tail_ratios': tail_ratios,
            'cold_tails': cold_tails,
            'hot_tails': hot_tails
        }
    
    def analyze_adjacent_numbers(self, window: int = 30) -> Dict:
        """
        邻号分析 (上期号码±1的号码)
        
        Returns:
            Adjacent number analysis
        """
        if len(self.all_numbers) < 2:
            return {'adjacent_freq': {}, 'hot_adjacent': []}
        
        adjacent_hits = Counter()
        
        for i in range(len(self.all_numbers) - window, len(self.all_numbers) - 1):
            prev_draw = set(self.all_numbers[i])
            next_draw = set(self.all_numbers[i + 1])
            
            # Check adjacent numbers
            for n in prev_draw:
                if n - 1 in next_draw and n - 1 >= 1:
                    adjacent_hits[n - 1] += 1
                if n + 1 in next_draw and n + 1 <= 80:
                    adjacent_hits[n + 1] += 1
        
        # Current candidates
        last_draw = set(self.all_numbers[-1])
        adjacent_candidates = set()
        for n in last_draw:
            if n - 1 >= 1:
                adjacent_candidates.add(n - 1)
            if n + 1 <= 80:
                adjacent_candidates.add(n + 1)
        
        return {
            'adjacent_freq': dict(adjacent_hits),
            'hot_adjacent': adjacent_hits.most_common(10),
            'current_adjacent_candidates': sorted(list(adjacent_candidates))
        }
    
    def find_similar_historical_patterns(self, target_pattern: DrawPattern = None,
                                        top_n: int = 5) -> List[Tuple[int, DrawPattern, float]]:
        """
        历史模式匹配
        
        Find historical draws with similar patterns to target.
        Returns indices and similarity scores.
        """
        if target_pattern is None:
            target_pattern = self.patterns[-1]
        
        similarities = []
        
        for i, pattern in enumerate(self.patterns[:-1]):  # Exclude last
            score = self._pattern_similarity(target_pattern, pattern)
            similarities.append((i, pattern, score))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[2], reverse=True)
        
        return similarities[:top_n]
    
    def _pattern_similarity(self, p1: DrawPattern, p2: DrawPattern) -> float:
        """Calculate similarity between two patterns"""
        score = 0.0
        
        # Sum value similarity (max 30 points)
        sum_diff = abs(p1.sum_value - p2.sum_value)
        score += max(0, 30 - sum_diff / 5)
        
        # Odd count similarity (max 20 points)
        odd_diff = abs(p1.odd_count - p2.odd_count)
        score += max(0, 20 - odd_diff * 5)
        
        # Big count similarity (max 20 points)
        big_diff = abs(p1.big_count - p2.big_count)
        score += max(0, 20 - big_diff * 5)
        
        # Consecutive similarity (max 15 points)
        consec_diff = abs(p1.consecutive_groups - p2.consecutive_groups)
        score += max(0, 15 - consec_diff * 5)
        
        # AC value similarity (max 15 points)
        ac_diff = abs(p1.ac_value - p2.ac_value)
        score += max(0, 15 - ac_diff * 3)
        
        return score
    
    def get_pattern_based_candidates(self) -> Dict[int, float]:
        """
        基于模式匹配获取候选号码分数
        
        Returns:
            Scores for each number 1-80
        """
        # Find similar historical patterns
        similar = self.find_similar_historical_patterns(top_n=10)
        
        scores = Counter()
        
        for idx, pattern, similarity in similar:
            # Next draw after similar pattern
            if idx + 1 < len(self.all_numbers):
                next_draw = self.all_numbers[idx + 1]
                for n in next_draw:
                    scores[n] += similarity / 100
        
        # Normalize
        max_score = max(scores.values()) if scores else 1
        return {n: scores.get(n, 0) / max_score for n in range(1, 81)}
    
    def get_comprehensive_scores(self) -> Dict[int, float]:
        """
        综合所有统计因子获取评分
        
        Combines all statistical factors into final scores.
        """
        scores = {n: 0.0 for n in range(1, 81)}
        
        # 1. Pattern matching (weight: 0.20)
        pattern_scores = self.get_pattern_based_candidates()
        
        # 2. Cold tail bonus (weight: 0.10)
        tail_analysis = self.analyze_tails()
        cold_tails = set(tail_analysis['cold_tails'])
        
        # 3. Adjacent analysis (weight: 0.10)
        adjacent = self.analyze_adjacent_numbers()
        adjacent_candidates = set(adjacent['current_adjacent_candidates'])
        
        # 4. Zonal Balance Extended (weight: 0.15)
        zonal_ext = self.analyze_zonal_balance_extended()
        zonal_ext_scores = zonal_ext['zone_scores']
        
        # 5. Gap Variance (Predictability) (weight: 0.15)
        gap_var_scores = self.analyze_gap_variance()
        
        # 6. LLN (Regression to Mean) (weight: 0.15)
        lln_scores = self.analyze_law_of_large_numbers()
        
        # 7. VWAP & CPR Analysis (weight: 0.15)
        vwap_cpr_scores = self.analyze_vwap_cpr()
        vwap_scores = vwap_cpr_scores['vwap_scores']

        # Combine factors
        for n in range(1, 81):
            scores[n] += pattern_scores.get(n, 0) * 2.0
            if n % 10 in cold_tails:
                scores[n] += 1.0
            if n in adjacent_candidates:
                scores[n] += 1.0
            scores[n] += zonal_ext_scores.get(n, 0) * 1.5
            scores[n] += gap_var_scores.get(n, 0) * 1.5
            scores[n] += lln_scores.get(n, 0) * 1.5
            scores[n] += vwap_scores.get(n, 0) * 1.5

        # Normalize
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {n: scores[n] / max_score for n in range(1, 81)}

    def analyze_vwap_cpr(self, window: int = 60) -> Dict:
        """
        VWAP (Volume Weighted Average Price) & CPR (Central Pivot Range) Analysis
        Borrowed from finance to identify number 'pivots'.
        'Volume' here is treated as the frequency of occurrence.
        """
        # Frequency in the window serves as 'Volume'
        counts = Counter()
        for draw in self.all_numbers[-window:]:
            for num in draw:
                counts[num] += 1
        
        # High, Low, Close (Current frequency relative to recent history)
        # For lottery, let's redefine:
        # High = Max frequency in window
        # Low = Min frequency in window
        # Close = Current frequency (or last 10 draws avg)
        
        history_len = min(len(self.all_numbers), 180)
        recent_history = self.all_numbers[-history_len:]
        hist_counts = Counter()
        for draw in recent_history:
            for num in draw:
                hist_counts[num] += 1
                
        # CPR calculation for each number
        # Pivot = (High + Low + Close) / 3
        # BC (Bottom Central) = (High + Low) / 2
        # TC (Top Central) = (Pivot - BC) + Pivot
        
        vwap_scores = {}
        pivot_data = {}
        
        max_freq = max(counts.values()) if counts else 1
        min_freq = min(counts.values()) if counts else 0
        
        for num in range(1, 81):
            high = max_freq
            low = min_freq
            close = counts.get(num, 0)
            
            pivot = (high + low + close) / 3
            bc = (high + low) / 2
            tc = (pivot - bc) + pivot
            
            # If current freq (close) is near pivot or entering CPR range, it's a breakout or consolidation
            # We favor numbers that are crossing above their VWAP/Pivot
            
            # Simple VWAP proxy: (Σ Frequency * Price) / Σ Frequency
            # Redefined for lottery: Frequency weighted by recent 'momentum' (recency)
            weighted_freq = 0
            for i, draw in enumerate(self.all_numbers[-20:]):
                if num in draw:
                    weighted_freq += (i + 1) # More weight to recent
            
            vwap_proxy = weighted_freq / 210 # 1+2+...+20 = 210
            vwap_scores[num] = vwap_proxy
            
            pivot_data[num] = {
                'pivot': pivot,
                'tc': tc,
                'bc': bc
            }
            
        # Normalize vwap scores
        max_v = max(vwap_scores.values()) if vwap_scores else 1
        min_v = min(vwap_scores.values()) if vwap_scores else 0
        if max_v > min_v:
            normalized_vwap = {n: (v - min_v) / (max_v - min_v) for n, v in vwap_scores.items()}
        else:
            normalized_vwap = {n: 1.0 for n in range(1, 81)}
            
        return {
            'vwap_scores': normalized_vwap,
            'pivot_data': pivot_data
        }

    def analyze_gap_variance(self) -> Dict[int, float]:
        """
        Analyze Gap Variance (间隔方差分析) to find numbers with predictable rhythms.
        Lower variance = More predictable/consistent rhythm.
        
        Returns:
            Normalized scores (Higher score = Lower variance/More predictable)
        """
        n_draws = len(self.all_numbers)
        variance_scores = {}
        
        for num in range(1, 81):
            # Calculate gaps
            gaps = []
            last_idx = -1
            
            # Find indices where number appeared
            indices = []
            for i, draw in enumerate(self.all_numbers):
                if num in draw:
                    indices.append(i)
            
            if len(indices) < 2:
                # Not enough data, assign low score
                variance_scores[num] = float('inf') 
                continue
                
            # Calculate gaps between indices
            for i in range(len(indices) - 1):
                gaps.append(indices[i+1] - indices[i])
            
            # Include gap since last appearance to now
            current_gap = n_draws - 1 - indices[-1]
            gaps.append(current_gap)
            
            if len(gaps) > 1:
                variance = np.var(gaps)
                variance_scores[num] = variance
            else:
                variance_scores[num] = float('inf')
        
        # Convert variance to score (Inverse: Low Variance -> High Score)
        # Filter out inf
        valid_variances = [v for v in variance_scores.values() if v != float('inf')]
        if not valid_variances:
            return {n: 0.0 for n in range(1, 81)}
            
        min_var = min(valid_variances)
        max_var = max(valid_variances)
        
        scores = {}
        for num in range(1, 81):
            var = variance_scores.get(num, float('inf'))
            if var == float('inf'):
                scores[num] = 0.0
            else:
                # Normalize: Min variance gets 1.0, Max variance gets 0.0
                if max_var > min_var:
                    scores[num] = 1.0 - (var - min_var) / (max_var - min_var)
                else:
                    scores[num] = 1.0
                    
        return scores

    def analyze_law_of_large_numbers(self) -> Dict[int, float]:
        """
        Analyze Law of Large Numbers (大数定律回归)
        Identify numbers that are statistically under-represented compared to theoretical expectation.
        
        Theoretical Prob: 20/80 = 0.25
        
        Returns:
            Scores based on deviation (Z-score approach). 
            Higher score = More under-represented (Due for correction).
        """
        n_draws = len(self.all_numbers)
        if n_draws < 100: # Need sufficient sample size
             return {n: 0.0 for n in range(1, 81)}
             
        theoretical_count = n_draws * 0.25
        std_dev = np.sqrt(n_draws * 0.25 * 0.75) # Binomial distribution std dev
        
        scores = {}
        counts = Counter()
        for draw in self.all_numbers:
            for num in draw:
                counts[num] += 1
                
        for num in range(1, 81):
            actual_count = counts[num]
            # Z-score: (Actual - Theoretical) / StdDev
            z_score = (actual_count - theoretical_count) / std_dev
            
            # We want numbers with NEGATIVE z-scores (under-represented)
            # Score should be high if z-score is very negative
            if z_score < 0:
                scores[num] = abs(z_score) # Magnitude of under-representation
            else:
                scores[num] = 0.0 # Over-represented or average
        
        # Normalize
        max_score = max(scores.values()) if scores and max(scores.values()) > 0 else 1
        return {n: scores.get(n, 0) / max_score for n in range(1, 81)}


if __name__ == "__main__":
    print("=== Advanced Statistical Analyzer Test ===")
    
    analyzer = AdvancedStatisticalAnalyzer()
    
    print("\n--- Sum Value Analysis ---")
    print(analyzer.analyze_sum_value())
    
    print("\n--- Odd/Even Analysis ---")
    print(analyzer.analyze_odd_even())
    
    print("\n--- Zone Analysis ---")
    print(analyzer.analyze_zones())
    
    print("\n--- Tail Analysis ---")
    print(analyzer.analyze_tails())
    
    print("\n--- Comprehensive Top 10 ---")
    scores = analyzer.get_comprehensive_scores()
    top_10 = sorted(range(1, 81), key=lambda x: scores[x], reverse=True)[:10]
    print(f"Top 10: {top_10}")
