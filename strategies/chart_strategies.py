"""
Chart Strategies Module - 17500.cn Chart Implementations

This module implements specific chart analysis methods found on 17500.cn/plot/kl8.html.
Includes:
- PositionAnalyzer: Analyzes numbers at sorted positions (1-20)
- RemainderAnalyzer: Modulo analysis (Mod 3-20)
- ZoneAnalyzer: Extended zone analysis
- CommonChartAnalyzer: Sum tails, Span tails, etc.

Author: LotteryPredictor Team
Date: 2026-01-01
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class PositionAnalyzer:
    """
    定位图表分析 (Position Charts)
    Analyzes specific properties of numbers at sorted positions 1-20.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        # Pre-sort all draws for positional analysis
        self.sorted_draws = np.sort(self.all_draws, axis=1)

    def get_position_stats(self, position: int, lookback: int = 50) -> Dict:
        """
        Get statistics for a specific position (1-indexed).
        
        Args:
            position: 1-20
            lookback: Number of recent draws to analyze
            
        Returns:
            Dict containing mean, range, most common values, tail stats
        """
        if not 1 <= position <= 20:
            raise ValueError("Position must be between 1 and 20")
            
        # Adjust for 0-index
        idx = position - 1
        recent_values = self.sorted_draws[-lookback:, idx]
        
        stats = {
            'position': position,
            'mean': np.mean(recent_values),
            'min': np.min(recent_values),
            'max': np.max(recent_values),
            'std': np.std(recent_values),
            'last_value': recent_values[-1],
            'common_values': [int(x) for x in pd.Series(recent_values).mode().tolist()[:3]],
            'tails': Counter([x % 10 for x in recent_values]),
            'odd_even': Counter(['Odd' if x % 2 != 0 else 'Even' for x in recent_values]),
            'big_small_threshold': 41, # Simplistic threshold, actual depends on pos
        }
        
        # Calculate hot tail
        stats['hot_tail'] = stats['tails'].most_common(1)[0][0]
        
        return stats
    
    def analyze_all_positions(self, lookback: int = 50) -> List[Dict]:
        """Analyze all 20 positions."""
        return [self.get_position_stats(i, lookback) for i in range(1, 21)]


class RemainderAnalyzer:
    """
    余数图表分析 (Remainder Charts)
    Analyzes numbers based on Modulo operations.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        
    def analyze_modulo(self, divisor: int, lookback: int = 30) -> Dict:
        """
        Analyze specific modulus (e.g., Mod 3).
        
        Returns:
            Dict with remainder counts (road_0, road_1, etc.) and hot remainders.
        """
        recent_draws = self.all_draws[-lookback:]
        
        # Count total occurrences of each remainder
        remainder_counts = Counter()
        for draw in recent_draws:
            for num in draw:
                remainder_counts[num % divisor] += 1
        
        # Count how many numbers in EACH draw fall into each remainder (Zone counts)
        # e.g. for Mod 3, Draw N has [X numbers 0-route, Y numbers 1-route, Z numbers 2-route]
        history_distributions = []
        for draw in recent_draws:
            dist = Counter(n % divisor for n in draw)
            history_distributions.append(dist)
            
        current_distribution = history_distributions[-1]
        
        return {
            'divisor': divisor,
            'total_counts': dict(remainder_counts),
            'hot_remainder': remainder_counts.most_common(1)[0][0],
            'cold_remainder': remainder_counts.most_common()[-1][0],
            'current_distribution': dict(current_distribution)
        }

    def get_all_mod_stats(self, divisors: List[int] = [3, 4, 5, 8, 10]) -> Dict[int, Dict]:
        return {d: self.analyze_modulo(d) for d in divisors}


class ZoneAnalyzer:
    """
    分区图表分析 (Zone Charts)
    Extended zone analysis.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        
    def analyze_zones(self, num_zones: int, lookback: int = 30) -> Dict:
        """
        Analyze distribution across N zones.
        1-80 split into N equal(ish) zones.
        """
        zone_size = 80 / num_zones
        recent_draws = self.all_draws[-lookback:]
        
        def get_zone(num):
            return min(int((num - 1) / zone_size), num_zones - 1)
        
        zone_hits = Counter() # Total hits over period
        current_hits = Counter() # Hits in last draw
        
        for draw in recent_draws:
            for num in draw:
                z = get_zone(num)
                zone_hits[z] += 1
        
        current_draw = recent_draws[-1]
        for num in current_draw:
            current_hits[get_zone(num)] += 1
            
        # Identify hot/cold zones
        avg_hits = np.mean(list(zone_hits.values()))
        
        return {
            'num_zones': num_zones,
            'zone_counts': dict(zone_hits),
            'current_counts': dict(current_hits),
            'hot_zones': [z for z, c in zone_hits.items() if c > avg_hits * 1.2],
            'cold_zones': [z for z, c in zone_hits.items() if c < avg_hits * 0.8],
            'empty_zones_current': [z for z in range(num_zones) if current_hits[z] == 0]
        }


class CommonChartAnalyzer:
    """
    常用图表分析 (Common Charts: Sum, Span, tails)
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        
    def analyze_tails(self, lookback: int = 30) -> Dict:
        """Analyze Sum Tail, Span Tail, Mean Tail."""
        recent_draws = self.all_draws[-lookback:]
        
        sum_tails = []
        span_tails = []
        
        for draw in recent_draws:
            s = np.sum(draw)
            sum_tails.append(int(s % 10))
            
            span = np.max(draw) - np.min(draw)
            span_tails.append(int(span % 10))
            
        return {
            'sum_tail_trend': sum_tails,
            'last_sum_tail': sum_tails[-1],
            'hot_sum_tails': [t for t, c in Counter(sum_tails).most_common(3)],
            'span_tail_trend': span_tails,
            'last_span_tail': span_tails[-1]
        }


class RepeatNumberAnalyzer:
    """
    同号分析 (Repeat Number Analysis)
    Tracks numbers that repeat between consecutive draws.
    Based on 17500.cn/chart/kl8-tjb.html 同号个数/同号值 statistics.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        
    def analyze_repeats(self, lookback: int = 30) -> Dict:
        """
        Analyze repeat numbers between consecutive draws.
        
        Returns:
            Dict with repeat counts, values, and hot repeat candidates.
        """
        recent_draws = self.all_draws[-lookback:]
        
        # Track repeat counts and values for each draw
        repeat_counts = []
        repeat_values_history = []
        
        for i in range(1, len(recent_draws)):
            prev_draw = set(recent_draws[i-1])
            curr_draw = set(recent_draws[i])
            repeats = prev_draw & curr_draw
            repeat_counts.append(len(repeats))
            repeat_values_history.append(sorted(list(repeats)))
        
        # Current draw's repeats with previous draw
        last_repeats = repeat_values_history[-1] if repeat_values_history else []
        
        # Identify hot repeat numbers (appear frequently as repeats)
        all_repeats = []
        for rv in repeat_values_history:
            all_repeats.extend(rv)
        repeat_frequency = Counter(all_repeats)
        
        # Calculate expected repeat candidates for next draw
        # (Numbers in last draw that frequently appear as repeats)
        last_draw = set(recent_draws[-1])
        candidates = []
        for num in last_draw:
            if repeat_frequency.get(num, 0) >= 2:  # Appeared as repeat 2+ times
                candidates.append((num, repeat_frequency[num]))
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        return {
            'last_repeat_count': repeat_counts[-1] if repeat_counts else 0,
            'last_repeat_values': [int(n) for n in last_repeats],
            'avg_repeat_count': np.mean(repeat_counts) if repeat_counts else 0,
            'repeat_count_trend': repeat_counts[-10:] if len(repeat_counts) >= 10 else repeat_counts,
            'hot_repeat_numbers': [int(n) for n, _ in repeat_frequency.most_common(10)],
            'next_repeat_candidates': [int(n) for n, _ in candidates[:5]]
        }


class SameTailAnalyzer:
    """
    同尾分析 (Same Tail Analysis)
    Groups numbers with the same last digit (0-9).
    Based on 17500.cn/chart/kl8-tjb.html 同尾个数/同尾组数 statistics.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        
    def analyze_same_tail(self, lookback: int = 30) -> Dict:
        """
        Analyze same-tail groups in recent draws.
        
        Returns:
            Dict with tail group counts, sizes, and hot tail groups.
        """
        recent_draws = self.all_draws[-lookback:]
        
        # Track same-tail statistics for each draw
        tail_group_counts = []  # Number of groups with 2+ same-tail numbers
        tail_total_counts = []  # Total numbers that share tails with others
        
        for draw in recent_draws:
            tail_counter = Counter(n % 10 for n in draw)
            # Groups with 2+ numbers
            groups_with_multiple = sum(1 for c in tail_counter.values() if c >= 2)
            total_in_groups = sum(c for c in tail_counter.values() if c >= 2)
            
            tail_group_counts.append(groups_with_multiple)
            tail_total_counts.append(total_in_groups)
        
        # Analyze last draw in detail
        last_draw = recent_draws[-1]
        last_tail_counter = Counter(n % 10 for n in last_draw)
        last_tail_groups = {}
        for tail, count in last_tail_counter.items():
            if count >= 2:
                last_tail_groups[tail] = [n for n in last_draw if n % 10 == tail]
        
        # Calculate hot tails across all draws
        all_tail_counts = Counter()
        for draw in recent_draws:
            for num in draw:
                all_tail_counts[num % 10] += 1
        
        hot_tails = [int(t) for t, _ in all_tail_counts.most_common(5)]
        cold_tails = [int(t) for t, c in all_tail_counts.most_common()[-3:]]
        
        # Convert last_tail_groups values to native int
        last_tail_groups_converted = {
            int(tail): [int(n) for n in nums] 
            for tail, nums in last_tail_groups.items()
        }
        
        return {
            'last_group_count': tail_group_counts[-1] if tail_group_counts else 0,
            'last_total_in_groups': tail_total_counts[-1] if tail_total_counts else 0,
            'last_tail_groups': last_tail_groups_converted,
            'avg_group_count': np.mean(tail_group_counts) if tail_group_counts else 0,
            'group_count_trend': tail_group_counts[-10:] if len(tail_group_counts) >= 10 else tail_group_counts,
            'hot_tails': hot_tails,
            'cold_tails': cold_tails,
            'tail_distribution': {int(k): v for k, v in all_tail_counts.items()}
        }


class HotNumberExpectationAnalyzer:
    """
    热号欲出分析 (Hot Number Expectation Analysis)
    Predicts numbers likely to appear based on frequency + omission.
    Based on 17500.cn/tool/kl8-hot.html algorithm.
    
    热号欲出指数 = 出现次数权重 + 遗漏期数权重
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        
    def analyze_hot_expectation(self, period: int = 100, freq_weight: float = 0.4, 
                                 omission_weight: float = 0.6) -> Dict:
        """
        Calculate hot-number expectation scores.
        
        Args:
            period: Number of recent draws to analyze
            freq_weight: Weight for frequency factor
            omission_weight: Weight for omission factor
        
        Returns:
            Dict with expectation rankings and scores.
        """
        recent_draws = self.all_draws[-period:]
        
        # Calculate frequency for each number
        frequency = Counter()
        for draw in recent_draws:
            for num in draw:
                frequency[num] += 1
        
        # Calculate current omission (期数 since last appearance)
        omission = {}
        last_draw_set = set(recent_draws[-1])
        
        for num in range(1, 81):
            if num in last_draw_set:
                omission[num] = 0
            else:
                # Find when it last appeared
                for i in range(len(recent_draws) - 2, -1, -1):
                    if num in recent_draws[i]:
                        omission[num] = len(recent_draws) - 1 - i
                        break
                else:
                    omission[num] = period  # Not appeared in period
        
        # Normalize scores
        max_freq = max(frequency.values()) if frequency else 1
        max_omission = max(omission.values()) if omission else 1
        
        # Calculate expectation index
        expectation_scores = {}
        for num in range(1, 81):
            freq_score = frequency.get(num, 0) / max_freq
            omission_score = omission.get(num, 0) / max_omission
            
            # 热号欲出指数: high frequency + moderate-high omission = likely to appear
            expectation_scores[num] = (freq_score * freq_weight + 
                                        omission_score * omission_weight)
        
        # Rank by expectation score
        ranked = sorted(expectation_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Top candidates with details
        top_candidates = []
        for num, score in ranked[:20]:
            top_candidates.append({
                'number': num,
                'frequency': frequency.get(num, 0),
                'omission': omission.get(num, 0),
                'expectation_score': round(score, 3)
            })
        
        return {
            'period': period,
            'top_candidates': top_candidates,
            'hot_numbers': [c['number'] for c in top_candidates[:10]],
            'expectation_scores': {num: round(score, 3) for num, score in ranked[:30]}
        }
    
    def get_multi_code_rankings(self, period: int = 100) -> Dict:
        """
        Get 1-code to 5-code hot number rankings (similar to 17500.cn).
        
        Returns:
            Dict with rankings for 1-5 code combinations.
        """
        from itertools import combinations
        
        expectation = self.analyze_hot_expectation(period)
        top_numbers = expectation['hot_numbers']
        
        rankings = {
            '1_code': top_numbers[:10],
            '2_code': list(combinations(top_numbers[:8], 2))[:10],
            '3_code': list(combinations(top_numbers[:7], 3))[:10],
            '4_code': list(combinations(top_numbers[:6], 4))[:5],
            '5_code': list(combinations(top_numbers[:6], 5))[:3]
        }
        
        return rankings
