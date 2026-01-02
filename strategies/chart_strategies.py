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
