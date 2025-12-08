"""
Professional Analysis Methods Module (专业分析方法模块)
Inspired by 17500.cn lottery analysis community methods

Key professional methods implemented:
1. 除3余数分布 (Remainder by 3 Distribution)
2. 历史跟随分析 (Historical Following Analysis)
3. 号码定位分析 (Number Positioning Analysis)
4. 矩形图分析 (Rectangle/Grid Analysis)
5. 跨度分析 (Span Analysis)
6. AC值分析 (AC Value Analysis)
7. 012路分析 (012 Path Analysis)
8. 重号分析 (Repeat Number Analysis)
9. 邻号分析 (Adjacent Number Analysis)
10. 冷热温分析 (Hot/Warm/Cold Analysis)
"""

import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
import config


class ProfessionalAnalyzer:
    """
    Professional lottery analysis methods
    专业彩票分析方法
    
    Based on methods used by the 17500.cn community
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.number_columns = config.NUMBER_COLUMNS
        self.all_numbers = df[self.number_columns].values if df is not None else []
        
    def analyze_remainder_by_3(self, window: int = 20) -> Dict:
        """
        除3余数分析 (Remainder by 3 / 012路分析)
        Numbers are classified as:
        - 0路: 3, 6, 9, 12, ... 能被3整除的数
        - 1路: 1, 4, 7, 10, ... 除3余1的数
        - 2路: 2, 5, 8, 11, ... 除3余2的数
        
        Analyze the distribution of remainder types in recent draws
        """
        recent_draws = self.all_numbers[-window:] if len(self.all_numbers) >= window else self.all_numbers
        
        remainder_counts = {0: 0, 1: 0, 2: 0}
        
        for draw in recent_draws:
            for num in draw:
                remainder = num % 3
                remainder_counts[remainder] += 1
        
        total = sum(remainder_counts.values())
        remainder_ratios = {k: v / total for k, v in remainder_counts.items()}
        
        # Expected ratio is 1/3 each
        # Calculate deviation
        expected = 1/3
        deviations = {k: v - expected for k, v in remainder_ratios.items()}
        
        # Find which path is hot/cold
        hot_path = max(deviations, key=deviations.get)
        cold_path = min(deviations, key=deviations.get)
        
        # Recent trend (last 5 draws)
        last_5_counts = {0: 0, 1: 0, 2: 0}
        for draw in self.all_numbers[-5:]:
            for num in draw:
                last_5_counts[num % 3] += 1
        
        return {
            'counts': remainder_counts,
            'ratios': remainder_ratios,
            'hot_path': hot_path,
            'cold_path': cold_path,
            'deviations': deviations,
            'expected': expected,
            'last_5_trend': last_5_counts,
            'recommendation': f"关注{cold_path}路号码回补" if deviations[cold_path] < -0.05 else "各路均衡"
        }
    
    def analyze_historical_following(self, lookback: int = 10) -> Dict:
        """
        历史跟随分析 (Historical Following Analysis)
        Analyze which numbers tend to follow which numbers
        找出号码之间的跟随规律
        """
        if len(self.all_numbers) < 2:
            return {}
        
        # Build following matrix: following[a][b] = count of b appearing right after a
        following_counts = defaultdict(lambda: defaultdict(int))
        
        for i in range(len(self.all_numbers) - 1):
            current_draw = set(self.all_numbers[i])
            next_draw = set(self.all_numbers[i + 1])
            
            for curr_num in current_draw:
                for next_num in next_draw:
                    following_counts[curr_num][next_num] += 1
        
        # Find top following pairs
        top_pairs = []
        for curr_num, follows in following_counts.items():
            for next_num, count in follows.items():
                if count >= 3:  # At least 3 occurrences
                    top_pairs.append((curr_num, next_num, count))
        
        top_pairs.sort(key=lambda x: x[2], reverse=True)
        
        # Based on last draw, find numbers likely to follow
        last_draw = set(self.all_numbers[-1]) if len(self.all_numbers) > 0 else set()
        likely_followers = Counter()
        
        for num in last_draw:
            if num in following_counts:
                for follower, count in following_counts[num].items():
                    if count >= 2:
                        likely_followers[follower] += count
        
        # Get top 20 likely followers
        top_followers = likely_followers.most_common(20)
        
        return {
            'top_pairs': top_pairs[:30],
            'last_draw': list(last_draw),
            'likely_followers': top_followers,
            'follower_numbers': [f[0] for f in top_followers]
        }
    
    def analyze_spans(self) -> Dict:
        """
        跨度分析 (Span Analysis)
        Analyze the span (max - min) of each draw
        """
        if len(self.all_numbers) == 0:
            return {}
        
        spans = []
        for draw in self.all_numbers:
            span = max(draw) - min(draw)
            spans.append(span)
        
        avg_span = np.mean(spans)
        last_span = spans[-1]
        
        # Span trend
        recent_spans = spans[-10:]
        span_trend = 'increasing' if recent_spans[-1] > np.mean(recent_spans[:-1]) else 'decreasing'
        
        # Optimal span range
        span_std = np.std(spans)
        optimal_range = (avg_span - span_std, avg_span + span_std)
        
        return {
            'average_span': avg_span,
            'last_span': last_span,
            'trend': span_trend,
            'optimal_range': optimal_range,
            'recommendation': '关注较大跨度' if last_span < avg_span else '关注较小跨度'
        }
    
    def analyze_ac_value(self, window: int = 30) -> Dict:
        """
        AC值分析 (AC Value Analysis)
        AC值 = 不同差值的个数 - (选号个数 - 1)
        用于衡量号码的离散程度
        """
        ac_values = []
        
        for draw in self.all_numbers[-window:]:
            sorted_draw = sorted(draw)
            differences = set()
            
            for i in range(len(sorted_draw)):
                for j in range(i + 1, len(sorted_draw)):
                    differences.add(sorted_draw[j] - sorted_draw[i])
            
            # AC = unique differences - (n - 1)
            ac = len(differences) - (len(sorted_draw) - 1)
            ac_values.append(ac)
        
        avg_ac = np.mean(ac_values)
        last_ac = ac_values[-1] if ac_values else 0
        
        return {
            'average_ac': avg_ac,
            'last_ac': last_ac,
            'ac_range': (min(ac_values), max(ac_values)),
            'trend': 'high' if last_ac > avg_ac else 'low',
            'recommendation': '关注高AC值组合' if last_ac < avg_ac else '关注低AC值组合'
        }
    
    def analyze_repeat_numbers(self, lookback: int = 5) -> Dict:
        """
        重号分析 (Repeat Number Analysis)
        Analyze numbers that repeat from previous draws
        """
        if len(self.all_numbers) < 2:
            return {}
        
        repeat_counts = []
        
        for i in range(1, min(len(self.all_numbers), lookback + 1)):
            current = set(self.all_numbers[-1])
            previous = set(self.all_numbers[-1 - i])
            repeats = current & previous
            repeat_counts.append(len(repeats))
        
        # Historical repeat pattern
        historical_repeats = []
        for i in range(1, len(self.all_numbers)):
            current = set(self.all_numbers[i])
            previous = set(self.all_numbers[i - 1])
            historical_repeats.append(len(current & previous))
        
        avg_repeat = np.mean(historical_repeats) if historical_repeats else 0
        
        # Numbers from last draw (potential repeats)
        last_draw = set(self.all_numbers[-1])
        
        # Calculate repeat probability for each number
        repeat_probs = {}
        for num in range(1, 81):
            if num in last_draw:
                # Check historical repeat rate
                appearances = sum(1 for draw in self.all_numbers if num in draw)
                total_possible = len(self.all_numbers) - 1
                if total_possible > 0:
                    repeat_rate = sum(1 for i in range(1, len(self.all_numbers)) 
                                     if num in self.all_numbers[i] and num in self.all_numbers[i-1])
                    repeat_probs[num] = repeat_rate / max(appearances - 1, 1)
        
        return {
            'repeat_counts': repeat_counts,
            'average_repeat': avg_repeat,
            'last_draw_numbers': list(last_draw),
            'expected_repeats': round(avg_repeat),
            'repeat_probabilities': repeat_probs,
            'top_repeat_candidates': sorted(repeat_probs.keys(), 
                                           key=lambda x: repeat_probs.get(x, 0), 
                                           reverse=True)[:10]
        }
    
    def analyze_adjacent_numbers(self, window: int = 20) -> Dict:
        """
        邻号分析 (Adjacent Number Analysis)
        Analyze numbers adjacent to those in the last draw
        """
        if len(self.all_numbers) == 0:
            return {}
        
        last_draw = set(self.all_numbers[-1])
        
        # Adjacent numbers (±1, ±2)
        adjacent_1 = set()
        adjacent_2 = set()
        
        for num in last_draw:
            for adj in [num - 2, num - 1, num + 1, num + 2]:
                if 1 <= adj <= 80 and adj not in last_draw:
                    if abs(adj - num) == 1:
                        adjacent_1.add(adj)
                    else:
                        adjacent_2.add(adj)
        
        # Historical adjacent appearance rate
        adjacent_appearance_counts = []
        for i in range(1, min(len(self.all_numbers), window + 1)):
            prev_draw = set(self.all_numbers[-1 - i])
            curr_draw = set(self.all_numbers[-i]) if i < len(self.all_numbers) else set()
            
            # Count how many adjacent numbers appeared
            adj_nums = set()
            for num in prev_draw:
                adj_nums.update([num - 1, num + 1])
            adj_nums = {n for n in adj_nums if 1 <= n <= 80}
            
            appeared = len(adj_nums & curr_draw)
            adjacent_appearance_counts.append(appeared)
        
        avg_adjacent = np.mean(adjacent_appearance_counts) if adjacent_appearance_counts else 0
        
        return {
            'adjacent_1': sorted(adjacent_1),
            'adjacent_2': sorted(adjacent_2),
            'average_adjacent_appearance': avg_adjacent,
            'expected_adjacent': round(avg_adjacent),
            'recommendation': f"关注邻号: {sorted(list(adjacent_1)[:5])}"
        }
    
    def analyze_hot_warm_cold(self, hot_window: int = 10, total_window: int = 50) -> Dict:
        """
        冷热温分析 (Hot/Warm/Cold Analysis)
        More granular than simple hot/cold
        - Hot: Appeared >= 4 times in last 10 draws
        - Warm: Appeared 2-3 times in last 10 draws  
        - Cold: Appeared 0-1 times in last 10 draws
        """
        hot_draws = self.all_numbers[-hot_window:] if len(self.all_numbers) >= hot_window else self.all_numbers
        
        recent_counts = Counter()
        for draw in hot_draws:
            for num in draw:
                recent_counts[num] += 1
        
        hot_numbers = []
        warm_numbers = []
        cold_numbers = []
        
        for num in range(1, 81):
            count = recent_counts.get(num, 0)
            if count >= 4:
                hot_numbers.append((num, count))
            elif count >= 2:
                warm_numbers.append((num, count))
            else:
                cold_numbers.append((num, count))
        
        # Sort by count
        hot_numbers.sort(key=lambda x: -x[1])
        warm_numbers.sort(key=lambda x: -x[1])
        cold_numbers.sort(key=lambda x: x[1])  # Coldest first
        
        # Long-term frequency for context
        total_draws = self.all_numbers[-total_window:] if len(self.all_numbers) >= total_window else self.all_numbers
        total_counts = Counter()
        for draw in total_draws:
            for num in draw:
                total_counts[num] += 1
        
        return {
            'hot': [n[0] for n in hot_numbers],
            'hot_with_counts': hot_numbers,
            'warm': [n[0] for n in warm_numbers],
            'warm_with_counts': warm_numbers,
            'cold': [n[0] for n in cold_numbers[:30]],  # Top 30 coldest
            'cold_with_counts': cold_numbers[:30],
            'recommendation': {
                'hot_picks': [n[0] for n in hot_numbers[:5]],
                'warm_picks': [n[0] for n in warm_numbers[:10]],
                'cold_recovery': [n[0] for n in cold_numbers[:10]]
            }
        }
    
    def analyze_positional_tendency(self, position_idx: int = 0, window: int = 30) -> Dict:
        """
        位置定位分析 (Position Tendency Analysis)
        Analyze tendencies for specific positions (k01-k20)
        """
        if len(self.all_numbers) < window:
            window = len(self.all_numbers)
        
        if position_idx >= len(self.number_columns):
            return {}
        
        col = self.number_columns[position_idx]
        position_values = self.df[col].tail(window).values
        
        # Frequency distribution
        value_counts = Counter(position_values)
        
        # Rolling trend
        last_5 = position_values[-5:]
        avg_last_5 = np.mean(last_5)
        avg_all = np.mean(position_values)
        
        trend = 'rising' if avg_last_5 > avg_all else 'falling'
        
        # Expected range
        min_val, max_val = config.NUMBER_RANGES[col]
        
        return {
            'position': col,
            'top_values': value_counts.most_common(10),
            'average': avg_all,
            'recent_average': avg_last_5,
            'trend': trend,
            'range': (min_val, max_val),
            'last_value': position_values[-1]
        }
    
    def get_comprehensive_analysis(self) -> Dict:
        """
        综合专业分析 (Comprehensive Professional Analysis)
        Combine all professional analysis methods
        """
        analysis = {
            'remainder_by_3': self.analyze_remainder_by_3(),
            'historical_following': self.analyze_historical_following(),
            'spans': self.analyze_spans(),
            'ac_value': self.analyze_ac_value(),
            'repeat_numbers': self.analyze_repeat_numbers(),
            'adjacent_numbers': self.analyze_adjacent_numbers(),
            'hot_warm_cold': self.analyze_hot_warm_cold()
        }
        
        # Generate consolidated recommendations
        recommendations = {
            'path_recommendation': analysis['remainder_by_3'].get('recommendation', ''),
            'follower_numbers': analysis['historical_following'].get('follower_numbers', [])[:10],
            'repeat_candidates': analysis['repeat_numbers'].get('top_repeat_candidates', [])[:5],
            'adjacent_candidates': analysis['adjacent_numbers'].get('adjacent_1', [])[:5],
            'hot_picks': analysis['hot_warm_cold'].get('recommendation', {}).get('hot_picks', []),
            'cold_recovery': analysis['hot_warm_cold'].get('recommendation', {}).get('cold_recovery', [])
        }
        
        # Combine all recommended numbers with weights
        all_recommended = Counter()
        
        for num in recommendations['follower_numbers']:
            all_recommended[num] += 2  # Weight 2 for followers
        for num in recommendations['repeat_candidates']:
            all_recommended[num] += 1.5  # Weight 1.5 for repeats
        for num in recommendations['adjacent_candidates']:
            all_recommended[num] += 1  # Weight 1 for adjacent
        for num in recommendations['hot_picks']:
            all_recommended[num] += 2  # Weight 2 for hot
        for num in recommendations['cold_recovery']:
            all_recommended[num] += 1  # Weight 1 for cold recovery
        
        # Top combined recommendations
        top_combined = all_recommended.most_common(20)
        
        analysis['recommendations'] = recommendations
        analysis['top_combined'] = top_combined
        analysis['professional_pick10'] = [n[0] for n in top_combined[:10]]
        
        return analysis


if __name__ == "__main__":
    from data_processor import DataProcessor
    
    print("=== Professional Analyzer Test ===\n")
    
    processor = DataProcessor()
    processor.load_data()
    
    analyzer = ProfessionalAnalyzer(processor.df)
    
    # Test individual analyses
    print("1. Remainder by 3 Analysis (012路分析):")
    r3 = analyzer.analyze_remainder_by_3()
    print(f"   Ratios: {r3['ratios']}")
    print(f"   Hot path: {r3['hot_path']}, Cold path: {r3['cold_path']}")
    print(f"   Recommendation: {r3['recommendation']}")
    
    print("\n2. Historical Following (历史跟随):")
    hf = analyzer.analyze_historical_following()
    print(f"   Likely followers: {hf['follower_numbers'][:10]}")
    
    print("\n3. Hot/Warm/Cold Analysis (冷热温):")
    hwc = analyzer.analyze_hot_warm_cold()
    print(f"   Hot: {hwc['hot'][:10]}")
    print(f"   Warm: {hwc['warm'][:10]}")
    print(f"   Cold: {hwc['cold'][:10]}")
    
    print("\n4. Repeat Numbers (重号分析):")
    rn = analyzer.analyze_repeat_numbers()
    print(f"   Expected repeats: {rn['expected_repeats']}")
    print(f"   Top repeat candidates: {rn['top_repeat_candidates']}")
    
    print("\n5. Adjacent Numbers (邻号分析):")
    adj = analyzer.analyze_adjacent_numbers()
    print(f"   Adjacent ±1: {adj['adjacent_1'][:10]}")
    print(f"   Recommendation: {adj['recommendation']}")
    
    print("\n=== Comprehensive Analysis ===")
    full = analyzer.get_comprehensive_analysis()
    print(f"Professional Pick 10: {full['professional_pick10']}")
