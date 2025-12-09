"""
Jackpot Strategy Module - 超期/短期必中头奖策略

Two complementary strategies for maximizing lottery winning probability:
1. OverdueJackpotStrategy - Tracks critically overdue numbers
2. ShortTermJackpotStrategy - Captures hot number trends for 3-5 days

Author: LotteryPredictor Team
Date: 2025-12-09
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
class OverdueNumber:
    """超期号码信息"""
    number: int
    current_omission: int
    avg_omission: float
    max_omission: int
    overdue_ratio: float      # current / avg
    max_proximity: float      # current / max
    urgency_score: float      # Combined urgency metric
    is_critical: bool         # >= 95% of max
    is_record_breaking: bool  # Exceeds historical max


@dataclass
class HotNumber:
    """热号信息"""
    number: int
    freq_10: float    # Frequency in last 10 draws
    freq_20: float    # Frequency in last 20 draws
    acceleration: float  # freq_10 - freq_20 (positive = accelerating)
    markov_score: float  # Transition probability score
    period_due: bool     # Due based on periodicity


class OverdueJackpotStrategy:
    """
    超期必中策略 - 追踪严重超期号码
    
    核心思想：追踪那些遗漏值接近或超过历史最大遗漏的号码。
    这些号码在统计上"必须"很快出现。
    """
    
    CRITICAL_THRESHOLD = 0.95  # 95% of max omission is critical
    WINDOW_OPTIONS = [7, 10, 15, 20, 30]  # 支持的时间窗口
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        # Compute omission statistics
        self.omission_stats: Dict[int, Dict] = {}
        self._compute_omission_statistics()
    
    def _compute_omission_statistics(self):
        """Compute comprehensive omission statistics for all 80 numbers"""
        n_draws = len(self.all_numbers)
        omission_history = {i: [] for i in range(1, 81)}
        current_omission = {i: 0 for i in range(1, 81)}
        
        for draw in self.all_numbers:
            drawn_set = set(draw)
            for num in range(1, 81):
                if num in drawn_set:
                    if current_omission[num] > 0:
                        omission_history[num].append(current_omission[num])
                    current_omission[num] = 0
                else:
                    current_omission[num] += 1
        
        for num in range(1, 81):
            history = omission_history[num]
            curr_omit = current_omission[num]
            
            if len(history) > 0:
                avg_omit = np.mean(history)
                max_omit = max(history)
                std_omit = np.std(history) if len(history) > 1 else 1
            else:
                avg_omit = n_draws / 4
                max_omit = n_draws / 2
                std_omit = avg_omit / 2
            
            overdue_ratio = curr_omit / avg_omit if avg_omit > 0 else 0
            max_proximity = curr_omit / max_omit if max_omit > 0 else 0
            
            # Urgency score: combines overdue ratio and max proximity
            urgency = (max_proximity ** 2) * overdue_ratio
            
            self.omission_stats[num] = {
                'current_omission': curr_omit,
                'avg_omission': avg_omit,
                'max_omission': max_omit,
                'std_omission': std_omit,
                'overdue_ratio': overdue_ratio,
                'max_proximity': max_proximity,
                'urgency_score': urgency,
                'is_critical': max_proximity >= self.CRITICAL_THRESHOLD,
                'is_record_breaking': curr_omit > max_omit
            }
    
    def find_critical_overdue_numbers(self) -> List[OverdueNumber]:
        """
        找出临界超期号码（遗漏值 >= 95% 历史最大值）
        
        Returns:
            List of OverdueNumber with critical status
        """
        critical_numbers = []
        
        for num, stats in self.omission_stats.items():
            if stats['max_proximity'] >= self.CRITICAL_THRESHOLD:
                critical_numbers.append(OverdueNumber(
                    number=num,
                    current_omission=stats['current_omission'],
                    avg_omission=stats['avg_omission'],
                    max_omission=stats['max_omission'],
                    overdue_ratio=stats['overdue_ratio'],
                    max_proximity=stats['max_proximity'],
                    urgency_score=stats['urgency_score'],
                    is_critical=True,
                    is_record_breaking=stats['is_record_breaking']
                ))
        
        # Sort by urgency score (highest first)
        critical_numbers.sort(key=lambda x: x.urgency_score, reverse=True)
        return critical_numbers
    
    def find_record_breaking_numbers(self) -> List[OverdueNumber]:
        """
        找出正在突破历史记录的号码
        
        Returns:
            List of OverdueNumber that are breaking records
        """
        record_breakers = []
        
        for num, stats in self.omission_stats.items():
            if stats['is_record_breaking']:
                record_breakers.append(OverdueNumber(
                    number=num,
                    current_omission=stats['current_omission'],
                    avg_omission=stats['avg_omission'],
                    max_omission=stats['max_omission'],
                    overdue_ratio=stats['overdue_ratio'],
                    max_proximity=stats['max_proximity'],
                    urgency_score=stats['urgency_score'],
                    is_critical=True,
                    is_record_breaking=True
                ))
        
        record_breakers.sort(key=lambda x: x.current_omission - x.max_omission, reverse=True)
        return record_breakers
    
    def calculate_expected_appearance_window(self, number: int) -> Dict:
        """
        计算号码预期出现的时间窗口
        
        Args:
            number: The number to analyze
            
        Returns:
            Dict with min_days, max_days, expected_days, confidence
        """
        stats = self.omission_stats[number]
        
        # Based on historical patterns
        remaining_to_max = max(0, stats['max_omission'] - stats['current_omission'])
        remaining_to_avg = max(0, stats['avg_omission'] - stats['current_omission'])
        
        # If already overdue, expected appearance is imminent
        if stats['overdue_ratio'] >= 1.0:
            min_days = 1
            expected_days = max(1, int(remaining_to_max / 2))
            max_days = remaining_to_max + 5  # Add some buffer
        else:
            min_days = 1
            expected_days = max(1, int(remaining_to_avg))
            max_days = stats['max_omission'] - stats['current_omission'] + 3
        
        # Confidence based on how close to max
        if stats['max_proximity'] >= 0.95:
            confidence = 0.95
        elif stats['max_proximity'] >= 0.8:
            confidence = 0.80
        elif stats['overdue_ratio'] >= 1.0:
            confidence = 0.70
        else:
            confidence = 0.50
        
        return {
            'number': number,
            'min_days': min_days,
            'max_days': int(max_days),
            'expected_days': expected_days,
            'confidence': confidence,
            'current_omission': stats['current_omission'],
            'max_omission': stats['max_omission']
        }
    
    def get_jackpot_recommendation(self, pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        生成超期必中推荐
        
        Args:
            pick_count: Number of recommendations
            
        Returns:
            (recommended_numbers, analysis_details)
        """
        # Score all numbers based on overdue urgency
        scores = {}
        for num, stats in self.omission_stats.items():
            score = 0.0
            
            # Factor 1: Max proximity (highest weight)
            score += 5.0 * (stats['max_proximity'] ** 2)
            
            # Factor 2: Overdue ratio
            if stats['overdue_ratio'] >= 1.5:
                score += 3.0 * stats['overdue_ratio']
            elif stats['overdue_ratio'] >= 1.0:
                score += 2.0 * stats['overdue_ratio']
            else:
                score += stats['overdue_ratio']
            
            # Factor 3: Critical status bonus
            if stats['is_critical']:
                score += 2.0
            
            # Factor 4: Record breaking bonus
            if stats['is_record_breaking']:
                score += 3.0
            
            scores[num] = score
        
        # Sort and pick top numbers
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        picked = sorted_nums[:pick_count]
        
        # Analysis details
        critical = self.find_critical_overdue_numbers()
        record_breakers = self.find_record_breaking_numbers()
        
        analysis = {
            'critical_count': len(critical),
            'record_breaking_count': len(record_breakers),
            'top_critical': [n.number for n in critical[:5]],
            'top_record_breakers': [n.number for n in record_breakers[:5]],
            'avg_urgency': np.mean([scores[n] for n in picked]),
            'expected_windows': [self.calculate_expected_appearance_window(n) for n in picked[:5]]
        }
        
        return sorted(picked), analysis
    
    def get_window_recommendation(self, window_days: int, pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        根据指定窗口生成超期推荐
        窗口越长，包含更多中等超期号码；窗口越短，更注重临界号码
        
        Args:
            window_days: 目标窗口天数 (7/10/15/20/30)
            pick_count: 推荐号码数量
            
        Returns:
            (recommended_numbers, analysis_details)
        """
        scores = {}
        for num, stats in self.omission_stats.items():
            score = 0.0
            
            # 根据窗口调整权重
            if window_days <= 7:
                # 短窗口：最注重临界状态
                score += 6.0 * (stats['max_proximity'] ** 2)
                if stats['overdue_ratio'] >= 1.5:
                    score += 4.0 * stats['overdue_ratio']
                elif stats['overdue_ratio'] >= 1.0:
                    score += 3.0 * stats['overdue_ratio']
                else:
                    score += stats['overdue_ratio'] * 0.5
            elif window_days <= 15:
                # 中等窗口：平衡临界和超期
                score += 4.0 * (stats['max_proximity'] ** 1.5)
                if stats['overdue_ratio'] >= 1.0:
                    score += 3.0 * stats['overdue_ratio']
                elif stats['overdue_ratio'] >= 0.7:
                    score += 2.0 * stats['overdue_ratio']
                else:
                    score += stats['overdue_ratio']
            else:
                # 长窗口：更注重平均超期比
                score += 3.0 * stats['max_proximity']
                if stats['overdue_ratio'] >= 0.8:
                    score += 3.0 * stats['overdue_ratio']
                elif stats['overdue_ratio'] >= 0.5:
                    score += 2.0 * stats['overdue_ratio']
                else:
                    score += 1.5 * stats['overdue_ratio']
            
            # 临界/破纪录奖励
            if stats['is_critical']:
                score += 2.0
            if stats['is_record_breaking']:
                score += 3.0
            
            scores[num] = score
        
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        picked = sorted_nums[:pick_count]
        
        # 分析
        analysis = {
            'window_days': window_days,
            'avg_score': np.mean([scores[n] for n in picked]),
            'expected_windows': [self.calculate_expected_appearance_window(n) for n in picked[:5]],
            'top_overdue': sorted(
                [(n, self.omission_stats[n]['overdue_ratio']) for n in range(1, 81)],
                key=lambda x: x[1], reverse=True
            )[:5]
        }
        
        return sorted(picked), analysis
    
    def generate_all_window_recommendations(self) -> Dict[int, Tuple[List[int], Dict]]:
        """
        生成所有窗口的推荐
        
        Returns:
            Dict mapping window_days to (recommendations, analysis)
        """
        recommendations = {}
        for window in self.WINDOW_OPTIONS:
            recommendations[window] = self.get_window_recommendation(window, 10)
        return recommendations
    
    def backtest(self, window_days: int = 7, test_periods: int = 50) -> Dict:
        """
        回测超期策略
        """
        n_draws = len(self.all_numbers)
        if n_draws < test_periods + window_days + 100:
            test_periods = n_draws - window_days - 100
        
        results = {
            'window_days': window_days,
            'test_periods': test_periods,
            'total_hits': [],
            'success_count': 0
        }
        
        print(f"Running Overdue Jackpot Strategy backtest...")
        
        for i, start_idx in enumerate(range(n_draws - test_periods - window_days, n_draws - window_days)):
            # Create strategy with past data only
            past_df = self.df.iloc[:start_idx + 1].copy()
            
            temp_strategy = OverdueJackpotStrategy.__new__(OverdueJackpotStrategy)
            temp_strategy.df = past_df
            temp_strategy.all_numbers = past_df[config.NUMBER_COLUMNS].values
            temp_strategy.omission_stats = {}
            temp_strategy.CRITICAL_THRESHOLD = self.CRITICAL_THRESHOLD
            temp_strategy._compute_omission_statistics()
            
            # Get predictions
            pick_10, _ = temp_strategy.get_jackpot_recommendation(10)
            
            # Evaluate on future window
            future_draws = self.all_numbers[start_idx + 1:start_idx + 1 + window_days]
            
            hits = set()
            for draw in future_draws:
                draw_set = set(draw)
                hits.update(draw_set.intersection(set(pick_10)))
            
            results['total_hits'].append(len(hits))
            if len(hits) == 10:
                results['success_count'] += 1
            
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{test_periods}")
        
        results['avg_hits'] = np.mean(results['total_hits'])
        results['success_rate'] = results['success_count'] / test_periods
        
        # Random baseline
        random_expected = 10 * (1 - (60/80) ** window_days)
        results['random_baseline'] = random_expected
        results['improvement'] = results['avg_hits'] - random_expected
        
        return results


class ShortTermJackpotStrategy:
    """
    短期必中策略 - 3-5天内高概率命中
    
    核心思想：结合热门号码趋势和短周期规律，捕捉短期内高概率出现的号码。
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        # Precompute all factors
        self._compute_all_factors()
    
    def _compute_all_factors(self):
        """Compute all short-term prediction factors"""
        n_draws = len(self.all_numbers)
        
        # 1. Frequency analysis
        self.freq_10 = self._compute_frequency(10)
        self.freq_20 = self._compute_frequency(20)
        
        # 2. Markov transitions
        self.markov_scores = self._compute_markov_transitions()
        
        # 3. Periodicity analysis
        self.periodicity_stats = self._compute_periodicity()
        
        # 4. Delta patterns
        self.delta_scores = self._compute_delta_patterns()
    
    def _compute_frequency(self, last_n: int) -> Dict[int, float]:
        """Compute frequency for last N draws"""
        recent_draws = self.all_numbers[-last_n:]
        freq = Counter()
        for draw in recent_draws:
            for num in draw:
                freq[num] += 1
        
        # Normalize
        max_freq = max(freq.values()) if freq else 1
        return {num: freq.get(num, 0) / max_freq for num in range(1, 81)}
    
    def _compute_markov_transitions(self) -> Dict[int, float]:
        """Compute Markov transition probabilities from current state"""
        transitions = defaultdict(Counter)
        
        for i in range(len(self.all_numbers) - 1):
            current = set(self.all_numbers[i])
            next_draw = set(self.all_numbers[i + 1])
            
            for curr_num in current:
                for next_num in next_draw:
                    transitions[curr_num][next_num] += 1
        
        # Probability scores based on current draw
        current_draw = set(self.all_numbers[-1])
        scores = Counter()
        
        for curr_num in current_draw:
            if curr_num in transitions:
                total = sum(transitions[curr_num].values())
                for next_num, count in transitions[curr_num].items():
                    scores[next_num] += count / total
        
        # Normalize
        max_score = max(scores.values()) if scores else 1
        return {num: scores.get(num, 0) / max_score for num in range(1, 81)}
    
    def _compute_periodicity(self) -> Dict[int, Dict]:
        """Compute periodicity for each number"""
        n_draws = len(self.all_numbers)
        number_gaps = {num: [] for num in range(1, 81)}
        last_seen = {num: -1 for num in range(1, 81)}
        
        for i, draw in enumerate(self.all_numbers):
            for num in draw:
                if last_seen[num] >= 0:
                    number_gaps[num].append(i - last_seen[num])
                last_seen[num] = i
        
        stats = {}
        for num in range(1, 81):
            gaps = number_gaps[num]
            current_gap = n_draws - 1 - last_seen[num] if last_seen[num] >= 0 else n_draws
            
            if len(gaps) >= 3:
                avg_gap = np.mean(gaps)
                std_gap = np.std(gaps)
                cycle_position = current_gap / avg_gap if avg_gap > 0 else 0
                is_due = cycle_position >= 0.8
            else:
                avg_gap = n_draws / 4
                cycle_position = 0
                is_due = False
            
            stats[num] = {
                'avg_period': avg_gap,
                'current_gap': current_gap,
                'cycle_position': cycle_position,
                'is_due': is_due
            }
        
        return stats
    
    def _compute_delta_patterns(self) -> Dict[int, float]:
        """Analyze delta patterns and predict likely numbers"""
        recent_draws = self.all_numbers[-30:]
        delta_by_position = [[] for _ in range(19)]
        
        for draw in recent_draws:
            sorted_draw = sorted(draw)
            for pos in range(19):
                delta_by_position[pos].append(sorted_draw[pos + 1] - sorted_draw[pos])
        
        avg_deltas = [np.mean(deltas) for deltas in delta_by_position]
        
        last_draw = sorted(self.all_numbers[-1])
        scores = {}
        
        for num in range(1, 81):
            score = 0
            for pos in range(20):
                if pos < len(last_draw):
                    expected_next = last_draw[pos] + avg_deltas[min(pos, 18)]
                    distance = abs(num - expected_next)
                    if distance < 5:
                        score += (5 - distance) / 5
            scores[num] = score
        
        max_score = max(scores.values()) if scores else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def find_accelerating_hot_numbers(self) -> List[HotNumber]:
        """
        找出频率加速上升的热号
        """
        hot_numbers = []
        
        for num in range(1, 81):
            f10 = self.freq_10[num]
            f20 = self.freq_20[num]
            acceleration = f10 - f20
            
            # Only include if accelerating or hot
            if acceleration > 0 or f10 >= 0.5:
                hot_numbers.append(HotNumber(
                    number=num,
                    freq_10=f10,
                    freq_20=f20,
                    acceleration=acceleration,
                    markov_score=self.markov_scores[num],
                    period_due=self.periodicity_stats[num]['is_due']
                ))
        
        hot_numbers.sort(key=lambda x: x.acceleration + x.freq_10, reverse=True)
        return hot_numbers
    
    def find_markov_hot_targets(self) -> List[Dict]:
        """
        基于马尔可夫转移找出下一期热点号码
        """
        sorted_nums = sorted(range(1, 81), key=lambda n: self.markov_scores[n], reverse=True)
        
        hot_targets = []
        for num in sorted_nums[:20]:
            hot_targets.append({
                'number': num,
                'markov_score': self.markov_scores[num],
                'is_hot': self.freq_10[num] >= 0.5
            })
        
        return hot_targets
    
    def find_periodic_due_numbers(self) -> List[Dict]:
        """
        找出周期规律即将触发的号码
        """
        due_numbers = []
        
        for num in range(1, 81):
            stats = self.periodicity_stats[num]
            if stats['is_due'] or stats['cycle_position'] >= 0.7:
                due_numbers.append({
                    'number': num,
                    'avg_period': stats['avg_period'],
                    'current_gap': stats['current_gap'],
                    'cycle_position': stats['cycle_position']
                })
        
        due_numbers.sort(key=lambda x: x['cycle_position'], reverse=True)
        return due_numbers
    
    def get_short_term_recommendation(self, days: int = 3, pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        生成短期必中推荐
        
        Args:
            days: Target window (affects weight tuning)
            pick_count: Number of recommendations
            
        Returns:
            (recommended_numbers, analysis_details)
        """
        # Adjust weights based on window
        if days <= 3:
            weights = {'markov': 0.35, 'hot': 0.30, 'periodicity': 0.20, 'delta': 0.15}
        else:
            weights = {'markov': 0.25, 'hot': 0.25, 'periodicity': 0.30, 'delta': 0.20}
        
        scores = {}
        for num in range(1, 81):
            score = 0.0
            
            # Hot/frequency score
            hot_score = self.freq_10[num] + max(0, self.freq_10[num] - self.freq_20[num])
            score += weights['hot'] * hot_score
            
            # Markov score
            score += weights['markov'] * self.markov_scores[num]
            
            # Periodicity score
            period_stats = self.periodicity_stats[num]
            period_score = min(period_stats['cycle_position'], 1.5) / 1.5
            score += weights['periodicity'] * period_score
            
            # Delta score
            score += weights['delta'] * self.delta_scores[num]
            
            scores[num] = score
        
        # Sort and pick
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        picked = sorted_nums[:pick_count]
        
        # Analysis
        hot_numbers = self.find_accelerating_hot_numbers()
        markov_targets = self.find_markov_hot_targets()
        periodic_due = self.find_periodic_due_numbers()
        
        analysis = {
            'target_days': days,
            'top_accelerating': [n.number for n in hot_numbers[:5]],
            'top_markov': [t['number'] for t in markov_targets[:5]],
            'top_periodic': [p['number'] for p in periodic_due[:5]],
            'avg_score': np.mean([scores[n] for n in picked])
        }
        
        return sorted(picked), analysis
    
    def backtest(self, window_days: int = 3, test_periods: int = 50) -> Dict:
        """
        回测短期策略
        """
        n_draws = len(self.all_numbers)
        if n_draws < test_periods + window_days + 100:
            test_periods = n_draws - window_days - 100
        
        results = {
            'window_days': window_days,
            'test_periods': test_periods,
            'total_hits': [],
            'success_count': 0
        }
        
        print(f"Running Short-term Jackpot Strategy backtest...")
        
        for i, start_idx in enumerate(range(n_draws - test_periods - window_days, n_draws - window_days)):
            # Create strategy with past data only
            past_df = self.df.iloc[:start_idx + 1].copy()
            
            temp_strategy = ShortTermJackpotStrategy.__new__(ShortTermJackpotStrategy)
            temp_strategy.df = past_df
            temp_strategy.all_numbers = past_df[config.NUMBER_COLUMNS].values
            temp_strategy._compute_all_factors()
            
            # Get predictions
            pick_10, _ = temp_strategy.get_short_term_recommendation(window_days, 10)
            
            # Evaluate
            future_draws = self.all_numbers[start_idx + 1:start_idx + 1 + window_days]
            
            hits = set()
            for draw in future_draws:
                hits.update(set(draw).intersection(set(pick_10)))
            
            results['total_hits'].append(len(hits))
            if len(hits) == 10:
                results['success_count'] += 1
            
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{test_periods}")
        
        results['avg_hits'] = np.mean(results['total_hits'])
        results['success_rate'] = results['success_count'] / test_periods
        
        random_expected = 10 * (1 - (60/80) ** window_days)
        results['random_baseline'] = random_expected
        results['improvement'] = results['avg_hits'] - random_expected
        
        return results


class JackpotAnalyzer:
    """
    综合分析器 - 整合超期和短期两种策略
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.overdue_strategy = OverdueJackpotStrategy(data_processor)
        self.short_term_strategy = ShortTermJackpotStrategy(data_processor)
    
    def get_comprehensive_analysis(self) -> Dict:
        """
        生成综合分析报告
        """
        # Get overdue analysis
        overdue_rec, overdue_analysis = self.overdue_strategy.get_jackpot_recommendation(10)
        critical_numbers = self.overdue_strategy.find_critical_overdue_numbers()
        record_breakers = self.overdue_strategy.find_record_breaking_numbers()
        
        # Get short-term analysis
        short_3, short_3_analysis = self.short_term_strategy.get_short_term_recommendation(3, 10)
        short_5, short_5_analysis = self.short_term_strategy.get_short_term_recommendation(5, 10)
        
        hot_numbers = self.short_term_strategy.find_accelerating_hot_numbers()
        
        # Find consensus numbers (appear in both strategies)
        consensus = set(overdue_rec).intersection(set(short_3))
        
        return {
            'overdue': {
                'recommendation': overdue_rec,
                'analysis': overdue_analysis,
                'critical_count': len(critical_numbers),
                'record_breaking_count': len(record_breakers),
                'critical_numbers': [n.number for n in critical_numbers[:10]]
            },
            'short_term_3day': {
                'recommendation': short_3,
                'analysis': short_3_analysis
            },
            'short_term_5day': {
                'recommendation': short_5,
                'analysis': short_5_analysis
            },
            'hot_numbers': [n.number for n in hot_numbers[:10]],
            'consensus_numbers': sorted(list(consensus)),
            'consensus_count': len(consensus)
        }
    
    def get_best_pick_today(self, pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        今日最佳选号推荐 - 综合两种策略
        """
        # Get scores from both strategies
        overdue_rec, _ = self.overdue_strategy.get_jackpot_recommendation(20)
        short_rec, _ = self.short_term_strategy.get_short_term_recommendation(3, 20)
        
        # Score based on appearance in recommendations
        scores = Counter()
        
        for i, num in enumerate(overdue_rec):
            scores[num] += (20 - i) * 0.6  # Overdue weight
        
        for i, num in enumerate(short_rec):
            scores[num] += (20 - i) * 0.4  # Short-term weight
        
        # Critical bonus
        critical = self.overdue_strategy.find_critical_overdue_numbers()
        for n in critical:
            scores[n.number] += 5
        
        # Top picks
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        picked = sorted_nums[:pick_count]
        
        analysis = {
            'overdue_contribution': len(set(picked).intersection(set(overdue_rec[:10]))),
            'short_term_contribution': len(set(picked).intersection(set(short_rec[:10]))),
            'critical_in_pick': len(set(picked).intersection({n.number for n in critical}))
        }
        
        return sorted(picked), analysis
    
    def format_jackpot_report(self) -> str:
        """
        格式化输出综合报告（Markdown格式）
        """
        analysis = self.get_comprehensive_analysis()
        best_pick, pick_analysis = self.get_best_pick_today(10)
        
        lines = []
        lines.append("# 🎯 KL8 必中头奖策略分析报告")
        lines.append("")
        lines.append(f"*生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}*")
        lines.append("")
        
        # Today's Best Pick
        lines.append("## 🔥 今日最佳推荐 (Best Pick)")
        lines.append("")
        lines.append(f"**10号码推荐:** `{', '.join(map(str, best_pick))}`")
        lines.append("")
        lines.append(f"- 超期因子贡献: {pick_analysis['overdue_contribution']}/10")
        lines.append(f"- 短期因子贡献: {pick_analysis['short_term_contribution']}/10")
        lines.append(f"- 临界号码命中: {pick_analysis['critical_in_pick']}个")
        lines.append("")
        
        # Overdue Strategy
        lines.append("---")
        lines.append("## 📊 超期必中策略 (Overdue Jackpot)")
        lines.append("")
        lines.append(f"- 临界超期号码数: **{analysis['overdue']['critical_count']}**")
        lines.append(f"- 破纪录号码数: **{analysis['overdue']['record_breaking_count']}**")
        
        if analysis['overdue']['critical_numbers']:
            lines.append(f"- 临界号码: `{analysis['overdue']['critical_numbers'][:5]}`")
        lines.append("")
        
        # Generate recommendations for all windows
        all_window_recs = self.overdue_strategy.generate_all_window_recommendations()
        
        lines.append("### 多窗口推荐 (Multi-Window Recommendations)")
        lines.append("")
        lines.append("| 窗口 | 推荐号码 |")
        lines.append("|------|----------|")
        for window in self.overdue_strategy.WINDOW_OPTIONS:
            rec, _ = all_window_recs[window]
            lines.append(f"| **{window}天** | `{', '.join(map(str, rec))}` |")
        lines.append("")
        
        # Expected windows for top overdue numbers
        if analysis['overdue']['analysis'].get('expected_windows'):
            lines.append("### 预期出现窗口")
            lines.append("")
            lines.append("| 号码 | 当前遗漏 | 历史最大 | 预期天数 | 置信度 |")
            lines.append("|------|----------|----------|----------|--------|")
            for w in analysis['overdue']['analysis']['expected_windows'][:5]:
                lines.append(f"| {w['number']} | {w['current_omission']} | {w['max_omission']} | {w['expected_days']}天 | {w['confidence']*100:.0f}% |")
        
        lines.append("")
        
        # Short-term Strategy
        lines.append("---")
        lines.append("## ⚡ 短期必中策略 (Short-term Jackpot)")
        lines.append("")
        lines.append(f"**3天推荐:** `{', '.join(map(str, analysis['short_term_3day']['recommendation']))}`")
        lines.append("")
        lines.append(f"**5天推荐:** `{', '.join(map(str, analysis['short_term_5day']['recommendation']))}`")
        lines.append("")
        
        st_analysis = analysis['short_term_3day']['analysis']
        lines.append("**因子分析:**")
        lines.append(f"- 加速热号: `{st_analysis['top_accelerating']}`")
        lines.append(f"- 马尔可夫热点: `{st_analysis['top_markov']}`")
        lines.append(f"- 周期触发号: `{st_analysis['top_periodic']}`")
        lines.append("")
        
        # Consensus
        if analysis['consensus_numbers']:
            lines.append("---")
            lines.append("## 🎯 共识号码 (Consensus)")
            lines.append("")
            lines.append(f"两种策略同时推荐的号码 ({analysis['consensus_count']}个):")
            lines.append(f"`{', '.join(map(str, analysis['consensus_numbers']))}`")
            lines.append("")
            lines.append("> 这些号码同时具有超期紧迫性和短期热度，是最高优先级的选择。")
        
        lines.append("")
        lines.append("---")
        lines.append("*注: 彩票随机性强，请理性投注*")
        
        return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Jackpot Strategy Analysis")
    parser.add_argument("--backtest", action="store_true", help="Run backtest")
    parser.add_argument("--window", type=int, default=7, help="Window days for backtest")
    parser.add_argument("--strategy", choices=['overdue', 'short', 'all'], default='all', 
                        help="Strategy to analyze")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Jackpot Strategy Analysis - 必中头奖策略分析")
    print("=" * 60)
    
    if args.backtest:
        if args.strategy in ['overdue', 'all']:
            print("\n--- Overdue Jackpot Strategy ---")
            overdue = OverdueJackpotStrategy()
            results = overdue.backtest(args.window, test_periods=50)
            print(f"\n回测结果 ({args.window}天窗口):")
            print(f"  平均命中: {results['avg_hits']:.1f}/10")
            print(f"  完全覆盖率: {results['success_rate']*100:.1f}%")
            print(f"  随机基线: {results['random_baseline']:.1f}/10")
            print(f"  策略提升: {results['improvement']:+.2f}")
        
        if args.strategy in ['short', 'all']:
            print("\n--- Short-term Jackpot Strategy ---")
            short = ShortTermJackpotStrategy()
            results = short.backtest(min(args.window, 5), test_periods=50)
            print(f"\n回测结果 ({min(args.window, 5)}天窗口):")
            print(f"  平均命中: {results['avg_hits']:.1f}/10")
            print(f"  完全覆盖率: {results['success_rate']*100:.1f}%")
            print(f"  随机基线: {results['random_baseline']:.1f}/10")
            print(f"  策略提升: {results['improvement']:+.2f}")
    else:
        # Generate comprehensive report
        analyzer = JackpotAnalyzer()
        print("\n" + analyzer.format_jackpot_report())
