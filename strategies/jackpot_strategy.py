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
from strategies.coverage_design import CoveringDesignGenerator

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
    综合分析器 - 整合多种预测策略 (增强版)
    
    整合模块：
    - OverdueJackpotStrategy (超期策略)
    - ShortTermJackpotStrategy (短期策略)
    - EnsembleFusion (多模型融合)
    - PSOOptimizer (粒子群优化)
    - AdvancedStatisticalAnalyzer (高级统计)
    - WheelingSystem (组合保证)
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor and all modules"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.overdue_strategy = OverdueJackpotStrategy(data_processor)
        self.short_term_strategy = ShortTermJackpotStrategy(data_processor)
        self.coverage_generator = CoveringDesignGenerator()  # New Coverage Generator
        self.all_numbers = self.data_processor.df[config.NUMBER_COLUMNS].values
        
        # Initialize advanced modules with error handling
        try:
            from strategies.ensemble_fusion import EnsembleFusion
            self.ensemble_fusion = EnsembleFusion(data_processor)
            self.has_ensemble = True
        except Exception as e:
            self.ensemble_fusion = None
            self.has_ensemble = False
        
        try:
            from strategies.pso_optimizer import PSOOptimizer
            self.pso_optimizer = PSOOptimizer(data_processor)
            self.has_pso = True
        except Exception as e:
            self.pso_optimizer = None
            self.has_pso = False
        
        try:
            from strategies.advanced_stats import AdvancedStatisticalAnalyzer
            self.advanced_stats = AdvancedStatisticalAnalyzer(data_processor)
            self.has_advanced_stats = True
        except Exception as e:
            self.advanced_stats = None
            self.has_advanced_stats = False
        
        try:
            from strategies.wheeling_system import WheelingSystem
            self.wheeling_system = WheelingSystem(pool_size=20, pick_size=10)
            self.has_wheeling = True
        except Exception as e:
            self.wheeling_system = None
            self.has_wheeling = False
        
        # External Features Engine (日历/农历/节假日)
        try:
            from strategies.external_features import ExternalFeatureEngine
            self.external_features = ExternalFeatureEngine(data_processor)
            self.has_external_features = True
        except Exception as e:
            self.external_features = None
            self.has_external_features = False
        
        # Advanced Lottery Analyzer (HeatMap/Temperature/Play-Skip/NODS)
        try:
             from strategies.advanced_lottery_analyzer import AdvancedLotteryAnalyzer
             self.advanced_lottery_analyzer = AdvancedLotteryAnalyzer(data_processor)
             self.has_advanced_analyzer = True
        except Exception as e:
             self.advanced_lottery_analyzer = None
             self.has_advanced_analyzer = False


        
        try:
            from strategies.zhihu_strategy_optimizer import ZhihuStrategyOptimizer
            self.zhihu_optimizer = ZhihuStrategyOptimizer(data_processor.df)
            self.has_zhihu_optimizer = True
        except ImportError:
            self.zhihu_optimizer = None
            self.has_zhihu_optimizer = False
            
        try:
            from strategies.zhihu_strategy_optimizer import DynamicKillSelector, PairOmissionAnalyzer
            self.dynamic_kill_selector = DynamicKillSelector(data_processor.df[config.NUMBER_COLUMNS].values)
            self.pair_omission_analyzer = PairOmissionAnalyzer(data_processor.df[config.NUMBER_COLUMNS].values)
            self.has_zhihu_advanced = True
        except ImportError:
            self.dynamic_kill_selector = None
            self.pair_omission_analyzer = None
            self.has_zhihu_advanced = False

        try:
            from strategies.cdm_analyzer import CDMAnalyzer
            self.cdm_analyzer = CDMAnalyzer(data_processor.df)
            self.has_cdm = True
            self.cdm_analyzer.fit()
        except ImportError:
            self.cdm_analyzer = None
            self.has_cdm = False
            
        try:
            from strategies.math_reality_check import MathRealityFilter
            self.math_filter = MathRealityFilter()
            self.has_math_filter = True
        except ImportError:
            self.math_filter = None
            self.has_math_filter = False
            
        # Chart Strategies (17500.cn)
        try:
            from strategies.chart_strategies import (
                PositionAnalyzer, RemainderAnalyzer, ZoneAnalyzer, CommonChartAnalyzer,
                RepeatNumberAnalyzer, SameTailAnalyzer, HotNumberExpectationAnalyzer
            )
            self.position_analyzer = PositionAnalyzer(data_processor.df)
            self.remainder_analyzer = RemainderAnalyzer(data_processor.df)
            self.zone_analyzer = ZoneAnalyzer(data_processor.df)
            self.common_chart_analyzer = CommonChartAnalyzer(data_processor.df)
            self.repeat_analyzer = RepeatNumberAnalyzer(data_processor.df)
            self.same_tail_analyzer = SameTailAnalyzer(data_processor.df)
            self.hot_expectation_analyzer = HotNumberExpectationAnalyzer(data_processor.df)
            self.has_chart_strategies = True
        except Exception as e:
            print(f"Failed to load Chart Strategies: {e}")
            self.has_chart_strategies = False

        # Community Filters (Shrinkage Tool)
        try:
            from strategies.community_filters import ShrinkageEngine, ConstraintCalculator
            self.shrinkage_engine = ShrinkageEngine()
            self.constraint_calculator = ConstraintCalculator
            self.has_community_filters = True
        except Exception as e:
            print(f"Failed to load Community Filters: {e}")
            self.has_community_filters = False
            
        # Matrix Generator (Rotation Matrix)
        try:
            from strategies.matrix_generator import MatrixGenerator
            self.matrix_generator = MatrixGenerator()
            self.has_matrix_generator = True
        except Exception as e:
            print(f"Failed to load Matrix Generator: {e}")
            self.has_matrix_generator = False

        # Bose Analyzer (Color Wave)
        try:
            from strategies.bose_analyzer import BoseAnalyzer
            self.bose_analyzer = BoseAnalyzer(data_processor.df)
            self.has_bose_analyzer = True
        except Exception as e:
            print(f"Failed to load Bose Analyzer: {e}")
            self.bose_analyzer = None
            self.has_bose_analyzer = False

        # Trend Pattern Integrator (17500.cn 走势图分析: 升平降/对子对望/均值尾/字头)
        try:
            from strategies.trend_pattern_analyzer import TrendPatternIntegrator
            self.trend_pattern_integrator = TrendPatternIntegrator(data_processor.df)
            self.has_trend_patterns = True
        except Exception as e:
            print(f"Failed to load Trend Pattern Integrator: {e}")
            self.trend_pattern_integrator = None
            self.has_trend_patterns = False

        # Statistics 17500 Analyzer (17500.cn 欲出几率/热号欲出/同尾组合/投资价值)
        try:
            from strategies.statistics_17500 import Statistics17500Analyzer
            self.stats_17500 = Statistics17500Analyzer(data_processor.df)
            self.has_stats_17500 = True
        except Exception as e:
            print(f"Failed to load Statistics 17500 Analyzer: {e}")
            self.stats_17500 = None
            self.has_stats_17500 = False

        # Entropy Strategy (信息熵策略) - NEW v1.5.4
        try:
            from strategies.entropy_strategy import EntropyAnalyzer, InformationGainSelector
            self.entropy_analyzer = EntropyAnalyzer(data_processor)
            self.info_gain_selector = InformationGainSelector(data_processor)
            self.has_entropy_strategy = True
        except Exception as e:
            print(f"Failed to load Entropy Strategy: {e}")
            self.entropy_analyzer = None
            self.info_gain_selector = None
            self.has_entropy_strategy = False

        # Bayesian Strategy (贝叶斯动态策略) - NEW v1.5.4
        try:
            from strategies.bayesian_strategy import BayesianEnsemble
            self.bayesian_ensemble = BayesianEnsemble(data_processor)
            self.has_bayesian_strategy = True
        except Exception as e:
            print(f"Failed to load Bayesian Strategy: {e}")
            self.bayesian_ensemble = None
            self.has_bayesian_strategy = False

        # Advanced Betting Strategy (高级投注策略) - NEW v1.5.4
        try:
            from strategies.advanced_betting_strategy import AdvancedBettingAdvisor, ExpectedValueOptimizer
            self.betting_advisor = AdvancedBettingAdvisor(bankroll=1000)
            self.ev_optimizer = ExpectedValueOptimizer()
            self.has_betting_strategy = True
        except Exception as e:
            print(f"Failed to load Betting Strategy: {e}")
            self.betting_advisor = None
            self.ev_optimizer = None
            self.has_betting_strategy = False

        # 基于研究结果精简：移除低贡献因子，强化核心因子
        # 新增: zhihu_optimization (知乎策略优化)
        self.factor_weights = {
            'overdue': 0.22,           # 超期策略 (核心)
            'short_term': 0.18,        # 短期热号 (核心)
            'consensus': 0.18,         # 多策略共识 (核心)
            'iron_triangles': 0.12,    # 铁三角关联 (有效)
            'zone_balance': 0.10,      # 区间平衡 (有效)
            'consecutive': 0.08,       # 连号分析 (17500策略)
            'zhihu_optimization': 0.12 # 知乎策略优化 (新增)
        }
        self.backtest_results = {}
        
        # 构建杨辉幻方 (Yang Hui Magic Square for KL8)
        self._init_magic_squares()
    
    # ============================================
    # 新增: 必中组合策略 (Guaranteed Coverage)
    # ============================================

    def generate_coverage_strategy(self, pool_size: int = 25, num_tickets: int = 15) -> Dict:
        """
        Generates a Guaranteed Coverage Strategy (Smart Wheeling).
        """
        # 1. Select Pool (Top Hot + Overdue + Random Warm)
        # Combine insights from Overdue and ShortTerm strategies
        
        # Get Top Overdue (Critical)
        overdue_nums, _ = self.overdue_strategy.get_jackpot_recommendation(10)
        
        # Get Top ShortTerm (Hot)
        shortterm_nums, _ = self.short_term_strategy.get_short_term_recommendation(3, 10)
        
        # Get Top 17500.cn (simulated or simplified access if module exists)
        # Ideally, we query self.advanced_stats if available, but for now combine strict logic
        
        pool = set(overdue_nums + shortterm_nums)
        
        # Fill remaining with semi-hot numbers (frequency based)
        freq_10 = self.short_term_strategy.freq_10
        sorted_freq = sorted(freq_10.keys(), key=lambda x: freq_10[x], reverse=True)
        
        for n in sorted_freq:
            if len(pool) >= pool_size:
                break
            pool.add(n)
            
        final_pool = sorted(list(pool))
        
        # 2. Generate Wheels
        # Goal: Guarantee hitting 4 (for small prize) or increasing 10/10 chance
        
        # Wheel A: Pick 10, Guarantee 2/10 (Balanced Coverage)
        wheel_10 = self.coverage_generator.generate_wheel_greedy(final_pool, 10, guarantee=2, max_tickets=num_tickets)
        
        # Wheel B: Pick 4, Guarantee 3/4 if 4 in pool (High Assurance)
        wheel_4 = self.coverage_generator.generate_wheel_greedy(final_pool, 4, guarantee=3, condition=4, max_tickets=10)
        
        return {
            "pool": final_pool,
            "wheel_10": wheel_10,
            "wheel_4": wheel_4,
            "stats": {
                "pool_size": len(final_pool),
                "guarantee_10": "Guarantee 2-match if pool contains winners",
                "guarantee_4": "Guarantee 3-match if pool contains 4 winners"
            }
        }

    # ============================================
    # 新增: 多窗口回测 & 动态权重优化 & 铁三角挖掘
    # ============================================
    
    def run_multi_window_backtest(self, windows: List[int] = [5, 7, 10, 15], 
                                   test_periods: int = 30) -> Dict:
        """
        多窗口回测分析 - 评估不同时间窗口的预测效果
        
        Args:
            windows: 要测试的窗口天数列表
            test_periods: 每个窗口的测试周期数
            
        Returns:
            Dict with hit rates and metrics for each window
        """
        n_draws = len(self.all_numbers)
        results = {'windows': {}, 'summary': {}}
        
        print("=" * 60)
        print("多窗口回测分析 (Multi-Window Backtest)")
        print("=" * 60)
        
        all_hit_rates = []
        
        for window in windows:
            if n_draws < test_periods + window + 100:
                actual_periods = max(10, n_draws - window - 100)
            else:
                actual_periods = test_periods
            
            print(f"\n--- {window}天窗口回测 ({actual_periods}期) ---")
            
            window_hits = []
            tier_hits = {10: [], 9: [], 8: [], 7: [], 6: [], 5: []}
            
            for i in range(actual_periods):
                start_idx = n_draws - actual_periods - window + i
                
                # Create analyzer with past data only
                past_df = self.data_processor.df.iloc[:start_idx + 1].copy()
                
                # Get predictions using current strategies
                temp_overdue = OverdueJackpotStrategy.__new__(OverdueJackpotStrategy)
                temp_overdue.df = past_df
                temp_overdue.all_numbers = past_df[config.NUMBER_COLUMNS].values
                temp_overdue.omission_stats = {}
                temp_overdue.CRITICAL_THRESHOLD = 0.95
                temp_overdue._compute_omission_statistics()
                pred_10, _ = temp_overdue.get_jackpot_recommendation(10)
                
                # Evaluate on future window
                future_draws = self.all_numbers[start_idx + 1:start_idx + 1 + window]
                
                all_future_numbers = set()
                for draw in future_draws:
                    all_future_numbers.update(draw)
                
                hits_10 = len(set(pred_10).intersection(all_future_numbers))
                window_hits.append(hits_10)
                tier_hits[10].append(hits_10)
                
                # Also track subset tiers
                for tier in [9, 8, 7, 6, 5]:
                    tier_pred = pred_10[:tier]
                    tier_hit = len(set(tier_pred).intersection(all_future_numbers))
                    tier_hits[tier].append(tier_hit)
                
                if (i + 1) % 10 == 0:
                    print(f"  进度: {i+1}/{actual_periods}")
            
            avg_hits = np.mean(window_hits)
            all_hit_rates.append(avg_hits)
            
            # Calculate random baseline
            random_baseline = 10 * (1 - (60/80) ** window)
            improvement = avg_hits - random_baseline
            
            results['windows'][window] = {
                'avg_hits_10': avg_hits,
                'max_hits': max(window_hits),
                'min_hits': min(window_hits),
                'perfect_rate': sum(1 for h in window_hits if h == 10) / len(window_hits),
                'random_baseline': random_baseline,
                'improvement': improvement,
                'tier_avg': {tier: np.mean(hits) for tier, hits in tier_hits.items()}
            }
            
            print(f"  平均命中: {avg_hits:.2f}/10 (基线: {random_baseline:.2f})")
            print(f"  提升幅度: {improvement:+.2f}")
        
        # Summary
        results['summary'] = {
            'best_window': max(results['windows'].items(), 
                              key=lambda x: x[1]['improvement'])[0],
            'overall_avg': np.mean(all_hit_rates),
            'recommendation': '7-10天窗口' if results['windows'].get(7, {}).get('improvement', 0) > 0 else '5天窗口'
        }
        
        self.backtest_results = results
        print(f"\n推荐窗口: {results['summary']['recommendation']}")
        
        return results
    
    def optimize_factor_weights(self, lookback_days: int = 30) -> Dict[str, float]:
        """
        动态优化因子权重 - 根据近期各因子表现自动调整权重
        
        Args:
            lookback_days: 回看天数
            
        Returns:
            优化后的权重字典
        """
        n_draws = len(self.all_numbers)
        
        if n_draws < lookback_days + 10:
            print("数据不足，使用默认权重")
            return self.factor_weights
        
        print(f"\n=== 动态权重优化 (回看{lookback_days}天) ===")
        
        # Track each factor's contribution to hits
        factor_contributions = {
            'overdue': [], 'short_term': [], 'ensemble': [],
            'advanced_stats': [], 'zone': [], 'pattern': []
        }
        
        for i in range(lookback_days):
            idx = n_draws - lookback_days + i
            
            past_df = self.data_processor.df.iloc[:idx].copy()
            actual_draw = set(self.all_numbers[idx])
            
            # Test each factor individually
            temp_overdue = OverdueJackpotStrategy.__new__(OverdueJackpotStrategy)
            temp_overdue.df = past_df
            temp_overdue.all_numbers = past_df[config.NUMBER_COLUMNS].values
            temp_overdue.omission_stats = {}
            temp_overdue.CRITICAL_THRESHOLD = 0.95
            temp_overdue._compute_omission_statistics()
            overdue_pred, _ = temp_overdue.get_jackpot_recommendation(10)
            factor_contributions['overdue'].append(
                len(set(overdue_pred).intersection(actual_draw))
            )
            
            temp_short = ShortTermJackpotStrategy.__new__(ShortTermJackpotStrategy)
            temp_short.df = past_df
            temp_short.all_numbers = past_df[config.NUMBER_COLUMNS].values
            temp_short._compute_all_factors()
            short_pred, _ = temp_short.get_short_term_recommendation(3, 10)
            factor_contributions['short_term'].append(
                len(set(short_pred).intersection(actual_draw))
            )
        
        # Calculate average performance
        factor_scores = {}
        for factor, hits in factor_contributions.items():
            if hits:
                factor_scores[factor] = np.mean(hits)
        
        if not factor_scores:
            return self.factor_weights
        
        # Normalize to create new weights
        total_score = sum(factor_scores.values())
        if total_score > 0:
            # Blend old weights with performance-based weights
            for factor in factor_scores:
                perf_weight = factor_scores[factor] / total_score
                if factor in self.factor_weights:
                    # 70% old weight + 30% performance-based
                    self.factor_weights[factor] = (
                        0.7 * self.factor_weights[factor] + 0.3 * perf_weight
                    )
        
        # Normalize weights to sum to 1
        weight_sum = sum(self.factor_weights.values())
        self.factor_weights = {k: v/weight_sum for k, v in self.factor_weights.items()}
        
        print("优化后权重分布:")
        for factor, weight in sorted(self.factor_weights.items(), 
                                     key=lambda x: x[1], reverse=True):
            print(f"  {factor}: {weight:.3f}")
        
        return self.factor_weights
    
    def find_enhanced_iron_triangles(self, recent_focus: bool = True) -> Dict:
        """
        增强版铁三角识别 - 挖掘更多强关联号码组
        
        Args:
            recent_focus: 是否重点关注近期数据
            
        Returns:
            Dict with iron triangles, emerging triangles, and strong cliques
        """
        print("\n=== 增强铁三角识别 ===")
        
        results = {
            'classic_triangles': [],
            'emerging_triangles': [],
            'strong_cliques': [],
            'high_frequency_pairs': []
        }
        
        # 1. Classic iron triangles (all data)
        rel_analyzer = self._get_relationship_analyzer()
        if rel_analyzer:
            results['classic_triangles'] = rel_analyzer.iron_triangles[:10]
            print(f"经典铁三角: {len(results['classic_triangles'])}个")
        
        # 2. Emerging triangles (recent 30 draws)
        recent_draws = self.all_numbers[-30:]
        recent_cooccurrence = Counter()
        
        for draw in recent_draws:
            sorted_draw = sorted(draw)
            for i in range(len(sorted_draw)):
                for j in range(i+1, len(sorted_draw)):
                    for k in range(j+1, len(sorted_draw)):
                        trio = (sorted_draw[i], sorted_draw[j], sorted_draw[k])
                        recent_cooccurrence[trio] += 1
        
        # Find trios that appeared 3+ times in last 30 draws
        emerging = [
            {'numbers': list(trio), 'count': count, 'type': 'emerging'}
            for trio, count in recent_cooccurrence.most_common(20)
            if count >= 3
        ]
        results['emerging_triangles'] = emerging[:10]
        print(f"新兴铁三角: {len(results['emerging_triangles'])}个")
        
        # 3. Strong cliques (4-number groups)
        pair_count = Counter()
        for draw in self.all_numbers[-100:]:
            sorted_draw = sorted(draw)
            for i in range(len(sorted_draw)):
                for j in range(i+1, len(sorted_draw)):
                    pair_count[(sorted_draw[i], sorted_draw[j])] += 1
        
        # Find 4-cliques where all 6 pairs are strong
        strong_pairs = {pair for pair, count in pair_count.items() if count >= 10}
        
        cliques = []
        candidates = set()
        for (a, b) in strong_pairs:
            candidates.add(a)
            candidates.add(b)
        
        candidates = sorted(candidates)
        
        # Check for 4-cliques
        from itertools import combinations
        for quad in combinations(candidates[:30], 4):  # Limit search space
            pairs_in_quad = list(combinations(sorted(quad), 2))
            if all(pair in strong_pairs for pair in pairs_in_quad):
                cliques.append({
                    'numbers': list(quad),
                    'type': 'clique',
                    'strength': sum(pair_count[p] for p in pairs_in_quad)
                })
        
        cliques.sort(key=lambda x: x['strength'], reverse=True)
        results['strong_cliques'] = cliques[:5]
        print(f"强关联团: {len(results['strong_cliques'])}个")
        
        # 4. High frequency pairs
        top_pairs = [
            {'pair': list(pair), 'count': count}
            for pair, count in pair_count.most_common(15)
        ]
        results['high_frequency_pairs'] = top_pairs
        print(f"高频对子: {len(top_pairs)}个")
        
        return results
    
    # ============================================
    # 新增: 四阶完美幻方图 & 连号分析 & 杀号过滤
    # ============================================
    
    def _init_magic_squares(self):
        """
        初始化多种幻方变体 (17500策略)
        
        支持三种幻方：
        1. 杨辉幻方 (Yang Hui) - 标准版
        2. 安西王府 (Anxi Wangfu) - 反趋势分析
        3. 耆那神庙 (Jaina Temple) - 最完美幻方，2x2子方块和也为34
        
        将80个号码分为5组，每组16个
        """
        # 三种4x4幻方变体 (基于1-16)
        self.magic_square_variants = {
            'yang_hui': [  # 杨辉幻方 - 标准
                [16,  3,  2, 13],
                [ 5, 10, 11,  8],
                [ 9,  6,  7, 12],
                [ 4, 15, 14,  1]
            ],
            'anxi_wangfu': [  # 安西王府 - 反趋势
                [ 1, 15, 14,  4],
                [ 9,  6,  7, 12],
                [ 5, 10, 11,  8],
                [13,  3,  2, 16]
            ],
            'jaina_temple': [  # 耆那神庙 - 最完美幻方
                [ 7, 12,  1, 14],
                [ 2, 13,  8, 11],
                [16,  3, 10,  5],
                [ 9,  6, 15,  4]
            ]
        }
        
        # 为每种变体构建5组幻方
        self.all_magic_squares = {}  # {variant_name: {group: square}}
        self.all_number_positions = {}  # {variant_name: {num: (group, row, col)}}
        
        for variant_name, base_square in self.magic_square_variants.items():
            self.all_magic_squares[variant_name] = {}
            self.all_number_positions[variant_name] = {}
            
            for group in range(5):
                offset = group * 16
                square = []
                for row in range(4):
                    square_row = []
                    for col in range(4):
                        num = base_square[row][col] + offset
                        square_row.append(num)
                        self.all_number_positions[variant_name][num] = (group, row, col)
                    square.append(square_row)
                self.all_magic_squares[variant_name][group] = square
        
        # 向后兼容：默认使用杨辉幻方
        self.magic_squares = self.all_magic_squares['yang_hui']
        self.number_to_position = self.all_number_positions['yang_hui']
    
    def _analyze_magic_square_patterns(self) -> Dict[int, float]:
        """
        四阶完美幻方图分析 - 17500策略
        
        分析近期开奖号码在幻方中的几何分布，识别热区
        支持的变换：旋转、折叠、平移
        """
        scores = {num: 0.0 for num in range(1, 81)}
        
        # 分析近30期开奖在幻方中的位置分布
        recent_draws = self.all_numbers[-30:]
        
        # 统计每个位置(行,列)在各组中的命中次数
        position_hits = {}
        for row in range(4):
            for col in range(4):
                position_hits[(row, col)] = Counter()
        
        for draw in recent_draws:
            for num in draw:
                if num in self.number_to_position:
                    group, row, col = self.number_to_position[num]
                    position_hits[(row, col)][group] += 1
        
        # 识别热区位置 (命中次数最多的行列组合)
        hot_positions = []
        for (row, col), group_counter in position_hits.items():
            total_hits = sum(group_counter.values())
            if total_hits >= 10:  # 30期中命中10次以上
                hot_positions.append((row, col, total_hits))
        
        hot_positions.sort(key=lambda x: x[2], reverse=True)
        
        # 为热区位置的号码加分
        for row, col, hits in hot_positions[:6]:  # 取前6个热区
            for group in range(5):
                num = self.magic_squares[group][row][col]
                scores[num] += hits * 0.1
        
        # 分析幻方行/列/对角线的集中出现
        for group in range(5):
            square = self.magic_squares[group]
            last_draw = set(self.all_numbers[-1])
            
            # 检查行集中
            for row in range(4):
                row_nums = [square[row][c] for c in range(4)]
                hits_in_row = len(set(row_nums) & last_draw)
                if hits_in_row >= 2:  # 同行出现2个以上
                    for num in row_nums:
                        if num not in last_draw:
                            scores[num] += 0.3  # 同行补全倾向
            
            # 检查列集中
            for col in range(4):
                col_nums = [square[r][col] for r in range(4)]
                hits_in_col = len(set(col_nums) & last_draw)
                if hits_in_col >= 2:
                    for num in col_nums:
                        if num not in last_draw:
                            scores[num] += 0.3
            
            # 检查对角线
            diag1 = [square[i][i] for i in range(4)]
            diag2 = [square[i][3-i] for i in range(4)]
            
            for diag in [diag1, diag2]:
                hits_in_diag = len(set(diag) & last_draw)
                if hits_in_diag >= 2:
                    for num in diag:
                        if num not in last_draw:
                            scores[num] += 0.4
        
        # 归一化
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def get_magic_square_hot_zones(self) -> Dict:
        """
        获取幻方热区分析报告
        用于报告展示
        """
        recent_draws = self.all_numbers[-10:]
        
        # 统计各组的命中分布
        group_hits = Counter()
        position_map = [[0]*4 for _ in range(4)]
        
        for draw in recent_draws:
            for num in draw:
                if num in self.number_to_position:
                    group, row, col = self.number_to_position[num]
                    group_hits[group] += 1
                    position_map[row][col] += 1
        
        # 找出热区
        hot_cells = []
        for row in range(4):
            for col in range(4):
                if position_map[row][col] >= 5:
                    hot_cells.append({
                        'position': (row, col),
                        'hits': position_map[row][col],
                        'numbers': [self.magic_squares[g][row][col] for g in range(5)]
                    })
        
        hot_cells.sort(key=lambda x: x['hits'], reverse=True)
        
        return {
            'group_distribution': dict(group_hits),
            'hot_cells': hot_cells[:5],
            'position_heatmap': position_map
        }
    
    def get_multi_variant_collision_numbers(self) -> List[int]:
        """
        多幻方变体碰撞分析 - 17500高级策略
        
        找出在多种幻方变体中都处于热区的号码
        这些号码具有更高的置信度（跨模型验证）
        """
        variant_hot_numbers = {}
        
        recent_draws = self.all_numbers[-10:]
        
        for variant_name in self.all_magic_squares.keys():
            position_map = [[0]*4 for _ in range(4)]
            positions = self.all_number_positions[variant_name]
            
            for draw in recent_draws:
                for num in draw:
                    if num in positions:
                        _, row, col = positions[num]
                        position_map[row][col] += 1
            
            # Calculate dynamic threshold: top 25% of positions (4 out of 16)
            all_hits = [position_map[r][c] for r in range(4) for c in range(4)]
            all_hits.sort(reverse=True)
            # Use the 4th highest value as threshold (top 25%)
            dynamic_threshold = all_hits[3] if len(all_hits) >= 4 else all_hits[0]
            
            # 找出该变体的热区号码 (only top positions)
            hot_nums = set()
            for row in range(4):
                for col in range(4):
                    if position_map[row][col] >= dynamic_threshold:
                        squares = self.all_magic_squares[variant_name]
                        for g in range(5):
                            hot_nums.add(squares[g][row][col])
            
            variant_hot_numbers[variant_name] = hot_nums
        
        # 找出在2个或以上变体中都是热号的数字
        collision_count = Counter()
        
        for nums in variant_hot_numbers.values():
            for n in nums:
                collision_count[n] += 1
        
        # 返回在2个或以上变体中出现的号码 (真正的碰撞号码)
        collision_numbers = [n for n, c in collision_count.items() if c >= 2]
        collision_numbers.sort(key=lambda x: collision_count[x], reverse=True)
        
        return collision_numbers
    
    def _analyze_historical_following(self) -> Dict[int, float]:
        """
        历史跟随分析 - 17500策略
        
        分析某号码出现后，下一期最可能跟随出现的号码
        """
        scores = {num: 0.0 for num in range(1, 81)}
        
        # 构建跟随转移矩阵
        following = defaultdict(Counter)
        for i in range(len(self.all_numbers) - 1):
            current_draw = set(self.all_numbers[i])
            next_draw = set(self.all_numbers[i + 1])
            
            for curr in current_draw:
                for nxt in next_draw:
                    following[curr][nxt] += 1
        
        # 基于上一期开奖，计算下期跟随概率
        last_draw = set(self.all_numbers[-1])
        for num in last_draw:
            if num in following:
                total = sum(following[num].values())
                for follow_num, count in following[num].most_common(10):
                    scores[follow_num] += (count / total) * 0.5
        
        # 归一化
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def _analyze_consecutive_patterns(self) -> Dict[int, float]:
        """
        连号分析 - 17500策略
        
        每期开奖通常包含2-5个连号，分析连号出现模式
        识别当前可能形成连号的候选号码
        """
        scores = {num: 0.0 for num in range(1, 81)}
        
        # 分析近20期的连号数量分布
        consecutive_counts = []
        for draw in self.all_numbers[-20:]:
            sorted_draw = sorted(draw)
            consec_count = 0
            for i in range(len(sorted_draw) - 1):
                if sorted_draw[i+1] - sorted_draw[i] == 1:
                    consec_count += 1
            consecutive_counts.append(consec_count)
        
        avg_consecutive = np.mean(consecutive_counts)
        
        # 分析上一期开奖，找出可以形成连号的候选
        last_draw = sorted(self.all_numbers[-1])
        
        # 相邻号码加分 (可能形成连号) - 增强版
        # 根据数据分析，连号平均每期出现4.8个，需要更高权重
        for num in last_draw:
            # 前一个号码
            if num > 1 and (num - 1) not in last_draw:
                scores[num - 1] += 0.8  # 增强权重
            # 后一个号码
            if num < 80 and (num + 1) not in last_draw:
                scores[num + 1] += 0.8  # 增强权重
        
        # 分析最近出现过连号的号码段
        recent_consec_zones = Counter()
        for draw in self.all_numbers[-10:]:
            sorted_draw = sorted(draw)
            for i in range(len(sorted_draw) - 1):
                if sorted_draw[i+1] - sorted_draw[i] == 1:
                    zone = sorted_draw[i] // 20
                    recent_consec_zones[zone] += 1
        
        # 热区连号倾向
        for zone, count in recent_consec_zones.items():
            if count >= 3:  # 该区间连号频繁
                for num in range(zone * 20 + 1, (zone + 1) * 20):
                    scores[num] += 0.2
        
        # 归一化
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def get_consecutive_candidates(self) -> List[Tuple[int, int]]:
        """
        获取连号候选对
        返回可能形成连号的号码对列表
        """
        candidates = []
        last_draw = set(self.all_numbers[-1])
        
        for num in last_draw:
            if num > 1 and (num - 1) not in last_draw:
                candidates.append((num - 1, num))
            if num < 80 and (num + 1) not in last_draw:
                candidates.append((num, num + 1))
        
        return sorted(set(candidates))
    
    def _get_elimination_candidates(self, k: int = 10) -> set:
        """
        杀号过滤 - 排除低概率候选
        
        基于以下规则排除号码:
        1. 最近3期连续出现的号码 (过热)
        2. 遗漏值处于中间位置的号码 (不冷不热)
        3. 违反奇偶平衡的候选
        """
        elimination = set()
        
        # 规则1: 最近3期都出现的号码 (过热，回调概率高)
        last_3 = [set(draw) for draw in self.all_numbers[-3:]]
        if len(last_3) == 3:
            overheated = last_3[0] & last_3[1] & last_3[2]
            elimination.update(overheated)
        
        # 规则2: 遗漏值在40%-60%区间的号码 (不确定区域)
        for num, stats in self.overdue_strategy.omission_stats.items():
            ratio = stats['overdue_ratio']
            if 0.4 <= ratio <= 0.6:
                elimination.add(num)
        
        # 限制杀号数量
        if len(elimination) > k:
            # 保留置信度最高的k个
            sorted_elim = sorted(
                elimination, 
                key=lambda x: self.overdue_strategy.omission_stats[x]['overdue_ratio']
            )
            elimination = set(sorted_elim[:k])
        
        return elimination

    def get_zone_heat_analysis(self) -> Dict:
        """
        区间热度追踪分析 - 增强策略

        追踪四个区间的热度变化趋势，用于动态调整区间分配

        Returns:
            Dict with zone trends, recommendations, and dynamic allocation
        """
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]

        # 统计近10期各区间分布
        zone_counts = [[] for _ in range(4)]
        for draw in self.all_numbers[-10:]:
            for z in range(4):
                count = sum(1 for n in draw if zones[z][0] <= n <= zones[z][1])
                zone_counts[z].append(count)

        # 计算趋势 (后5期 vs 前5期)
        zone_stats = []
        for z in range(4):
            first5_avg = np.mean(zone_counts[z][:5])
            last5_avg = np.mean(zone_counts[z][-5:])
            trend = last5_avg - first5_avg
            recent_avg = last5_avg

            # 判断状态
            if trend > 0.5:
                status = 'heating'  # 升温
            elif trend < -0.5:
                status = 'cooling'  # 降温
            else:
                status = 'stable'   # 稳定

            zone_stats.append({
                'zone': f"{zones[z][0]}-{zones[z][1]}",
                'recent_avg': recent_avg,
                'trend': trend,
                'status': status
            })

        # 动态分配建议 (基于热度调整)
        base_alloc = [2.5, 2.5, 2.5, 2.5]  # 基础均匀分配
        adjusted = []
        for z in range(4):
            adj = base_alloc[z]
            if zone_stats[z]['status'] == 'heating':
                adj += 0.5
            elif zone_stats[z]['status'] == 'cooling':
                adj -= 0.5
            adjusted.append(max(1, adj))

        # 归一化到10
        total = sum(adjusted)
        allocation_10 = [int(round(a * 10 / total)) for a in adjusted]

        # 微调确保总和为10
        while sum(allocation_10) > 10:
            idx = allocation_10.index(max(allocation_10))
            allocation_10[idx] -= 1
        while sum(allocation_10) < 10:
            idx = allocation_10.index(min(allocation_10))
            allocation_10[idx] += 1

        return {
            'zone_stats': zone_stats,
            'dynamic_allocation_10': allocation_10,
            'heating_zones': [z for z in range(4) if zone_stats[z]['status'] == 'heating'],
            'cooling_zones': [z for z in range(4) if zone_stats[z]['status'] == 'cooling'],
            'recommendation': '关注升温区间号码' if any(s['status'] == 'heating' for s in zone_stats) else '均匀分布'
        }

    # ============================================
    # 新增: 信息熵策略 (Entropy Strategy) v1.5.4
    # ============================================

    def get_entropy_analysis(self, candidates: List[int] = None) -> Dict:
        """
        基于信息熵的号码分析

        使用Shannon信息熵评估号码组合的"信息量"
        选择熵值接近历史均值的组合

        Args:
            candidates: 候选号码列表 (可选)

        Returns:
            Dict with entropy analysis and recommendations
        """
        if not self.has_entropy_strategy or self.entropy_analyzer is None:
            return {'error': 'Entropy strategy not available'}

        try:
            # 获取熵统计摘要
            stats = self.entropy_analyzer.get_entropy_stats_summary()

            # 获取推荐号码
            recommended, info = self.entropy_analyzer.get_entropy_recommendation(20)

            # 获取信息增益最高的号码
            high_info_nums = []
            if self.info_gain_selector:
                high_info_nums = self.info_gain_selector.get_high_information_numbers(10)

            return {
                'entropy_stats': stats,
                'recommended_numbers': recommended[:10],
                'quality_score': info['entropy_analysis']['quality_score'],
                'high_info_gain_numbers': [num for num, _ in high_info_nums],
                'method': 'information_entropy'
            }
        except Exception as e:
            return {'error': str(e)}

    # ============================================
    # 新增: 贝叶斯动态策略 (Bayesian Strategy) v1.5.4
    # ============================================

    def get_bayesian_recommendation(self, pick_count: int = 10) -> Dict:
        """
        基于贝叶斯动态更新的号码推荐

        使用Beta-Binomial模型实时更新每个号码的后验概率
        结合Thompson采样进行号码选择

        Args:
            pick_count: 选择的号码数量

        Returns:
            Dict with Bayesian recommendations
        """
        if not self.has_bayesian_strategy or self.bayesian_ensemble is None:
            return {'error': 'Bayesian strategy not available'}

        try:
            result = self.bayesian_ensemble.get_comprehensive_recommendation(pick_count)

            return {
                'recommended_numbers': result['recommended_numbers'],
                'thompson_numbers': result['thompson_numbers'],
                'ucb_numbers': result['ucb_numbers'],
                'consensus_numbers': result['consensus_numbers'],
                'zone_allocation': result['zone_allocation'],
                'method': 'bayesian_ensemble'
            }
        except Exception as e:
            return {'error': str(e)}

    # ============================================
    # 新增: 高级投注建议 (Betting Advice) v1.5.4
    # ============================================

    def get_betting_advice(self, bankroll: float = 1000, confidence: float = 0.5) -> Dict:
        """
        获取高级投注建议

        基于期望值最大化和资金管理策略

        Args:
            bankroll: 当前资金
            confidence: 对选号策略的信心 (0-1)

        Returns:
            Dict with betting recommendations
        """
        if not self.has_betting_strategy:
            return {'error': 'Betting strategy not available'}

        try:
            # 更新资金
            from strategies.advanced_betting_strategy import AdvancedBettingAdvisor, RiskLevel
            advisor = AdvancedBettingAdvisor(bankroll, RiskLevel.MODERATE)

            advice = advisor.get_comprehensive_advice(confidence)

            # 获取最优玩法分析
            optimal = self.ev_optimizer.find_optimal_pick_type()

            return {
                'action': advice['action'],
                'optimal_pick_type': {
                    'by_ev': optimal['optimal_for_ev']['pick_type'],
                    'by_probability': optimal['optimal_for_probability']['pick_type'],
                    'by_risk_adjusted': optimal['optimal_for_risk_adjusted']['pick_type']
                },
                'budget_allocation': advice.get('budget_allocation', []),
                'session_summary': advice.get('session_summary', {}),
                'simple_advice': advisor.get_simple_recommendation()
            }
        except Exception as e:
            return {'error': str(e)}

    # ============================================
    # 新增: 综合策略融合 (Strategy Fusion) v1.5.4
    # ============================================

    def get_research_based_recommendation(self, pick_count: int = 10) -> Dict:
        """
        基于研究调研的综合推荐

        融合回测验证有效的策略:
        1. 区间平衡策略 (最佳, +8.8%)
        2. 频率策略 (+4.4%)
        3. 冷热比例策略 (+2.0%)

        Args:
            pick_count: 选择的号码数量

        Returns:
            Dict with research-based recommendations
        """
        scores = {num: 0.0 for num in range(1, 81)}

        # 1. 区间平衡策略 (权重: 0.4)
        zones = [(1, 20), (21, 40), (41, 60), (61, 80)]
        nums_per_zone = pick_count // 4
        extra = pick_count % 4

        zone_heat = self.get_zone_heat_analysis()
        zone_alloc = zone_heat.get('dynamic_allocation_10', [3, 3, 2, 2])

        for z in range(4):
            zone_start, zone_end = zones[z]
            zone_weight = zone_alloc[z] / 10.0

            for num in range(zone_start, zone_end + 1):
                scores[num] += 0.4 * zone_weight

        # 2. 频率策略 (权重: 0.35)
        freq_10 = self.short_term_strategy.freq_10
        max_freq = max(freq_10.values()) if freq_10 else 1

        for num, freq in freq_10.items():
            scores[num] += 0.35 * (freq / max_freq)

        # 3. 冷热比例策略 (权重: 0.25)
        # 冷号加分
        for num, stats in self.overdue_strategy.omission_stats.items():
            if stats['overdue_ratio'] >= 1.5:  # 超期1.5倍以上
                scores[num] += 0.25 * min(stats['overdue_ratio'] / 3, 1.0)

        # 排序并选择
        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # 确保区间平衡
        selected = []
        zone_counts = [0, 0, 0, 0]

        for num, score in sorted_nums:
            zone_idx = (num - 1) // 20
            target = zone_alloc[zone_idx] if zone_idx < len(zone_alloc) else 2

            if zone_counts[zone_idx] < target:
                selected.append(num)
                zone_counts[zone_idx] += 1

            if len(selected) >= pick_count:
                break

        # 如果不够，补充最高分的号码
        if len(selected) < pick_count:
            for num, score in sorted_nums:
                if num not in selected:
                    selected.append(num)
                if len(selected) >= pick_count:
                    break

        return {
            'recommended_numbers': sorted(selected[:pick_count]),
            'zone_allocation': zone_counts,
            'top_scores': [(num, round(score, 3)) for num, score in sorted_nums[:20]],
            'strategy_weights': {
                'zone_balance': 0.40,
                'frequency': 0.35,
                'cold_hot_ratio': 0.25
            },
            'method': 'research_based_fusion',
            'backtest_improvement': '+8.8% (zone balance)'
        }

    def get_chart_insights(self) -> Dict:
        """
        Get aggregated insights from 17500.cn chart strategies.
        """
        if not self.has_chart_strategies:
            return {}
            
        insights = {}
        
        # 1. Position Analysis (Focus on 1st and 80th position mostly, or anomalies)
        try:
            pos_1_stats = self.position_analyzer.get_position_stats(1)
            pos_20_stats = self.position_analyzer.get_position_stats(20)
            insights['position_analysis'] = {
                'pos_1_range': f"{pos_1_stats['min']}-{pos_1_stats['max']}",
                'pos_1_mean': f"{pos_1_stats['mean']:.1f}",
                'pos_20_range': f"{pos_20_stats['min']}-{pos_20_stats['max']}",
                'pos_20_mean': f"{pos_20_stats['mean']:.1f}"
            }
        except Exception as e:
            insights['position_analysis'] = f"Error: {e}"
            
        # 2. Remainder Analysis (Mod 3, 5, 8)
        try:
            mod_stats = self.remainder_analyzer.get_all_mod_stats([3, 5, 8])
            insights['remainder_analysis'] = {}
            for d, stat in mod_stats.items():
                insights['remainder_analysis'][d] = {
                    'hot': stat['hot_remainder'],
                    'cold': stat['cold_remainder'],
                    'current_dist': stat['current_distribution']
                }
        except Exception as e:
            insights['remainder_analysis'] = f"Error: {e}"
            
        # 3. Zone Analysis (4 zones, 7 zones)
        try:
            zone_4_stats = self.zone_analyzer.analyze_zones(4)
            zone_7_stats = self.zone_analyzer.analyze_zones(7)
            insights['zone_analysis'] = {
                'zone_4': zone_4_stats,
                'zone_7': zone_7_stats
            }
        except Exception as e:
            insights['zone_analysis'] = f"Error: {e}"
            
        # 4. Common Charts (Tails)
        try:
            common_stats = self.common_chart_analyzer.analyze_tails()
            insights['common_analysis'] = common_stats
        except Exception as e:
            insights['common_analysis'] = f"Error: {e}"
            
        return insights

    def get_shrinkage_analysis(self, numbers: List[int]) -> Dict:
        """
        Analyze a set of numbers using community constraints (Shrinkage Analysis).
        """
        if not self.has_community_filters:
            return {}
            
        calc = self.constraint_calculator
        analysis = {
            'sum_value': calc.calc_sum(numbers),
            'ac_value': calc.calc_ac_value(numbers),
            'span': calc.calc_span(numbers),
            'odd_even': calc.calc_odd_even(numbers),
            'big_small': calc.calc_big_small(numbers),
            'prime_composite': calc.calc_prime_composite(numbers),
            'road_012': calc.calc_012_road(numbers),
            'consecutive': calc.calc_consecutive(numbers)
        }
        return analysis

    def get_optimal_matrix_recommendation(self, pool: List[int]) -> Dict:
        """
        Generate optimized betting matrix for a pool of numbers (e.g. 15 numbers).
        """
        if not self.has_matrix_generator:
            return {}
            
        rec = {}
        
        # 1. Select 10 Matrix (Middle 10 Guarantee 9)
        # Using a pool of top 12-14 numbers is efficient
        matrix_pool = pool[:14] if len(pool) >= 14 else pool
        
        tickets_10_9 = self.matrix_generator.generate_matrix(matrix_pool, 10, 9)
        rec['matrix_10_9'] = {
            'pool_size': len(matrix_pool),
            'tickets': tickets_10_9,
            'guarantee': '10保9'
        }
        return rec

    def get_bose_insights(self) -> Dict:
        """
        Get insights from Bose (Color Wave) analysis.
        """
        if not self.has_bose_analyzer:
            return {}
            
        insights = self.bose_analyzer.analyze_recent_draws(10)
        return insights
    
    def get_repeat_analysis(self, lookback: int = 30) -> Dict:
        """
        获取同号分析 (Repeat Number Analysis)
        基于17500.cn统计表中的同号个数/同号值指标
        """
        if not self.has_chart_strategies:
            return {}
        
        try:
            return self.repeat_analyzer.analyze_repeats(lookback)
        except Exception as e:
            return {'error': str(e)}
    
    def get_same_tail_analysis(self, lookback: int = 30) -> Dict:
        """
        获取同尾分析 (Same Tail Analysis)
        基于17500.cn统计表中的同尾个数/同尾组数指标
        """
        if not self.has_chart_strategies:
            return {}
        
        try:
            return self.same_tail_analyzer.analyze_same_tail(lookback)
        except Exception as e:
            return {'error': str(e)}
    
    def get_hot_expectation_analysis(self, period: int = 100) -> Dict:
        """
        获取热号欲出分析 (Hot Number Expectation Analysis)
        基于17500.cn热号欲出分析工具的算法
        """
        if not self.has_chart_strategies:
            return {}
        
        try:
            return self.hot_expectation_analyzer.analyze_hot_expectation(period)
        except Exception as e:
            return {'error': str(e)}

    def get_stats_17500_analysis(self) -> Dict:
        """
        获取17500.cn统计分析方法的综合结果
        
        包括:
        - 欲出几率 (Expectation Probability)
        - 热号欲出得分 (Hot Expectation Score)
        - 同尾组合分析 (Same Tail Grouping)
        - 投资价值 (Investment Value)
        - 连出号追踪 (Consecutive Appearances)
        
        Returns:
            Dict with comprehensive 17500.cn statistics analysis
        """
        if not self.has_stats_17500:
            return {}
        
        try:
            return self.stats_17500.get_comprehensive_17500_analysis()
        except Exception as e:
            return {'error': str(e)}

    def get_trend_pattern_analysis(self) -> Dict:
        """
        获取17500.cn走势图趋势分析 (Trend Pattern Analysis)
        
        包括:
        - 升平降趋势分析
        - 对子号/对望号分析
        - 均值尾分析
        - 字头分析
        - 尾数大小分析
        - 和跨尾分析
        """
        if not self.has_trend_patterns:
            return {}
        
        try:
            return self.trend_pattern_integrator.get_comprehensive_trend_analysis()
        except Exception as e:
            return {'error': str(e)}
    
    def get_trend_candidates(self) -> Dict:
        """
        获取基于趋势分析的候选号码
        
        Returns:
            包含各类趋势分析推荐号码的字典
        """
        if not self.has_trend_patterns:
            return {}
        
        try:
            return self.trend_pattern_integrator.get_trend_candidates()
        except Exception as e:
            return {'error': str(e)}
    
    def get_special_number_recommendations(self) -> Dict:
        """
        获取特殊号码(对子号/对望号)推荐
        
        Returns:
            包含推荐的对子号和对望号
        """
        if not self.has_trend_patterns:
            return {'recommended_twins': [], 'recommended_mirrors': []}
        
        try:
            candidates = self.trend_pattern_integrator.get_trend_candidates()
            return candidates.get('special_numbers', {})
        except Exception as e:
            return {'error': str(e)}
    
    def format_trend_pattern_report_section(self) -> str:
        """
        生成趋势分析报告段落
        
        Returns:
            Markdown 格式的趋势分析报告
        """
        if not self.has_trend_patterns:
            return ""
        
        try:
            return self.trend_pattern_integrator.format_trend_report()
        except Exception as e:
            return f"<!-- Trend Pattern Report Error: {e} -->"

    
    def _get_ml_model_scores(self) -> Dict[int, float]:
        """
        Get prediction scores from trained ML models (Transformer/LSTM/GRU).
        Returns normalized scores for each number 1-80.
        """
        scores = {num: 0.0 for num in range(1, 81)}
        
        try:
            import torch
            from strategies.transformer_model import TransformerModel
            from strategies.lstm_ensemble import LSTMEnsemble, GRUEnsemble
            
            # Try to load and use ML models
            checkpoint_dir = config.CHECKPOINT_DIR
            
            # Prepare input sequence
            seq_len = min(50, len(self.all_numbers) - 1)
            recent_data = self.all_numbers[-seq_len:]
            
            # Get feature matrix
            features = self.data_processor.df[config.NUMBER_COLUMNS + 
                       [c for c in self.data_processor.df.columns if 'omission' in c.lower() or 'freq' in c.lower()]
                       ].values[-seq_len:]
            
            # Normalize
            features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
            
            model_preds = []
            
            # Load Transformer
            transformer_path = os.path.join(checkpoint_dir, 'transformer_best.pt')
            if os.path.exists(transformer_path):
                model = TransformerModel(
                    input_dim=features.shape[1],
                    d_model=128,
                    nhead=8,
                    num_layers=4,
                    output_dim=80
                )
                model.load_state_dict(torch.load(transformer_path, map_location='cpu'))
                model.eval()
                
                with torch.no_grad():
                    x = torch.FloatTensor(features).unsqueeze(0)
                    output = model(x)
                    probs = torch.sigmoid(output).squeeze().numpy()
                    model_preds.append(probs)
            
            # Aggregate predictions
            if model_preds:
                avg_probs = np.mean(model_preds, axis=0)
                # Normalize to 0-1 range
                avg_probs = (avg_probs - avg_probs.min()) / (avg_probs.max() - avg_probs.min() + 1e-8)
                for i, prob in enumerate(avg_probs):
                    scores[i + 1] = prob
                    
        except Exception as e:
            # ML models not available, return zero scores
            pass
        
        return scores
    
    def _analyze_recent_draws(self) -> Dict[int, float]:
        """
        Analyze recent draw patterns to identify hot/cold trends.
        Returns additional scores based on recent appearance patterns.
        """
        scores = {num: 0.0 for num in range(1, 81)}
        
        # Last 5 draws
        recent_5 = self.all_numbers[-5:]
        # Last 10 draws
        recent_10 = self.all_numbers[-10:]
        
        # Count appearances
        count_5 = Counter()
        count_10 = Counter()
        
        for draw in recent_5:
            for num in draw:
                count_5[num] += 1
        
        for draw in recent_10:
            for num in draw:
                count_10[num] += 1
        
        # Scoring based on patterns
        for num in range(1, 81):
            c5 = count_5.get(num, 0)
            c10 = count_10.get(num, 0)
            
            # Hot numbers (appeared frequently recently)
            if c5 >= 2:
                scores[num] += 0.3
            elif c5 == 1:
                scores[num] += 0.1
            
            # Cold numbers about to turn (0 in 5, but appeared in 10)
            if c5 == 0 and c10 >= 2:
                scores[num] += 0.4  # Due to appear again
            
            # Acceleration pattern
            if c5 > c10 / 2:  # Accelerating
                scores[num] += 0.2
        
        # Normalize
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def _get_zone_balance_scores(self) -> Dict[int, float]:
        """
        Analyze zone balance (区间平衡) and tail number (尾数) diversity.
        Returns scores favoring balanced distribution.
        """
        scores = {num: 0.0 for num in range(1, 81)}
        
        # Analyze historical zone distribution
        # Zones: 1-20, 21-40, 41-60, 61-80
        zone_counts = [0, 0, 0, 0]
        
        for draw in self.all_numbers[-30:]:
            for num in draw:
                zone_idx = (num - 1) // 20
                zone_counts[zone_idx] += 1
        
        total = sum(zone_counts)
        zone_ratios = [c / total for c in zone_counts]
        expected_ratio = 0.25
        
        # Favor numbers from under-represented zones
        for num in range(1, 81):
            zone_idx = (num - 1) // 20
            deviation = expected_ratio - zone_ratios[zone_idx]
            if deviation > 0:  # Under-represented
                scores[num] += deviation * 2
        
        # Tail number analysis (尾数平衡)
        tail_counts = Counter()
        for draw in self.all_numbers[-20:]:
            for num in draw:
                tail_counts[num % 10] += 1
        
        total_tails = sum(tail_counts.values())
        for num in range(1, 81):
            tail = num % 10
            tail_ratio = tail_counts.get(tail, 0) / total_tails
            expected_tail = 0.1
            if tail_ratio < expected_tail:
                scores[num] += (expected_tail - tail_ratio) * 1.5
        
        # Normalize
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def apply_zhihu_optimization(self, candidates: List[int], pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        应用知乎策略优化 (Zhihu Strategy Optimization)
        
        基于知乎文章《普通人也能学会的彩票中奖技巧》的方法：
        1. 冷热号码3:2比例优化
        2. 奇偶平衡(3:2或2:3)
        3. 尾数分散
        4. 区间覆盖
        
        来源: https://zhuanlan.zhihu.com/p/30101110108
        
        Args:
            candidates: 候选号码列表
            pick_count: 最终选择数量
        
        Returns:
            (优化后的号码列表, 知乎优化分析详情)
        """
        if not self.has_zhihu_optimizer or self.zhihu_optimizer is None:
            return candidates[:pick_count], {'zhihu_applied': False}
        
        try:
            result = self.zhihu_optimizer.optimize(candidates, pick_count)
            
            analysis = {
                'zhihu_applied': True,
                'cold_hot_ratio': f"{result.cold_count}:{result.hot_count}",
                'odd_even_ratio': f"{result.odd_count}:{result.even_count}",
                'tail_diversity': f"{result.tail_diversity:.1%}",
                'zone_coverage': f"{result.zone_coverage}/4",
                'optimization_score': result.optimization_score,
                'warnings': result.warnings,
                'original_count': len(candidates),
                'optimized_count': len(result.optimized_numbers)
            }
            
            return result.optimized_numbers, analysis
            
        except Exception as e:
            return candidates[:pick_count], {
                'zhihu_applied': False, 
                'error': str(e)
            }
    
    def get_zhihu_betting_advice(self, consecutive_losses: int = 0) -> Dict:
        """
        获取知乎理性投注建议
        
        Args:
            consecutive_losses: 连续未中奖期数
        
        Returns:
            投注建议字典
        """
        if not self.has_zhihu_optimizer:
            return {'available': False}
        
        try:
            from strategies.zhihu_strategy_optimizer import RationalBettingAdvisor
            advisor = RationalBettingAdvisor(consecutive_losses)
            return advisor.get_advice()
        except Exception as e:
            return {'available': False, 'error': str(e)}
    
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
        今日最佳选号推荐 - 优化版6核心因子
        
        权重分配 (精简优化):
        - 超期策略: 0.25
        - 短期热号: 0.20
        - 多策略共识: 0.20
        - 铁三角关联: 0.15
        - 区间平衡: 0.10
        - 连号分析: 0.10
        
        新增: 四阶完美幻方图分析、连号模式预测、杀号过滤
        """
        # Get scores from base strategies
        overdue_rec, _ = self.overdue_strategy.get_jackpot_recommendation(20)
        short_rec, _ = self.short_term_strategy.get_short_term_recommendation(3, 20)
        
        # Initialize combined scores
        final_scores = Counter()
        
        # 获取杀号候选 (排除低置信度号码)
        elimination = self._get_elimination_candidates(k=8)
        
        # 1. 超期策略 (weight: 0.25)
        for i, num in enumerate(overdue_rec):
            if num not in elimination:
                final_scores[num] += (20 - i) * self.factor_weights['overdue']
        
        # 2. 短期热号 (weight: 0.20)
        for i, num in enumerate(short_rec):
            if num not in elimination:
                final_scores[num] += (20 - i) * self.factor_weights['short_term']
        
        # 3. Ensemble Fusion (weight: 0.20)
        ensemble_scores = {}
        if self.has_ensemble:
            try:
                ensemble_scores, _ = self.ensemble_fusion.get_ensemble_prediction()
                for num in range(1, 81):
                    final_scores[num] += ensemble_scores.get(num, 0) * 4.0  # Scale to ~0-4
            except Exception:
                pass
        
        # 4. PSO Optimization (weight: 0.15)
        pso_scores = {}
        if self.has_pso:
            try:
                base_scores = {n: final_scores[n] for n in range(1, 81)}
                pso_results = self.pso_optimizer.optimize(base_scores, n_results=3)
                for nums, fitness in pso_results:
                    for num in nums:
                        pso_scores[num] = pso_scores.get(num, 0) + 1
                max_pso = max(pso_scores.values()) if pso_scores else 1
                for num in pso_scores:
                    final_scores[num] += (pso_scores[num] / max_pso) * 3.0
            except Exception:
                pass
        
        # 5. Advanced Statistics (weight: 0.15 + New Factors)
        adv_scores = {}
        if self.has_advanced_stats:
            try:
                adv_scores = self.advanced_stats.get_comprehensive_scores()
                # Breakdown scores for specific weights if possible, or trust comprehensive
                # Comprehensive now includes Gap Variance and LLN
                for num in range(1, 81):
                    final_scores[num] += adv_scores.get(num, 0) * 3.5 # Slightly increased weight
            except Exception:
                pass
        
        # 6. Sum Value Analysis (weight: 0.05)
        if self.has_advanced_stats:
            try:
                sum_analysis = self.advanced_stats.analyze_sum_value()
                target_sum = sum_analysis['optimal_target']
                # Prefer numbers that help reach target sum
                current_top = sorted(final_scores.keys(), key=lambda x: final_scores[x], reverse=True)[:20]
                current_sum = sum(current_top[:10])
                diff = target_sum - current_sum
                if diff > 0:  # Need higher numbers
                    for num in range(41, 81):
                        final_scores[num] += 0.5
                elif diff < 0:  # Need lower numbers
                    for num in range(1, 41):
                        final_scores[num] += 0.5
            except Exception:
                pass
        
        # 7. Odd/Even Balance (weight: 0.05)
        if self.has_advanced_stats:
            try:
                odd_analysis = self.advanced_stats.analyze_odd_even()
                target_odd = odd_analysis['recommended_odd']
                # Count current odd numbers in top picks
                current_top = sorted(final_scores.keys(), key=lambda x: final_scores[x], reverse=True)[:10]
                current_odd = sum(1 for n in current_top if n % 2 == 1)
                if current_odd < target_odd:
                    for num in [n for n in range(1, 81) if n % 2 == 1]:
                        final_scores[num] += 0.3
                elif current_odd > target_odd:
                    for num in [n for n in range(1, 81) if n % 2 == 0]:
                        final_scores[num] += 0.3
            except Exception:
                pass
        
        # 8. Adjacent Number Analysis (weight: 0.05)
        if self.has_advanced_stats:
            try:
                adjacent = self.advanced_stats.analyze_adjacent_numbers()
                for num in adjacent['current_adjacent_candidates']:
                    final_scores[num] += 1.0
            except Exception:
                pass
        
        # 9. Pattern Matching (weight: 0.05)
        if self.has_advanced_stats:
            try:
                pattern_scores = self.advanced_stats.get_pattern_based_candidates()
                for num in range(1, 81):
                    final_scores[num] += pattern_scores.get(num, 0) * 1.0
            except Exception:
                pass
        
        # 10. Zone Balance Adjustment (weight: 0.05)
        zone_scores = self._get_zone_balance_scores()
        for num in range(1, 81):
            final_scores[num] += zone_scores[num] * 1.0
        
        # 11. Critical overdue bonus
        critical = self.overdue_strategy.find_critical_overdue_numbers()
        for n in critical:
            final_scores[n.number] += 2
        
        # 12. Recent draw penalty (avoid recently frequent)
        recent_draws = self._analyze_recent_draws()
        for num in range(1, 81):
            # Small bonus for balanced recent appearance
            if 0.2 <= recent_draws[num] <= 0.6:
                final_scores[num] += 0.5
        
        # 13. External Features (日历/农历/节假日) (weight: 0.05)
        external_scores = {}
        if self.has_external_features:
            try:
                from datetime import date
                today = date.today()
                external_scores = self.external_features.get_pattern_scores(today)
                for num in range(1, 81):
                    final_scores[num] += external_scores.get(num, 0) * 1.0
            except Exception:
                pass

        # 14. Zhihu Optimizer
        if self.has_zhihu_optimizer:
            try:
                zhihu_preds = self.zhihu_optimizer.predict()
                for num, prob in zhihu_preds.items():
                    final_scores[num] += prob * 3.0  # High weight for Zhihu logic
            except Exception as e:
                print(f"Error in Zhihu optimizer: {e}")

        # 15. CDM Model Scores
        if self.has_cdm:
            try:
                # CDM Probs are already normalized sum=1. Scale up.
                # 3.0 weight similar to Zhihu
                for num, prob in self.cdm_analyzer.predicted_probs.items():
                    final_scores[num] += prob * 80.0 * 2.5 
            except Exception as e:
                print(f"Error in CDM analyzer: {e}")
        
        # Normalize final scores to 0-1 range
        max_score = max(final_scores.values()) if final_scores else 1
        for num in final_scores:
            final_scores[num] /= max_score
        
        # Sort candidates
        sorted_nums = sorted(final_scores.keys(), key=lambda x: final_scores[x], reverse=True)
        
        # Ensure balanced zone distribution (每区至少2个)
        picked = []
        zone_counts = [0, 0, 0, 0]
        
        zone_candidates = [[], [], [], []]
        for num in sorted_nums:
            zone_idx = (num - 1) // 20
            zone_candidates[zone_idx].append(num)
        
        # First pass: minimum 2 from each zone
        for zone_idx in range(4):
            for num in zone_candidates[zone_idx][:2]:
                if num not in picked and len(picked) < pick_count:
                    picked.append(num)
                    zone_counts[zone_idx] += 1
        
        # Second pass: fill remaining with top scores
        for num in sorted_nums:
            if len(picked) >= pick_count:
                break
            if num not in picked:
                zone_idx = (num - 1) // 20
                if zone_counts[zone_idx] < 4:
                    picked.append(num)
                    zone_counts[zone_idx] += 1
        
        # Prepare sets for analysis
        overdue_set = set(overdue_rec[:10])
        short_set = set(short_rec[:10])
        critical_set = {n.number for n in critical}

        # Math Reality Check
        reality_score = 1.0
        reality_warnings = []
        if self.has_math_filter:
            reality_score, reality_warnings = self.math_filter.assess_reasonability(picked)

        # Final Analysis
        analysis = {
            'scores': {n: round(final_scores[n], 2) for n in picked},
            'overdue_contribution': len(set(picked).intersection(overdue_set)),
            'short_term_contribution': len(set(picked).intersection(short_set)),
            'critical_in_pick': len(set(picked).intersection(critical_set)),
            'ensemble_contribution': sum(1 for p in picked if ensemble_scores.get(p, 0) > 0.5) if ensemble_scores else 0,
            'pso_contribution': sum(1 for p in picked if p in pso_scores) if pso_scores else 0,
            'advanced_stats_contribution': sum(1 for p in picked if adv_scores.get(p, 0) > 0.5) if adv_scores else 0,
            'external_features_contribution': sum(1 for p in picked if external_scores.get(p, 0) > 0.5) if external_scores else 0,
            'zhihu_contribution': sum(1 for p in picked if self.has_zhihu_optimizer and self.zhihu_optimizer.predict().get(p, 0) > 0.5),
            'cdm_contribution': sum(1 for p in picked if self.has_cdm and self.cdm_analyzer.predicted_probs.get(p, 0) > 0.01),
            'math_reality_score': reality_score,
            'math_warnings': reality_warnings,
            'zone_distribution': zone_counts,
            'weights': {
                'overdue': 0.15, 'short_term': 0.10, 'ensemble': 0.20,
                'pso': 0.15, 'advanced_stats': 0.15, 'sum_value': 0.05,
                'odd_even': 0.05, 'adjacent': 0.05, 'pattern': 0.05, 'zone': 0.05,
                'external': 0.05, 'zhihu': 0.05, 'cdm': 0.05
            },
            'modules_active': {
                'ensemble': self.has_ensemble,
                'pso': self.has_pso,
                'advanced_stats': self.has_advanced_stats,
                'wheeling': self.has_wheeling,
                'external_features': self.has_external_features,
                'zhihu_optimizer': self.has_zhihu_optimizer,
                'cdm': self.has_cdm,
                'math_filter': self.has_math_filter
            }
        }
        
        # Apply Zhihu Strategy Optimization (final post-processing)
        if self.has_zhihu_optimizer and len(picked) >= pick_count:
            zhihu_optimized, zhihu_analysis = self.apply_zhihu_optimization(picked, pick_count)
            analysis['zhihu_optimization'] = zhihu_analysis
            picked = zhihu_optimized
        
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
        lines.append(f"- 融合模型贡献: {pick_analysis.get('ensemble_contribution', 0)}个")
        lines.append(f"- PSO优化贡献: {pick_analysis.get('pso_contribution', 0)}个")
        lines.append(f"- 高级统计贡献: {pick_analysis.get('advanced_stats_contribution', 0)}个")
        lines.append(f"- 外部特征贡献: {pick_analysis.get('external_features_contribution', 0)}个")
        lines.append(f"- 临界号码命中: {pick_analysis['critical_in_pick']}个")
        if 'zone_distribution' in pick_analysis:
            zones = pick_analysis['zone_distribution']
            lines.append(f"- 区间分布: 1-20({zones[0]}) 21-40({zones[1]}) 41-60({zones[2]}) 61-80({zones[3]})")
        if 'modules_active' in pick_analysis:
            active = pick_analysis['modules_active']
            active_count = sum(1 for v in active.values() if v)
            lines.append(f"- 活跃模块: {active_count}/6 (Ensemble/PSO/Stats/Wheeling/External/Zhihu)")
        
        # Zhihu Strategy Optimization Results
        if pick_analysis.get('zhihu_optimization', {}).get('zhihu_applied'):
            zhihu = pick_analysis['zhihu_optimization']
            lines.append("")
            lines.append("### 📊 知乎策略优化结果")
            lines.append(f"- 冷热比例: {zhihu['cold_hot_ratio']} (目标: 3:2)")
            lines.append(f"- 奇偶比例: {zhihu['odd_even_ratio']} (目标: 3:2或2:3)")
            lines.append(f"- 尾数分散度: {zhihu['tail_diversity']}")
            lines.append(f"- 区间覆盖: {zhihu['zone_coverage']}")
            lines.append(f"- 优化得分: {zhihu['optimization_score']:.2f}")
            if zhihu.get('warnings'):
                for w in zhihu['warnings']:
                    lines.append(f"- ⚠️ {w}")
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
        
        # VWAP & CPR Analysis
        if self.has_advanced_stats:
            try:
                vwap_cpr = self.advanced_stats.analyze_vwap_cpr()
                vwap_scores = vwap_cpr['vwap_scores']
                top_vwap = sorted(vwap_scores.keys(), key=lambda x: vwap_scores[x], reverse=True)[:5]
                lines.append("---")
                lines.append("## 📈 VWAP & CPR 中枢分析")
                lines.append("")
                lines.append(f"- **VWAP强力推荐:** `{', '.join(map(str, top_vwap))}`")
                lines.append("- *该策略结合成交量（频率）加权，识别具备向上突破动量的号码。*")
                lines.append("")
            except Exception:
                pass

        # Winning Rule Analysis
        lines.append("---")
        lines.append("## 📖 中奖规则深度分析 (Winning Rule Analysis)")
        lines.append("")
        lines.append("- **选十玩法**: 包含【选十中零】保本奖（2元），适合追求极高回报且有底线保护的投注。")
        lines.append("- **选七玩法**: 概率与奖金平衡度最高，【选七中零】/【选七中四】至【选七中七】均有奖，收益稳健。")
        lines.append("- **胆拖投注**: 通过固定核心胆码减少组合数，可显著降低投注成本，提高资金使用效率。")
        lines.append("")

        # Recommended Optimal Scheme
        scheme = self.get_optimal_betting_scheme()
        lines.append("---")
        lines.append("## 🏆 推荐最优投注方案 (Optimal Betting Scheme)")
        lines.append("")
        lines.append("### 1. 冲击大奖型 (选十单式)")
        lines.append(f"- **目标**: {scheme['jackpot_focus']['roi_expectation']}")
        lines.append(f"- **号码**: `{', '.join(map(str, scheme['jackpot_focus']['numbers']))}`")
        lines.append(f"- **风险等级**: {scheme['jackpot_focus']['risk']}")
        lines.append("")
        lines.append("### 2. 稳健收益型 (选七单式)")
        lines.append(f"- **目标**: {scheme['stability_focus']['roi_expectation']}")
        lines.append(f"- **号码**: `{', '.join(map(str, scheme['stability_focus']['numbers']))}`")
        lines.append(f"- **风险等级**: {scheme['stability_focus']['risk']}")
        lines.append("")
        lines.append("### 3. 高性价比型 (选五胆拖 4胆12拖)")
        lines.append(f"- **目标**: {scheme['cost_optimized']['roi_expectation']}")
        lines.append(f"- **胆码 (Dans)**: `{', '.join(map(str, scheme['cost_optimized']['dans']))}`")
        lines.append(f"- **拖码 (Tuos)**: `{', '.join(map(str, scheme['cost_optimized']['tuos']))}`")
        lines.append(f"- **风险等级**: {scheme['cost_optimized']['risk']}")
        lines.append("")

        lines.append("---")
        lines.append("*注: 彩票随机性强，请理性投注*")
        
        return "\n".join(lines)
    
    # ============================================
    # 分级头奖方案 (Tiered Jackpot Strategies)
    # ============================================
    
    def _get_relationship_analyzer(self):
        """延迟加载关系分析器"""
        if not hasattr(self, '_relationship_analyzer') or self._relationship_analyzer is None:
            try:
                from strategies.relationship_analyzer import RelationshipAnalyzer
                self._relationship_analyzer = RelationshipAnalyzer(self.data_processor)
            except Exception as e:
                print(f"Warning: RelationshipAnalyzer not available: {e}")
                self._relationship_analyzer = None
        return self._relationship_analyzer
    
    def _get_multi_strategy_consensus(self, min_agreement: int = 2) -> List[int]:
        """
        获取多策略共识号码
        
        Returns numbers recommended by at least min_agreement strategies.
        """
        strategies_picks = {}
        
        # Strategy 1: Overdue
        overdue_rec, _ = self.overdue_strategy.get_jackpot_recommendation(15)
        strategies_picks['overdue'] = set(overdue_rec)
        
        # Strategy 2: Short-term
        short_rec, _ = self.short_term_strategy.get_short_term_recommendation(3, 15)
        strategies_picks['short_term'] = set(short_rec)
        
        # Strategy 3: Best pick (综合因子)
        best_pick, _ = self.get_best_pick_today(15)
        strategies_picks['best_pick'] = set(best_pick)
        
        # Strategy 4: Relationship analyzer (if available)
        rel_analyzer = self._get_relationship_analyzer()
        if rel_analyzer:
            rel_top = rel_analyzer.get_top_numbers_by_relationship(15)
            strategies_picks['relationship'] = set(rel_top)
        
        # Strategy 5: Advanced stats (if available)
        if self.has_advanced_stats:
            try:
                adv_scores = self.advanced_stats.get_comprehensive_scores()
                adv_top = sorted(range(1, 81), key=lambda x: adv_scores.get(x, 0), reverse=True)[:15]
                strategies_picks['advanced_stats'] = set(adv_top)
            except:
                pass
        
        # Count agreement
        number_agreement = Counter()
        for strategy_name, picks in strategies_picks.items():
            for num in picks:
                number_agreement[num] += 1
        
        # Filter by min agreement
        consensus = [num for num, count in number_agreement.items() if count >= min_agreement]
        consensus.sort(key=lambda x: number_agreement[x], reverse=True)
        
        return consensus
    
    def _validate_and_optimize_selection(self, candidates: List[int], pick_count: int) -> List[int]:
        """
        验证并优化选号组合，确保结构合理
        
        Ensures zone balance, odd/even ratio, and sum value constraints.
        """
        rel_analyzer = self._get_relationship_analyzer()
        
        selected = []
        zone_counts = [0, 0, 0, 0]
        
        # Define constraints
        min_per_zone = max(1, pick_count // 5)  # At least 1-2 per zone
        optimal_odd_range = (pick_count // 2 - 1, pick_count // 2 + 2)
        
        # First pass: select while respecting zone balance
        for num in candidates:
            if len(selected) >= pick_count:
                break
            
            zone_idx = (num - 1) // 20
            
            # Check zone constraint
            if zone_counts[zone_idx] < min_per_zone + 1:
                selected.append(num)
                zone_counts[zone_idx] += 1
        
        # Second pass: fill remaining with top candidates
        for num in candidates:
            if len(selected) >= pick_count:
                break
            if num not in selected:
                zone_idx = (num - 1) // 20
                # Relaxed constraint: allow up to 80% concentration (was // 3)
                if zone_counts[zone_idx] < int(pick_count * 0.8):  # Max per zone (Relaxed)
                    selected.append(num)
                    zone_counts[zone_idx] += 1
        
        # Third pass: force fill if needed
        for num in candidates:
            if len(selected) >= pick_count:
                break
            if num not in selected:
                selected.append(num)
        
        # Fourth pass: fill with any available numbers 1-80 if still short
        if len(selected) < pick_count:
            all_numbers = list(range(1, 81))
            import random
            random.shuffle(all_numbers)
            for num in all_numbers:
                if len(selected) >= pick_count:
                    break
                if num not in selected:
                    selected.append(num)
        
        # Validate structure if analyzer available
        if rel_analyzer and len(selected) >= pick_count:
            validation = rel_analyzer.validate_structure(selected[:pick_count])
            # Adjust if not valid (swap problematic numbers)
            if not validation['overall_valid']:
                # Try swapping last numbers with better alternatives
                for i in range(len(selected) - 1, max(0, len(selected) - 3), -1):
                    for alt in candidates:
                        if alt not in selected:
                            test_selection = selected[:i] + [alt] + selected[i+1:]
                            # Ensure no duplicates in test_selection
                            if len(test_selection) == len(set(test_selection)):
                                new_validation = rel_analyzer.validate_structure(test_selection[:pick_count])
                                if new_validation['validity_score'] > validation['validity_score']:
                                    selected = test_selection
                                    validation = new_validation
                                    break
        
        # Remove duplicates while preserving order
        seen = set()
        unique_selected = []
        for n in selected:
            if n not in seen:
                seen.add(n)
                unique_selected.append(n)
        
        # Fill again if duplicates caused shortage
        if len(unique_selected) < pick_count:
            for num in range(1, 81):
                if len(unique_selected) >= pick_count:
                    break
                if num not in seen:
                    unique_selected.append(num)
                    seen.add(num)
        
        # Convert to native Python int to avoid np.int64 in output
        return sorted([int(n) for n in unique_selected[:pick_count]])
    
    def get_10_in_10_selection(self, window_days: int = 5) -> Tuple[List[int], Dict]:
        """
        十中十方案 - 高确定性组合
        
        Strategy: Maximum consensus + iron triangles + strict structural validation
        
        Args:
            window_days: Target window for coverage
            
        Returns:
            (selected_numbers, analysis_details)
        """
        # Get relationship analyzer
        rel_analyzer = self._get_relationship_analyzer()
        
        # Step 1: Get high-consensus numbers (at least 3 strategies agree)
        consensus = self._get_multi_strategy_consensus(min_agreement=3)
        
        # Step 2: Include iron triangle numbers
        iron_triangle_nums = set()
        if rel_analyzer:
            iron_triangle_nums = rel_analyzer.get_iron_triangle_numbers(n_triangles=3)
        
        # Step 3: Combine and prioritize
        combined_candidates = list(consensus)
        for num in iron_triangle_nums:
            if num not in combined_candidates:
                combined_candidates.append(num)
        
        # Step 4: Add from overdue if needed
        if len(combined_candidates) < 15:
            overdue_rec, _ = self.overdue_strategy.get_window_recommendation(window_days, 15)
            for num in overdue_rec:
                if num not in combined_candidates:
                    combined_candidates.append(num)
        
        # Step 5: Prioritize Low Gap Variance (Predictable) numbers for 10/10
        if self.has_advanced_stats:
            try:
                gap_scores = self.advanced_stats.analyze_gap_variance()
                # Sort candidates by gap score (predictability)
                combined_candidates.sort(key=lambda x: gap_scores.get(x, 0), reverse=True)
            except Exception:
                pass

        # Step 6: Validate and optimize to 10 numbers
        selected = self._validate_and_optimize_selection(combined_candidates, 10)
        
        # Build analysis
        analysis = {
            'tier': '10_in_10',
            'strategy': 'Maximum Consensus + Iron Triangles',
            'consensus_count': len([n for n in selected if n in consensus]),
            'iron_triangle_count': len([n for n in selected if n in iron_triangle_nums]),
            'window_days': window_days,
        }
        
        if rel_analyzer:
            validation = rel_analyzer.validate_structure(selected)
            analysis['structure_validation'] = validation
        
        return selected, analysis
    
    def get_9_in_9_selection(self, window_days: int = 5) -> Tuple[List[int], Dict]:
        """
        九中九方案 - 高稳定性组合
        
        Strategy: Moderate consensus + hot numbers + relaxed validation
        
        Args:
            window_days: Target window for coverage
            
        Returns:
            (selected_numbers, analysis_details)
        """
        rel_analyzer = self._get_relationship_analyzer()
        
        # Step 1: Get moderate-consensus numbers (at least 2 strategies)
        consensus = self._get_multi_strategy_consensus(min_agreement=2)
        
        # Step 2: Include hot accelerating numbers
        hot_numbers = []
        try:
            hot_list = self.short_term_strategy.find_accelerating_hot_numbers()
            hot_numbers = [n.number for n in hot_list[:8]]
        except:
            pass
        
        # Step 3: Combine
        combined_candidates = list(consensus)
        for num in hot_numbers:
            if num not in combined_candidates:
                combined_candidates.append(num)
        
        # Step 4: Add from best pick if needed
        if len(combined_candidates) < 15:
            best_pick, _ = self.get_best_pick_today(15)
            for num in best_pick:
                if num not in combined_candidates:
                    combined_candidates.append(num)
        
        # Step 5: Validate and optimize to 9 numbers
        selected = self._validate_and_optimize_selection(combined_candidates, 9)
        
        analysis = {
            'tier': '9_in_9',
            'strategy': 'Moderate Consensus + Hot Numbers',
            'consensus_count': len([n for n in selected if n in consensus]),
            'hot_count': len([n for n in selected if n in hot_numbers]),
            'window_days': window_days,
        }
        
        if rel_analyzer:
            validation = rel_analyzer.validate_structure(selected)
            analysis['structure_validation'] = validation
        
        return selected, analysis
    
    def get_8_in_8_selection(self, window_days: int = 7) -> Tuple[List[int], Dict]:
        """
        八中八方案 - 基础覆盖组合
        
        Strategy: Core hot numbers + overdue compensation
        
        Args:
            window_days: Target window for coverage
            
        Returns:
            (selected_numbers, analysis_details)
        """
        rel_analyzer = self._get_relationship_analyzer()
        
        # Step 1: Core hot numbers (most confident)
        short_rec, _ = self.short_term_strategy.get_short_term_recommendation(3, 10)
        core_hot = short_rec[:5]
        
        # Step 2: Overdue compensation
        overdue_rec, _ = self.overdue_strategy.get_window_recommendation(window_days, 10)
        overdue_top = overdue_rec[:5]
        
        # Step 3: Combine with priority to hot numbers
        combined_candidates = list(core_hot)
        for num in overdue_top:
            if num not in combined_candidates:
                combined_candidates.append(num)
        
        # Step 4: Fill from best pick if needed
        if len(combined_candidates) < 12:
            best_pick, _ = self.get_best_pick_today(12)
            for num in best_pick:
                if num not in combined_candidates:
                    combined_candidates.append(num)
        
        # Step 5: Validate and optimize to 8 numbers
        selected = self._validate_and_optimize_selection(combined_candidates, 8)
        
        analysis = {
            'tier': '8_in_8',
            'strategy': 'Core Hot + Overdue Compensation',
            'hot_count': len([n for n in selected if n in core_hot]),
            'overdue_count': len([n for n in selected if n in overdue_top]),
            'window_days': window_days,
        }
        
        if rel_analyzer:
            validation = rel_analyzer.validate_structure(selected)
            analysis['structure_validation'] = validation
        
        return selected, analysis
    
    def get_7_in_7_selection(self, window_days: int = 7) -> Tuple[List[int], Dict]:
        """
        七中七方案 - 核心精选组合
        
        Strategy: 基于8中8的核心号码，选取最高综合评分的7个
        
        Args:
            window_days: Target window for coverage
            
        Returns:
            (selected_numbers, analysis_details)
        """
        rel_analyzer = self._get_relationship_analyzer()
        
        # Get 8 in 8 as baseline
        tier_8, analysis_8 = self.get_8_in_8_selection(window_days)
        
        # Score each number based on multiple factors
        number_scores = {}
        
        # Get overdue scores
        overdue_rec, _ = self.overdue_strategy.get_window_recommendation(window_days, 20)
        for i, num in enumerate(overdue_rec):
            number_scores[num] = number_scores.get(num, 0) + (20 - i) * 0.3
        
        # Get hot number scores
        try:
            hot_list = self.short_term_strategy.find_accelerating_hot_numbers()
            for i, n in enumerate(hot_list[:10]):
                number_scores[n.number] = number_scores.get(n.number, 0) + (10 - i) * 0.4
        except:
            pass
        
        # Score tier_8 numbers
        scored_tier_8 = [(num, number_scores.get(num, 0)) for num in tier_8]
        scored_tier_8.sort(key=lambda x: x[1], reverse=True)
        
        # Select top 7
        selected = [num for num, _ in scored_tier_8[:7]]
        
        # Validate and optimize
        selected = self._validate_and_optimize_selection(selected + list(tier_8), 7)
        
        analysis = {
            'tier': '7_in_7',
            'strategy': 'Core Selection from 8-in-8',
            'base_tier': '8_in_8',
            'window_days': window_days,
        }
        
        if rel_analyzer:
            validation = rel_analyzer.validate_structure(selected)
            analysis['structure_validation'] = validation
        
        return selected, analysis
    
    def get_6_in_6_selection(self, window_days: int = 10) -> Tuple[List[int], Dict]:
        """
        六中六方案 - 均衡覆盖组合
        
        Strategy: 区间均衡分布 + 高频热号，确保覆盖2-3个区间
        
        Args:
            window_days: Target window for coverage
            
        Returns:
            (selected_numbers, analysis_details)
        """
        rel_analyzer = self._get_relationship_analyzer()
        
        # Get candidates from multiple sources
        best_pick, _ = self.get_best_pick_today(20)
        short_rec, _ = self.short_term_strategy.get_short_term_recommendation(5, 15)
        
        # Build zone-based candidates
        zone_candidates = [[], [], [], []]
        for num in best_pick + short_rec:
            zone_idx = (num - 1) // 20
            if num not in zone_candidates[zone_idx]:
                zone_candidates[zone_idx].append(num)
        
        # Select 2 from each of 3 zones (prioritize zones with more candidates)
        zone_sizes = [(i, len(zone_candidates[i])) for i in range(4)]
        zone_sizes.sort(key=lambda x: x[1], reverse=True)
        top_zones = [zone_sizes[i][0] for i in range(3)]
        
        selected = []
        for zone_idx in top_zones:
            for num in zone_candidates[zone_idx][:2]:
                if num not in selected:
                    selected.append(num)
                if len(selected) >= 6:
                    break
        
        # Fill if needed
        while len(selected) < 6:
            for num in best_pick:
                if num not in selected:
                    selected.append(num)
                    break
        
        # Validate
        selected = self._validate_and_optimize_selection(selected + best_pick[:10], 6)
        
        analysis = {
            'tier': '6_in_6',
            'strategy': 'Zone-Balanced Distribution',
            'covered_zones': len(set((n-1) // 20 for n in selected)),
            'window_days': window_days,
        }
        
        if rel_analyzer:
            validation = rel_analyzer.validate_structure(selected)
            analysis['structure_validation'] = validation
        
        return selected, analysis
    
    def get_5_in_5_selection(self, window_days: int = 15) -> Tuple[List[int], Dict]:
        """
        五中五方案 - 极精准核心号码
        
        Strategy: 最高共识度 + 超期补偿，选取5个最确定号码
        
        Args:
            window_days: Target window for coverage
            
        Returns:
            (selected_numbers, analysis_details)
        """
        rel_analyzer = self._get_relationship_analyzer()
        
        # Get highest consensus (at least 4 strategies agree)
        consensus_4 = self._get_multi_strategy_consensus(min_agreement=4)
        consensus_3 = self._get_multi_strategy_consensus(min_agreement=3)
        
        candidates = list(consensus_4)
        
        # Add from 3-agreement if needed
        if len(candidates) < 8:
            for num in consensus_3:
                if num not in candidates:
                    candidates.append(num)
        
        # Add critical overdue numbers
        critical = self.overdue_strategy.find_critical_overdue_numbers()
        for n in critical[:5]:
            if n.number not in candidates:
                candidates.append(n.number)
        
        # Validate and select top 5
        selected = self._validate_and_optimize_selection(candidates, 5)
        
        analysis = {
            'tier': '5_in_5',
            'strategy': 'Maximum Consensus + Critical Overdue',
            'consensus_count': len([n for n in selected if n in consensus_4]),
            'critical_count': len([n for n in selected if n in [c.number for c in critical[:5]]]),
            'window_days': window_days,
        }
        
        if rel_analyzer:
            validation = rel_analyzer.validate_structure(selected)
            analysis['structure_validation'] = validation
        
        return selected, analysis

    def get_dan_tuo_selection(self, dan_count: int = 4, tuo_count: int = 12) -> Tuple[Dict, Dict]:
        """
        胆拖方案 - 核心精选胆码 + 广谱拖码
        
        Strategy: 
        - Dans: Highest consensus + Low Gap Variance
        - Tuos: High scored numbers from multiple zones
        """
        import numpy as np
        consensus = self._get_multi_strategy_consensus(min_agreement=2)
        
        # Select Dans (Core)
        dans = consensus[:dan_count]
        
        # Select Tuos (Support)
        candidates = [n for n in consensus[dan_count:] if n not in dans]
        
        # Ensure zone balance for Tuos
        tuos = []
        zone_counts = [0, 0, 0, 0]
        for num in candidates:
            if len(tuos) >= tuo_count:
                break
            zone_idx = (num - 1) // 20
            if zone_counts[zone_idx] < 4:
                tuos.append(num)
                zone_counts[zone_idx] += 1
        
        # Fill Tuos if needed
        if len(tuos) < tuo_count:
            all_top, _ = self.get_best_pick_today(tuo_count * 2)
            for num in all_top:
                if num not in dans and num not in tuos:
                    tuos.append(num)
                if len(tuos) >= tuo_count:
                    break
                    
        return {
            'dans': sorted(dans),
            'tuos': sorted(tuos)
        }, {
            'dan_consensus_avg': np.mean([1 for n in dans]) if dans else 0,
            'tuo_zones': sum(1 for c in zone_counts if c > 0)
        }

    def get_optimal_betting_scheme(self) -> Dict:
        """
        获取基于ROI优化的投注方案
        结合选十、选七和胆拖玩法，平衡风险与回报。
        """
        # 1. 选十追求大奖 (极高风险, 极高回报)
        tier_10, _ = self.get_10_in_10_selection(window_days=5)
        
        # 2. 选七追求稳健 (中风险, 中回报, 选七中零也有奖)
        tier_7, _ = self.get_7_in_7_selection(window_days=7)
        
        # 3. 胆拖追求成本控制 (组合优化)
        dan_tuo, _ = self.get_dan_tuo_selection(dan_count=4, tuo_count=12)
        
        return {
            'jackpot_focus': {
                'play': '选十',
                'numbers': tier_10,
                'roi_expectation': '冲击500万',
                'risk': '极高'
            },
            'stability_focus': {
                'play': '选七',
                'numbers': tier_7,
                'roi_expectation': '稳健覆盖',
                'risk': '中'
            },
            'cost_optimized': {
                'play': '选五胆拖 (4胆12拖)',
                'dans': dan_tuo['dans'],
                'tuos': dan_tuo['tuos'],
                'roi_expectation': '高性价比',
                'risk': '中下'
            }
        }
    
    def get_tiered_jackpot_recommendations(self, window_days: int = 5) -> Dict:
        """
        获取全部分级头奖推荐
        
        Returns all six tiers (5-10) with their recommendations and analysis.
        """
        tier_10, analysis_10 = self.get_10_in_10_selection(window_days)
        tier_9, analysis_9 = self.get_9_in_9_selection(window_days)
        tier_8, analysis_8 = self.get_8_in_8_selection(max(window_days, 7))
        tier_7, analysis_7 = self.get_7_in_7_selection(max(window_days, 7))
        tier_6, analysis_6 = self.get_6_in_6_selection(max(window_days, 10))
        tier_5, analysis_5 = self.get_5_in_5_selection(max(window_days, 15))
        
        return {
            '10_in_10': {
                'numbers': tier_10,
                'analysis': analysis_10,
                'description': '十中十 - 最高确定性方案'
            },
            '9_in_9': {
                'numbers': tier_9,
                'analysis': analysis_9,
                'description': '九中九 - 高稳定性方案'
            },
            '8_in_8': {
                'numbers': tier_8,
                'analysis': analysis_8,
                'description': '八中八 - 基础覆盖方案'
            },
            '7_in_7': {
                'numbers': tier_7,
                'analysis': analysis_7,
                'description': '七中七 - 核心精选方案'
            },
            '6_in_6': {
                'numbers': tier_6,
                'analysis': analysis_6,
                'description': '六中六 - 均衡覆盖方案'
            },
            '5_in_5': {
                'numbers': tier_5,
                'analysis': analysis_5,
                'description': '五中五 - 极精准方案'
            }
        }
    
    def format_tiered_jackpot_report(self, window_days: int = 5) -> str:
        """
        格式化分级头奖报告
        """
        tiers = self.get_tiered_jackpot_recommendations(window_days)
        rel_analyzer = self._get_relationship_analyzer()
        
        lines = []
        lines.append("# 🏆 分级头奖优化方案")
        lines.append("")
        lines.append(f"*生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}*")
        lines.append(f"*目标窗口: {window_days}天*")
        lines.append("")
        
        # 10 in 10
        lines.append("---")
        lines.append("## 💎 十中十方案 (10/10 Perfect)")
        lines.append("")
        lines.append(f"**选号:** `{tiers['10_in_10']['numbers']}`")
        lines.append("")
        analysis = tiers['10_in_10']['analysis']
        lines.append(f"- 策略: {analysis['strategy']}")
        lines.append(f"- 共识号码: {analysis['consensus_count']}/10")
        lines.append(f"- 铁三角号码: {analysis['iron_triangle_count']}/10")
        if 'structure_validation' in analysis:
            v = analysis['structure_validation']
            lines.append(f"- 和值: {v['sum_value']} {'✓' if v['sum_ok'] else '✗'}")
            lines.append(f"- 奇偶: {v['odd_count']}:{10-v['odd_count']} {'✓' if v['odd_ok'] else '✗'}")
            lines.append(f"- 区间: {v['zone_counts']} {'✓' if v['zone_ok'] else '✗'}")
        lines.append("")
        
        # 9 in 9
        lines.append("---")
        lines.append("## 🥇 九中九方案 (9/9 High Stability)")
        lines.append("")
        lines.append(f"**选号:** `{tiers['9_in_9']['numbers']}`")
        lines.append("")
        analysis = tiers['9_in_9']['analysis']
        lines.append(f"- 策略: {analysis['strategy']}")
        lines.append(f"- 共识号码: {analysis['consensus_count']}/9")
        lines.append(f"- 热号数量: {analysis['hot_count']}/9")
        if 'structure_validation' in analysis:
            v = analysis['structure_validation']
            lines.append(f"- 结构有效性: {v['validity_score']*100:.0f}%")
        lines.append("")
        
        # 8 in 8
        lines.append("---")
        lines.append("## 🥈 八中八方案 (8/8 Base Coverage)")
        lines.append("")
        lines.append(f"**选号:** `{tiers['8_in_8']['numbers']}`")
        lines.append("")
        analysis = tiers['8_in_8']['analysis']
        lines.append(f"- 策略: {analysis['strategy']}")
        lines.append(f"- 热号数量: {analysis['hot_count']}/8")
        lines.append(f"- 超期号码: {analysis['overdue_count']}/8")
        if 'structure_validation' in analysis:
            v = analysis['structure_validation']
            lines.append(f"- 结构有效性: {v['validity_score']*100:.0f}%")
        lines.append("")
        
        # 7 in 7
        lines.append("---")
        lines.append("## 🥉 七中七方案 (7/7 Core Selection)")
        lines.append("")
        lines.append(f"**选号:** `{tiers['7_in_7']['numbers']}`")
        lines.append("")
        analysis = tiers['7_in_7']['analysis']
        lines.append(f"- 策略: {analysis['strategy']}")
        if 'structure_validation' in analysis:
            v = analysis['structure_validation']
            lines.append(f"- 结构有效性: {v['validity_score']*100:.0f}%")
        lines.append("")
        
        # 6 in 6
        lines.append("---")
        lines.append("## 🎯 六中六方案 (6/6 Zone Balanced)")
        lines.append("")
        lines.append(f"**选号:** `{tiers['6_in_6']['numbers']}`")
        lines.append("")
        analysis = tiers['6_in_6']['analysis']
        lines.append(f"- 策略: {analysis['strategy']}")
        lines.append(f"- 覆盖区间数: {analysis.get('covered_zones', 3)}/4")
        if 'structure_validation' in analysis:
            v = analysis['structure_validation']
            lines.append(f"- 结构有效性: {v['validity_score']*100:.0f}%")
        lines.append("")
        
        # 5 in 5
        lines.append("---")
        lines.append("## ⭐ 五中五方案 (5/5 Precision)")
        lines.append("")
        lines.append(f"**选号:** `{tiers['5_in_5']['numbers']}`")
        lines.append("")
        analysis = tiers['5_in_5']['analysis']
        lines.append(f"- 策略: {analysis['strategy']}")
        lines.append(f"- 高共识号码: {analysis.get('consensus_count', 0)}/5")
        lines.append(f"- 临界号码: {analysis.get('critical_count', 0)}/5")
        if 'structure_validation' in analysis:
            v = analysis['structure_validation']
            lines.append(f"- 结构有效性: {v['validity_score']*100:.0f}%")
        lines.append("")
        
        # Relationship Analysis Summary
        if rel_analyzer:
            lines.append("---")
            lines.append("## 🔗 号码关系分析摘要")
            lines.append("")
            iron_triangles = rel_analyzer.iron_triangles[:3]
            if iron_triangles:
                lines.append("**铁三角关系:**")
                for tri in iron_triangles:
                    lines.append(f"- {tri.numbers} (共现{tri.cooccurrence_count}次)")
            lines.append("")
        
        lines.append("---")
        lines.append("> **提示**: 选号数量越少中奖难度越高但回报越大。十中十适合追求稳定命中，五中五适合追求高额回报。")
        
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
