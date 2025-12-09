"""
Enhanced Coverage Predictor - Comprehensive Multi-Factor Strategy (综合因子策略)

Combines ALL prediction factors for optimal coverage:
1. Omission/Overdue Analysis (遗漏分析)
2. Frequency Distribution (频率分布)  
3. Markov Transition Patterns (马尔可夫转移)
4. Zone/Tail Balance (区尾平衡)
5. Periodicity Cycles (周期循环)
6. Delta Patterns (差值模式)
7. Recent Trend Weighting (近期趋势)
8. Gradient Boost Predictions (梯度提升预测)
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
class ComprehensiveScore:
    """Comprehensive score for a single number"""
    number: int
    omission_score: float       # Overdue analysis score
    frequency_score: float      # Historical + recent frequency
    markov_score: float         # Transition probability score
    periodicity_score: float    # Cycle-based score
    zone_balance_score: float   # Zone distribution fit
    delta_score: float          # Delta pattern match
    trend_score: float          # Recent trend alignment
    total_score: float          # Weighted combination


class EnhancedCoveragePredictor:
    """
    Enhanced Coverage Predictor with Multi-Factor Analysis
    综合考虑所有影响因子的增强型覆盖预测器
    """
    
    WINDOW_OPTIONS = [3, 5, 7, 15, 30]
    
    # Factor weights (tuned for comprehensive analysis)
    WEIGHTS = {
        'omission': 0.15,        # Overdue patterns
        'frequency': 0.20,       # Historical frequency
        'markov': 0.15,          # Transition probabilities
        'periodicity': 0.15,     # Cyclic patterns
        'zone_balance': 0.10,    # Zone distribution
        'delta': 0.10,           # Delta patterns
        'trend': 0.15,           # Recent trend
    }
    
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
        """Precompute all analysis factors"""
        n_draws = len(self.all_numbers)
        
        # 1. Omission Analysis
        self.omission_stats = self._compute_omission_stats()
        
        # 2. Frequency Analysis
        self.frequency_stats = self._compute_frequency_stats()
        
        # 3. Markov Transitions
        self.markov_transitions = self._compute_markov_transitions()
        
        # 4. Periodicity Analysis
        self.periodicity_stats = self._compute_periodicity_stats()
        
        # 5. Delta Pattern Analysis
        self.delta_stats = self._compute_delta_patterns()
        
        # 6. Recent Trend (last 30 draws)
        self.trend_stats = self._compute_trend_stats()
    
    def _compute_omission_stats(self) -> Dict[int, Dict]:
        """Compute omission statistics for each number"""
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
        
        stats = {}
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
            
            stats[num] = {
                'current_omission': curr_omit,
                'avg_omission': avg_omit,
                'max_omission': max_omit,
                'overdue_ratio': overdue_ratio,
                'max_proximity': max_proximity,
                'consistency': 1.0 / (1.0 + std_omit / max(avg_omit, 1))
            }
        
        return stats
    
    def _compute_frequency_stats(self) -> Dict[int, Dict]:
        """Compute frequency statistics with decay weighting"""
        n_draws = len(self.all_numbers)
        
        # Overall frequency
        total_freq = Counter()
        for draw in self.all_numbers:
            for num in draw:
                total_freq[num] += 1
        
        # Recent frequency (last 50 draws)
        recent_freq = Counter()
        recent_draws = self.all_numbers[-min(50, n_draws):]
        for draw in recent_draws:
            for num in draw:
                recent_freq[num] += 1
        
        # Decay weighted frequency
        decay_freq = Counter()
        for i, draw in enumerate(self.all_numbers):
            weight = 0.99 ** (n_draws - 1 - i)  # More recent = higher weight
            for num in draw:
                decay_freq[num] += weight
        
        max_total = max(total_freq.values()) if total_freq else 1
        max_recent = max(recent_freq.values()) if recent_freq else 1
        max_decay = max(decay_freq.values()) if decay_freq else 1
        
        stats = {}
        for num in range(1, 81):
            stats[num] = {
                'total_freq': total_freq.get(num, 0) / max_total,
                'recent_freq': recent_freq.get(num, 0) / max_recent,
                'decay_freq': decay_freq.get(num, 0) / max_decay,
                'combined_freq': (
                    0.4 * total_freq.get(num, 0) / max_total +
                    0.3 * recent_freq.get(num, 0) / max_recent +
                    0.3 * decay_freq.get(num, 0) / max_decay
                )
            }
        
        return stats
    
    def _compute_markov_transitions(self) -> Dict[int, float]:
        """Compute Markov transition probabilities for next draw"""
        transitions = defaultdict(Counter)
        
        for i in range(len(self.all_numbers) - 1):
            current_draw = set(self.all_numbers[i])
            next_draw = set(self.all_numbers[i + 1])
            
            for curr_num in current_draw:
                for next_num in next_draw:
                    transitions[curr_num][next_num] += 1
        
        # Compute probability scores for current state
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
    
    def _compute_periodicity_stats(self) -> Dict[int, Dict]:
        """Compute periodicity/cycle analysis for each number"""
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
                cv = std_gap / avg_gap if avg_gap > 0 else 1
                
                # Is it due based on average cycle?
                cycle_position = current_gap / avg_gap if avg_gap > 0 else 0
                is_due = cycle_position >= 0.8
                
                stats[num] = {
                    'avg_period': avg_gap,
                    'cv': cv,  # Lower = more periodic
                    'cycle_position': cycle_position,
                    'is_due': is_due,
                    'periodicity_score': (1 / (1 + cv)) * min(cycle_position, 1.5)
                }
            else:
                stats[num] = {
                    'avg_period': n_draws / 4,
                    'cv': 1.0,
                    'cycle_position': 0,
                    'is_due': False,
                    'periodicity_score': 0
                }
        
        return stats
    
    def _compute_delta_patterns(self) -> Dict[int, float]:
        """Analyze delta patterns and predict likely numbers"""
        # Calculate average deltas between consecutive numbers in draws
        recent_draws = self.all_numbers[-30:]
        delta_by_position = [[] for _ in range(19)]
        
        for draw in recent_draws:
            sorted_draw = sorted(draw)
            for pos in range(19):
                delta_by_position[pos].append(sorted_draw[pos + 1] - sorted_draw[pos])
        
        avg_deltas = [np.mean(deltas) for deltas in delta_by_position]
        
        # Score numbers based on delta pattern fit
        last_draw = sorted(self.all_numbers[-1])
        scores = {}
        
        for num in range(1, 81):
            # Check if this number fits the delta pattern from any position
            score = 0
            for pos in range(20):
                if pos < len(last_draw):
                    expected_next = last_draw[pos] + avg_deltas[min(pos, 18)]
                    distance = abs(num - expected_next)
                    if distance < 5:
                        score += (5 - distance) / 5
            
            scores[num] = score
        
        # Normalize
        max_score = max(scores.values()) if scores else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def _compute_trend_stats(self) -> Dict[int, float]:
        """Compute recent trend scores"""
        # Hot/cold analysis on last 20 draws
        recent_20 = self.all_numbers[-20:]
        recent_10 = self.all_numbers[-10:]
        
        freq_20 = Counter()
        freq_10 = Counter()
        
        for draw in recent_20:
            for num in draw:
                freq_20[num] += 1
        
        for draw in recent_10:
            for num in draw:
                freq_10[num] += 1
        
        # Trend = acceleration (increasing frequency is positive trend)
        scores = {}
        for num in range(1, 81):
            f20 = freq_20.get(num, 0) / 20
            f10 = freq_10.get(num, 0) / 10
            
            # Blend: current frequency + trend direction
            trend = (f10 - f20) * 2  # Positive if accelerating
            base = f20
            
            scores[num] = max(0, base + trend)
        
        # Normalize
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def _compute_zone_balance_score(self, candidate: int, current_selection: List[int]) -> float:
        """Score based on how well adding this number balances zone distribution"""
        if not current_selection:
            return 0.5
        
        # Current zone distribution
        current_zones = Counter((n - 1) // 10 for n in current_selection)
        candidate_zone = (candidate - 1) // 10
        
        # Ideal: spread across zones
        n_selected = len(current_selection)
        ideal_per_zone = n_selected / 8
        
        # If zone is underrepresented, bonus
        current_count = current_zones.get(candidate_zone, 0)
        if current_count < ideal_per_zone:
            return 1.0
        elif current_count == int(ideal_per_zone):
            return 0.5
        else:
            return 0.2
    
    def get_comprehensive_scores(self) -> Dict[int, ComprehensiveScore]:
        """Calculate comprehensive scores for all numbers"""
        scores = {}
        
        for num in range(1, 81):
            omission = self.omission_stats[num]
            frequency = self.frequency_stats[num]
            markov = self.markov_transitions[num]
            periodicity = self.periodicity_stats[num]
            delta = self.delta_stats[num]
            trend = self.trend_stats[num]
            
            # Component scores (normalized 0-1)
            omission_score = min(omission['overdue_ratio'], 2.0) / 2.0 * omission['consistency']
            frequency_score = frequency['combined_freq']
            markov_score = markov
            periodicity_score = periodicity['periodicity_score']
            delta_score = delta
            trend_score = trend
            zone_score = 0.5  # Default, will be adjusted during selection
            
            # Weighted total
            total = (
                self.WEIGHTS['omission'] * omission_score +
                self.WEIGHTS['frequency'] * frequency_score +
                self.WEIGHTS['markov'] * markov_score +
                self.WEIGHTS['periodicity'] * periodicity_score +
                self.WEIGHTS['zone_balance'] * zone_score +
                self.WEIGHTS['delta'] * delta_score +
                self.WEIGHTS['trend'] * trend_score
            )
            
            scores[num] = ComprehensiveScore(
                number=num,
                omission_score=omission_score,
                frequency_score=frequency_score,
                markov_score=markov_score,
                periodicity_score=periodicity_score,
                zone_balance_score=zone_score,
                delta_score=delta_score,
                trend_score=trend_score,
                total_score=total
            )
        
        return scores
    
    def get_coverage_numbers(self, window_days: int, pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        Get optimal numbers for coverage using comprehensive multi-factor analysis.
        
        Args:
            window_days: Coverage window (affects weight tuning)
            pick_count: Number of picks (10 or 20)
        
        Returns:
            (selected_numbers, analysis_details)
        """
        base_scores = self.get_comprehensive_scores()
        
        # Adjust weights based on window
        if window_days <= 3:
            # Short window: emphasize trend and hot numbers
            adjusted_weights = {'trend': 1.2, 'frequency': 1.1, 'omission': 0.9}
        elif window_days <= 7:
            # Medium window: balanced
            adjusted_weights = {'trend': 1.0, 'frequency': 1.0, 'omission': 1.0}
        else:
            # Long window: emphasize periodicity and omission
            adjusted_weights = {'periodicity': 1.2, 'omission': 1.1, 'trend': 0.9}
        
        # Recalculate with adjusted weights
        final_scores = {}
        for num, score in base_scores.items():
            adjusted_total = (
                self.WEIGHTS['omission'] * adjusted_weights.get('omission', 1.0) * score.omission_score +
                self.WEIGHTS['frequency'] * adjusted_weights.get('frequency', 1.0) * score.frequency_score +
                self.WEIGHTS['markov'] * score.markov_score +
                self.WEIGHTS['periodicity'] * adjusted_weights.get('periodicity', 1.0) * score.periodicity_score +
                self.WEIGHTS['zone_balance'] * score.zone_balance_score +
                self.WEIGHTS['delta'] * score.delta_score +
                self.WEIGHTS['trend'] * adjusted_weights.get('trend', 1.0) * score.trend_score
            )
            final_scores[num] = adjusted_total
        
        # Greedy selection with zone balancing
        selected = []
        remaining = set(range(1, 81))
        
        while len(selected) < pick_count and remaining:
            best_num = None
            best_score = -1
            
            for num in remaining:
                # Add zone balance bonus
                balance_bonus = self._compute_zone_balance_score(num, selected)
                adjusted = final_scores[num] + 0.1 * balance_bonus
                
                if adjusted > best_score:
                    best_score = adjusted
                    best_num = num
            
            if best_num:
                selected.append(best_num)
                remaining.remove(best_num)
        
        # Analysis details
        analysis = {
            'top_by_omission': sorted(range(1, 81), key=lambda n: -base_scores[n].omission_score)[:5],
            'top_by_frequency': sorted(range(1, 81), key=lambda n: -base_scores[n].frequency_score)[:5],
            'top_by_markov': sorted(range(1, 81), key=lambda n: -base_scores[n].markov_score)[:5],
            'top_by_periodicity': sorted(range(1, 81), key=lambda n: -base_scores[n].periodicity_score)[:5],
            'top_by_trend': sorted(range(1, 81), key=lambda n: -base_scores[n].trend_score)[:5],
        }
        
        return sorted(selected), analysis
    
    def backtest(self, window_days: int, test_periods: int = 50) -> Dict:
        """
        Honest backtest without data leakage.
        Recomputes all factors using only past data at each test point.
        """
        if len(self.df) < test_periods + window_days + 100:
            test_periods = len(self.df) - window_days - 100
        
        n_draws = len(self.all_numbers)
        
        results = {
            'window_days': window_days,
            'test_periods': test_periods,
            'total_hits_10': [],
            'total_hits_20': [],
            'success_count_10': 0,
            'success_count_20': 0,
        }
        
        print(f"Running comprehensive backtest (no data leakage)...")
        
        for i, start_idx in enumerate(range(n_draws - test_periods - window_days, n_draws - window_days)):
            # Create predictor with only past data
            past_df = self.df.iloc[:start_idx + 1].copy()
            
            # Temporary predictor with past data only
            temp_predictor = EnhancedCoveragePredictor.__new__(EnhancedCoveragePredictor)
            temp_predictor.df = past_df
            temp_predictor.all_numbers = past_df[config.NUMBER_COLUMNS].values
            temp_predictor.WEIGHTS = self.WEIGHTS
            temp_predictor._compute_all_factors()
            
            # Get predictions
            pick_10, _ = temp_predictor.get_coverage_numbers(window_days, 10)
            pick_20, _ = temp_predictor.get_coverage_numbers(window_days, 20)
            
            # Evaluate on future window
            future_draws = self.all_numbers[start_idx + 1:start_idx + 1 + window_days]
            
            hits_10 = set()
            hits_20 = set()
            for draw in future_draws:
                draw_set = set(draw)
                hits_10.update(draw_set.intersection(set(pick_10)))
                hits_20.update(draw_set.intersection(set(pick_20)))
            
            results['total_hits_10'].append(len(hits_10))
            results['total_hits_20'].append(len(hits_20))
            
            if len(hits_10) == 10:
                results['success_count_10'] += 1
            if len(hits_20) == 20:
                results['success_count_20'] += 1
            
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{test_periods}")
        
        # Summary
        results['avg_hits_10'] = np.mean(results['total_hits_10'])
        results['avg_hits_20'] = np.mean(results['total_hits_20'])
        results['success_rate_10'] = results['success_count_10'] / test_periods
        results['success_rate_20'] = results['success_count_20'] / test_periods
        
        # Random baseline
        random_expected_10 = 10 * (1 - (60/80) ** window_days)
        random_expected_20 = 20 * (1 - (60/80) ** window_days)
        results['random_baseline_10'] = random_expected_10
        results['random_baseline_20'] = random_expected_20
        results['improvement_vs_random_10'] = results['avg_hits_10'] - random_expected_10
        results['improvement_vs_random_20'] = results['avg_hits_20'] - random_expected_20
        
        return results
    
    def format_report(self) -> str:
        """Generate comprehensive analysis report"""
        lines = []
        lines.append("## 🎯 Comprehensive Coverage Strategy (综合因子策略)")
        lines.append("*Multi-factor analysis combining all prediction signals*\n")
        
        for window in self.WINDOW_OPTIONS:
            pick_10, analysis = self.get_coverage_numbers(window, 10)
            pick_20, _ = self.get_coverage_numbers(window, 20)
            
            lines.append(f"### {window}天覆盖 ({window}-Day Coverage)")
            lines.append("")
            lines.append(f"**10号码推荐:** `{', '.join(map(str, pick_10))}`")
            lines.append(f"**20号码推荐:** `{', '.join(map(str, pick_20))}`")
            lines.append("")
            lines.append("**因子分析:**")
            lines.append(f"- 遗漏热门: {analysis['top_by_omission']}")
            lines.append(f"- 频率热门: {analysis['top_by_frequency']}")
            lines.append(f"- 马尔可夫: {analysis['top_by_markov']}")
            lines.append(f"- 周期热门: {analysis['top_by_periodicity']}")
            lines.append(f"- 趋势热门: {analysis['top_by_trend']}")
            lines.append("")
            lines.append("---\n")
        
        return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced Coverage Predictor")
    parser.add_argument("--backtest", action="store_true", help="Run backtest")
    parser.add_argument("--window", type=int, default=7, help="Window days")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Enhanced Coverage Predictor - 综合因子策略预测器")
    print("=" * 60)
    
    predictor = EnhancedCoveragePredictor()
    
    if args.backtest:
        print(f"\n运行 {args.window} 天窗口综合回测 (无数据泄漏)...")
        results = predictor.backtest(args.window, test_periods=50)
        
        print(f"\n回测结果 ({args.window} 天窗口, {results['test_periods']} 期):")
        print(f"  10号码 - 平均命中: {results['avg_hits_10']:.1f}/10")
        print(f"  10号码 - 完全覆盖率: {results['success_rate_10']*100:.1f}%")
        print(f"  20号码 - 平均命中: {results['avg_hits_20']:.1f}/20")
        print(f"  20号码 - 完全覆盖率: {results['success_rate_20']*100:.1f}%")
        print(f"\n📊 与随机基线对比:")
        print(f"  随机选10个号码预期命中: {results['random_baseline_10']:.1f}/10")
        print(f"  策略相对于随机提升: {results['improvement_vs_random_10']:+.2f}")
        if results['improvement_vs_random_10'] > 0.1:
            print(f"  ✅ 综合策略优于随机选择!")
        elif results['improvement_vs_random_10'] > 0:
            print(f"  ✅ 略优于随机 (边际提升)")
        else:
            print(f"  ⚠️ 策略未超过随机基线")
    else:
        # Show recommendations
        print("\n" + predictor.format_report())
        
        # Show factor weights
        print("\n因子权重配置:")
        for factor, weight in predictor.WEIGHTS.items():
            print(f"  {factor}: {weight:.0%}")
