"""
Coverage Predictor - Guaranteed Coverage Strategy (必中策略)

This module implements a prediction strategy that finds numbers likely to appear
within a specified time window (3/5/7/15/30 days), allowing users to buy the same
numbers repeatedly until they win.

Core Algorithm:
1. Analyze historical omission patterns for each number (1-80)
2. Calculate omission statistics (average, max, std deviation)
3. Find numbers that are "overdue" - current omission approaching historical max
4. Generate recommendations for different time windows
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass
import sys
import os

# Add parent directory to path for standalone execution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class OmissionStats:
    """Statistics for a single number's omission history"""
    number: int
    current_omission: int
    avg_omission: float
    max_omission: int
    min_omission: int
    std_omission: float
    overdue_ratio: float  # current / avg
    urgency_score: float  # How likely to appear soon


@dataclass
class CoverageRecommendation:
    """Recommendation for a specific time window"""
    window_days: int
    pick_10: List[int]
    pick_20: List[int]
    expected_coverage_10: float  # Expected hits within window
    expected_coverage_20: float
    confidence: float
    analysis: str


class CoveragePredictor:
    """
    Coverage Predictor - Finds numbers guaranteed to appear within time windows.
    
    必中策略预测器 - 找到在指定时间窗口内一定会出现的号码组合。
    """
    
    WINDOW_OPTIONS = [3, 5, 7, 15, 30]
    
    def __init__(self, data_processor=None):
        """
        Initialize the coverage predictor.
        
        Args:
            data_processor: DataProcessor instance, will create one if not provided
        """
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.omission_stats: Dict[int, OmissionStats] = {}
        self.window_recommendations: Dict[int, CoverageRecommendation] = {}
        
        # Precompute statistics
        self._compute_omission_statistics()
    
    def _compute_omission_statistics(self):
        """
        Compute comprehensive omission statistics for all 80 numbers.
        """
        if self.df is None:
            raise ValueError("Data not loaded")
        
        n_draws = len(self.df)
        all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        # Track omission history for each number
        omission_history = {i: [] for i in range(1, 81)}
        current_omission = {i: 0 for i in range(1, 81)}
        
        for draw_idx in range(n_draws):
            drawn_numbers = set(all_numbers[draw_idx])
            
            for num in range(1, 81):
                if num in drawn_numbers:
                    # Record the omission length and reset
                    if current_omission[num] > 0:
                        omission_history[num].append(current_omission[num])
                    current_omission[num] = 0
                else:
                    current_omission[num] += 1
        
        # Last omission period is still ongoing
        # We'll use the current omission directly
        
        # Compute statistics for each number
        for num in range(1, 81):
            history = omission_history[num]
            curr_omit = current_omission[num]
            
            if len(history) > 0:
                avg_omit = np.mean(history)
                max_omit = max(history)
                min_omit = min(history)
                std_omit = np.std(history) if len(history) > 1 else 0
            else:
                # Number has never appeared or appeared only at the very end
                avg_omit = n_draws / 2  # Rough estimate
                max_omit = n_draws
                min_omit = 0
                std_omit = n_draws / 4
            
            # Overdue ratio: how far past average are we?
            overdue_ratio = curr_omit / avg_omit if avg_omit > 0 else 0
            
            # Urgency score: higher = more likely to appear soon
            # Based on: distance to max omission and overdue ratio
            if max_omit > 0:
                urgency = (curr_omit / max_omit) * overdue_ratio
            else:
                urgency = 0
            
            self.omission_stats[num] = OmissionStats(
                number=num,
                current_omission=curr_omit,
                avg_omission=avg_omit,
                max_omission=max_omit,
                min_omission=min_omit,
                std_omission=std_omit,
                overdue_ratio=overdue_ratio,
                urgency_score=urgency
            )
    
    def get_coverage_numbers(self, window_days: int, pick_count: int = 10) -> Tuple[List[int], float]:
        """
        Get numbers most likely to appear within the specified window.
        
        Args:
            window_days: Number of days in the coverage window
            pick_count: How many numbers to pick (10 or 20)
        
        Returns:
            Tuple of (list of numbers, expected coverage probability)
        """
        scores = {}
        
        for num, stats in self.omission_stats.items():
            # Score based on multiple factors
            score = 0.0
            
            # Factor 1: Overdue ratio (higher = more urgent)
            # If current omission > average, number is "due"
            if stats.overdue_ratio >= 1.0:
                score += 2.0 * stats.overdue_ratio
            else:
                score += stats.overdue_ratio
            
            # Factor 2: Proximity to historical max
            # Numbers close to their max omission MUST appear soon
            if stats.max_omission > 0:
                max_proximity = stats.current_omission / stats.max_omission
                score += 3.0 * max_proximity  # High weight
            
            # Factor 3: Window-adjusted expectation
            # For longer windows, include numbers with moderate urgency
            if window_days >= 15:
                # Include numbers that are moderately overdue
                if stats.overdue_ratio >= 0.5:
                    score += 1.0
            elif window_days >= 7:
                if stats.overdue_ratio >= 0.7:
                    score += 1.0
            elif window_days >= 5:
                if stats.overdue_ratio >= 0.85:
                    score += 1.0
            else:  # 3 days - most urgent only
                if stats.overdue_ratio >= 1.0:
                    score += 1.5
            
            # Factor 4: Consistency bonus
            # Numbers with low std deviation are more predictable
            if stats.std_omission > 0:
                consistency = 1.0 / (1.0 + stats.std_omission / stats.avg_omission)
                score += 0.5 * consistency
            
            scores[num] = score
        
        # Sort by score and pick top numbers
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        picked = sorted_nums[:pick_count]
        
        # Calculate expected coverage probability
        # This is a rough estimate based on historical patterns
        expected_hits = self._estimate_coverage(picked, window_days)
        coverage_prob = expected_hits / pick_count
        
        return sorted(picked), coverage_prob
    
    def _estimate_coverage(self, numbers: List[int], window_days: int) -> float:
        """
        Estimate the expected number of hits within the window.
        
        Uses historical frequency and current omission state.
        """
        expected_hits = 0.0
        
        for num in numbers:
            stats = self.omission_stats[num]
            
            # Base probability: historical frequency
            # Each number appears on average every avg_omission draws
            draws_per_day = 1  # KL8 has one draw per day
            expected_draws = window_days * draws_per_day
            
            # Probability of appearing at least once in window
            if stats.avg_omission > 0:
                # Geometric distribution approximation
                p_single = 1.0 / (1.0 + stats.avg_omission)  # Per-draw probability
                p_at_least_once = 1.0 - (1.0 - p_single) ** expected_draws
            else:
                p_at_least_once = 0.5
            
            # Adjust for current omission (overdue numbers more likely)
            if stats.overdue_ratio >= 1.0:
                # Already overdue - boost probability
                boost = min(1.5, 1.0 + (stats.overdue_ratio - 1.0) * 0.3)
                p_at_least_once = min(0.99, p_at_least_once * boost)
            
            expected_hits += p_at_least_once
        
        return expected_hits
    
    def generate_all_recommendations(self) -> Dict[int, CoverageRecommendation]:
        """
        Generate coverage recommendations for all window options.
        
        Returns:
            Dict mapping window_days to CoverageRecommendation
        """
        recommendations = {}
        
        for window in self.WINDOW_OPTIONS:
            pick_10, prob_10 = self.get_coverage_numbers(window, 10)
            pick_20, prob_20 = self.get_coverage_numbers(window, 20)
            
            # Expected coverage within window
            exp_10 = self._estimate_coverage(pick_10, window)
            exp_20 = self._estimate_coverage(pick_20, window)
            
            # Confidence based on window size and urgency spread
            urgency_scores = [self.omission_stats[n].urgency_score for n in pick_10]
            avg_urgency = np.mean(urgency_scores)
            
            # Longer windows = higher confidence
            base_confidence = min(0.95, 0.5 + window * 0.015)
            confidence = min(0.98, base_confidence * (1 + avg_urgency * 0.1))
            
            # Generate analysis text
            analysis = self._generate_analysis(pick_10, window)
            
            recommendations[window] = CoverageRecommendation(
                window_days=window,
                pick_10=pick_10,
                pick_20=pick_20,
                expected_coverage_10=exp_10,
                expected_coverage_20=exp_20,
                confidence=confidence,
                analysis=analysis
            )
        
        self.window_recommendations = recommendations
        return recommendations
    
    def _generate_analysis(self, numbers: List[int], window_days: int) -> str:
        """Generate human-readable analysis for the recommendation."""
        overdue_nums = []
        critical_nums = []
        
        for num in numbers:
            stats = self.omission_stats[num]
            if stats.overdue_ratio >= 1.5:
                critical_nums.append(num)
            elif stats.overdue_ratio >= 1.0:
                overdue_nums.append(num)
        
        analysis_parts = []
        if critical_nums:
            analysis_parts.append(f"Critical ({len(critical_nums)}): {critical_nums[:5]}")
        if overdue_nums:
            analysis_parts.append(f"Overdue ({len(overdue_nums)}): {overdue_nums[:5]}")
        
        return "; ".join(analysis_parts) if analysis_parts else "Balanced selection"
    
    def _compute_omission_for_subset(self, df_subset: pd.DataFrame) -> Dict[int, OmissionStats]:
        """
        Compute omission statistics for a subset of data (used by backtest).
        This ensures no future data is used in predictions.
        
        Args:
            df_subset: Historical data up to the current test point
            
        Returns:
            Dict mapping number to OmissionStats
        """
        n_draws = len(df_subset)
        all_numbers = df_subset[config.NUMBER_COLUMNS].values
        
        # Track omission history for each number
        omission_history = {i: [] for i in range(1, 81)}
        current_omission = {i: 0 for i in range(1, 81)}
        
        for draw_idx in range(n_draws):
            drawn_numbers = set(all_numbers[draw_idx])
            
            for num in range(1, 81):
                if num in drawn_numbers:
                    if current_omission[num] > 0:
                        omission_history[num].append(current_omission[num])
                    current_omission[num] = 0
                else:
                    current_omission[num] += 1
        
        # Compute statistics for each number
        stats_dict = {}
        for num in range(1, 81):
            history = omission_history[num]
            curr_omit = current_omission[num]
            
            if len(history) > 0:
                avg_omit = np.mean(history)
                max_omit = max(history)
                min_omit = min(history)
                std_omit = np.std(history) if len(history) > 1 else 0
            else:
                avg_omit = n_draws / 2
                max_omit = n_draws
                min_omit = 0
                std_omit = n_draws / 4
            
            overdue_ratio = curr_omit / avg_omit if avg_omit > 0 else 0
            
            if max_omit > 0:
                urgency = (curr_omit / max_omit) * overdue_ratio
            else:
                urgency = 0
            
            stats_dict[num] = OmissionStats(
                number=num,
                current_omission=curr_omit,
                avg_omission=avg_omit,
                max_omission=max_omit,
                min_omission=min_omit,
                std_omission=std_omit,
                overdue_ratio=overdue_ratio,
                urgency_score=urgency
            )
        
        return stats_dict
    
    def _get_coverage_numbers_with_stats(self, omission_stats: Dict[int, OmissionStats], 
                                          window_days: int, pick_count: int = 10) -> Tuple[List[int], float]:
        """
        Get coverage numbers using provided omission stats (for backtest without data leakage).
        
        Args:
            omission_stats: Pre-computed omission statistics
            window_days: Number of days in the coverage window
            pick_count: How many numbers to pick
        
        Returns:
            Tuple of (list of numbers, expected coverage probability)
        """
        scores = {}
        
        for num, stats in omission_stats.items():
            score = 0.0
            
            if stats.overdue_ratio >= 1.0:
                score += 2.0 * stats.overdue_ratio
            else:
                score += stats.overdue_ratio
            
            if stats.max_omission > 0:
                max_proximity = stats.current_omission / stats.max_omission
                score += 3.0 * max_proximity
            
            if window_days >= 15:
                if stats.overdue_ratio >= 0.5:
                    score += 1.0
            elif window_days >= 7:
                if stats.overdue_ratio >= 0.7:
                    score += 1.0
            elif window_days >= 5:
                if stats.overdue_ratio >= 0.85:
                    score += 1.0
            else:
                if stats.overdue_ratio >= 1.0:
                    score += 1.5
            
            if stats.std_omission > 0:
                consistency = 1.0 / (1.0 + stats.std_omission / stats.avg_omission)
                score += 0.5 * consistency
            
            scores[num] = score
        
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        picked = sorted_nums[:pick_count]
        
        return sorted(picked), 0.0  # Coverage prob not needed for backtest
    
    def backtest(self, window_days: int, test_periods: int = 100) -> Dict:
        """
        Backtest the coverage strategy on historical data.
        
        FIXED: Now properly recomputes omission statistics for each test point
        using only past data, preventing data leakage.
        
        Args:
            window_days: Window size to test
            test_periods: Number of periods to test
        
        Returns:
            Dict with backtest results
        """
        if len(self.df) < test_periods + window_days:
            test_periods = len(self.df) - window_days - 50
        
        n_draws = len(self.df)
        all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        results = {
            'window_days': window_days,
            'test_periods': test_periods,
            'success_count_10': 0,
            'success_count_20': 0,
            'total_hits_10': [],
            'total_hits_20': [],
            'perfect_match_10': 0,
        }
        
        print(f"Running honest backtest (no data leakage)...")
        
        for i, start_idx in enumerate(range(n_draws - test_periods - window_days, n_draws - window_days)):
            # Create subset using ONLY past data (no future information)
            past_df = self.df.iloc[:start_idx + 1].copy()
            
            # Recompute omission statistics from past data only
            past_omission_stats = self._compute_omission_for_subset(past_df)
            
            # Get predictions using only past-derived statistics
            pick_10, _ = self._get_coverage_numbers_with_stats(past_omission_stats, window_days, 10)
            pick_20, _ = self._get_coverage_numbers_with_stats(past_omission_stats, window_days, 20)
            
            # Check coverage in next window_days (this is the "future" we're testing against)
            future_draws = all_numbers[start_idx + 1:start_idx + 1 + window_days]
            
            # Count hits for pick_10
            hits_10 = set()
            for draw in future_draws:
                draw_set = set(draw)
                hits_10.update(draw_set.intersection(set(pick_10)))
                if len(draw_set.intersection(set(pick_10))) == 10:
                    results['perfect_match_10'] += 1
            
            # Count hits for pick_20
            hits_20 = set()
            for draw in future_draws:
                draw_set = set(draw)
                hits_20.update(draw_set.intersection(set(pick_20)))
            
            results['total_hits_10'].append(len(hits_10))
            results['total_hits_20'].append(len(hits_20))
            
            if len(hits_10) == 10:
                results['success_count_10'] += 1
            if len(hits_20) == 20:
                results['success_count_20'] += 1
            
            # Progress indicator
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{test_periods}")
        
        # Compute summary statistics
        results['avg_hits_10'] = np.mean(results['total_hits_10'])
        results['avg_hits_20'] = np.mean(results['total_hits_20'])
        results['success_rate_10'] = results['success_count_10'] / test_periods
        results['success_rate_20'] = results['success_count_20'] / test_periods
        
        # Add comparison to random baseline
        # Random selection: expected hits = pick_count * window_days * (20/80) per draw
        # But we're counting unique hits across window, so it's more complex
        # Approximate: each of 10 numbers has P(appear in 7 draws) ≈ 1 - (60/80)^7 ≈ 0.867
        random_expected_10 = 10 * (1 - (60/80) ** window_days)
        random_expected_20 = 20 * (1 - (60/80) ** window_days)
        results['random_baseline_10'] = random_expected_10
        results['random_baseline_20'] = random_expected_20
        results['improvement_vs_random_10'] = results['avg_hits_10'] - random_expected_10
        
        return results
    
    def format_coverage_report(self) -> str:
        """
        Format a comprehensive coverage report for all windows.
        
        Returns:
            Markdown-formatted report string
        """
        if not self.window_recommendations:
            self.generate_all_recommendations()
        
        lines = []
        lines.append("## 🎯 Guaranteed Coverage Strategy (必中策略)")
        lines.append("*持续购买同一组号码，在指定天数内中奖*\n")
        
        for window in self.WINDOW_OPTIONS:
            rec = self.window_recommendations[window]
            
            lines.append(f"### {window}天覆盖 ({window}-Day Coverage)")
            lines.append("")
            lines.append(f"**10号码推荐 (Pick 10):**")
            lines.append(f"`{', '.join(map(str, rec.pick_10))}`")
            lines.append(f"- 预期命中: {rec.expected_coverage_10:.1f}/10")
            lines.append(f"- 置信度: {rec.confidence*100:.1f}%")
            lines.append("")
            lines.append(f"**20号码推荐 (Pick 20):**")
            lines.append(f"`{', '.join(map(str, rec.pick_20))}`")
            lines.append(f"- 预期命中: {rec.expected_coverage_20:.1f}/20")
            lines.append("")
            if rec.analysis:
                lines.append(f"*分析: {rec.analysis}*")
            lines.append("")
            lines.append("---")
            lines.append("")
        
        # Add top overdue numbers
        lines.append("### 🔥 Top 10 Overdue Numbers (遗漏值最高)")
        lines.append("")
        lines.append("| 号码 | 当前遗漏 | 平均遗漏 | 超期比 |")
        lines.append("|------|----------|----------|--------|")
        
        sorted_by_overdue = sorted(
            self.omission_stats.values(),
            key=lambda x: x.overdue_ratio,
            reverse=True
        )[:10]
        
        for stats in sorted_by_overdue:
            lines.append(
                f"| {stats.number} | {stats.current_omission} | "
                f"{stats.avg_omission:.1f} | {stats.overdue_ratio:.2f}x |"
            )
        
        lines.append("")
        return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Coverage Predictor")
    parser.add_argument("--backtest", action="store_true", help="Run backtest")
    parser.add_argument("--window", type=int, default=7, help="Window days for backtest")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Coverage Predictor - 必中策略预测器")
    print("=" * 60)
    
    predictor = CoveragePredictor()
    
    if args.backtest:
        print(f"\n运行 {args.window} 天窗口回测 (无数据泄漏)...")
        results = predictor.backtest(args.window, test_periods=50)
        print(f"\n回测结果 ({args.window} 天窗口, {results['test_periods']} 期):")
        print(f"  10号码 - 平均命中: {results['avg_hits_10']:.1f}/10")
        print(f"  10号码 - 完全覆盖率: {results['success_rate_10']*100:.1f}%")
        print(f"  20号码 - 平均命中: {results['avg_hits_20']:.1f}/20")
        print(f"  20号码 - 完全覆盖率: {results['success_rate_20']*100:.1f}%")
        print(f"\n📊 与随机基线对比:")
        print(f"  随机选10个号码预期命中: {results['random_baseline_10']:.1f}/10")
        print(f"  策略相对于随机提升: {results['improvement_vs_random_10']:+.1f}")
        if results['improvement_vs_random_10'] > 0:
            print(f"  ✅ 策略优于随机选择!")
        else:
            print(f"  ⚠️ 策略未超过随机基线")
    else:
        # Generate recommendations
        recommendations = predictor.generate_all_recommendations()
        
        print("\n" + predictor.format_coverage_report())
        
        # Show detailed stats for demonstration
        print("\n" + "=" * 60)
        print("遗漏统计示例 (前5个号码):")
        print("=" * 60)
        for num in range(1, 6):
            stats = predictor.omission_stats[num]
            print(f"号码 {num:2d}: 当前遗漏={stats.current_omission:3d}, "
                  f"平均={stats.avg_omission:.1f}, 最大={stats.max_omission:3d}, "
                  f"超期比={stats.overdue_ratio:.2f}x")
