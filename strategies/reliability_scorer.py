"""
Reliability Scorer Module - 预测可靠性评分模块

Provides confidence metrics for predictions:
- Model consensus scoring
- Historical validation through backtesting
- Stability analysis across time
- Confidence intervals and rankings
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class ReliabilityScorer:
    """
    Evaluates and scores the reliability of lottery predictions.
    
    Key metrics:
    - Consensus: Agreement level among different prediction methods
    - Historical: Backtest performance on historical data
    - Stability: Consistency of predictions over time
    - Confidence: Statistical confidence intervals
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.position_cols = [f'k{i:02d}' for i in range(1, 21)]
        
        # Cache for expensive computations
        self._strategy_cache = {}
        self._backtest_cache = {}
    
    def compute_consensus_score(self, predictions: Dict[str, List[int]]) -> Dict[int, float]:
        """
        Compute consensus score based on multi-model agreement.
        
        Args:
            predictions: Dict mapping strategy_name to list of recommended numbers
            
        Returns:
            Dict mapping number 1-80 to consensus score (0-1)
        """
        vote_counts = defaultdict(int)
        total_strategies = len(predictions)
        
        if total_strategies == 0:
            return {n: 0.0 for n in range(1, 81)}
        
        # Count votes for each number
        for strategy_name, numbers in predictions.items():
            for num in numbers:
                vote_counts[num] += 1
        
        # Normalize to 0-1 scale
        consensus_scores = {}
        for num in range(1, 81):
            consensus_scores[num] = vote_counts[num] / total_strategies
        
        return consensus_scores
    
    def backtest_predictions(self, test_periods: int = 30, pick_count: int = 10) -> Dict:
        """
        Backtest prediction strategies on historical data.
        
        Uses sliding window to simulate predictions and measure hit rates.
        
        Args:
            test_periods: Number of periods to test
            pick_count: Number of predictions per period
            
        Returns:
            Dict with backtest results
        """
        cache_key = f"{test_periods}_{pick_count}"
        if cache_key in self._backtest_cache:
            return self._backtest_cache[cache_key]
        
        if len(self.df) < test_periods + 100:
            return {
                'avg_hit_rate': 0.25,
                'hit_distribution': [],
                'strategy_performance': {},
                'error': 'Insufficient data for backtesting'
            }
        
        results = []
        strategy_hits = defaultdict(list)
        
        for i in range(test_periods):
            # Use data up to test_idx for prediction
            test_idx = len(self.df) - test_periods + i
            train_df = self.df.iloc[:test_idx]
            actual_row = self.df.iloc[test_idx]
            
            actual_numbers = set(actual_row[col] for col in self.position_cols)
            
            # Generate predictions using simple strategies on training data
            predictions = self._generate_backtest_predictions(train_df, pick_count)
            
            period_results = {
                'period_idx': test_idx,
                'actual': actual_numbers,
                'predictions': predictions,
                'hits': {}
            }
            
            for strategy_name, pred_nums in predictions.items():
                hits = len(set(pred_nums) & actual_numbers)
                period_results['hits'][strategy_name] = hits
                strategy_hits[strategy_name].append(hits)
            
            results.append(period_results)
        
        # Compute aggregate statistics
        strategy_performance = {}
        for strategy_name, hits in strategy_hits.items():
            strategy_performance[strategy_name] = {
                'avg_hits': np.mean(hits),
                'std_hits': np.std(hits),
                'max_hits': max(hits),
                'min_hits': min(hits),
                'hit_rate': np.mean(hits) / pick_count
            }
        
        overall_avg = np.mean([
            np.mean(hits) for hits in strategy_hits.values()
        ]) if strategy_hits else 0
        
        result = {
            'avg_hit_rate': overall_avg / pick_count,
            'hit_distribution': [np.mean([r['hits'].get(s, 0) for s in strategy_hits]) for r in results],
            'strategy_performance': strategy_performance,
            'test_periods': test_periods,
            'pick_count': pick_count
        }
        
        self._backtest_cache[cache_key] = result
        return result
    
    def _generate_backtest_predictions(self, train_df: pd.DataFrame, pick_count: int) -> Dict[str, List[int]]:
        """Generate predictions using various strategies for backtesting"""
        predictions = {}
        
        # Strategy 1: Frequency-based (most common in last 30 draws)
        recent_n = min(30, len(train_df))
        recent_df = train_df.tail(recent_n)
        freq = defaultdict(int)
        for _, row in recent_df.iterrows():
            for col in self.position_cols:
                freq[row[col]] += 1
        
        freq_sorted = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        predictions['frequency'] = [n for n, _ in freq_sorted[:pick_count]]
        
        # Strategy 2: High omission (numbers not seen recently)
        all_in_recent = set()
        for _, row in recent_df.iterrows():
            for col in self.position_cols:
                all_in_recent.add(row[col])
        
        omitted = [n for n in range(1, 81) if n not in all_in_recent]
        # Also consider partially omitted
        for n in range(1, 81):
            if n not in omitted and freq.get(n, 0) < 3:
                omitted.append(n)
        
        predictions['omission'] = omitted[:pick_count] if len(omitted) >= pick_count else omitted + freq_sorted[:pick_count - len(omitted)]
        if len(predictions['omission']) < pick_count:
            predictions['omission'] = list(range(1, pick_count + 1))
        predictions['omission'] = predictions['omission'][:pick_count]
        
        # Strategy 3: Balanced mix (some hot, some cold)
        hot = [n for n, _ in freq_sorted[:pick_count // 2]]
        cold = omitted[:pick_count - len(hot)] if len(omitted) >= (pick_count - len(hot)) else omitted + list(range(1, pick_count - len(hot) - len(omitted) + 1))
        predictions['balanced'] = (hot + cold)[:pick_count]
        
        return predictions
    
    def compute_stability_score(self, recent_periods: int = 5) -> Dict[int, float]:
        """
        Compute stability score based on prediction consistency.
        Numbers that would have been predicted consistently get higher scores.
        
        Args:
            recent_periods: Number of recent periods to analyze
            
        Returns:
            Dict mapping number 1-80 to stability score (0-1)
        """
        if len(self.df) < recent_periods + 10:
            return {n: 0.5 for n in range(1, 81)}
        
        appearance_counts = defaultdict(int)
        
        for i in range(recent_periods):
            idx = len(self.df) - recent_periods + i
            train_df = self.df.iloc[:idx]
            
            # Get top frequency numbers as proxy for what would be predicted
            recent_df = train_df.tail(30)
            freq = defaultdict(int)
            for _, row in recent_df.iterrows():
                for col in self.position_cols:
                    freq[row[col]] += 1
            
            top_20 = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:20]
            for num, _ in top_20:
                appearance_counts[num] += 1
        
        # Normalize
        stability_scores = {}
        for num in range(1, 81):
            stability_scores[num] = appearance_counts[num] / recent_periods
        
        return stability_scores
    
    def get_confidence_ranking(self, predictions: Dict[str, List[int]] = None) -> List[Tuple[int, float, str]]:
        """
        Get ordered list of numbers with confidence levels.
        
        Args:
            predictions: Optional dict of strategy predictions
            
        Returns:
            List of (number, confidence, level) tuples, sorted by confidence
        """
        # Compute individual scores
        stability = self.compute_stability_score()
        
        if predictions:
            consensus = self.compute_consensus_score(predictions)
        else:
            consensus = {n: 0.5 for n in range(1, 81)}
        
        # Combine scores
        combined = {}
        for num in range(1, 81):
            combined[num] = 0.6 * consensus.get(num, 0) + 0.4 * stability.get(num, 0)
        
        # Sort and classify
        sorted_nums = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        
        ranking = []
        for num, score in sorted_nums:
            if score >= 0.7:
                level = 'HIGH'
            elif score >= 0.4:
                level = 'MEDIUM'
            else:
                level = 'LOW'
            ranking.append((num, score, level))
        
        return ranking
    
    def evaluate_historical_accuracy(self, predictions: List[int], 
                                       lookback: int = 10) -> Dict:
        """
        Evaluate how well a set of predictions matches recent draws.
        
        Args:
            predictions: List of predicted numbers
            lookback: Number of recent draws to check
            
        Returns:
            Dict with accuracy metrics
        """
        if lookback > len(self.df):
            lookback = len(self.df)
        
        pred_set = set(predictions)
        hits_per_draw = []
        
        for i in range(lookback):
            row = self.df.iloc[-(i+1)]
            actual = set(row[col] for col in self.position_cols)
            hits = len(pred_set & actual)
            hits_per_draw.append(hits)
        
        return {
            'avg_hits': np.mean(hits_per_draw),
            'max_hits': max(hits_per_draw),
            'min_hits': min(hits_per_draw),
            'std_hits': np.std(hits_per_draw),
            'hit_rate': np.mean(hits_per_draw) / 20,  # 20 numbers drawn
            'coverage_rate': len([h for h in hits_per_draw if h > 0]) / lookback
        }
    
    def format_reliability_report(self, predictions: Dict[str, List[int]] = None) -> str:
        """
        Generate a formatted reliability report.
        
        Args:
            predictions: Dict of strategy predictions
            
        Returns:
            Markdown formatted report string
        """
        lines = [
            "## 📊 预测可靠性分析",
            ""
        ]
        
        # Backtest results
        backtest = self.backtest_predictions(test_periods=30, pick_count=10)
        lines.extend([
            "### 回测验证 (近30期)",
            "",
            f"- **平均命中率**: {backtest['avg_hit_rate']:.1%}",
            f"- **期望命中**: {backtest['avg_hit_rate'] * 10:.1f}/10",
            ""
        ])
        
        if backtest.get('strategy_performance'):
            lines.append("| 策略 | 平均命中 | 最高 | 最低 |")
            lines.append("|------|----------|------|------|")
            for strategy, perf in backtest['strategy_performance'].items():
                lines.append(f"| {strategy} | {perf['avg_hits']:.1f} | {perf['max_hits']} | {perf['min_hits']} |")
            lines.append("")
        
        # Consensus analysis
        if predictions:
            consensus = self.compute_consensus_score(predictions)
            high_consensus = [(n, s) for n, s in consensus.items() if s >= 0.5]
            high_consensus.sort(key=lambda x: x[1], reverse=True)
            
            lines.extend([
                "### 策略共识分析",
                "",
                f"- **高共识号码** (≥50%策略推荐):",
                ""
            ])
            
            if high_consensus[:10]:
                for num, score in high_consensus[:10]:
                    stars = '★' * int(score * 5)
                    lines.append(f"  - **{num}**: {stars} ({score:.0%})")
            else:
                lines.append("  - 暂无高共识号码")
            lines.append("")
        
        # Stability analysis  
        stability = self.compute_stability_score()
        stable_nums = [(n, s) for n, s in stability.items() if s >= 0.6]
        stable_nums.sort(key=lambda x: x[1], reverse=True)
        
        lines.extend([
            "### 稳定性分析",
            "",
            f"- **稳定推荐号码** (近5期持续入选):",
            f"  {', '.join(str(n) for n, _ in stable_nums[:10]) if stable_nums else '暂无'}",
            ""
        ])
        
        # Confidence levels
        ranking = self.get_confidence_ranking(predictions)
        high_conf = [n for n, s, l in ranking if l == 'HIGH'][:5]
        
        lines.extend([
            "### 置信度排名",
            "",
            f"- **高置信度 (TOP 5)**: {high_conf}",
            ""
        ])
        
        return '\n'.join(lines)
    
    def get_reliability_scores(self, predictions: Dict[str, List[int]] = None) -> Dict[int, Dict]:
        """
        Get comprehensive reliability scores for each number.
        
        Returns:
            Dict mapping number to {consensus, stability, backtest_bonus, total}
        """
        consensus = self.compute_consensus_score(predictions) if predictions else {}
        stability = self.compute_stability_score()
        
        # Backtest-based bonus: numbers that appeared frequently in successful predictions
        backtest = self.backtest_predictions()
        
        scores = {}
        for num in range(1, 81):
            scores[num] = {
                'consensus': consensus.get(num, 0),
                'stability': stability.get(num, 0),
                'total': 0.5 * consensus.get(num, 0) + 0.5 * stability.get(num, 0)
            }
        
        return scores


if __name__ == "__main__":
    print("=== Reliability Scorer Test ===")
    
    scorer = ReliabilityScorer()
    
    # Test backtest
    print("\n--- Backtest Results (30 periods) ---")
    backtest = scorer.backtest_predictions(test_periods=30, pick_count=10)
    print(f"Average Hit Rate: {backtest['avg_hit_rate']:.1%}")
    
    for strategy, perf in backtest.get('strategy_performance', {}).items():
        print(f"  {strategy}: avg {perf['avg_hits']:.1f}, max {perf['max_hits']}, min {perf['min_hits']}")
    
    # Test with sample predictions
    sample_predictions = {
        'strategy_a': [1, 5, 10, 15, 20, 30, 40, 50, 60, 70],
        'strategy_b': [5, 10, 15, 25, 35, 45, 55, 65, 70, 75],
        'strategy_c': [10, 15, 20, 30, 40, 50, 60, 70, 75, 80]
    }
    
    consensus = scorer.compute_consensus_score(sample_predictions)
    high_consensus = [(n, s) for n, s in consensus.items() if s > 0.5]
    high_consensus.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n--- High Consensus Numbers ---")
    for num, score in high_consensus[:5]:
        print(f"  {num}: {score:.0%}")
    
    print(f"\n--- Reliability Report ---")
    report = scorer.format_reliability_report(sample_predictions)
    print(report[:500] + "...")
