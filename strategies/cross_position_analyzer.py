"""
Cross-Position Learning Module - 位置交叉学习模块

Analyzes relationships between the 20 positions (k01-k20) in KL8:
- Position pair correlations
- Position-specific number preferences
- Cross-position patterns and transitions
- Position-aware hot/cold analysis
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class CrossPositionAnalyzer:
    """
    Analyzes cross-position relationships for KL8 lottery.
    
    Key insights:
    - K01 is always the smallest number drawn
    - K20 is always the largest number drawn
    - Adjacent positions often have correlated patterns
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.df = data_processor.df
        self.position_cols = [f'k{i:02d}' for i in range(1, 21)]
        
        # Precompute all analysis
        self._compute_position_correlations()
        self._compute_position_preferences()
        self._compute_interval_patterns()
        self._compute_position_heat_cycles()
    
    def _compute_position_correlations(self):
        """
        Compute correlation matrix between all 20 positions.
        Reveals which positions tend to move together.
        """
        position_data = self.df[self.position_cols].values
        self.correlation_matrix = np.corrcoef(position_data.T)
        
        # Find strongly correlated pairs (excluding self-correlation)
        self.strong_correlations = []
        for i in range(20):
            for j in range(i+1, 20):
                corr = self.correlation_matrix[i, j]
                if abs(corr) > 0.3:  # Threshold for significance
                    self.strong_correlations.append({
                        'pos1': i + 1,
                        'pos2': j + 1,
                        'correlation': corr
                    })
        
        # Sort by absolute correlation
        self.strong_correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
    
    def _compute_position_preferences(self):
        """
        Compute position-specific number preferences.
        For each position, track frequency of each number 1-80.
        """
        self.position_number_freq = {}
        
        for pos_idx, pos in enumerate(self.position_cols):
            freq = defaultdict(int)
            for val in self.df[pos]:
                freq[val] += 1
            
            # Normalize to probability
            total = sum(freq.values())
            self.position_number_freq[pos_idx + 1] = {
                num: count / total for num, count in freq.items()
            }
        
        # Compute position range statistics
        self.position_stats = {}
        for pos_idx, pos in enumerate(self.position_cols):
            vals = self.df[pos].values
            self.position_stats[pos_idx + 1] = {
                'mean': np.mean(vals),
                'std': np.std(vals),
                'min': np.min(vals),
                'max': np.max(vals),
                'median': np.median(vals),
                'q25': np.percentile(vals, 25),
                'q75': np.percentile(vals, 75)
            }
    
    def _compute_interval_patterns(self):
        """
        Analyze intervals between adjacent positions.
        Interval = k(n+1) - k(n)
        """
        self.interval_patterns = {}
        
        for i in range(19):  # 19 intervals between 20 positions
            pos_curr = self.position_cols[i]
            pos_next = self.position_cols[i + 1]
            
            intervals = self.df[pos_next] - self.df[pos_curr]
            
            self.interval_patterns[i + 1] = {
                'mean_interval': intervals.mean(),
                'std_interval': intervals.std(),
                'min_interval': intervals.min(),
                'max_interval': intervals.max(),
                'mode_interval': intervals.mode().values[0] if len(intervals.mode()) > 0 else 1
            }
        
        # Compute recent interval trends
        recent_n = min(30, len(self.df))
        recent_df = self.df.tail(recent_n)
        
        self.recent_interval_trends = {}
        for i in range(19):
            pos_curr = self.position_cols[i]
            pos_next = self.position_cols[i + 1]
            
            recent_intervals = recent_df[pos_next] - recent_df[pos_curr]
            self.recent_interval_trends[i + 1] = {
                'recent_mean': recent_intervals.mean(),
                'recent_std': recent_intervals.std()
            }
    
    def _compute_position_heat_cycles(self):
        """
        Compute position-aware hot/cold cycles.
        Track which numbers are "hot" at specific positions.
        """
        recent_n = min(30, len(self.df))
        recent_df = self.df.tail(recent_n)
        historical_df = self.df.iloc[:-recent_n] if len(self.df) > recent_n else self.df
        
        self.position_heat = {}
        
        for pos_idx, pos in enumerate(self.position_cols):
            # Recent frequency
            recent_freq = defaultdict(int)
            for val in recent_df[pos]:
                recent_freq[val] += 1
            
            # Historical frequency  
            hist_freq = defaultdict(int)
            for val in historical_df[pos]:
                hist_freq[val] += 1
            
            # Calculate heat score: (recent_freq / recent_n) / (hist_freq / len(hist))
            heat_scores = {}
            hist_n = len(historical_df)
            
            for num in range(1, 81):
                recent_rate = recent_freq.get(num, 0) / recent_n
                hist_rate = hist_freq.get(num, 0) / hist_n if hist_n > 0 else 0
                
                if hist_rate > 0:
                    heat_scores[num] = recent_rate / hist_rate
                else:
                    heat_scores[num] = recent_rate * 10 if recent_rate > 0 else 0
            
            self.position_heat[pos_idx + 1] = heat_scores
    
    def get_position_based_scores(self) -> Dict[int, float]:
        """
        Generate prediction scores based on cross-position analysis.
        
        Returns:
            Dict mapping number 1-80 to score
        """
        scores = {n: 0.0 for n in range(1, 81)}
        
        # Get last draw for context
        last_draw = self.df.iloc[-1]
        last_numbers = [last_draw[pos] for pos in self.position_cols]
        
        # Factor 1: Position preference scoring
        # More weight to numbers fitting expected position ranges
        for pos_idx in range(1, 21):
            stats = self.position_stats[pos_idx]
            mean, std = stats['mean'], stats['std']
            
            for num in range(1, 81):
                # Gaussian weighting based on position mean
                z_score = abs(num - mean) / std if std > 0 else 0
                if z_score < 2:  # Within 2 std
                    weight = np.exp(-0.5 * z_score ** 2) * 0.3
                    scores[num] += weight
        
        # Factor 2: Position heat scoring
        for pos_idx in range(1, 21):
            heat = self.position_heat.get(pos_idx, {})
            for num, heat_score in heat.items():
                if heat_score > 1.2:  # Hot at this position
                    scores[num] += 0.2 * (heat_score - 1)
        
        # Factor 3: Interval pattern scoring
        # Predict likely next positions based on interval patterns
        for i in range(19):
            pattern = self.interval_patterns[i + 1]
            trend = self.recent_interval_trends[i + 1]
            
            # If recent intervals are below average, expect expansion
            if trend['recent_mean'] < pattern['mean_interval'] * 0.9:
                # Numbers further apart may be selected
                for num in range(1, 81):
                    if num > last_numbers[i]:
                        expected_interval = pattern['mean_interval'] * 1.1
                        if abs(num - last_numbers[i] - expected_interval) < pattern['std_interval']:
                            scores[num] += 0.15
        
        # Factor 4: Position correlation bonus
        # If position pairs are strongly correlated, boost related numbers
        for corr_info in self.strong_correlations[:5]:
            pos1, pos2 = corr_info['pos1'], corr_info['pos2']
            corr = corr_info['correlation']
            
            # Numbers in the expected range for both positions get bonus
            stats1, stats2 = self.position_stats[pos1], self.position_stats[pos2]
            
            for num in range(1, 81):
                in_range1 = stats1['q25'] <= num <= stats1['q75']
                in_range2 = stats2['q25'] <= num <= stats2['q75']
                
                if in_range1 or in_range2:
                    scores[num] += 0.1 * abs(corr)
        
        # Normalize scores
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v / max_score for k, v in scores.items()}
        
        return scores
    
    def get_position_insights(self) -> Dict:
        """
        Get human-readable insights from position analysis.
        """
        insights = {
            'top_correlations': self.strong_correlations[:5],
            'position_ranges': {},
            'hot_positions': {},
            'interval_anomalies': []
        }
        
        # Summarize position ranges
        for pos_idx in range(1, 21):
            stats = self.position_stats[pos_idx]
            insights['position_ranges'][f'K{pos_idx:02d}'] = {
                'typical_range': f"{stats['q25']:.0f}-{stats['q75']:.0f}",
                'mean': f"{stats['mean']:.1f}"
            }
        
        # Find hot numbers at each position (top 3)
        for pos_idx in range(1, 21):
            heat = self.position_heat.get(pos_idx, {})
            sorted_heat = sorted(heat.items(), key=lambda x: x[1], reverse=True)[:3]
            insights['hot_positions'][f'K{pos_idx:02d}'] = [
                {'number': num, 'heat': f"{score:.2f}x"} 
                for num, score in sorted_heat if score > 1.2
            ]
        
        # Find interval anomalies
        for i in range(1, 20):
            pattern = self.interval_patterns[i]
            trend = self.recent_interval_trends[i]
            
            deviation = (trend['recent_mean'] - pattern['mean_interval']) / pattern['std_interval']
            if abs(deviation) > 1.5:
                insights['interval_anomalies'].append({
                    'interval': f'K{i:02d}-K{i+1:02d}',
                    'expected': f"{pattern['mean_interval']:.1f}",
                    'recent': f"{trend['recent_mean']:.1f}",
                    'status': 'compressed' if deviation < 0 else 'expanded'
                })
        
        return insights
    
    def get_top_recommendations(self, n: int = 10) -> List[int]:
        """Get top N recommended numbers based on position analysis"""
        scores = self.get_position_based_scores()
        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [num for num, _ in sorted_nums[:n]]


if __name__ == "__main__":
    print("=== Cross-Position Analyzer Test ===")
    
    analyzer = CrossPositionAnalyzer()
    
    print(f"\nTop 5 Position Correlations:")
    for corr in analyzer.strong_correlations[:5]:
        print(f"  K{corr['pos1']:02d} ↔ K{corr['pos2']:02d}: {corr['correlation']:.3f}")
    
    print(f"\nPosition-based Top 10 Recommendations:")
    top_10 = analyzer.get_top_recommendations(10)
    print(f"  {sorted(top_10)}")
    
    insights = analyzer.get_position_insights()
    print(f"\nInterval Anomalies:")
    for anomaly in insights['interval_anomalies']:
        print(f"  {anomaly['interval']}: {anomaly['status']} (expected {anomaly['expected']}, recent {anomaly['recent']})")
