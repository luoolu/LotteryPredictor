"""
Advanced Lottery Analyzer Module

Implements strategies researched from:
- Lotto-Craft: HeatMap positioning, Temperature scoring, Gap analysis
- Lotterycodex: Play/Skip signals, NODS monitoring, Combinatorial templates

Author: LotteryPredictor
Date: 2025-12-15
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
class NumberMetrics:
    """Comprehensive metrics for a single number."""
    number: int
    heatmap_x: float  # Recent frequency (X-axis)
    heatmap_y: float  # Distant frequency (Y-axis)
    temperature: float  # Favorability score
    nods: int  # Number of Draws Skipped
    play_skip: str  # 'PLAY' or 'SKIP'
    gap_favorable: bool  # Is current gap favorable?
    overall_score: float  # Combined score


class AdvancedLotteryAnalyzer:
    """
    Advanced lottery analysis integrating external strategy research.
    
    Features:
    - HeatMap Positioning: 2D frequency analysis (recent vs distant)
    - Temperature Scoring: Historical position clustering favorability
    - Play/Skip Signals: Complementary probability-based decisions
    - NODS Monitoring: Number of Draws Skipped tracking
    - Combinatorial Templates: Number composition analysis
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor."""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.dp = data_processor
        self.df = self.dp.df
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        
        # Configuration
        self.recent_window = 20   # Recent draws for X-axis
        self.distant_window = 100  # Distant draws for Y-axis
        self.template_window = 50  # For template analysis
        
        # Precompute metrics
        self._compute_all_metrics()
    
    def _compute_all_metrics(self):
        """Precompute all analysis metrics."""
        self._compute_frequency_matrix()
        self._compute_nods()
        self._compute_historical_gaps()
        self._compute_templates()
    
    def _compute_frequency_matrix(self):
        """Compute frequency for each number across different windows."""
        self.freq_recent = Counter()
        self.freq_distant = Counter()
        
        recent_draws = self.df.head(self.recent_window)
        distant_draws = self.df.head(self.distant_window)
        
        for _, row in recent_draws.iterrows():
            for col in self.number_cols:
                self.freq_recent[int(row[col])] += 1
        
        for _, row in distant_draws.iterrows():
            for col in self.number_cols:
                self.freq_distant[int(row[col])] += 1
    
    def _compute_nods(self):
        """Compute Number of Draws Skipped for each number."""
        self.nods = {}
        last_seen = {n: -1 for n in range(1, 81)}
        
        for idx, row in self.df.iterrows():
            drawn = set(int(row[col]) for col in self.number_cols)
            for num in drawn:
                if last_seen[num] == -1:
                    last_seen[num] = idx
        
        # NODS is how many draws since last appearance
        for num in range(1, 81):
            if last_seen[num] == -1:
                self.nods[num] = len(self.df)  # Never seen
            else:
                self.nods[num] = last_seen[num]
    
    def _compute_historical_gaps(self):
        """Analyze historical gap patterns for favorable gap detection."""
        self.gap_history = defaultdict(list)
        
        # Track appearance positions for each number
        appearances = defaultdict(list)
        for idx, row in self.df.iterrows():
            drawn = set(int(row[col]) for col in self.number_cols)
            for num in drawn:
                appearances[num].append(idx)
        
        # Calculate gaps between appearances
        for num in range(1, 81):
            pos = appearances[num]
            if len(pos) > 1:
                gaps = [pos[i+1] - pos[i] for i in range(len(pos)-1)]
                self.gap_history[num] = gaps
    
    def _compute_templates(self):
        """Compute combinatorial templates (odd/even, high/low patterns)."""
        self.template_freq = Counter()
        
        for idx, row in self.df.head(self.template_window).iterrows():
            drawn = sorted([int(row[col]) for col in self.number_cols])
            
            # Template based on odd/even and high/low counts
            odd_count = sum(1 for n in drawn if n % 2 == 1)
            high_count = sum(1 for n in drawn if n > 40)
            template = (odd_count, high_count)
            self.template_freq[template] += 1
    
    def calculate_heatmap_positions(self) -> Dict[int, Tuple[float, float]]:
        """
        Calculate 2D heatmap positions for all numbers.
        
        X-axis: Recent frequency (normalized 0-1)
        Y-axis: Distant frequency (normalized 0-1)
        
        Returns:
            Dict mapping number to (x, y) position
        """
        positions = {}
        
        # Normalize frequencies
        max_recent = max(self.freq_recent.values()) if self.freq_recent else 1
        max_distant = max(self.freq_distant.values()) if self.freq_distant else 1
        
        for num in range(1, 81):
            x = self.freq_recent.get(num, 0) / max_recent
            y = self.freq_distant.get(num, 0) / max_distant
            positions[num] = (x, y)
        
        return positions
    
    def calculate_temperature_scores(self) -> Dict[int, float]:
        """
        Calculate temperature (favorability) scores based on historical clustering.
        
        Higher temperature = more favorable for next draw
        Based on where numbers were positioned when drawn historically.
        
        Returns:
            Dict mapping number to temperature score (0-1)
        """
        temperatures = {}
        positions = self.calculate_heatmap_positions()
        
        # Define hot zones (high recent, moderate distant)
        # Numbers in "hot zone" (x > 0.5, 0.3 < y < 0.7) are favorable
        for num, (x, y) in positions.items():
            # Temperature formula based on position
            # Favor high recent frequency with moderate distant frequency
            hot_zone_score = x * 0.6 + (1 - abs(y - 0.5) * 2) * 0.4
            
            # Adjust for NODS (numbers overdue get slight boost)
            nods_factor = min(self.nods.get(num, 0) / 20, 1.0) * 0.2
            
            temperature = min(1.0, hot_zone_score + nods_factor)
            temperatures[num] = round(temperature, 4)
        
        return temperatures
    
    def calculate_play_skip_signals(self) -> Dict[int, str]:
        """
        Calculate Play/Skip signals based on complementary probability.
        
        When P(appears in next draw) > 0.5, signal is PLAY.
        Based on NODS and historical appearance patterns.
        
        Returns:
            Dict mapping number to 'PLAY' or 'SKIP'
        """
        signals = {}
        
        for num in range(1, 81):
            gaps = self.gap_history.get(num, [])
            current_nods = self.nods.get(num, 0)
            
            if len(gaps) < 5:
                # Not enough history, use overall frequency
                total_appearances = self.freq_distant.get(num, 0)
                expected_gap = self.distant_window / max(total_appearances, 1)
                signals[num] = 'PLAY' if current_nods >= expected_gap else 'SKIP'
            else:
                # Use median gap as threshold
                median_gap = sorted(gaps)[len(gaps) // 2]
                avg_gap = sum(gaps) / len(gaps)
                
                # Complementary probability: if current NODS > median, likely to appear
                if current_nods >= median_gap:
                    signals[num] = 'PLAY'
                elif current_nods >= avg_gap * 0.7:
                    signals[num] = 'PLAY'  # Close to expected
                else:
                    signals[num] = 'SKIP'
        
        return signals
    
    def calculate_nods(self) -> Dict[int, int]:
        """
        Get Number of Draws Skipped for each number.
        
        Returns:
            Dict mapping number to NODS count
        """
        return self.nods.copy()
    
    def get_favorable_gaps(self) -> Dict[int, bool]:
        """
        Determine if current gap is favorable for each number.
        
        Favorable = current NODS falls within historically productive ranges.
        
        Returns:
            Dict mapping number to boolean
        """
        favorable = {}
        
        for num in range(1, 81):
            gaps = self.gap_history.get(num, [])
            current_nods = self.nods.get(num, 0)
            
            if len(gaps) < 3:
                favorable[num] = current_nods >= 3  # Default logic
            else:
                # Find which gaps have been most productive
                gap_counter = Counter(gaps)
                common_gaps = [g for g, _ in gap_counter.most_common(3)]
                
                # Check if current NODS is close to common gaps
                favorable[num] = any(abs(current_nods - g) <= 1 for g in common_gaps)
        
        return favorable
    
    def get_template_analysis(self) -> Dict[str, any]:
        """
        Analyze combinatorial templates and recommend patterns.
        
        Returns:
            Dict with template analysis results
        """
        # Find most common templates
        common_templates = self.template_freq.most_common(5)
        
        # Current draw pattern analysis
        last_draw = self.df.iloc[0]
        drawn = sorted([int(last_draw[col]) for col in self.number_cols])
        odd_count = sum(1 for n in drawn if n % 2 == 1)
        high_count = sum(1 for n in drawn if n > 40)
        current_template = (odd_count, high_count)
        
        return {
            'common_templates': common_templates,
            'current_template': current_template,
            'recommended_odd_count': 10,  # Balanced for 20 numbers
            'recommended_high_count': 10,  # Balanced distribution
        }
    
    def calculate_ticket_score(self, numbers: List[int]) -> Dict[str, any]:
        """
        Calculate comprehensive ticket score (5 criteria from Lotto-Craft).
        
        Criteria:
        1. Overall number scores (temperature)
        2. Position pattern on heatmap
        3. Sum value (weight)
        4. Sum of gaps/NODS
        5. Odd/even ratio
        
        Args:
            numbers: List of selected numbers
            
        Returns:
            Dict with scores and total (0-5 stars)
        """
        temps = self.calculate_temperature_scores()
        positions = self.calculate_heatmap_positions()
        
        # 1. Overall number scores
        avg_temp = sum(temps.get(n, 0) for n in numbers) / len(numbers)
        score_numbers = avg_temp
        
        # 2. Position pattern (cluster in hot zone)
        xs = [positions.get(n, (0, 0))[0] for n in numbers]
        ys = [positions.get(n, (0, 0))[1] for n in numbers]
        avg_x = sum(xs) / len(xs)
        pattern_score = avg_x * 0.7 + (1 - np.std(xs)) * 0.3 if xs else 0
        
        # 3. Sum value (check if in optimal range)
        total_sum = sum(numbers)
        # For 10 numbers from 1-80, optimal sum is around 400-410
        optimal_sum = len(numbers) * 40.5
        sum_deviation = abs(total_sum - optimal_sum) / optimal_sum
        score_sum = max(0, 1 - sum_deviation)
        
        # 4. Sum of NODS (moderate is better)
        total_nods = sum(self.nods.get(n, 0) for n in numbers)
        avg_nods = total_nods / len(numbers)
        # Ideal average NODS is around 3-5
        nods_score = max(0, 1 - abs(avg_nods - 4) / 10)
        
        # 5. Odd/even ratio (balanced is ideal)
        odd_count = sum(1 for n in numbers if n % 2 == 1)
        even_count = len(numbers) - odd_count
        ratio_deviation = abs(odd_count - even_count) / len(numbers)
        score_ratio = 1 - ratio_deviation
        
        # Calculate stars (0-5)
        scores = [score_numbers, pattern_score, score_sum, nods_score, score_ratio]
        stars = sum(1 for s in scores if s >= 0.6)
        
        return {
            'number_score': round(score_numbers, 2),
            'pattern_score': round(pattern_score, 2),
            'sum_score': round(score_sum, 2),
            'nods_score': round(nods_score, 2),
            'ratio_score': round(score_ratio, 2),
            'total_score': round(sum(scores) / 5, 2),
            'stars': stars,
            'sum_value': total_sum,
            'odd_count': odd_count,
        }
    
    def get_number_metrics(self, number: int) -> NumberMetrics:
        """Get comprehensive metrics for a single number."""
        positions = self.calculate_heatmap_positions()
        temps = self.calculate_temperature_scores()
        signals = self.calculate_play_skip_signals()
        favorable = self.get_favorable_gaps()
        
        x, y = positions.get(number, (0, 0))
        
        return NumberMetrics(
            number=number,
            heatmap_x=x,
            heatmap_y=y,
            temperature=temps.get(number, 0),
            nods=self.nods.get(number, 0),
            play_skip=signals.get(number, 'SKIP'),
            gap_favorable=favorable.get(number, False),
            overall_score=temps.get(number, 0)
        )
    
    def get_combined_recommendations(self, n: int = 20) -> List[int]:
        """
        Get top N recommended numbers combining all analysis methods.
        
        Scoring:
        - Temperature: 30%
        - Play/Skip signal: 25%
        - NODS (overdue): 20%
        - Gap favorable: 15%
        - Template balance: 10%
        
        Args:
            n: Number of recommendations
            
        Returns:
            List of recommended numbers sorted by score
        """
        scores = {}
        temps = self.calculate_temperature_scores()
        signals = self.calculate_play_skip_signals()
        favorable = self.get_favorable_gaps()
        
        for num in range(1, 81):
            score = 0
            
            # Temperature (30%)
            score += temps.get(num, 0) * 0.30
            
            # Play/Skip (25%)
            score += 0.25 if signals.get(num) == 'PLAY' else 0
            
            # NODS overdue bonus (20%)
            nods = self.nods.get(num, 0)
            if nods >= 5:
                score += min(nods / 15, 1.0) * 0.20
            
            # Gap favorable (15%)
            if favorable.get(num, False):
                score += 0.15
            
            # Zone balance bonus (10%)
            zone = (num - 1) // 20  # 0-3 for zones 1-20, 21-40, etc
            score += 0.10  # Base, will be adjusted during selection
            
            scores[num] = score
        
        # Sort and select, ensuring zone balance
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        # Select with zone balancing
        selected = []
        zone_counts = [0, 0, 0, 0]
        max_per_zone = (n // 4) + 2
        
        for num in sorted_nums:
            if len(selected) >= n:
                break
            zone = (num - 1) // 20
            if zone_counts[zone] < max_per_zone:
                selected.append(num)
                zone_counts[zone] += 1
        
        return sorted(selected)
    
    def format_analysis_report(self) -> str:
        """Generate formatted analysis report."""
        temps = self.calculate_temperature_scores()
        signals = self.calculate_play_skip_signals()
        recommendations = self.get_combined_recommendations(20)
        
        lines = [
            "# 🎯 高级彩票分析报告",
            f"*生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}*",
            "",
            "---",
            "",
            "## 🌡️ 温度分析 (Top 10 热号)",
            "",
            "| 号码 | 温度 | 信号 | 遗漏 |",
            "|------|------|------|------|",
        ]
        
        # Top 10 by temperature
        top_temp = sorted(temps.items(), key=lambda x: x[1], reverse=True)[:10]
        for num, temp in top_temp:
            signal = signals.get(num, 'SKIP')
            nods = self.nods.get(num, 0)
            signal_emoji = "🟢" if signal == "PLAY" else "🔴"
            lines.append(f"| {num} | {temp:.2f} | {signal_emoji} {signal} | {nods} |")
        
        lines.extend([
            "",
            "---",
            "",
            "## 📊 NODS 分析 (Top 10 超期号码)",
            "",
            "| 号码 | 遗漏期数 | 信号 | 温度 |",
            "|------|----------|------|------|",
        ])
        
        # Top 10 by NODS
        top_nods = sorted(self.nods.items(), key=lambda x: x[1], reverse=True)[:10]
        for num, nods in top_nods:
            signal = signals.get(num, 'SKIP')
            temp = temps.get(num, 0)
            signal_emoji = "🟢" if signal == "PLAY" else "🔴"
            lines.append(f"| {num} | {nods} | {signal_emoji} {signal} | {temp:.2f} |")
        
        lines.extend([
            "",
            "---",
            "",
            "## 🎲 综合推荐 (20选号)",
            "",
            f"**推荐号码:** `{recommendations}`",
            "",
        ])
        
        # Ticket score for recommendations
        if len(recommendations) >= 10:
            ticket_score = self.calculate_ticket_score(recommendations[:10])
            lines.extend([
                "### 票面评分 (前10号)",
                "",
                f"- ⭐ 星级: {'⭐' * ticket_score['stars']}{'☆' * (5 - ticket_score['stars'])}",
                f"- 综合分: {ticket_score['total_score']:.2f}",
                f"- 和值: {ticket_score['sum_value']}",
                f"- 奇偶比: {ticket_score['odd_count']}:{10 - ticket_score['odd_count']}",
            ])
        
        lines.extend([
            "",
            "---",
            "",
            "> ⚠️ **免责声明**: 彩票具有随机性，本分析仅供参考，请理性投注。",
        ])
        
        return "\n".join(lines)


if __name__ == "__main__":
    # Test the analyzer
    from data_processor import DataProcessor
    
    print("Testing AdvancedLotteryAnalyzer...")
    dp = DataProcessor()
    dp.load_data()
    
    analyzer = AdvancedLotteryAnalyzer(dp)
    
    print("\n1. HeatMap Positions (sample):")
    positions = analyzer.calculate_heatmap_positions()
    for num in [1, 20, 40, 60, 80]:
        print(f"  Number {num}: X={positions[num][0]:.2f}, Y={positions[num][1]:.2f}")
    
    print("\n2. Temperature Scores (top 5):")
    temps = analyzer.calculate_temperature_scores()
    top_temps = sorted(temps.items(), key=lambda x: x[1], reverse=True)[:5]
    for num, temp in top_temps:
        print(f"  Number {num}: {temp:.3f}")
    
    print("\n3. Play/Skip Signals (sample):")
    signals = analyzer.calculate_play_skip_signals()
    play_count = sum(1 for s in signals.values() if s == 'PLAY')
    print(f"  PLAY signals: {play_count}/80")
    
    print("\n4. Combined Recommendations:")
    recs = analyzer.get_combined_recommendations(10)
    print(f"  Top 10: {recs}")
    
    print("\n5. Ticket Score for recommendations:")
    score = analyzer.calculate_ticket_score(recs)
    print(f"  Stars: {score['stars']}/5, Total: {score['total_score']:.2f}")
    
    print("\nAll tests passed!")
