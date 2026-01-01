"""
Relationship Analyzer Module - 综合号码关系分析器

Analyzes multi-dimensional relationships between lottery numbers:
1. Co-occurrence: Numbers that appear together frequently
2. Temporal: Markov transitions, periodicity, omission patterns
3. Positional: K01-K20 position preferences and correlations
4. Structural: Sum value, odd/even, zone distribution

This module provides the foundation for tiered jackpot strategies.
"""

import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from itertools import combinations
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class IronTriangle:
    """铁三角结构 - 三个号码的强关联组合"""
    numbers: Tuple[int, int, int]
    cooccurrence_count: int
    strength_score: float
    last_occurrence: int  # 最近一次同时出现的期数


@dataclass
class NumberPair:
    """号码对关系"""
    num1: int
    num2: int
    cooccurrence_count: int
    total_draws: int
    cooccurrence_rate: float
    is_strong: bool  # 共现率 > 期望值
    is_exclusive: bool  # 共现率 < 期望值的一半


@dataclass  
class RelationshipScore:
    """号码综合关系得分"""
    number: int
    cooccurrence_score: float
    temporal_score: float
    positional_score: float
    structural_score: float
    total_score: float


class RelationshipAnalyzer:
    """
    综合号码关系分析器
    
    Provides multi-dimensional relationship analysis for lottery prediction:
    - Co-occurrence matrix and strong pairs/triangles
    - Markov transition probabilities
    - Periodicity detection
    - Structural pattern matching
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
        self.n_draws = len(self.all_numbers)
        
        # Pre-compute relationship matrices
        self._build_cooccurrence_matrix()
        self._find_iron_triangles()
        self._compute_markov_transitions()
        self._analyze_periodicity()
        self._compute_structural_patterns()
    
    def _build_cooccurrence_matrix(self):
        """
        构建共现矩阵
        
        Matrix[i][j] = 号码i和号码j同时出现的次数
        """
        self.cooccurrence_matrix = np.zeros((81, 81), dtype=int)
        
        for draw in self.all_numbers:
            draw_set = set(draw)
            for i in draw_set:
                for j in draw_set:
                    if i != j:
                        self.cooccurrence_matrix[i][j] += 1
        
        # Expected cooccurrence rate (binomial)
        # P(both appear) = C(18,20) / C(80,20) * 2 for single draw
        # Simplified: each number appears in ~25% of draws (20/80)
        # Expected pair cooccurrence ~ n_draws * 0.25 * 0.25 * adjustment
        self.expected_cooccurrence = self.n_draws * (20/80) * (19/79)
        
        # Identify strong and exclusive pairs
        self.strong_pairs: List[NumberPair] = []
        self.exclusive_pairs: List[NumberPair] = []
        
        for i in range(1, 81):
            for j in range(i + 1, 81):
                count = self.cooccurrence_matrix[i][j]
                rate = count / self.n_draws
                expected_rate = self.expected_cooccurrence / self.n_draws
                
                is_strong = rate > expected_rate * 1.3  # 30% above expected
                is_exclusive = rate < expected_rate * 0.5  # 50% below expected
                
                pair = NumberPair(
                    num1=i, num2=j,
                    cooccurrence_count=count,
                    total_draws=self.n_draws,
                    cooccurrence_rate=rate,
                    is_strong=is_strong,
                    is_exclusive=is_exclusive
                )
                
                if is_strong:
                    self.strong_pairs.append(pair)
                if is_exclusive:
                    self.exclusive_pairs.append(pair)
        
        # Sort by cooccurrence count
        self.strong_pairs.sort(key=lambda x: x.cooccurrence_count, reverse=True)
        self.exclusive_pairs.sort(key=lambda x: x.cooccurrence_count)
    
    def _find_iron_triangles(self, min_count: int = None):
        """
        发现铁三角 - 三个号码频繁同时出现的组合
        
        Iron triangles are sets of 3 numbers that co-occur significantly
        more often than random chance would predict.
        """
        if min_count is None:
            # Expected triple cooccurrence
            min_count = max(3, int(self.n_draws * (20/80) * (19/79) * (18/78) * 1.5))
        
        # Count triple occurrences
        triple_counts = Counter()
        triple_last_occurrence = {}
        
        for idx, draw in enumerate(self.all_numbers):
            draw_sorted = tuple(sorted(draw))
            for triple in combinations(draw_sorted, 3):
                triple_counts[triple] += 1
                triple_last_occurrence[triple] = idx
        
        # Find significant triangles
        self.iron_triangles: List[IronTriangle] = []
        
        for triple, count in triple_counts.most_common(100):
            if count >= min_count:
                # Calculate strength score based on excess over expected
                expected = self.n_draws * (20/80) * (19/79) * (18/78)
                strength = count / max(expected, 1)
                
                self.iron_triangles.append(IronTriangle(
                    numbers=triple,
                    cooccurrence_count=count,
                    strength_score=strength,
                    last_occurrence=triple_last_occurrence.get(triple, -1)
                ))
        
        # Sort by strength
        self.iron_triangles.sort(key=lambda x: x.strength_score, reverse=True)
    
    def _compute_markov_transitions(self):
        """
        计算马尔可夫转移概率
        
        For each number, compute the probability that other numbers
        appear in the next draw given this number appeared.
        """
        self.markov_matrix = np.zeros((81, 81))
        transition_counts = np.zeros((81, 81))
        number_occurrences = np.zeros(81)
        
        for idx in range(len(self.all_numbers) - 1):
            current_draw = set(self.all_numbers[idx])
            next_draw = set(self.all_numbers[idx + 1])
            
            for curr_num in current_draw:
                number_occurrences[curr_num] += 1
                for next_num in next_draw:
                    transition_counts[curr_num][next_num] += 1
        
        # Normalize to get probabilities
        for i in range(1, 81):
            if number_occurrences[i] > 0:
                self.markov_matrix[i] = transition_counts[i] / number_occurrences[i]
        
        # Compute Markov scores (deviation from expected 20/80 = 0.25)
        expected_prob = 20 / 80
        self.markov_scores = {}
        
        last_draw = set(self.all_numbers[-1])
        for num in range(1, 81):
            # Score based on transition probabilities from last draw
            score = 0
            for prev_num in last_draw:
                score += self.markov_matrix[prev_num][num] - expected_prob
            self.markov_scores[num] = score / len(last_draw)
    
    def _analyze_periodicity(self):
        """
        分析号码周期规律
        
        For each number, detect if it appears with regular intervals.
        """
        self.periodicity = {}
        
        for num in range(1, 81):
            # Find all occurrences
            occurrences = []
            for idx, draw in enumerate(self.all_numbers):
                if num in draw:
                    occurrences.append(idx)
            
            if len(occurrences) < 5:
                self.periodicity[num] = {
                    'avg_gap': float('inf'),
                    'gap_std': float('inf'),
                    'current_gap': self.n_draws - occurrences[-1] if occurrences else self.n_draws,
                    'cycle_position': 0,
                    'is_periodic': False
                }
                continue
            
            # Calculate gaps between occurrences
            gaps = [occurrences[i+1] - occurrences[i] for i in range(len(occurrences)-1)]
            avg_gap = np.mean(gaps)
            gap_std = np.std(gaps)
            current_gap = self.n_draws - 1 - occurrences[-1]
            
            # Periodicity score: low std relative to mean indicates regularity
            is_periodic = gap_std / avg_gap < 0.5 if avg_gap > 0 else False
            cycle_position = current_gap / avg_gap if avg_gap > 0 else 0
            
            self.periodicity[num] = {
                'avg_gap': avg_gap,
                'gap_std': gap_std,
                'current_gap': current_gap,
                'cycle_position': cycle_position,
                'is_periodic': is_periodic,
                'is_due': cycle_position >= 1.0
            }
    
    def _compute_structural_patterns(self):
        """
        计算结构模式统计
        
        Analyze historical patterns for sum values, odd/even ratios, etc.
        """
        # Analyze last N draws for patterns
        window = min(100, self.n_draws)
        recent_draws = self.all_numbers[-window:]
        
        # Sum value analysis
        sum_values = [sum(draw) for draw in recent_draws]
        self.sum_stats = {
            'mean': np.mean(sum_values),
            'std': np.std(sum_values),
            'min': min(sum_values),
            'max': max(sum_values),
            'optimal_range': (
                int(np.mean(sum_values) - np.std(sum_values)),
                int(np.mean(sum_values) + np.std(sum_values))
            )
        }
        
        # Odd/even analysis
        odd_counts = [sum(1 for n in draw if n % 2 == 1) for draw in recent_draws]
        self.odd_even_stats = {
            'mean_odd': np.mean(odd_counts),
            'std': np.std(odd_counts),
            'optimal_odd': round(np.mean(odd_counts)),
            'optimal_range': (
                max(0, int(np.mean(odd_counts) - np.std(odd_counts))),
                min(20, int(np.mean(odd_counts) + np.std(odd_counts)))
            )
        }
        
        # Zone analysis (4 zones: 1-20, 21-40, 41-60, 61-80)
        zone_counts = []
        for draw in recent_draws:
            zones = [0, 0, 0, 0]
            for n in draw:
                zones[(n - 1) // 20] += 1
            zone_counts.append(zones)
        
        self.zone_stats = {
            'mean': np.mean(zone_counts, axis=0),
            'optimal': [5, 5, 5, 5]  # Balanced distribution
        }
        
        # AC value analysis (complexity)
        ac_values = []
        for draw in recent_draws:
            sorted_draw = sorted(draw)
            diffs = set()
            for i in range(len(sorted_draw)):
                for j in range(i + 1, len(sorted_draw)):
                    diffs.add(sorted_draw[j] - sorted_draw[i])
            ac = len(diffs) - (len(sorted_draw) - 1)
            ac_values.append(ac)
        
        self.ac_stats = {
            'mean': np.mean(ac_values),
            'std': np.std(ac_values),
            'optimal_range': (
                int(np.mean(ac_values) - np.std(ac_values)),
                int(np.mean(ac_values) + np.std(ac_values))
            )
        }
    
    def get_cooccurrence_score(self, number: int) -> float:
        """
        获取号码的共现关系得分
        
        Based on how many strong pairs this number belongs to
        and if it's part of any iron triangles.
        """
        score = 0.0
        
        # Strong pairs contribution
        for pair in self.strong_pairs[:50]:
            if number == pair.num1 or number == pair.num2:
                score += pair.cooccurrence_rate / self.expected_cooccurrence * self.n_draws * 0.1
        
        # Iron triangle contribution
        for triangle in self.iron_triangles[:20]:
            if number in triangle.numbers:
                score += triangle.strength_score * 0.3
        
        # Exclusive pairs penalty (avoid numbers with many exclusions)
        for pair in self.exclusive_pairs[:30]:
            if number == pair.num1 or number == pair.num2:
                score -= 0.05
        
        return min(1.0, max(0.0, score))
    
    def get_temporal_score(self, number: int) -> float:
        """
        获取号码的时序关系得分
        
        Combines Markov transition and periodicity analysis.
        """
        score = 0.0
        
        # Markov score (normalized)
        markov = self.markov_scores.get(number, 0)
        score += (markov + 0.2) / 0.4 * 0.5  # Normalize to 0-0.5
        
        # Periodicity score
        period_info = self.periodicity.get(number, {})
        if period_info.get('is_due', False):
            score += 0.3
        elif period_info.get('cycle_position', 0) > 0.8:
            score += 0.2
        
        return min(1.0, max(0.0, score))
    
    def get_positional_score(self, number: int) -> float:
        """
        获取号码的位置关系得分
        
        Based on position preferences from historical data.
        """
        # Calculate position frequency for this number
        position_counts = np.zeros(20)
        total_appearances = 0
        
        for draw in self.all_numbers[-200:]:  # Recent draws
            sorted_draw = sorted(draw)
            for pos, num in enumerate(sorted_draw):
                if num == number:
                    position_counts[pos] += 1
                    total_appearances += 1
                    break
        
        if total_appearances == 0:
            return 0.3  # Neutral score for never-appeared numbers
        
        # Score based on position consistency
        position_probs = position_counts / total_appearances
        max_prob = np.max(position_probs)
        
        # Higher score for numbers with clear position preference
        return min(1.0, 0.3 + max_prob * 0.7)
    
    def get_structural_score(self, number: int, current_selection: List[int] = None) -> float:
        """
        获取号码的结构贡献得分
        
        Evaluates how well this number contributes to optimal structure.
        """
        if current_selection is None:
            current_selection = []
        
        score = 0.5  # Base score
        
        # Zone balance contribution
        zone = (number - 1) // 20
        zone_counts = [0, 0, 0, 0]
        for n in current_selection:
            zone_counts[(n - 1) // 20] += 1
        
        # Favor numbers from under-represented zones
        if zone_counts[zone] < self.zone_stats['optimal'][zone]:
            score += 0.2
        
        # Odd/even balance
        current_odd = sum(1 for n in current_selection if n % 2 == 1)
        if number % 2 == 1:
            if current_odd < self.odd_even_stats['optimal_odd']:
                score += 0.1
        else:
            if current_odd >= self.odd_even_stats['optimal_odd']:
                score += 0.1
        
        return min(1.0, score)
    
    def get_relationship_scores(self, current_selection: List[int] = None) -> Dict[int, RelationshipScore]:
        """
        获取所有号码的综合关系得分
        
        Returns comprehensive scores for all 80 numbers.
        """
        scores = {}
        
        for num in range(1, 81):
            cooccurrence = self.get_cooccurrence_score(num)
            temporal = self.get_temporal_score(num)
            positional = self.get_positional_score(num)
            structural = self.get_structural_score(num, current_selection)
            
            # Weighted combination
            total = (
                cooccurrence * 0.25 +
                temporal * 0.35 +
                positional * 0.15 +
                structural * 0.25
            )
            
            scores[num] = RelationshipScore(
                number=num,
                cooccurrence_score=cooccurrence,
                temporal_score=temporal,
                positional_score=positional,
                structural_score=structural,
                total_score=total
            )
        
        return scores
    
    def get_top_numbers_by_relationship(self, n: int = 20) -> List[int]:
        """获取关系得分最高的n个号码"""
        scores = self.get_relationship_scores()
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x].total_score, reverse=True)
        return sorted_nums[:n]
    
    def get_iron_triangle_numbers(self, n_triangles: int = 5) -> Set[int]:
        """获取前n个铁三角包含的所有号码"""
        numbers = set()
        for triangle in self.iron_triangles[:n_triangles]:
            numbers.update(triangle.numbers)
        return numbers
    
    def validate_structure(self, numbers: List[int]) -> Dict:
        """
        验证号码组合的结构合理性
        
        Returns validation results with scores.
        """
        sorted_nums = sorted(numbers)
        
        # Sum value check
        total_sum = sum(sorted_nums)
        sum_ok = self.sum_stats['optimal_range'][0] <= total_sum <= self.sum_stats['optimal_range'][1]
        
        # Odd/even check
        odd_count = sum(1 for n in sorted_nums if n % 2 == 1)
        odd_ok = self.odd_even_stats['optimal_range'][0] <= odd_count <= self.odd_even_stats['optimal_range'][1]
        
        # Zone balance check
        zone_counts = [0, 0, 0, 0]
        for n in sorted_nums:
            zone_counts[(n - 1) // 20] += 1
        zone_ok = all(z >= 1 for z in zone_counts) if len(sorted_nums) >= 10 else True
        
        # AC value check
        diffs = set()
        for i in range(len(sorted_nums)):
            for j in range(i + 1, len(sorted_nums)):
                diffs.add(sorted_nums[j] - sorted_nums[i])
        ac = len(diffs) - (len(sorted_nums) - 1)
        ac_ok = self.ac_stats['optimal_range'][0] <= ac <= self.ac_stats['optimal_range'][1]
        
        return {
            'sum_value': total_sum,
            'sum_ok': sum_ok,
            'sum_optimal': self.sum_stats['optimal_range'],
            'odd_count': odd_count,
            'odd_ok': odd_ok,
            'odd_optimal': self.odd_even_stats['optimal_range'],
            'zone_counts': zone_counts,
            'zone_ok': zone_ok,
            'ac_value': ac,
            'ac_ok': ac_ok,
            'ac_optimal': self.ac_stats['optimal_range'],
            'overall_valid': sum_ok and odd_ok and zone_ok and ac_ok,
            'validity_score': (sum_ok + odd_ok + zone_ok + ac_ok) / 4
        }
    
    def format_analysis_report(self) -> str:
        """生成分析报告"""
        lines = []
        lines.append("# 🔗 号码关系分析报告")
        lines.append("")
        
        # Iron Triangles
        lines.append("## 🔺 铁三角关系 (Iron Triangles)")
        lines.append("")
        for i, tri in enumerate(self.iron_triangles[:5]):
            lines.append(f"{i+1}. **{tri.numbers}** - 共现{tri.cooccurrence_count}次, 强度{tri.strength_score:.2f}")
        lines.append("")
        
        # Strong Pairs
        lines.append("## 💪 强共现对 (Strong Pairs)")
        lines.append("")
        lines.append("| 号码对 | 共现次数 | 共现率 |")
        lines.append("|--------|----------|--------|")
        for pair in self.strong_pairs[:10]:
            lines.append(f"| ({pair.num1}, {pair.num2}) | {pair.cooccurrence_count} | {pair.cooccurrence_rate:.2%} |")
        lines.append("")
        
        # Markov Hot Targets
        lines.append("## 🔥 马尔可夫热点")
        lines.append("")
        hot_targets = sorted(self.markov_scores.items(), key=lambda x: x[1], reverse=True)[:10]
        lines.append(f"基于最近一期转移概率最高的号码: `{[t[0] for t in hot_targets]}`")
        lines.append("")
        
        # Periodic Due Numbers
        lines.append("## ⏰ 周期触发号码")
        lines.append("")
        due_nums = [num for num, info in self.periodicity.items() if info.get('is_due', False)]
        lines.append(f"周期已到达的号码: `{sorted(due_nums)[:10]}`")
        lines.append("")
        
        # Structural Stats
        lines.append("## 📊 结构统计")
        lines.append("")
        lines.append(f"- **和值最优区间**: {self.sum_stats['optimal_range']}")
        lines.append(f"- **奇数最优数量**: {self.odd_even_stats['optimal_odd']} (范围 {self.odd_even_stats['optimal_range']})")
        lines.append(f"- **AC值最优区间**: {self.ac_stats['optimal_range']}")
        
        return "\n".join(lines)


if __name__ == "__main__":
    print("=== Relationship Analyzer Test ===")
    
    analyzer = RelationshipAnalyzer()
    
    print(f"\nFound {len(analyzer.iron_triangles)} iron triangles")
    print(f"Top 5 iron triangles:")
    for tri in analyzer.iron_triangles[:5]:
        print(f"  {tri.numbers}: count={tri.cooccurrence_count}, strength={tri.strength_score:.2f}")
    
    print(f"\nFound {len(analyzer.strong_pairs)} strong pairs")
    print(f"Top 5 strong pairs:")
    for pair in analyzer.strong_pairs[:5]:
        print(f"  ({pair.num1}, {pair.num2}): count={pair.cooccurrence_count}, rate={pair.cooccurrence_rate:.2%}")
    
    print(f"\nTop 10 by relationship score:")
    top_10 = analyzer.get_top_numbers_by_relationship(10)
    print(f"  {top_10}")
    
    # Validate structure
    print(f"\nStructure validation for top 10:")
    validation = analyzer.validate_structure(top_10)
    print(f"  Sum: {validation['sum_value']} (OK: {validation['sum_ok']})")
    print(f"  Odd: {validation['odd_count']} (OK: {validation['odd_ok']})")
    print(f"  Zones: {validation['zone_counts']} (OK: {validation['zone_ok']})")
    print(f"  Overall valid: {validation['overall_valid']}")
