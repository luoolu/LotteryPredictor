"""
Information Entropy Strategy Module - 信息论熵值策略

基于Shannon信息熵理论，评估号码组合的"信息量"和"惊喜度"。
选择熵值适中的组合，避免极端常见或极端罕见的模式。

理论基础:
- Shannon熵: H(X) = -Σ p(x) * log2(p(x))
- 高熵 = 高不确定性 = 更均匀分布
- 低熵 = 低不确定性 = 更集中分布

应用于彩票:
- 计算历史组合特征的熵值分布
- 选择接近历史平均熵的组合
- 避免极端高熵(过于分散)或极端低熵(过于集中)的组合

Author: LotteryPredictor Research Team
Date: 2026-01-15
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter
from scipy.stats import entropy
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class EntropyAnalyzer:
    """
    信息熵分析器

    分析历史开奖数据的熵值分布，并用于优化号码选择
    """

    def __init__(self, data_processor=None):
        """
        初始化信息熵分析器

        Args:
            data_processor: 数据处理器实例
        """
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()

        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values

        # 计算历史熵值分布
        self._compute_entropy_distributions()

    def _compute_entropy_distributions(self):
        """计算历史开奖的各种熵值分布"""

        self.zone_entropy_history = []
        self.tail_entropy_history = []
        self.gap_entropy_history = []
        self.odd_even_entropy_history = []

        for draw in self.all_numbers:
            sorted_draw = sorted(draw)

            # 区间熵 (4区)
            zones = [(n - 1) // 20 for n in sorted_draw]
            zone_counts = [zones.count(z) for z in range(4)]
            self.zone_entropy_history.append(self._safe_entropy(zone_counts))

            # 尾数熵 (0-9)
            tails = [n % 10 for n in sorted_draw]
            tail_counts = [tails.count(t) for t in range(10)]
            self.tail_entropy_history.append(self._safe_entropy(tail_counts))

            # 间隔熵 (相邻号码差值)
            gaps = [sorted_draw[i+1] - sorted_draw[i] for i in range(len(sorted_draw)-1)]
            gap_counter = Counter(gaps)
            gap_counts = list(gap_counter.values())
            self.gap_entropy_history.append(self._safe_entropy(gap_counts))

            # 奇偶熵
            odd_count = sum(1 for n in sorted_draw if n % 2 == 1)
            even_count = 20 - odd_count
            self.odd_even_entropy_history.append(self._safe_entropy([odd_count, even_count]))

        # 计算统计量
        self.zone_entropy_mean = np.mean(self.zone_entropy_history)
        self.zone_entropy_std = np.std(self.zone_entropy_history)

        self.tail_entropy_mean = np.mean(self.tail_entropy_history)
        self.tail_entropy_std = np.std(self.tail_entropy_history)

        self.gap_entropy_mean = np.mean(self.gap_entropy_history)
        self.gap_entropy_std = np.std(self.gap_entropy_history)

        self.odd_even_entropy_mean = np.mean(self.odd_even_entropy_history)
        self.odd_even_entropy_std = np.std(self.odd_even_entropy_history)

    def _safe_entropy(self, counts: List[int]) -> float:
        """计算熵值，处理零值情况"""
        total = sum(counts)
        if total == 0:
            return 0.0
        probs = [c / total for c in counts if c > 0]
        return entropy(probs, base=2)

    def compute_combination_entropy(self, numbers: List[int]) -> Dict:
        """
        计算一组号码的各维度熵值

        Args:
            numbers: 号码列表 (长度应为10或20)

        Returns:
            Dict containing entropy values and scores
        """
        sorted_nums = sorted(numbers)
        n = len(sorted_nums)

        # 区间熵
        zones = [(num - 1) // 20 for num in sorted_nums]
        zone_counts = [zones.count(z) for z in range(4)]
        zone_entropy = self._safe_entropy(zone_counts)

        # 尾数熵
        tails = [num % 10 for num in sorted_nums]
        tail_counts = [tails.count(t) for t in range(10)]
        tail_entropy = self._safe_entropy(tail_counts)

        # 间隔熵
        gaps = [sorted_nums[i+1] - sorted_nums[i] for i in range(n-1)]
        gap_counter = Counter(gaps)
        gap_entropy = self._safe_entropy(list(gap_counter.values()))

        # 奇偶熵
        odd_count = sum(1 for num in sorted_nums if num % 2 == 1)
        even_count = n - odd_count
        odd_even_entropy = self._safe_entropy([odd_count, even_count])

        # 计算偏离分数 (越接近历史均值越好)
        zone_deviation = abs(zone_entropy - self.zone_entropy_mean) / max(self.zone_entropy_std, 0.01)
        tail_deviation = abs(tail_entropy - self.tail_entropy_mean) / max(self.tail_entropy_std, 0.01)
        gap_deviation = abs(gap_entropy - self.gap_entropy_mean) / max(self.gap_entropy_std, 0.01)
        odd_even_deviation = abs(odd_even_entropy - self.odd_even_entropy_mean) / max(self.odd_even_entropy_std, 0.01)

        # 总偏离分数 (越低越好)
        total_deviation = (zone_deviation + tail_deviation + gap_deviation + odd_even_deviation) / 4

        # 质量分数 (100 - 偏离分数的标准化)
        quality_score = max(0, 100 - total_deviation * 20)

        return {
            'zone_entropy': zone_entropy,
            'tail_entropy': tail_entropy,
            'gap_entropy': gap_entropy,
            'odd_even_entropy': odd_even_entropy,
            'zone_deviation': zone_deviation,
            'tail_deviation': tail_deviation,
            'gap_deviation': gap_deviation,
            'odd_even_deviation': odd_even_deviation,
            'total_deviation': total_deviation,
            'quality_score': quality_score,
            'historical_means': {
                'zone': self.zone_entropy_mean,
                'tail': self.tail_entropy_mean,
                'gap': self.gap_entropy_mean,
                'odd_even': self.odd_even_entropy_mean
            }
        }

    def filter_by_entropy(self, candidates: List[List[int]],
                          top_n: int = 10,
                          min_quality: float = 60.0) -> List[Tuple[List[int], float]]:
        """
        根据熵值质量过滤候选组合

        Args:
            candidates: 候选号码组合列表
            top_n: 返回前N个最佳组合
            min_quality: 最低质量分数阈值

        Returns:
            List of (numbers, quality_score) tuples
        """
        scored_candidates = []

        for combo in candidates:
            entropy_info = self.compute_combination_entropy(combo)
            if entropy_info['quality_score'] >= min_quality:
                scored_candidates.append((combo, entropy_info['quality_score']))

        # 按质量分数排序
        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        return scored_candidates[:top_n]

    def optimize_combination(self, candidates: List[int], pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        从候选号码中优化选择，最大化熵质量分数

        Args:
            candidates: 候选号码池
            pick_count: 要选择的号码数量

        Returns:
            (优化后的号码列表, 熵分析详情)
        """
        import itertools
        import random

        if len(candidates) <= pick_count:
            entropy_info = self.compute_combination_entropy(candidates)
            return (sorted(candidates), entropy_info)

        # 使用采样+贪心方法
        best_combo = None
        best_score = -1
        best_info = None

        # 采样多个随机组合
        n_samples = min(1000, len(list(itertools.combinations(range(len(candidates)), pick_count))))

        for _ in range(n_samples):
            sample = random.sample(candidates, pick_count)
            entropy_info = self.compute_combination_entropy(sample)

            if entropy_info['quality_score'] > best_score:
                best_score = entropy_info['quality_score']
                best_combo = sample
                best_info = entropy_info

        return (sorted(best_combo), best_info)

    def get_entropy_recommendation(self, top_n: int = 20) -> Tuple[List[int], Dict]:
        """
        基于熵分析给出推荐号码

        策略: 选择使组合熵值接近历史均值的号码

        Args:
            top_n: 推荐号码数量

        Returns:
            (推荐号码列表, 分析详情)
        """
        # 1. 分析各号码的"熵贡献"
        number_entropy_scores = {}

        # 使用最近一期作为基础
        last_draw = list(self.all_numbers[-1])

        for num in range(1, 81):
            if num not in last_draw:
                # 模拟将该号码加入，计算熵变化
                test_combo = last_draw[:19] + [num]
                entropy_info = self.compute_combination_entropy(test_combo)
                number_entropy_scores[num] = entropy_info['quality_score']

        # 2. 排序并选择最佳号码
        sorted_nums = sorted(number_entropy_scores.items(), key=lambda x: x[1], reverse=True)
        recommended = [num for num, score in sorted_nums[:top_n]]

        # 3. 计算推荐组合的熵分析
        final_info = self.compute_combination_entropy(recommended[:10])

        return (recommended, {
            'method': 'entropy_optimization',
            'entropy_analysis': final_info,
            'all_scores': {num: score for num, score in sorted_nums[:top_n]}
        })

    def get_entropy_stats_summary(self) -> Dict:
        """获取熵值统计摘要"""
        return {
            'zone_entropy': {
                'mean': self.zone_entropy_mean,
                'std': self.zone_entropy_std,
                'min': min(self.zone_entropy_history),
                'max': max(self.zone_entropy_history)
            },
            'tail_entropy': {
                'mean': self.tail_entropy_mean,
                'std': self.tail_entropy_std,
                'min': min(self.tail_entropy_history),
                'max': max(self.tail_entropy_history)
            },
            'gap_entropy': {
                'mean': self.gap_entropy_mean,
                'std': self.gap_entropy_std,
                'min': min(self.gap_entropy_history),
                'max': max(self.gap_entropy_history)
            },
            'odd_even_entropy': {
                'mean': self.odd_even_entropy_mean,
                'std': self.odd_even_entropy_std,
                'min': min(self.odd_even_entropy_history),
                'max': max(self.odd_even_entropy_history)
            },
            'historical_draws_analyzed': len(self.all_numbers)
        }


class InformationGainSelector:
    """
    信息增益选择器

    基于条件熵和信息增益原理，选择能最大化信息增益的号码
    """

    def __init__(self, data_processor=None):
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()

        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values

        self._compute_conditional_probabilities()

    def _compute_conditional_probabilities(self):
        """计算条件概率表"""
        n_draws = len(self.all_numbers)

        # P(num | zone_hot) - 给定区间热度的条件概率
        self.zone_conditional = {}

        # 计算每期各区间的热度状态
        for z in range(4):
            zone_start = z * 20 + 1
            zone_end = (z + 1) * 20

            hot_counts = Counter()
            cold_counts = Counter()

            for i in range(1, n_draws):
                prev_zone_count = sum(1 for n in self.all_numbers[i-1] if zone_start <= n <= zone_end)
                is_hot = prev_zone_count >= 6  # 超过平均5个视为热

                for num in self.all_numbers[i]:
                    if zone_start <= num <= zone_end:
                        if is_hot:
                            hot_counts[num] += 1
                        else:
                            cold_counts[num] += 1

            self.zone_conditional[z] = {
                'hot': dict(hot_counts),
                'cold': dict(cold_counts)
            }

        # P(num | tail_trend) - 给定尾数趋势的条件概率
        self.tail_conditional = {}

        for tail in range(10):
            up_counts = Counter()
            down_counts = Counter()

            for i in range(2, n_draws):
                prev_tail_count = sum(1 for n in self.all_numbers[i-1] if n % 10 == tail)
                prev_prev_tail_count = sum(1 for n in self.all_numbers[i-2] if n % 10 == tail)

                is_uptrend = prev_tail_count > prev_prev_tail_count

                curr_tail_nums = [n for n in self.all_numbers[i] if n % 10 == tail]
                for num in curr_tail_nums:
                    if is_uptrend:
                        up_counts[num] += 1
                    else:
                        down_counts[num] += 1

            self.tail_conditional[tail] = {
                'up': dict(up_counts),
                'down': dict(down_counts)
            }

    def compute_information_gain(self, number: int) -> float:
        """
        计算单个号码的信息增益

        Args:
            number: 要评估的号码

        Returns:
            信息增益分数
        """
        zone = (number - 1) // 20
        tail = number % 10

        # 获取当前状态
        last_draw = self.all_numbers[-1]
        prev_draw = self.all_numbers[-2] if len(self.all_numbers) > 1 else last_draw

        # 区间状态
        zone_start = zone * 20 + 1
        zone_end = (zone + 1) * 20
        zone_count = sum(1 for n in last_draw if zone_start <= n <= zone_end)
        zone_is_hot = zone_count >= 6

        # 尾数趋势
        tail_count = sum(1 for n in last_draw if n % 10 == tail)
        prev_tail_count = sum(1 for n in prev_draw if n % 10 == tail)
        tail_is_up = tail_count > prev_tail_count

        # 计算条件概率
        zone_state = 'hot' if zone_is_hot else 'cold'
        tail_state = 'up' if tail_is_up else 'down'

        zone_prob = self.zone_conditional.get(zone, {}).get(zone_state, {}).get(number, 0)
        tail_prob = self.tail_conditional.get(tail, {}).get(tail_state, {}).get(number, 0)

        # 归一化
        zone_total = sum(self.zone_conditional.get(zone, {}).get(zone_state, {}).values()) or 1
        tail_total = sum(self.tail_conditional.get(tail, {}).get(tail_state, {}).values()) or 1

        zone_prob_norm = zone_prob / zone_total
        tail_prob_norm = tail_prob / tail_total

        # 信息增益 = 条件概率 - 边际概率
        # 边际概率 ≈ 20/80 = 0.25
        marginal_prob = 0.25

        info_gain = (zone_prob_norm - marginal_prob) + (tail_prob_norm - marginal_prob)

        return info_gain

    def get_high_information_numbers(self, top_n: int = 20) -> List[Tuple[int, float]]:
        """
        获取信息增益最高的号码

        Returns:
            List of (number, info_gain) tuples
        """
        gains = [(num, self.compute_information_gain(num)) for num in range(1, 81)]
        gains.sort(key=lambda x: x[1], reverse=True)
        return gains[:top_n]


# 测试代码
if __name__ == "__main__":
    print("Testing Entropy Strategy Module...")

    try:
        analyzer = EntropyAnalyzer()

        # 测试熵统计
        stats = analyzer.get_entropy_stats_summary()
        print("\n=== Entropy Statistics ===")
        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"{key}:")
                for k, v in value.items():
                    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
            else:
                print(f"{key}: {value}")

        # 测试推荐
        recommended, info = analyzer.get_entropy_recommendation(20)
        print(f"\n=== Entropy Recommendation ===")
        print(f"Recommended numbers: {recommended[:10]}")
        print(f"Quality score: {info['entropy_analysis']['quality_score']:.2f}")

        # 测试信息增益
        ig_selector = InformationGainSelector()
        high_info_nums = ig_selector.get_high_information_numbers(10)
        print(f"\n=== High Information Gain Numbers ===")
        for num, gain in high_info_nums:
            print(f"  {num}: {gain:.4f}")

        print("\n✅ All tests passed!")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
