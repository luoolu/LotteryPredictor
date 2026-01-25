#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fast Quantile Combination Analyzer - 快速分位组合分析器
======================================================

无需长时间训练的分位组合分析:
1. 基于历史频率的分位模拟
2. 滑动窗口验证
3. 多分位投票融合
4. 蒙特卡洛权重优化

Author: LotteryPredictor Research Team
Date: 2026-01-25
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple
from collections import Counter
from itertools import combinations
import random

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FastQuantileAnalyzer:
    """
    快速分位组合分析器

    使用统计方法替代深度学习，实现快速验证
    """

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

    def calculate_number_scores(
        self,
        historical_data: np.ndarray,
        method: str = 'frequency'
    ) -> Dict[int, float]:
        """
        计算号码得分

        Args:
            historical_data: 历史数据
            method: 计算方法
        """
        if method == 'frequency':
            # 频率法: 近期出现越多得分越高
            freq = Counter()
            for draw in historical_data[-30:]:
                for n in draw:
                    freq[n] += 1
            max_freq = max(freq.values()) if freq else 1
            return {n: freq.get(n, 0) / max_freq for n in range(1, 81)}

        elif method == 'recency':
            # 近期法: 最近出现的得分高
            scores = {}
            for num in range(1, 81):
                for i, draw in enumerate(reversed(historical_data[-50:])):
                    if num in draw:
                        scores[num] = 1 - i / 50
                        break
                else:
                    scores[num] = 0
            return scores

        elif method == 'momentum':
            # 动量法: 上升趋势得分高
            first_half = historical_data[-20:-10]
            second_half = historical_data[-10:]

            freq1 = Counter()
            freq2 = Counter()

            for draw in first_half:
                for n in draw:
                    freq1[n] += 1
            for draw in second_half:
                for n in draw:
                    freq2[n] += 1

            scores = {}
            for num in range(1, 81):
                momentum = freq2.get(num, 0) - freq1.get(num, 0)
                scores[num] = (momentum + 5) / 10  # 归一化到0-1
            return scores

        elif method == 'cold':
            # 冷号法: 长期未出现得分高
            freq = Counter()
            for draw in historical_data[-50:]:
                for n in draw:
                    freq[n] += 1
            max_freq = max(freq.values()) if freq else 1
            return {n: 1 - freq.get(n, 0) / max_freq for n in range(1, 81)}

        elif method == 'gap':
            # 遗漏法: 遗漏期数越高得分越高
            gaps = {}
            for num in range(1, 81):
                gap = 0
                for draw in reversed(historical_data):
                    if num in draw:
                        break
                    gap += 1
                gaps[num] = min(gap, 30) / 30
            return gaps

        return {n: 0.5 for n in range(1, 81)}

    def simulate_quantile_selection(
        self,
        scores: Dict[int, float],
        quantile: float,
        n_select: int = 20
    ) -> List[int]:
        """
        模拟分位选号

        Args:
            scores: 号码得分
            quantile: 分位数 (0-1)
            n_select: 选择数量
        """
        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # 根据分位选择不同位置
        # quantile=0.2 表示选择排名前20%的号码
        # quantile=0.8 表示选择排名靠后的号码（冷号思路）

        if quantile <= 0.5:
            # 低分位: 选择高分号码
            threshold_idx = int(80 * quantile * 2)
            candidates = [n for n, _ in sorted_nums[:max(threshold_idx, n_select * 2)]]
        else:
            # 高分位: 选择中低分号码（冷号）
            threshold_idx = int(80 * (quantile - 0.5) * 2)
            candidates = [n for n, _ in sorted_nums[threshold_idx:threshold_idx + n_select * 2]]

        # 随机选择
        if len(candidates) >= n_select:
            return sorted(random.sample(candidates, n_select))
        else:
            return sorted(candidates + random.sample(
                [n for n in range(1, 81) if n not in candidates],
                n_select - len(candidates)
            ))

    def evaluate_method_combination(
        self,
        methods: List[str],
        weights: List[float],
        test_periods: int = 100
    ) -> Dict:
        """
        评估方法组合

        Args:
            methods: 方法列表
            weights: 权重列表
            test_periods: 测试期数
        """
        hits_list = []

        for i in range(test_periods):
            cutoff = len(self.historical) - test_periods + i
            hist_data = self.historical[:cutoff]
            actual = set(self.historical[cutoff])

            # 综合得分
            combined_scores = {n: 0.0 for n in range(1, 81)}

            total_weight = sum(weights)
            for method, weight in zip(methods, weights):
                scores = self.calculate_number_scores(hist_data, method)
                for num, score in scores.items():
                    combined_scores[num] += (weight / total_weight) * score

            # 选择Top 20
            sorted_nums = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
            selected = set(n for n, _ in sorted_nums[:20])

            hits = len(selected & actual)
            hits_list.append(hits)

        hits_array = np.array(hits_list)

        return {
            'methods': methods,
            'weights': weights,
            'avg_hits': float(np.mean(hits_array)),
            'std_hits': float(np.std(hits_array)),
            'max_hits': int(np.max(hits_array)),
            'hit_rate_8plus': float(np.mean(hits_array >= 8) * 100),
            'hit_rate_9plus': float(np.mean(hits_array >= 9) * 100),
            'hit_rate_10plus': float(np.mean(hits_array >= 10) * 100),
            'hit_distribution': {str(k): int(v) for k, v in Counter(hits_array).items()}
        }

    def optimize_method_combination(
        self,
        test_periods: int = 100,
        n_iterations: int = 200
    ) -> Dict:
        """
        优化方法组合权重

        使用随机搜索找到最优组合
        """
        logger.info("Optimizing method combination weights...")

        all_methods = ['frequency', 'recency', 'momentum', 'cold', 'gap']

        best_result = None
        best_score = 0

        # 测试单方法
        logger.info("Testing single methods...")
        single_results = []
        for method in all_methods:
            result = self.evaluate_method_combination([method], [1.0], test_periods)
            single_results.append(result)
            logger.info(f"  {method}: avg_hits={result['avg_hits']:.2f}")

            if result['avg_hits'] > best_score:
                best_score = result['avg_hits']
                best_result = result

        # 测试双方法组合
        logger.info("Testing dual-method combinations...")
        for m1, m2 in combinations(all_methods, 2):
            for w1 in [0.3, 0.5, 0.7]:
                result = self.evaluate_method_combination([m1, m2], [w1, 1-w1], test_periods)

                if result['avg_hits'] > best_score:
                    best_score = result['avg_hits']
                    best_result = result
                    logger.info(f"  New best: {m1}+{m2} ({w1:.1f}/{1-w1:.1f}) "
                               f"avg_hits={result['avg_hits']:.2f}")

        # 测试三方法组合
        logger.info("Testing triple-method combinations...")
        for m1, m2, m3 in combinations(all_methods, 3):
            for w1 in [0.4, 0.5]:
                for w2 in [0.3, 0.35]:
                    w3 = 1 - w1 - w2
                    if w3 > 0.1:
                        result = self.evaluate_method_combination(
                            [m1, m2, m3], [w1, w2, w3], test_periods
                        )

                        if result['avg_hits'] > best_score:
                            best_score = result['avg_hits']
                            best_result = result
                            logger.info(f"  New best: {m1}+{m2}+{m3} "
                                       f"avg_hits={result['avg_hits']:.2f}")

        # 随机搜索进一步优化
        logger.info("Random search optimization...")
        for _ in range(n_iterations):
            n_methods = random.randint(2, 4)
            methods = random.sample(all_methods, n_methods)
            weights = np.random.dirichlet(np.ones(n_methods))

            result = self.evaluate_method_combination(methods, list(weights), test_periods)

            if result['avg_hits'] > best_score:
                best_score = result['avg_hits']
                best_result = result
                logger.info(f"  New best: {methods} weights={[f'{w:.2f}' for w in weights]} "
                           f"avg_hits={result['avg_hits']:.2f}")

        return {
            'single_results': single_results,
            'best_combination': best_result
        }

    def generate_today_prediction(
        self,
        methods: List[str],
        weights: List[float]
    ) -> Dict:
        """生成今日预测"""
        combined_scores = {n: 0.0 for n in range(1, 81)}

        total_weight = sum(weights)
        for method, weight in zip(methods, weights):
            scores = self.calculate_number_scores(self.historical, method)
            for num, score in scores.items():
                combined_scores[num] += (weight / total_weight) * score

        sorted_nums = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

        return {
            'top_20': [n for n, _ in sorted_nums[:20]],
            'top_10': [n for n, _ in sorted_nums[:10]],
            'scores': {n: f'{s:.4f}' for n, s in sorted_nums[:30]}
        }

    def run_full_analysis(self, output_dir: str = None) -> Dict:
        """运行完整分析"""
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 70)
        logger.info("Fast Quantile Combination Analysis")
        logger.info("=" * 70)

        # 1. 优化方法组合
        optimization_result = self.optimize_method_combination(test_periods=100)

        # 2. 生成今日预测
        best = optimization_result['best_combination']
        today_prediction = self.generate_today_prediction(best['methods'], best['weights'])

        results = {
            'timestamp': datetime.now().isoformat(),
            'optimization': optimization_result,
            'today_prediction': today_prediction
        }

        # 保存
        output_path = os.path.join(output_dir, 'fast_quantile_analysis.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"Results saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _print_summary(self, results: Dict):
        """打印摘要"""
        print("\n" + "=" * 70)
        print("Fast Quantile Combination Analysis Summary")
        print("=" * 70)

        print("\n--- Single Method Performance ---")
        for r in results['optimization']['single_results']:
            print(f"  {r['methods'][0]}: avg_hits={r['avg_hits']:.2f}, "
                  f"hit_rate_9+={r['hit_rate_9plus']:.1f}%")

        best = results['optimization']['best_combination']
        print("\n--- Best Combination ---")
        print(f"  Methods: {best['methods']}")
        print(f"  Weights: {[f'{w:.2f}' for w in best['weights']]}")
        print(f"  Avg Hits: {best['avg_hits']:.2f}")
        print(f"  Hit Rate 8+: {best['hit_rate_8plus']:.1f}%")
        print(f"  Hit Rate 9+: {best['hit_rate_9plus']:.1f}%")
        print(f"  Hit Rate 10+: {best['hit_rate_10plus']:.1f}%")
        print(f"  Max Hits: {best['max_hits']}")

        print("\n--- Today's Prediction ---")
        pred = results['today_prediction']
        print(f"  Top 10: {pred['top_10']}")
        print(f"  Top 20: {pred['top_20']}")


def run_fast_quantile_analysis(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """运行快速分位分析"""
    analyzer = FastQuantileAnalyzer(data_path)
    return analyzer.run_full_analysis(output_dir)


if __name__ == "__main__":
    results = run_fast_quantile_analysis()
