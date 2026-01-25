#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Hybrid Prediction Optimizer - 混合预测优化器
=============================================

结合快速分位分析和终极优化器的最佳特性:
1. 使用已验证的高性能方法 (recency, momentum, gap)
2. 添加高性能特征 (tail, zone_balance, cooccurrence)
3. 多轮随机搜索 + 局部优化
4. 增强的集成策略
5. 更长的验证周期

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
import random

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HybridOptimizer:
    """
    混合预测优化器

    结合统计方法和机器学习特征的混合优化
    """

    # 经过验证的核心方法
    CORE_METHODS = ['recency', 'momentum', 'gap']

    # 扩展特征
    EXTENDED_FEATURES = ['tail', 'zone_balance', 'cooccurrence', 'cold', 'frequency']

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        # 预计算共现矩阵
        self.cooccurrence_matrix = self._build_cooccurrence_matrix()

    def _build_cooccurrence_matrix(self) -> np.ndarray:
        """构建号码共现矩阵"""
        matrix = np.zeros((81, 81))
        for draw in self.historical[-100:]:  # 只用最近100期
            for i, n1 in enumerate(draw):
                for n2 in draw[i+1:]:
                    matrix[n1][n2] += 1
                    matrix[n2][n1] += 1
        return matrix

    def calculate_method_scores(
        self,
        historical_data: np.ndarray,
        method: str
    ) -> Dict[int, float]:
        """计算各方法的号码得分"""

        if method == 'frequency':
            # 频率法
            freq = Counter()
            for draw in historical_data[-30:]:
                for n in draw:
                    freq[n] += 1
            max_freq = max(freq.values()) if freq else 1
            return {n: freq.get(n, 0) / max_freq for n in range(1, 81)}

        elif method == 'recency':
            # 近期法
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
            # 动量法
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
                scores[num] = (momentum + 5) / 10
            return scores

        elif method == 'gap':
            # 遗漏法
            gaps = {}
            for num in range(1, 81):
                gap = 0
                for draw in reversed(historical_data):
                    if num in draw:
                        break
                    gap += 1
                gaps[num] = min(gap, 30) / 30
            return gaps

        elif method == 'cold':
            # 冷号法
            freq = Counter()
            for draw in historical_data[-50:]:
                for n in draw:
                    freq[n] += 1
            max_freq = max(freq.values()) if freq else 1
            return {n: 1 - freq.get(n, 0) / max_freq for n in range(1, 81)}

        elif method == 'tail':
            # 尾号法
            scores = {}
            tail_freq = Counter()

            for draw in historical_data[-20:]:
                for n in draw:
                    tail_freq[n % 10] += 1

            max_freq = max(tail_freq.values()) if tail_freq else 1
            for num in range(1, 81):
                tail = num % 10
                scores[num] = tail_freq.get(tail, 0) / max_freq
            return scores

        elif method == 'zone_balance':
            # 区间平衡法
            scores = {}
            zone_counts = {0: 0, 1: 0, 2: 0, 3: 0}  # 4个区间

            for draw in historical_data[-10:]:
                for n in draw:
                    zone = (n - 1) // 20
                    zone_counts[zone] += 1

            total = sum(zone_counts.values())
            avg = total / 4

            for num in range(1, 81):
                zone = (num - 1) // 20
                # 低于平均的区间得分更高
                deviation = avg - zone_counts[zone]
                scores[num] = 0.5 + deviation / (total + 1)
            return scores

        elif method == 'cooccurrence':
            # 共现法 - 与高频号码共现多的得分高
            scores = {}

            # 找出近期高频号码
            freq = Counter()
            for draw in historical_data[-20:]:
                for n in draw:
                    freq[n] += 1
            top_numbers = [n for n, _ in freq.most_common(20)]

            for num in range(1, 81):
                score = sum(self.cooccurrence_matrix[num][t] for t in top_numbers)
                scores[num] = score

            max_score = max(scores.values()) if scores else 1
            return {n: s/max_score for n, s in scores.items()}

        return {n: 0.5 for n in range(1, 81)}

    def combine_scores(
        self,
        historical_data: np.ndarray,
        methods: List[str],
        weights: List[float]
    ) -> Dict[int, float]:
        """组合多个方法的得分"""
        combined = {n: 0.0 for n in range(1, 81)}
        total_weight = sum(weights)

        for method, weight in zip(methods, weights):
            scores = self.calculate_method_scores(historical_data, method)
            for num, score in scores.items():
                combined[num] += (weight / total_weight) * score

        return combined

    def select_numbers(
        self,
        scores: Dict[int, float],
        n_select: int = 20,
        diversity_penalty: float = 0.1
    ) -> List[int]:
        """
        选择号码 - 带多样性惩罚

        不只选最高分，而是考虑分布多样性
        """
        selected = []
        remaining_scores = scores.copy()

        for _ in range(n_select):
            # 选择当前最高分
            best = max(remaining_scores.items(), key=lambda x: x[1])
            selected.append(best[0])
            del remaining_scores[best[0]]

            # 应用多样性惩罚 - 降低相邻号码的分数
            for num in remaining_scores:
                distance = min(abs(num - best[0]), 80 - abs(num - best[0]))
                if distance <= 5:
                    penalty = diversity_penalty * (1 - distance / 5)
                    remaining_scores[num] *= (1 - penalty)

        return sorted(selected)

    def evaluate_combination(
        self,
        methods: List[str],
        weights: List[float],
        test_periods: int = 100,
        diversity_penalty: float = 0.0
    ) -> Dict:
        """评估方法组合"""
        hits_list = []

        for i in range(test_periods):
            cutoff = len(self.historical) - test_periods + i
            hist_data = self.historical[:cutoff]
            actual = set(self.historical[cutoff])

            scores = self.combine_scores(hist_data, methods, weights)

            if diversity_penalty > 0:
                selected = set(self.select_numbers(scores, 20, diversity_penalty))
            else:
                sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                selected = set(n for n, _ in sorted_nums[:20])

            hits = len(selected & actual)
            hits_list.append(hits)

        hits_array = np.array(hits_list)

        return {
            'methods': methods,
            'weights': [float(w) for w in weights],
            'avg_hits': float(np.mean(hits_array)),
            'std_hits': float(np.std(hits_array)),
            'max_hits': int(np.max(hits_array)),
            'min_hits': int(np.min(hits_array)),
            'hit_rate_7plus': float(np.mean(hits_array >= 7) * 100),
            'hit_rate_8plus': float(np.mean(hits_array >= 8) * 100),
            'hit_rate_9plus': float(np.mean(hits_array >= 9) * 100),
            'hit_rate_10plus': float(np.mean(hits_array >= 10) * 100),
            'hit_distribution': {str(k): int(v) for k, v in Counter(hits_array).items()}
        }

    def optimize_hybrid(
        self,
        test_periods: int = 100,
        n_random_search: int = 300,
        n_local_search: int = 50
    ) -> Dict:
        """
        混合优化

        1. 测试核心方法
        2. 随机搜索最佳权重
        3. 局部搜索微调
        """
        logger.info("=" * 70)
        logger.info("Starting Hybrid Optimization")
        logger.info("=" * 70)

        results = {
            'timestamp': datetime.now().isoformat(),
            'core_methods': [],
            'extended_features': [],
            'random_search': [],
            'best_combination': None
        }

        # 1. 测试核心方法
        logger.info("\n[1/4] Testing core methods...")
        all_methods = self.CORE_METHODS + self.EXTENDED_FEATURES
        method_results = []

        for method in all_methods:
            result = self.evaluate_combination([method], [1.0], test_periods)
            method_results.append({
                'method': method,
                'avg_hits': result['avg_hits'],
                'hit_rate_9plus': result['hit_rate_9plus'],
                'max_hits': result['max_hits']
            })
            logger.info(f"  {method}: avg={result['avg_hits']:.2f}, 9+={result['hit_rate_9plus']:.1f}%")

        method_results.sort(key=lambda x: x['avg_hits'], reverse=True)
        results['method_performance'] = method_results

        # 2. 随机搜索
        logger.info(f"\n[2/4] Random search ({n_random_search} iterations)...")

        best_result = None
        best_score = 0

        # 使用top 6方法进行组合
        top_methods = [r['method'] for r in method_results[:6]]
        logger.info(f"  Using top methods: {top_methods}")

        for i in range(n_random_search):
            # 随机选择2-5个方法
            n_methods = random.randint(2, 5)
            methods = random.sample(top_methods, min(n_methods, len(top_methods)))

            # 随机权重
            weights = np.random.dirichlet(np.ones(len(methods)))

            # 随机多样性惩罚
            diversity = random.uniform(0, 0.2)

            result = self.evaluate_combination(
                methods, list(weights),
                test_periods=min(50, test_periods),
                diversity_penalty=diversity
            )
            result['diversity_penalty'] = diversity

            score = result['avg_hits'] + 0.1 * result['hit_rate_9plus']

            if score > best_score:
                best_score = score
                best_result = result
                logger.info(f"  [{i+1}] New best: {methods}, avg={result['avg_hits']:.2f}, "
                           f"9+={result['hit_rate_9plus']:.1f}%")

        results['random_search_best'] = best_result

        # 3. 局部搜索微调
        logger.info(f"\n[3/4] Local search refinement ({n_local_search} iterations)...")

        base_methods = best_result['methods']
        base_weights = np.array(best_result['weights'])
        base_diversity = best_result.get('diversity_penalty', 0)

        for i in range(n_local_search):
            # 微调权重
            noise = np.random.normal(0, 0.05, len(base_weights))
            new_weights = np.clip(base_weights + noise, 0.01, 1)
            new_weights = new_weights / new_weights.sum()

            # 微调多样性
            new_diversity = np.clip(base_diversity + random.uniform(-0.05, 0.05), 0, 0.3)

            result = self.evaluate_combination(
                base_methods, list(new_weights),
                test_periods=min(50, test_periods),
                diversity_penalty=new_diversity
            )
            result['diversity_penalty'] = new_diversity

            score = result['avg_hits'] + 0.1 * result['hit_rate_9plus']

            if score > best_score:
                best_score = score
                best_result = result
                base_weights = new_weights
                base_diversity = new_diversity
                logger.info(f"  [{i+1}] Improved: avg={result['avg_hits']:.2f}, "
                           f"9+={result['hit_rate_9plus']:.1f}%")

        # 4. 完整评估最佳组合
        logger.info("\n[4/4] Full evaluation of best combination...")

        final_result = self.evaluate_combination(
            best_result['methods'],
            best_result['weights'],
            test_periods=test_periods,
            diversity_penalty=best_result.get('diversity_penalty', 0)
        )
        final_result['diversity_penalty'] = best_result.get('diversity_penalty', 0)

        results['best_combination'] = final_result

        logger.info(f"\nFinal result:")
        logger.info(f"  Methods: {final_result['methods']}")
        logger.info(f"  Weights: {[f'{w:.3f}' for w in final_result['weights']]}")
        logger.info(f"  Avg Hits: {final_result['avg_hits']:.2f}")
        logger.info(f"  Hit Rate 9+: {final_result['hit_rate_9plus']:.1f}%")
        logger.info(f"  Max Hits: {final_result['max_hits']}")

        return results

    def generate_prediction(
        self,
        methods: List[str],
        weights: List[float],
        diversity_penalty: float = 0.0
    ) -> Dict:
        """生成今日预测"""
        scores = self.combine_scores(self.historical, methods, weights)

        if diversity_penalty > 0:
            selected_20 = self.select_numbers(scores, 20, diversity_penalty)
            selected_10 = self.select_numbers(scores, 10, diversity_penalty)
        else:
            sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            selected_20 = sorted([n for n, _ in sorted_nums[:20]])
            selected_10 = sorted([n for n, _ in sorted_nums[:10]])

        return {
            'top_20': selected_20,
            'top_10': selected_10,
            'scores': {str(n): f'{scores[n]:.4f}' for n in selected_20}
        }

    def run_full_optimization(self, output_dir: str = None) -> Dict:
        """运行完整优化流程"""
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        # 优化
        results = self.optimize_hybrid(
            test_periods=100,
            n_random_search=300,
            n_local_search=50
        )

        # 生成预测
        best = results['best_combination']
        prediction = self.generate_prediction(
            best['methods'],
            best['weights'],
            best.get('diversity_penalty', 0)
        )
        results['today_prediction'] = prediction

        # 保存结果
        output_path = os.path.join(output_dir, 'hybrid_optimization.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"\nResults saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _print_summary(self, results: Dict):
        """打印摘要"""
        print("\n" + "=" * 70)
        print("Hybrid Optimization Summary")
        print("=" * 70)

        print("\n--- Method Performance ---")
        for r in results['method_performance'][:6]:
            print(f"  {r['method']}: avg={r['avg_hits']:.2f}, 9+={r['hit_rate_9plus']:.1f}%")

        best = results['best_combination']
        print("\n--- Best Combination ---")
        print(f"  Methods: {best['methods']}")
        print(f"  Weights: {[f'{w:.3f}' for w in best['weights']]}")
        print(f"  Diversity Penalty: {best.get('diversity_penalty', 0):.3f}")
        print(f"  Avg Hits: {best['avg_hits']:.2f} ± {best['std_hits']:.2f}")
        print(f"  Max Hits: {best['max_hits']}")
        print(f"  Hit Rate 7+: {best['hit_rate_7plus']:.1f}%")
        print(f"  Hit Rate 8+: {best['hit_rate_8plus']:.1f}%")
        print(f"  Hit Rate 9+: {best['hit_rate_9plus']:.1f}%")
        print(f"  Hit Rate 10+: {best['hit_rate_10plus']:.1f}%")

        print("\n--- Today's Prediction ---")
        pred = results['today_prediction']
        print(f"  Top 10: {pred['top_10']}")
        print(f"  Top 20: {pred['top_20']}")


def run_hybrid_optimization(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """运行混合优化"""
    optimizer = HybridOptimizer(data_path)
    return optimizer.run_full_optimization(output_dir)


if __name__ == "__main__":
    results = run_hybrid_optimization()
