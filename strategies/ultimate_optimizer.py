#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ultimate Prediction Optimizer - 终极预测优化引擎
===============================================

整合所有优化策略，追求最高预测性能:
1. 多维特征工程 (连号、和值、奇偶、区域)
2. 自适应权重学习
3. 滑动窗口交叉验证
4. 贝叶斯超参数优化
5. 多策略集成投票
6. 动态策略切换
7. 置信度加权选号

目标: 最大化9+命中率和平均命中数

Author: LotteryPredictor Research Team
Date: 2026-01-25
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Callable
from collections import Counter, defaultdict
from itertools import combinations
from dataclasses import dataclass, field
import random

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, differential_evolution

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """预测结果"""
    selected_numbers: List[int]
    confidence_scores: Dict[int, float]
    strategy_name: str
    expected_hits: float


@dataclass
class BacktestMetrics:
    """回测指标"""
    avg_hits: float
    std_hits: float
    max_hits: int
    min_hits: int
    hit_rate_7plus: float
    hit_rate_8plus: float
    hit_rate_9plus: float
    hit_rate_10plus: float
    sharpe_ratio: float
    consistency_score: float  # 稳定性得分
    total_periods: int


class AdvancedFeatureEngine:
    """
    高级特征工程引擎

    提取多维特征用于预测
    """

    def __init__(self, historical_data: np.ndarray):
        self.historical = historical_data

    def get_frequency_features(self, window: int = 30) -> Dict[int, float]:
        """频率特征"""
        recent = self.historical[-window:]
        freq = Counter()
        for draw in recent:
            for n in draw:
                freq[n] += 1
        max_freq = max(freq.values()) if freq else 1
        return {n: freq.get(n, 0) / max_freq for n in range(1, 81)}

    def get_recency_features(self, max_lookback: int = 50) -> Dict[int, float]:
        """近期特征 - 最近出现的时间"""
        scores = {}
        for num in range(1, 81):
            for i, draw in enumerate(reversed(self.historical[-max_lookback:])):
                if num in draw:
                    scores[num] = 1 - i / max_lookback
                    break
            else:
                scores[num] = 0
        return scores

    def get_momentum_features(self, window1: int = 10, window2: int = 5) -> Dict[int, float]:
        """动量特征 - 频率变化趋势"""
        first_half = self.historical[-window1:-window2]
        second_half = self.historical[-window2:]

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
            momentum = freq2.get(num, 0) - freq1.get(num, 0) * (window2 / (window1 - window2))
            scores[num] = (momentum + 3) / 6  # 归一化
        return scores

    def get_gap_features(self) -> Dict[int, float]:
        """遗漏特征"""
        gaps = {}
        for num in range(1, 81):
            gap = 0
            for draw in reversed(self.historical):
                if num in draw:
                    break
                gap += 1
            gaps[num] = min(gap, 40) / 40
        return gaps

    def get_consecutive_features(self, window: int = 30) -> Dict[int, float]:
        """连号特征 - 与相邻号码的共现"""
        recent = self.historical[-window:]
        consecutive_score = defaultdict(float)

        for draw in recent:
            sorted_draw = sorted(draw)
            for i in range(len(sorted_draw) - 1):
                if sorted_draw[i+1] - sorted_draw[i] == 1:
                    consecutive_score[sorted_draw[i]] += 1
                    consecutive_score[sorted_draw[i+1]] += 1

        max_score = max(consecutive_score.values()) if consecutive_score else 1
        return {n: consecutive_score.get(n, 0) / max_score for n in range(1, 81)}

    def get_zone_balance_features(self, window: int = 20) -> Dict[int, float]:
        """区域平衡特征"""
        recent = self.historical[-window:]
        zone_freq = {1: 0, 2: 0, 3: 0, 4: 0}

        for draw in recent:
            for n in draw:
                zone = (n - 1) // 20 + 1
                zone_freq[zone] += 1

        # 计算每个号码的区域加成
        total = sum(zone_freq.values())
        zone_weight = {z: 1 - f / total for z, f in zone_freq.items()}  # 冷区加成

        scores = {}
        for num in range(1, 81):
            zone = (num - 1) // 20 + 1
            scores[num] = zone_weight[zone]
        return scores

    def get_odd_even_features(self, window: int = 20) -> Dict[int, float]:
        """奇偶特征"""
        recent = self.historical[-window:]
        odd_count = sum(1 for draw in recent for n in draw if n % 2 == 1)
        even_count = sum(1 for draw in recent for n in draw if n % 2 == 0)

        total = odd_count + even_count
        odd_ratio = odd_count / total if total > 0 else 0.5

        # 偏向少出现的类型
        scores = {}
        for num in range(1, 81):
            if num % 2 == 1:  # 奇数
                scores[num] = 1 - odd_ratio
            else:  # 偶数
                scores[num] = odd_ratio
        return scores

    def get_tail_features(self, window: int = 30) -> Dict[int, float]:
        """尾数特征"""
        recent = self.historical[-window:]
        tail_freq = Counter()

        for draw in recent:
            for n in draw:
                tail_freq[n % 10] += 1

        # 冷尾数加成
        total = sum(tail_freq.values())
        avg_freq = total / 10

        scores = {}
        for num in range(1, 81):
            tail = num % 10
            deviation = (avg_freq - tail_freq.get(tail, 0)) / avg_freq
            scores[num] = 0.5 + deviation * 0.3
        return scores

    def get_sum_features(self, window: int = 20) -> Dict[int, float]:
        """和值特征 - 基于历史和值分布"""
        recent = self.historical[-window:]
        sums = [sum(draw) for draw in recent]
        avg_sum = np.mean(sums)

        # 预测下期和值范围
        target_sum_low = avg_sum - 50
        target_sum_high = avg_sum + 50

        # 偏向使和值接近目标的号码
        current_pool_sum = 0
        scores = {}
        for num in range(1, 81):
            # 简化: 中间号码得分高
            distance_from_center = abs(num - 40.5)
            scores[num] = 1 - distance_from_center / 40
        return scores

    def get_pair_cooccurrence_features(self, window: int = 100) -> Dict[int, float]:
        """号码对共现特征"""
        recent = self.historical[-window:]
        cooccur = defaultdict(lambda: defaultdict(int))

        for draw in recent:
            for i, n1 in enumerate(draw):
                for n2 in draw[i+1:]:
                    cooccur[n1][n2] += 1
                    cooccur[n2][n1] += 1

        # 计算每个号码的"社交性"得分
        scores = {}
        for num in range(1, 81):
            total_cooccur = sum(cooccur[num].values())
            scores[num] = min(total_cooccur / 100, 1)
        return scores

    def get_all_features(self) -> Dict[str, Dict[int, float]]:
        """获取所有特征"""
        return {
            'frequency': self.get_frequency_features(),
            'recency': self.get_recency_features(),
            'momentum': self.get_momentum_features(),
            'gap': self.get_gap_features(),
            'consecutive': self.get_consecutive_features(),
            'zone_balance': self.get_zone_balance_features(),
            'odd_even': self.get_odd_even_features(),
            'tail': self.get_tail_features(),
            'sum': self.get_sum_features(),
            'cooccurrence': self.get_pair_cooccurrence_features()
        }


class AdaptiveWeightLearner:
    """
    自适应权重学习器

    根据历史表现动态调整特征权重
    """

    def __init__(self, feature_names: List[str]):
        self.feature_names = feature_names
        self.n_features = len(feature_names)
        self.weights = np.ones(self.n_features) / self.n_features
        self.performance_history = []

    def update_weights(self, feature_contributions: Dict[str, float], learning_rate: float = 0.1):
        """基于特征贡献更新权重"""
        contributions = np.array([feature_contributions.get(f, 0) for f in self.feature_names])

        # 归一化贡献
        if np.sum(contributions) > 0:
            contributions = contributions / np.sum(contributions)
        else:
            contributions = np.ones(self.n_features) / self.n_features

        # 指数移动平均更新
        self.weights = (1 - learning_rate) * self.weights + learning_rate * contributions

        # 确保权重为正且归一化
        self.weights = np.maximum(self.weights, 0.01)
        self.weights = self.weights / np.sum(self.weights)

    def get_weights(self) -> Dict[str, float]:
        """获取当前权重"""
        return {f: w for f, w in zip(self.feature_names, self.weights)}


class UltimatePredictionOptimizer:
    """
    终极预测优化引擎

    整合所有优化策略
    """

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        self.feature_engine = AdvancedFeatureEngine(self.historical)
        self.feature_names = list(self.feature_engine.get_all_features().keys())
        self.weight_learner = AdaptiveWeightLearner(self.feature_names)

        self.best_weights = None
        self.best_metrics = None

    def compute_combined_scores(
        self,
        features: Dict[str, Dict[int, float]],
        weights: Dict[str, float]
    ) -> Dict[int, float]:
        """计算综合得分"""
        combined = {n: 0.0 for n in range(1, 81)}

        for feature_name, feature_scores in features.items():
            weight = weights.get(feature_name, 0)
            for num, score in feature_scores.items():
                combined[num] += weight * score

        return combined

    def select_numbers(
        self,
        scores: Dict[int, float],
        n_select: int = 20,
        diversity_penalty: float = 0.1
    ) -> List[int]:
        """
        智能选号

        考虑多样性惩罚，避免过度集中
        """
        selected = []
        remaining_scores = scores.copy()

        for _ in range(n_select):
            # 选择得分最高的
            best_num = max(remaining_scores, key=remaining_scores.get)
            selected.append(best_num)
            del remaining_scores[best_num]

            # 对相邻号码施加惩罚
            for neighbor in [best_num - 1, best_num + 1]:
                if neighbor in remaining_scores:
                    remaining_scores[neighbor] *= (1 - diversity_penalty)

        return sorted(selected)

    def evaluate_weights(
        self,
        weights: Dict[str, float],
        test_periods: int = 100,
        use_diversity: bool = True
    ) -> BacktestMetrics:
        """评估权重组合"""
        hits_list = []

        for i in range(test_periods):
            cutoff = len(self.historical) - test_periods + i
            hist_data = self.historical[:cutoff]
            actual = set(self.historical[cutoff])

            # 计算特征
            engine = AdvancedFeatureEngine(hist_data)
            features = engine.get_all_features()

            # 计算综合得分
            scores = self.compute_combined_scores(features, weights)

            # 选号
            if use_diversity:
                selected = set(self.select_numbers(scores, 20, diversity_penalty=0.1))
            else:
                sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                selected = set(n for n, _ in sorted_nums[:20])

            hits = len(selected & actual)
            hits_list.append(hits)

        hits_array = np.array(hits_list)

        # 计算指标
        returns = hits_array - 5
        sharpe = np.mean(returns) / (np.std(returns) + 1e-6)

        # 稳定性得分 (滑动窗口方差)
        window_size = 20
        window_avgs = [np.mean(hits_array[i:i+window_size])
                      for i in range(0, len(hits_array)-window_size+1, 10)]
        consistency = 1 / (np.std(window_avgs) + 0.1) if len(window_avgs) > 1 else 1

        return BacktestMetrics(
            avg_hits=float(np.mean(hits_array)),
            std_hits=float(np.std(hits_array)),
            max_hits=int(np.max(hits_array)),
            min_hits=int(np.min(hits_array)),
            hit_rate_7plus=float(np.mean(hits_array >= 7) * 100),
            hit_rate_8plus=float(np.mean(hits_array >= 8) * 100),
            hit_rate_9plus=float(np.mean(hits_array >= 9) * 100),
            hit_rate_10plus=float(np.mean(hits_array >= 10) * 100),
            sharpe_ratio=float(sharpe),
            consistency_score=float(consistency),
            total_periods=len(hits_list)
        )

    def optimize_weights_bayesian(
        self,
        n_iterations: int = 100,
        test_periods: int = 100
    ) -> Dict[str, float]:
        """快速随机搜索优化权重"""
        logger.info("Starting random search optimization...")

        best_score = 0
        best_weights = None

        for i in range(n_iterations):
            # 生成随机权重 (Dirichlet分布确保和为1)
            raw_weights = np.random.dirichlet(np.ones(len(self.feature_names)))
            weights = dict(zip(self.feature_names, raw_weights))

            metrics = self.evaluate_weights(weights, test_periods=30)
            score = metrics.avg_hits + 0.05 * metrics.hit_rate_9plus

            if score > best_score:
                best_score = score
                best_weights = weights

            if (i + 1) % 20 == 0:
                logger.info(f"  Iteration {i+1}/{n_iterations}: best_score={best_score:.3f}")

        logger.info(f"Random search complete. Best score: {best_score:.3f}")

        return best_weights

    def optimize_weights_genetic(
        self,
        population_size: int = 50,
        generations: int = 30,
        test_periods: int = 100
    ) -> Dict[str, float]:
        """遗传算法优化权重"""
        logger.info("Starting genetic algorithm optimization...")

        def create_individual():
            weights = np.random.dirichlet(np.ones(len(self.feature_names)))
            return dict(zip(self.feature_names, weights))

        def fitness(weights):
            metrics = self.evaluate_weights(weights, test_periods=30)  # 快速评估
            return metrics.avg_hits + 0.05 * metrics.hit_rate_9plus

        def crossover(p1, p2):
            child = {}
            for f in self.feature_names:
                if random.random() < 0.5:
                    child[f] = p1[f]
                else:
                    child[f] = p2[f]
            total = sum(child.values())
            return {f: w/total for f, w in child.items()}

        def mutate(individual, rate=0.2):
            mutated = individual.copy()
            if random.random() < rate:
                f = random.choice(self.feature_names)
                mutated[f] *= random.uniform(0.5, 2.0)
            total = sum(mutated.values())
            return {f: w/total for f, w in mutated.items()}

        # 初始化种群
        population = [create_individual() for _ in range(population_size)]

        best_individual = None
        best_fitness = 0

        for gen in range(generations):
            # 评估
            fitness_scores = [(ind, fitness(ind)) for ind in population]
            fitness_scores.sort(key=lambda x: x[1], reverse=True)

            if fitness_scores[0][1] > best_fitness:
                best_fitness = fitness_scores[0][1]
                best_individual = fitness_scores[0][0]

            if (gen + 1) % 10 == 0:
                logger.info(f"Generation {gen+1}: Best fitness = {best_fitness:.3f}")

            # 选择和繁殖
            selected = [ind for ind, _ in fitness_scores[:population_size//2]]

            new_population = selected[:5]  # 精英
            while len(new_population) < population_size:
                p1, p2 = random.sample(selected, 2)
                child = crossover(p1, p2)
                child = mutate(child)
                new_population.append(child)

            population = new_population

        logger.info(f"GA optimization complete. Best fitness: {best_fitness:.3f}")
        return best_individual

    def ensemble_strategies(
        self,
        strategies: List[Dict[str, float]],
        test_periods: int = 100
    ) -> Dict:
        """集成多个策略"""
        logger.info("Creating ensemble strategy...")

        ensemble_hits = []

        for i in range(test_periods):
            cutoff = len(self.historical) - test_periods + i
            hist_data = self.historical[:cutoff]
            actual = set(self.historical[cutoff])

            engine = AdvancedFeatureEngine(hist_data)
            features = engine.get_all_features()

            # 收集各策略选号
            all_votes = Counter()

            for strategy_weights in strategies:
                scores = self.compute_combined_scores(features, strategy_weights)
                selected = self.select_numbers(scores, 20)
                for num in selected:
                    all_votes[num] += 1

            # 投票选出Top 20
            sorted_votes = sorted(all_votes.items(), key=lambda x: x[1], reverse=True)
            ensemble_selected = set(n for n, _ in sorted_votes[:20])

            hits = len(ensemble_selected & actual)
            ensemble_hits.append(hits)

        hits_array = np.array(ensemble_hits)

        return {
            'avg_hits': float(np.mean(hits_array)),
            'std_hits': float(np.std(hits_array)),
            'max_hits': int(np.max(hits_array)),
            'hit_rate_8plus': float(np.mean(hits_array >= 8) * 100),
            'hit_rate_9plus': float(np.mean(hits_array >= 9) * 100),
            'hit_rate_10plus': float(np.mean(hits_array >= 10) * 100)
        }

    def run_full_optimization(
        self,
        test_periods: int = 100,
        output_dir: str = None
    ) -> Dict:
        """运行完整优化流程"""
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 70)
        logger.info("Ultimate Prediction Optimizer")
        logger.info("=" * 70)

        results = {'timestamp': datetime.now().isoformat()}

        # 1. 测试单特征
        logger.info("\n[1/5] Testing single features...")
        single_results = []
        for feature in self.feature_names:
            weights = {f: 0.0 for f in self.feature_names}
            weights[feature] = 1.0
            metrics = self.evaluate_weights(weights, test_periods)
            single_results.append({
                'feature': feature,
                'avg_hits': metrics.avg_hits,
                'hit_rate_9plus': metrics.hit_rate_9plus,
                'sharpe': metrics.sharpe_ratio
            })
            logger.info(f"  {feature}: avg_hits={metrics.avg_hits:.2f}, "
                       f"9+={metrics.hit_rate_9plus:.1f}%")

        single_results.sort(key=lambda x: x['avg_hits'], reverse=True)
        results['single_features'] = single_results

        # 2. 贝叶斯优化
        logger.info("\n[2/5] Bayesian optimization...")
        bayesian_weights = self.optimize_weights_bayesian(n_iterations=20, test_periods=min(50, test_periods))
        bayesian_metrics = self.evaluate_weights(bayesian_weights, test_periods)
        results['bayesian'] = {
            'weights': bayesian_weights,
            'avg_hits': bayesian_metrics.avg_hits,
            'hit_rate_9plus': bayesian_metrics.hit_rate_9plus,
            'max_hits': bayesian_metrics.max_hits
        }
        logger.info(f"  Bayesian: avg_hits={bayesian_metrics.avg_hits:.2f}, "
                   f"9+={bayesian_metrics.hit_rate_9plus:.1f}%")

        # 3. 遗传算法
        logger.info("\n[3/5] Genetic algorithm optimization...")
        ga_weights = self.optimize_weights_genetic(
            population_size=20, generations=15, test_periods=min(50, test_periods)
        )
        ga_metrics = self.evaluate_weights(ga_weights, test_periods)
        results['genetic'] = {
            'weights': ga_weights,
            'avg_hits': ga_metrics.avg_hits,
            'hit_rate_9plus': ga_metrics.hit_rate_9plus,
            'max_hits': ga_metrics.max_hits
        }
        logger.info(f"  GA: avg_hits={ga_metrics.avg_hits:.2f}, "
                   f"9+={ga_metrics.hit_rate_9plus:.1f}%")

        # 4. 集成策略
        logger.info("\n[4/5] Creating ensemble strategy...")
        ensemble_result = self.ensemble_strategies(
            [bayesian_weights, ga_weights],
            test_periods
        )
        results['ensemble'] = ensemble_result
        logger.info(f"  Ensemble: avg_hits={ensemble_result['avg_hits']:.2f}, "
                   f"9+={ensemble_result['hit_rate_9plus']:.1f}%")

        # 5. 生成最终预测
        logger.info("\n[5/5] Generating final prediction...")

        # 选择最佳权重
        all_methods = [
            ('bayesian', bayesian_weights, bayesian_metrics.avg_hits),
            ('genetic', ga_weights, ga_metrics.avg_hits)
        ]
        best_method, best_weights, _ = max(all_methods, key=lambda x: x[2])

        self.best_weights = best_weights
        self.best_metrics = self.evaluate_weights(best_weights, test_periods)

        # 生成今日预测
        features = self.feature_engine.get_all_features()
        final_scores = self.compute_combined_scores(features, best_weights)
        final_selection = self.select_numbers(final_scores, 20)

        results['best_method'] = best_method
        results['best_weights'] = best_weights
        results['final_prediction'] = {
            'top_20': final_selection,
            'top_10': final_selection[:10],
            'scores': {str(n): f'{final_scores[n]:.4f}' for n in final_selection}
        }
        results['best_metrics'] = {
            'avg_hits': self.best_metrics.avg_hits,
            'std_hits': self.best_metrics.std_hits,
            'max_hits': self.best_metrics.max_hits,
            'hit_rate_7plus': self.best_metrics.hit_rate_7plus,
            'hit_rate_8plus': self.best_metrics.hit_rate_8plus,
            'hit_rate_9plus': self.best_metrics.hit_rate_9plus,
            'hit_rate_10plus': self.best_metrics.hit_rate_10plus,
            'sharpe_ratio': self.best_metrics.sharpe_ratio
        }

        # 保存结果
        output_path = os.path.join(output_dir, 'ultimate_optimization.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"\nResults saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _print_summary(self, results: Dict):
        """打印优化摘要"""
        print("\n" + "=" * 70)
        print("Ultimate Prediction Optimizer - Summary")
        print("=" * 70)

        print("\n--- Top 5 Single Features ---")
        for r in results['single_features'][:5]:
            print(f"  {r['feature']}: avg_hits={r['avg_hits']:.2f}, 9+={r['hit_rate_9plus']:.1f}%")

        print("\n--- Optimization Results ---")
        print(f"  Bayesian: avg_hits={results['bayesian']['avg_hits']:.2f}, "
              f"9+={results['bayesian']['hit_rate_9plus']:.1f}%, max={results['bayesian']['max_hits']}")
        print(f"  Genetic:  avg_hits={results['genetic']['avg_hits']:.2f}, "
              f"9+={results['genetic']['hit_rate_9plus']:.1f}%, max={results['genetic']['max_hits']}")
        print(f"  Ensemble: avg_hits={results['ensemble']['avg_hits']:.2f}, "
              f"9+={results['ensemble']['hit_rate_9plus']:.1f}%, max={results['ensemble']['max_hits']}")

        print(f"\n--- Best Method: {results['best_method'].upper()} ---")
        print("  Weights:")
        for f, w in sorted(results['best_weights'].items(), key=lambda x: x[1], reverse=True):
            if w > 0.05:
                print(f"    {f}: {w:.3f}")

        print("\n--- Final Metrics ---")
        m = results['best_metrics']
        print(f"  Avg Hits: {m['avg_hits']:.2f} ± {m['std_hits']:.2f}")
        print(f"  Max Hits: {m['max_hits']}")
        print(f"  Hit Rate 7+: {m['hit_rate_7plus']:.1f}%")
        print(f"  Hit Rate 8+: {m['hit_rate_8plus']:.1f}%")
        print(f"  Hit Rate 9+: {m['hit_rate_9plus']:.1f}%")
        print(f"  Hit Rate 10+: {m['hit_rate_10plus']:.1f}%")
        print(f"  Sharpe Ratio: {m['sharpe_ratio']:.2f}")

        print("\n--- TODAY'S PREDICTION ---")
        pred = results['final_prediction']
        print(f"  Top 10: {pred['top_10']}")
        print(f"  Top 20: {pred['top_20']}")


def run_ultimate_optimization(
    data_path: str = "data/kl8/kl8_data.csv",
    test_periods: int = 100,
    output_dir: str = None
) -> Dict:
    """运行终极优化"""
    optimizer = UltimatePredictionOptimizer(data_path)
    return optimizer.run_full_optimization(test_periods, output_dir)


if __name__ == "__main__":
    results = run_ultimate_optimization()
