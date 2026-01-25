#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced Multi-Quantile Combination Optimizer - 高级多分位组合优化器
====================================================================

系统化测试和优化多分位组合策略:
1. 穷举搜索最优双分位组合
2. 贝叶斯优化多分位权重
3. 遗传算法进化最优组合
4. 滑动窗口稳定性验证
5. 集成学习融合多分位

基于用户发现: 20分位经常命中9-11个号码

Author: LotteryPredictor Research Team
Date: 2026-01-25
"""

import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations, product
import random

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, differential_evolution

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class QuantileCombinationResult:
    """分位组合结果"""
    quantiles: Tuple[float, ...]
    weights: Tuple[float, ...]
    avg_hits: float
    std_hits: float
    max_hits: int
    hit_rate_8plus: float
    hit_rate_9plus: float
    hit_rate_10plus: float
    sharpe_ratio: float
    stability_score: float
    total_periods: int


class AdvancedQuantileCombinationOptimizer:
    """
    高级多分位组合优化器

    系统化搜索最优分位组合
    """

    # 候选分位数
    CANDIDATE_QUANTILES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                          0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data_path = data_path
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        self.predictor = None
        self.all_predictions = {}  # 缓存所有分位预测
        self.combination_results = []

    def _prepare_autogluon_data(self):
        """准备AutoGluon数据"""
        from autogluon.timeseries import TimeSeriesDataFrame

        matrix = np.zeros((len(self.data), 80))
        for idx, row in self.data.iterrows():
            nums = row[self.number_cols].values
            for n in nums:
                if 1 <= n <= 80:
                    matrix[idx, n-1] = 1.0

        item_ids = [f'num_{i:02d}' for i in range(1, 81)]
        wide_df = pd.DataFrame(matrix, columns=item_ids)
        wide_df['timestamp'] = self.data.index

        long_df = wide_df.melt(
            id_vars=['timestamp'],
            var_name='item_id',
            value_name='target'
        )

        return TimeSeriesDataFrame.from_data_frame(
            long_df,
            id_column='item_id',
            timestamp_column='timestamp'
        )

    def train_predictor(self, time_limit: int = 300):
        """训练预测器"""
        from autogluon.timeseries import TimeSeriesPredictor

        logger.info("Training AutoGluon predictor with all quantiles...")

        ts_data = self._prepare_autogluon_data()

        self.predictor = TimeSeriesPredictor(
            prediction_length=1,
            eval_metric='WQL',
            quantile_levels=self.CANDIDATE_QUANTILES,
            path=f"checkpoints/multi_quantile_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            verbosity=1
        )

        # 使用大部分数据训练
        train_data, _ = ts_data.train_test_split(100)

        self.predictor.fit(
            train_data=train_data,
            time_limit=time_limit,
            presets='medium_quality'
        )

        self.ts_data = ts_data
        logger.info("Predictor trained successfully")

    def _get_quantile_predictions(self, cutoff_idx: int) -> Dict[float, Dict[int, float]]:
        """获取指定截止点的各分位预测"""
        if cutoff_idx in self.all_predictions:
            return self.all_predictions[cutoff_idx]

        predictions = self.predictor.predict(
            self.ts_data.slice_by_timestep(None, cutoff_idx)
        )

        result = {}
        for q in self.CANDIDATE_QUANTILES:
            q_col = str(q)
            if q_col in predictions.columns:
                pred_values = {}
                for num in range(1, 81):
                    item_id = f'num_{num:02d}'
                    try:
                        pred_values[num] = float(predictions.loc[item_id][q_col].values[-1])
                    except:
                        pred_values[num] = 0.0
                result[q] = pred_values

        self.all_predictions[cutoff_idx] = result
        return result

    def _select_numbers_by_combination(
        self,
        quantiles: Tuple[float, ...],
        weights: Tuple[float, ...],
        predictions: Dict[float, Dict[int, float]],
        n_select: int = 20
    ) -> List[int]:
        """基于分位组合选号"""
        # 归一化权重
        total_weight = sum(weights)
        norm_weights = [w / total_weight for w in weights]

        # 加权融合
        combined_scores = {n: 0.0 for n in range(1, 81)}

        for q, w in zip(quantiles, norm_weights):
            if q in predictions:
                for num, score in predictions[q].items():
                    combined_scores[num] += w * score

        # 选择Top N
        sorted_nums = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return [n for n, _ in sorted_nums[:n_select]]

    def evaluate_combination(
        self,
        quantiles: Tuple[float, ...],
        weights: Tuple[float, ...],
        test_periods: int = 100
    ) -> QuantileCombinationResult:
        """评估单个分位组合"""
        hits_list = []

        for i in range(test_periods):
            cutoff_idx = len(self.historical) - test_periods + i
            actual_nums = set(self.historical[cutoff_idx])

            predictions = self._get_quantile_predictions(cutoff_idx)
            selected = set(self._select_numbers_by_combination(quantiles, weights, predictions))

            hits = len(selected & actual_nums)
            hits_list.append(hits)

        hits_array = np.array(hits_list)

        # 计算指标
        returns = hits_array - 5  # 基准5
        sharpe = np.mean(returns) / (np.std(returns) + 1e-6)

        # 稳定性评分 (滑动窗口一致性)
        window_size = 20
        window_avgs = [np.mean(hits_array[i:i+window_size])
                      for i in range(0, len(hits_array)-window_size+1, window_size//2)]
        stability = 1 / (np.std(window_avgs) + 0.1) if len(window_avgs) > 1 else 1

        return QuantileCombinationResult(
            quantiles=quantiles,
            weights=weights,
            avg_hits=float(np.mean(hits_array)),
            std_hits=float(np.std(hits_array)),
            max_hits=int(np.max(hits_array)),
            hit_rate_8plus=float(np.mean(hits_array >= 8) * 100),
            hit_rate_9plus=float(np.mean(hits_array >= 9) * 100),
            hit_rate_10plus=float(np.mean(hits_array >= 10) * 100),
            sharpe_ratio=float(sharpe),
            stability_score=float(stability),
            total_periods=len(hits_list)
        )

    def exhaustive_search_dual_quantile(
        self,
        test_periods: int = 100,
        weight_steps: int = 10
    ) -> List[QuantileCombinationResult]:
        """
        穷举搜索最优双分位组合

        测试所有分位对和权重组合
        """
        logger.info("Starting exhaustive dual-quantile search...")

        results = []
        total_combinations = len(list(combinations(self.CANDIDATE_QUANTILES, 2))) * weight_steps
        count = 0

        for q1, q2 in combinations(self.CANDIDATE_QUANTILES, 2):
            for w1_idx in range(1, weight_steps):
                w1 = w1_idx / weight_steps
                w2 = 1 - w1

                result = self.evaluate_combination(
                    quantiles=(q1, q2),
                    weights=(w1, w2),
                    test_periods=test_periods
                )
                results.append(result)

                count += 1
                if count % 50 == 0:
                    logger.info(f"Progress: {count}/{total_combinations}")

        # 按平均命中排序
        results.sort(key=lambda x: x.avg_hits, reverse=True)
        self.combination_results.extend(results)

        logger.info(f"Dual-quantile search complete. Best: {results[0].quantiles} "
                   f"with avg_hits={results[0].avg_hits:.2f}")

        return results

    def exhaustive_search_triple_quantile(
        self,
        test_periods: int = 100,
        top_quantiles: int = 10
    ) -> List[QuantileCombinationResult]:
        """
        搜索最优三分位组合

        使用Top分位减少搜索空间
        """
        logger.info("Starting triple-quantile search...")

        # 先找出单分位表现最好的
        single_results = []
        for q in self.CANDIDATE_QUANTILES:
            result = self.evaluate_combination(
                quantiles=(q,),
                weights=(1.0,),
                test_periods=test_periods
            )
            single_results.append((q, result.avg_hits))

        single_results.sort(key=lambda x: x[1], reverse=True)
        top_qs = [q for q, _ in single_results[:top_quantiles]]

        logger.info(f"Top {top_quantiles} single quantiles: {top_qs}")

        results = []
        weight_options = [(0.5, 0.3, 0.2), (0.4, 0.4, 0.2), (0.4, 0.3, 0.3),
                         (0.6, 0.2, 0.2), (0.33, 0.33, 0.34)]

        for q1, q2, q3 in combinations(top_qs, 3):
            for weights in weight_options:
                result = self.evaluate_combination(
                    quantiles=(q1, q2, q3),
                    weights=weights,
                    test_periods=test_periods
                )
                results.append(result)

        results.sort(key=lambda x: x.avg_hits, reverse=True)
        self.combination_results.extend(results)

        logger.info(f"Triple-quantile search complete. Best: {results[0].quantiles} "
                   f"with avg_hits={results[0].avg_hits:.2f}")

        return results

    def genetic_algorithm_optimization(
        self,
        n_quantiles: int = 3,
        population_size: int = 50,
        generations: int = 30,
        test_periods: int = 100
    ) -> QuantileCombinationResult:
        """
        遗传算法优化分位组合

        Args:
            n_quantiles: 组合中的分位数量
            population_size: 种群大小
            generations: 进化代数
            test_periods: 测试期数
        """
        logger.info(f"Starting genetic algorithm optimization ({n_quantiles} quantiles)...")

        def create_individual():
            """创建个体: 随机选择分位和权重"""
            qs = tuple(sorted(random.sample(self.CANDIDATE_QUANTILES, n_quantiles)))
            ws = np.random.dirichlet(np.ones(n_quantiles))
            return (qs, tuple(ws))

        def fitness(individual):
            """适应度函数"""
            qs, ws = individual
            result = self.evaluate_combination(qs, ws, test_periods=min(50, test_periods))
            # 综合考虑平均命中和稳定性
            return result.avg_hits + 0.1 * result.stability_score

        def crossover(parent1, parent2):
            """交叉"""
            qs1, ws1 = parent1
            qs2, ws2 = parent2

            # 分位交叉
            all_qs = list(set(qs1) | set(qs2))
            if len(all_qs) >= n_quantiles:
                child_qs = tuple(sorted(random.sample(all_qs, n_quantiles)))
            else:
                child_qs = qs1

            # 权重混合
            child_ws = tuple((w1 + w2) / 2 for w1, w2 in zip(ws1, ws2))
            child_ws = tuple(w / sum(child_ws) for w in child_ws)

            return (child_qs, child_ws)

        def mutate(individual, mutation_rate=0.2):
            """变异"""
            qs, ws = individual

            if random.random() < mutation_rate:
                # 替换一个分位
                qs = list(qs)
                idx = random.randint(0, len(qs)-1)
                new_q = random.choice([q for q in self.CANDIDATE_QUANTILES if q not in qs])
                qs[idx] = new_q
                qs = tuple(sorted(qs))

            if random.random() < mutation_rate:
                # 调整权重
                ws = list(ws)
                idx = random.randint(0, len(ws)-1)
                ws[idx] *= random.uniform(0.8, 1.2)
                ws = tuple(w / sum(ws) for w in ws)

            return (qs, ws)

        # 初始化种群
        population = [create_individual() for _ in range(population_size)]

        best_individual = None
        best_fitness = 0

        for gen in range(generations):
            # 评估适应度
            fitness_scores = [(ind, fitness(ind)) for ind in population]
            fitness_scores.sort(key=lambda x: x[1], reverse=True)

            # 更新最佳
            if fitness_scores[0][1] > best_fitness:
                best_fitness = fitness_scores[0][1]
                best_individual = fitness_scores[0][0]

            logger.info(f"Generation {gen+1}: Best fitness = {best_fitness:.3f}")

            # 选择
            selected = [ind for ind, _ in fitness_scores[:population_size//2]]

            # 产生下一代
            new_population = selected[:5]  # 精英保留

            while len(new_population) < population_size:
                p1, p2 = random.sample(selected, 2)
                child = crossover(p1, p2)
                child = mutate(child)
                new_population.append(child)

            population = new_population

        # 最终评估
        best_qs, best_ws = best_individual
        final_result = self.evaluate_combination(best_qs, best_ws, test_periods)

        logger.info(f"GA optimization complete. Best: {final_result.quantiles} "
                   f"weights={[f'{w:.2f}' for w in final_result.weights]} "
                   f"avg_hits={final_result.avg_hits:.2f}")

        return final_result

    def bayesian_optimization(
        self,
        n_quantiles: int = 2,
        n_iterations: int = 50,
        test_periods: int = 100
    ) -> QuantileCombinationResult:
        """
        贝叶斯优化分位权重

        固定分位，优化权重
        """
        logger.info(f"Starting Bayesian optimization for {n_quantiles}-quantile weights...")

        # 选择表现最好的分位
        single_results = []
        for q in self.CANDIDATE_QUANTILES:
            result = self.evaluate_combination((q,), (1.0,), test_periods=50)
            single_results.append((q, result.avg_hits))

        single_results.sort(key=lambda x: x[1], reverse=True)
        best_qs = tuple([q for q, _ in single_results[:n_quantiles]])

        logger.info(f"Selected quantiles: {best_qs}")

        def objective(weights):
            """目标函数 (最小化负平均命中)"""
            weights = tuple(weights / np.sum(weights))  # 归一化
            result = self.evaluate_combination(best_qs, weights, test_periods=50)
            return -result.avg_hits  # 最小化

        # 使用差分进化优化
        bounds = [(0.1, 0.9) for _ in range(n_quantiles)]

        result = differential_evolution(
            objective,
            bounds,
            maxiter=n_iterations,
            seed=42,
            disp=True
        )

        best_weights = tuple(result.x / np.sum(result.x))
        final_result = self.evaluate_combination(best_qs, best_weights, test_periods)

        logger.info(f"Bayesian optimization complete. "
                   f"Weights={[f'{w:.3f}' for w in best_weights]} "
                   f"avg_hits={final_result.avg_hits:.2f}")

        return final_result

    def ensemble_quantile_strategy(
        self,
        top_n_combinations: int = 5,
        test_periods: int = 100
    ) -> Dict:
        """
        集成学习融合多个分位组合

        选取Top N组合进行投票融合
        """
        logger.info("Creating ensemble quantile strategy...")

        if not self.combination_results:
            logger.warning("No combination results available. Run search first.")
            return {}

        # 选择Top组合
        sorted_results = sorted(self.combination_results, key=lambda x: x.avg_hits, reverse=True)
        top_combinations = sorted_results[:top_n_combinations]

        # 集成预测
        ensemble_hits = []

        for i in range(test_periods):
            cutoff_idx = len(self.historical) - test_periods + i
            actual_nums = set(self.historical[cutoff_idx])
            predictions = self._get_quantile_predictions(cutoff_idx)

            # 收集各组合的选号
            all_selections = []
            weights = []

            for combo in top_combinations:
                selected = self._select_numbers_by_combination(
                    combo.quantiles, combo.weights, predictions
                )
                all_selections.append(set(selected))
                weights.append(combo.avg_hits)  # 用历史表现作为权重

            # 加权投票
            vote_counts = Counter()
            total_weight = sum(weights)

            for selection, weight in zip(all_selections, weights):
                for num in selection:
                    vote_counts[num] += weight / total_weight

            # 选择得票最高的20个
            sorted_votes = sorted(vote_counts.items(), key=lambda x: x[1], reverse=True)
            ensemble_selection = set(n for n, _ in sorted_votes[:20])

            hits = len(ensemble_selection & actual_nums)
            ensemble_hits.append(hits)

        hits_array = np.array(ensemble_hits)

        ensemble_result = {
            'avg_hits': float(np.mean(hits_array)),
            'std_hits': float(np.std(hits_array)),
            'max_hits': int(np.max(hits_array)),
            'hit_rate_8plus': float(np.mean(hits_array >= 8) * 100),
            'hit_rate_9plus': float(np.mean(hits_array >= 9) * 100),
            'hit_rate_10plus': float(np.mean(hits_array >= 10) * 100),
            'top_combinations': [
                {
                    'quantiles': c.quantiles,
                    'weights': c.weights,
                    'avg_hits': c.avg_hits
                }
                for c in top_combinations
            ]
        }

        logger.info(f"Ensemble strategy: avg_hits={ensemble_result['avg_hits']:.2f}, "
                   f"hit_rate_9+={ensemble_result['hit_rate_9plus']:.1f}%")

        return ensemble_result

    def run_full_optimization(
        self,
        test_periods: int = 100,
        time_limit: int = 300,
        output_dir: str = None
    ) -> Dict:
        """
        运行完整优化流程
        """
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 70)
        logger.info("Advanced Multi-Quantile Combination Optimization")
        logger.info("=" * 70)

        results = {}

        # 1. 训练预测器
        logger.info("\n[1/6] Training predictor...")
        self.train_predictor(time_limit=time_limit)

        # 2. 单分位基准
        logger.info("\n[2/6] Evaluating single quantiles...")
        single_results = []
        for q in self.CANDIDATE_QUANTILES:
            result = self.evaluate_combination((q,), (1.0,), test_periods)
            single_results.append({
                'quantile': q,
                'avg_hits': result.avg_hits,
                'hit_rate_9plus': result.hit_rate_9plus,
                'sharpe_ratio': result.sharpe_ratio
            })

        single_results.sort(key=lambda x: x['avg_hits'], reverse=True)
        results['single_quantile'] = single_results[:10]

        logger.info(f"Best single quantile: {single_results[0]['quantile']} "
                   f"with avg_hits={single_results[0]['avg_hits']:.2f}")

        # 3. 双分位穷举
        logger.info("\n[3/6] Exhaustive dual-quantile search...")
        dual_results = self.exhaustive_search_dual_quantile(test_periods, weight_steps=10)
        results['dual_quantile_top10'] = [
            {
                'quantiles': r.quantiles,
                'weights': r.weights,
                'avg_hits': r.avg_hits,
                'hit_rate_9plus': r.hit_rate_9plus,
                'sharpe_ratio': r.sharpe_ratio
            }
            for r in dual_results[:10]
        ]

        # 4. 三分位搜索
        logger.info("\n[4/6] Triple-quantile search...")
        triple_results = self.exhaustive_search_triple_quantile(test_periods, top_quantiles=8)
        results['triple_quantile_top10'] = [
            {
                'quantiles': r.quantiles,
                'weights': r.weights,
                'avg_hits': r.avg_hits,
                'hit_rate_9plus': r.hit_rate_9plus,
                'sharpe_ratio': r.sharpe_ratio
            }
            for r in triple_results[:10]
        ]

        # 5. 遗传算法
        logger.info("\n[5/6] Genetic algorithm optimization...")
        ga_result = self.genetic_algorithm_optimization(
            n_quantiles=3,
            population_size=30,
            generations=20,
            test_periods=test_periods
        )
        results['genetic_algorithm'] = {
            'quantiles': ga_result.quantiles,
            'weights': ga_result.weights,
            'avg_hits': ga_result.avg_hits,
            'hit_rate_9plus': ga_result.hit_rate_9plus,
            'sharpe_ratio': ga_result.sharpe_ratio
        }

        # 6. 集成策略
        logger.info("\n[6/6] Creating ensemble strategy...")
        ensemble_result = self.ensemble_quantile_strategy(top_n_combinations=5, test_periods=test_periods)
        results['ensemble'] = ensemble_result

        # 最优组合总结
        all_results = (
            [(r['quantiles'], r['weights'], r['avg_hits'], 'dual')
             for r in results['dual_quantile_top10']] +
            [(r['quantiles'], r['weights'], r['avg_hits'], 'triple')
             for r in results['triple_quantile_top10']] +
            [(results['genetic_algorithm']['quantiles'],
              results['genetic_algorithm']['weights'],
              results['genetic_algorithm']['avg_hits'], 'GA')]
        )

        best_overall = max(all_results, key=lambda x: x[2])
        results['best_overall'] = {
            'quantiles': best_overall[0],
            'weights': best_overall[1],
            'avg_hits': best_overall[2],
            'method': best_overall[3]
        }

        # 保存结果
        output_path = os.path.join(output_dir, 'multi_quantile_optimization.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"\nResults saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _print_summary(self, results: Dict):
        """打印优化摘要"""
        print("\n" + "=" * 70)
        print("Multi-Quantile Combination Optimization Summary")
        print("=" * 70)

        print("\n--- Top 5 Single Quantiles ---")
        for r in results['single_quantile'][:5]:
            print(f"  Q{r['quantile']:.2f}: avg_hits={r['avg_hits']:.2f}, "
                  f"hit_rate_9+={r['hit_rate_9plus']:.1f}%")

        print("\n--- Top 5 Dual-Quantile Combinations ---")
        for r in results['dual_quantile_top10'][:5]:
            print(f"  {r['quantiles']}: weights={[f'{w:.2f}' for w in r['weights']]}, "
                  f"avg_hits={r['avg_hits']:.2f}, hit_rate_9+={r['hit_rate_9plus']:.1f}%")

        print("\n--- Top 5 Triple-Quantile Combinations ---")
        for r in results['triple_quantile_top10'][:5]:
            print(f"  {r['quantiles']}: weights={[f'{w:.2f}' for w in r['weights']]}, "
                  f"avg_hits={r['avg_hits']:.2f}")

        print("\n--- Genetic Algorithm Result ---")
        ga = results['genetic_algorithm']
        print(f"  Quantiles: {ga['quantiles']}")
        print(f"  Weights: {[f'{w:.3f}' for w in ga['weights']]}")
        print(f"  Avg Hits: {ga['avg_hits']:.2f}")

        print("\n--- Ensemble Strategy ---")
        ens = results['ensemble']
        print(f"  Avg Hits: {ens['avg_hits']:.2f}")
        print(f"  Hit Rate 9+: {ens['hit_rate_9plus']:.1f}%")
        print(f"  Hit Rate 10+: {ens['hit_rate_10plus']:.1f}%")

        print("\n--- BEST OVERALL ---")
        best = results['best_overall']
        print(f"  Method: {best['method']}")
        print(f"  Quantiles: {best['quantiles']}")
        print(f"  Weights: {[f'{w:.3f}' for w in best['weights']]}")
        print(f"  Avg Hits: {best['avg_hits']:.2f}")


def run_multi_quantile_optimization(
    data_path: str = "data/kl8/kl8_data.csv",
    test_periods: int = 100,
    time_limit: int = 300,
    output_dir: str = None
) -> Dict:
    """运行多分位组合优化"""
    optimizer = AdvancedQuantileCombinationOptimizer(data_path)
    return optimizer.run_full_optimization(test_periods, time_limit, output_dir)


if __name__ == "__main__":
    results = run_multi_quantile_optimization(
        data_path="data/kl8/kl8_data.csv",
        test_periods=100,
        time_limit=300
    )
