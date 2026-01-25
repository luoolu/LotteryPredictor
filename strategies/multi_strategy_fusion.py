#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Multi-Strategy Fusion Pipeline - 多策略融合预测流水线
=====================================================

基于全球彩票预测方法研究的综合预测流水线:
1. 频率分析 (6/49, Mark Six方法)
2. 马尔可夫链预测
3. 蒙特卡洛模拟
4. 模式分析 (区域+尾数)
5. 覆盖设计评分
6. 基础模型融合 (TimesFM/Sundial/Chronos)
7. 动态权重优化

参考文献:
- "A Statistical Analysis of Popular Lottery Strategies"
- "Markov-chain Based Lottery Analysis System"
- "New Constructions for Covering Designs"

Author: LotteryPredictor Research Team
Date: 2026-01-25
"""

import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import logging
import random
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Callable
from collections import Counter
from itertools import combinations
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class StrategyResult:
    """策略结果"""
    name: str
    scores: Dict[int, float]
    top_numbers: List[int]
    confidence: float
    metadata: Dict = field(default_factory=dict)


@dataclass
class FusionResult:
    """融合结果"""
    fusion_scores: Dict[int, float]
    top_20: List[Tuple[int, float]]
    strategy_weights: Dict[str, float]
    recommended_tickets: List[List[int]]
    coverage_rate: float
    expected_hits: float


class FrequencyAnalyzer:
    """
    频率分析策略

    基于历史频率的统计分析
    适用于所有彩票类型
    """

    def __init__(self, num_range: int = 80):
        self.num_range = num_range

    def analyze(
        self,
        historical_data: np.ndarray,
        window: int = 30,
        decay_factor: float = 0.95
    ) -> StrategyResult:
        """
        分析历史频率

        Args:
            historical_data: 历史开奖数据
            window: 分析窗口
            decay_factor: 时间衰减因子
        """
        recent = historical_data[-window:]
        freq = Counter()
        weighted_freq = Counter()

        for i, draw in enumerate(recent):
            weight = decay_factor ** (window - i - 1)
            for num in draw:
                freq[num] += 1
                weighted_freq[num] += weight

        # 归一化
        max_freq = max(weighted_freq.values()) if weighted_freq else 1
        scores = {num: weighted_freq.get(num, 0) / max_freq for num in range(1, self.num_range + 1)}

        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        return StrategyResult(
            name="frequency",
            scores=scores,
            top_numbers=top_numbers,
            confidence=0.6,
            metadata={"window": window, "decay_factor": decay_factor}
        )


class MarkovChainPredictor:
    """
    马尔可夫链预测

    基于状态转移概率的预测模型
    参考: "Markov-chain Based Lottery Analysis System" (Atlantis Press)
    """

    def __init__(self, num_range: int = 80):
        self.num_range = num_range
        self.transitions = {}

    def build_transition_matrix(self, historical_data: np.ndarray):
        """构建状态转移矩阵"""
        self.transitions = {}

        for i in range(len(historical_data) - 1):
            current = set(historical_data[i])
            next_draw = set(historical_data[i + 1])

            for curr_num in current:
                if curr_num not in self.transitions:
                    self.transitions[curr_num] = Counter()
                for next_num in next_draw:
                    self.transitions[curr_num][next_num] += 1

    def predict(self, historical_data: np.ndarray) -> StrategyResult:
        """预测下一期"""
        self.build_transition_matrix(historical_data)

        last_draw = set(historical_data[-1])
        scores = Counter()

        for num in last_draw:
            if num in self.transitions:
                total = sum(self.transitions[num].values())
                for next_num, count in self.transitions[num].items():
                    scores[next_num] += count / total

        # 归一化
        max_score = max(scores.values()) if scores else 1
        normalized = {num: scores.get(num, 0) / max_score for num in range(1, self.num_range + 1)}

        sorted_nums = sorted(normalized.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        return StrategyResult(
            name="markov",
            scores=normalized,
            top_numbers=top_numbers,
            confidence=0.55,
            metadata={"n_states": len(self.transitions)}
        )


class MonteCarloSimulator:
    """
    蒙特卡洛模拟器

    通过大量随机模拟估计概率分布
    """

    def __init__(self, num_range: int = 80, draw_size: int = 20):
        self.num_range = num_range
        self.draw_size = draw_size

    def simulate(
        self,
        historical_data: np.ndarray,
        n_simulations: int = 10000
    ) -> StrategyResult:
        """
        运行蒙特卡洛模拟

        Args:
            historical_data: 历史数据
            n_simulations: 模拟次数
        """
        # 学习分布
        freq = Counter()
        for draw in historical_data:
            for num in draw:
                freq[num] += 1

        total = sum(freq.values())
        probs = np.array([freq.get(i, 1) / total for i in range(1, self.num_range + 1)])
        probs = probs / probs.sum()

        # 模拟
        appearance_counts = Counter()
        for _ in range(n_simulations):
            draw = np.random.choice(self.num_range, size=self.draw_size, replace=False, p=probs) + 1
            for num in draw:
                appearance_counts[num] += 1

        # 归一化
        max_count = max(appearance_counts.values())
        scores = {num: appearance_counts.get(num, 0) / max_count for num in range(1, self.num_range + 1)}

        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        return StrategyResult(
            name="monte_carlo",
            scores=scores,
            top_numbers=top_numbers,
            confidence=0.65,
            metadata={"n_simulations": n_simulations}
        )


class PatternAnalyzer:
    """
    模式分析器

    分析区域分布、尾数分布、奇偶比等模式
    """

    def __init__(self, num_range: int = 80):
        self.num_range = num_range

    def analyze(self, historical_data: np.ndarray, window: int = 50) -> StrategyResult:
        """
        分析模式

        Args:
            historical_data: 历史数据
            window: 分析窗口
        """
        recent = historical_data[-window:]
        scores = {}

        # 区域分析 (8个区域，每区10个号码)
        zone_freq = Counter()
        for draw in recent:
            for num in draw:
                zone = (num - 1) // 10
                zone_freq[zone] += 1

        # 尾数分析
        tail_freq = Counter()
        for draw in recent:
            for num in draw:
                tail = num % 10
                tail_freq[tail] += 1

        # 奇偶分析
        odd_freq = sum(1 for draw in recent for num in draw if num % 2 == 1)
        even_freq = sum(1 for draw in recent for num in draw if num % 2 == 0)
        total = odd_freq + even_freq
        odd_bias = odd_freq / total if total > 0 else 0.5

        # 综合得分
        for num in range(1, self.num_range + 1):
            zone = (num - 1) // 10
            tail = num % 10
            is_odd = num % 2 == 1

            zone_score = zone_freq.get(zone, 0) / (max(zone_freq.values()) or 1)
            tail_score = tail_freq.get(tail, 0) / (max(tail_freq.values()) or 1)
            odd_even_score = odd_bias if is_odd else (1 - odd_bias)

            scores[num] = (zone_score + tail_score + odd_even_score) / 3

        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        return StrategyResult(
            name="pattern",
            scores=scores,
            top_numbers=top_numbers,
            confidence=0.5,
            metadata={"window": window, "odd_bias": odd_bias}
        )


class CoveringDesignOptimizer:
    """
    覆盖设计优化器

    基于组合数学的覆盖设计
    参考: "New Constructions for Covering Designs" (D.M. Gordon)
    """

    def __init__(self, pick_size: int = 10, num_range: int = 80):
        self.pick_size = pick_size
        self.num_range = num_range

    def greedy_wheel(
        self,
        pool: List[int],
        guarantee: int = 4,
        max_tickets: int = 10
    ) -> Tuple[List[List[int]], float]:
        """
        贪心轮盘系统

        Args:
            pool: 候选号码池
            guarantee: 保证中奖的最小匹配数
            max_tickets: 最大票数
        """
        if len(pool) < self.pick_size:
            return [sorted(pool)], 0.0

        # 目标子集
        target_subsets = set(combinations(pool, guarantee))
        uncovered = target_subsets.copy()

        # 所有可能的票
        all_picks = list(combinations(pool, self.pick_size))

        tickets = []
        while uncovered and len(tickets) < max_tickets and all_picks:
            # 找到覆盖最多未覆盖子集的票
            best_pick = max(
                all_picks,
                key=lambda p: len(set(combinations(p, guarantee)) & uncovered)
            )

            tickets.append(sorted(best_pick))
            uncovered -= set(combinations(best_pick, guarantee))
            all_picks.remove(best_pick)

        coverage_rate = 1 - len(uncovered) / len(target_subsets)
        return tickets, coverage_rate

    def simulated_annealing_wheel(
        self,
        pool: List[int],
        guarantee: int = 4,
        max_tickets: int = 10,
        initial_temp: float = 1000,
        cooling_rate: float = 0.995
    ) -> Tuple[List[List[int]], float]:
        """
        模拟退火优化覆盖设计

        比贪心算法能找到更优解
        """
        if len(pool) < self.pick_size:
            return [sorted(pool)], 0.0

        target_subsets = set(combinations(pool, guarantee))

        # 初始解
        current_solution = [
            sorted(random.sample(pool, self.pick_size))
            for _ in range(max_tickets)
        ]

        def coverage(solution):
            covered = set()
            for ticket in solution:
                covered |= set(combinations(ticket, guarantee))
            return len(covered & target_subsets)

        current_coverage = coverage(current_solution)
        best_solution = current_solution.copy()
        best_coverage = current_coverage

        temperature = initial_temp

        while temperature > 1:
            # 生成邻居解
            neighbor = [t.copy() for t in current_solution]
            idx = random.randint(0, len(neighbor) - 1)
            neighbor[idx] = sorted(random.sample(pool, self.pick_size))

            neighbor_coverage = coverage(neighbor)

            # 接受准则
            delta = neighbor_coverage - current_coverage
            if delta > 0 or random.random() < np.exp(delta / temperature):
                current_solution = neighbor
                current_coverage = neighbor_coverage

                if current_coverage > best_coverage:
                    best_solution = [t.copy() for t in current_solution]
                    best_coverage = current_coverage

            temperature *= cooling_rate

            if best_coverage == len(target_subsets):
                break

        return best_solution, best_coverage / len(target_subsets)

    def calculate_coverage_scores(
        self,
        pool: List[int]
    ) -> Dict[int, float]:
        """计算每个号码的覆盖重要性"""
        scores = {}

        for num in range(1, self.num_range + 1):
            if num in pool:
                rank = pool.index(num)
                scores[num] = 1.0 - (rank / len(pool))
            else:
                scores[num] = 0.1

        return scores


class DynamicWeightOptimizer:
    """
    动态权重优化器

    基于历史表现自动调整策略权重
    """

    def __init__(self):
        self.performance_history = {}
        self.initial_weights = {
            'frequency': 0.20,
            'markov': 0.20,
            'monte_carlo': 0.25,
            'pattern': 0.15,
            'coverage': 0.10,
            'foundation_models': 0.10
        }
        self.current_weights = self.initial_weights.copy()

    def update_weights(
        self,
        strategy_hits: Dict[str, List[int]],
        learning_rate: float = 0.1
    ):
        """
        基于命中率更新权重

        Args:
            strategy_hits: 各策略的命中数历史
            learning_rate: 学习率
        """
        if not strategy_hits:
            return

        # 计算每个策略的平均命中
        avg_hits = {}
        for name, hits in strategy_hits.items():
            if hits:
                avg_hits[name] = np.mean(hits)

        if not avg_hits:
            return

        # 计算相对表现
        max_hits = max(avg_hits.values())
        min_hits = min(avg_hits.values())
        range_hits = max_hits - min_hits

        if range_hits < 0.1:
            return  # 差异太小，不调整

        # 更新权重
        for name in self.current_weights:
            if name in avg_hits:
                relative_perf = (avg_hits[name] - min_hits) / range_hits
                adjustment = learning_rate * (relative_perf - 0.5)
                self.current_weights[name] = max(0.05, min(0.4,
                    self.current_weights[name] + adjustment
                ))

        # 归一化
        total = sum(self.current_weights.values())
        self.current_weights = {k: v/total for k, v in self.current_weights.items()}

    def get_weights(self) -> Dict[str, float]:
        """获取当前权重"""
        return self.current_weights.copy()


class MultiStrategyFusionPipeline:
    """
    多策略融合流水线

    完整的KL8预测流程
    """

    def __init__(self, data_path: str):
        """
        初始化流水线

        Args:
            data_path: 数据路径
        """
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        # 初始化组件
        self.frequency_analyzer = FrequencyAnalyzer()
        self.markov_predictor = MarkovChainPredictor()
        self.mc_simulator = MonteCarloSimulator()
        self.pattern_analyzer = PatternAnalyzer()
        self.covering_optimizer = CoveringDesignOptimizer()
        self.weight_optimizer = DynamicWeightOptimizer()

        self.strategy_results = {}

    def run_all_strategies(self) -> Dict[str, StrategyResult]:
        """运行所有策略"""
        logger.info("Running frequency analysis...")
        self.strategy_results['frequency'] = self.frequency_analyzer.analyze(self.historical)

        logger.info("Running Markov chain prediction...")
        self.strategy_results['markov'] = self.markov_predictor.predict(self.historical)

        logger.info("Running Monte Carlo simulation...")
        self.strategy_results['monte_carlo'] = self.mc_simulator.simulate(self.historical)

        logger.info("Running pattern analysis...")
        self.strategy_results['pattern'] = self.pattern_analyzer.analyze(self.historical)

        # 尝试加载基础模型
        try:
            from strategies.foundation_models_integration import MultiModelFusion
            fusion = MultiModelFusion()
            fusion.initialize_default_models()
            foundation_scores = fusion.fusion_predict(self.historical)

            sorted_nums = sorted(foundation_scores.items(), key=lambda x: x[1], reverse=True)
            top_numbers = [num for num, _ in sorted_nums[:20]]

            self.strategy_results['foundation_models'] = StrategyResult(
                name="foundation_models",
                scores=foundation_scores,
                top_numbers=top_numbers,
                confidence=0.7,
                metadata={"models": list(fusion.models.keys())}
            )
            logger.info("Foundation models prediction completed")
        except Exception as e:
            logger.warning(f"Foundation models not available: {e}")

        return self.strategy_results

    def fusion_predict(self) -> FusionResult:
        """
        融合预测

        Returns:
            融合结果
        """
        if not self.strategy_results:
            self.run_all_strategies()

        weights = self.weight_optimizer.get_weights()

        # 融合分数
        fusion_scores = {i: 0.0 for i in range(1, 81)}

        for name, result in self.strategy_results.items():
            weight = weights.get(name, 0)
            for num, score in result.scores.items():
                fusion_scores[num] += weight * score

        # 归一化
        total = sum(fusion_scores.values())
        if total > 0:
            fusion_scores = {k: v/total for k, v in fusion_scores.items()}

        # Top 20
        sorted_nums = sorted(fusion_scores.items(), key=lambda x: x[1], reverse=True)
        top_20 = sorted_nums[:20]

        # 生成投注组合
        pool = [num for num, _ in top_20]
        tickets, coverage_rate = self.covering_optimizer.greedy_wheel(
            pool, guarantee=4, max_tickets=10
        )

        # 计算预期命中
        expected_hits = self._calculate_expected_hits(tickets)

        return FusionResult(
            fusion_scores=fusion_scores,
            top_20=top_20,
            strategy_weights=weights,
            recommended_tickets=tickets,
            coverage_rate=coverage_rate,
            expected_hits=expected_hits
        )

    def _calculate_expected_hits(self, tickets: List[List[int]]) -> float:
        """计算预期命中数"""
        # 基于历史数据的蒙特卡洛估计
        n_simulations = 1000
        total_hits = 0

        for _ in range(n_simulations):
            # 随机选择一期历史数据作为模拟开奖
            idx = np.random.randint(0, len(self.historical))
            actual = set(self.historical[idx])

            # 计算最佳票的命中数
            best_hits = max(len(set(ticket) & actual) for ticket in tickets)
            total_hits += best_hits

        return total_hits / n_simulations

    def run(self) -> Dict:
        """
        运行完整流水线

        Returns:
            完整结果
        """
        print("\n" + "=" * 60)
        print("多策略融合预测流水线")
        print("=" * 60)

        # 运行所有策略
        self.run_all_strategies()

        # 融合预测
        result = self.fusion_predict()

        # 打印结果
        self._print_results(result)

        return {
            'fusion_result': result,
            'strategy_results': self.strategy_results
        }

    def _print_results(self, result: FusionResult):
        """打印结果"""
        print("\n--- 策略权重 ---")
        for name, weight in sorted(result.strategy_weights.items(), key=lambda x: x[1], reverse=True):
            print(f"  {name}: {weight:.3f}")

        print("\n--- Top 20 推荐号码 ---")
        for i, (num, score) in enumerate(result.top_20, 1):
            print(f"  {i:2d}. 号码 {num:2d} - 得分: {score:.4f}")

        print(f"\n--- 覆盖设计 (覆盖率: {result.coverage_rate:.1%}) ---")
        for i, ticket in enumerate(result.recommended_tickets[:5], 1):
            print(f"  第{i}组: {ticket}")

        print(f"\n预期命中数: {result.expected_hits:.2f}")


def run_multi_strategy_fusion(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """
    运行多策略融合

    Args:
        data_path: 数据路径
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
    os.makedirs(output_dir, exist_ok=True)

    # 运行流水线
    pipeline = MultiStrategyFusionPipeline(data_path)
    results = pipeline.run()

    # 保存结果
    fusion_result = results['fusion_result']
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'top_20': [(int(n), float(s)) for n, s in fusion_result.top_20],
        'strategy_weights': fusion_result.strategy_weights,
        'recommended_tickets': fusion_result.recommended_tickets,
        'coverage_rate': fusion_result.coverage_rate,
        'expected_hits': fusion_result.expected_hits
    }

    output_path = os.path.join(output_dir, "multi_strategy_fusion.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output_path}")
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Multi-Strategy Fusion Pipeline for KL8 Prediction")
    print("=" * 60)

    results = run_multi_strategy_fusion(
        data_path="data/kl8/kl8_data.csv"
    )
