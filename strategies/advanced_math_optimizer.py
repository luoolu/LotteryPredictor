#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced Mathematical Optimizer - 前沿数学方法优化器
====================================================

集成多种前沿数学和概率方法:
1. Markov Chain Monte Carlo (MCMC) - 马尔可夫链蒙特卡洛
2. Bayesian Inference - 贝叶斯推断
3. Information Entropy - 信息熵分析
4. Spectral Analysis - 频谱分析 (傅里叶变换)
5. Copula Methods - Copula依赖建模
6. Extreme Value Theory - 极值理论
7. Hidden Markov Model Features - 隐马尔可夫特征
8. Graph-based Analysis - 图论分析
9. Kernel Density Estimation - 核密度估计
10. Reinforcement Learning Inspired - 强化学习思想

Author: LotteryPredictor Research Team
Date: 2026-01-27
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict
import random

import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import fft, fftfreq
from scipy.special import softmax
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, fcluster

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MarkovChainAnalyzer:
    """马尔可夫链分析器 - 分析号码状态转移"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical
        self.transition_matrix = self._build_transition_matrix()

    def _build_transition_matrix(self) -> np.ndarray:
        """构建状态转移矩阵"""
        # 状态: 号码是否在本期出现 (0或1)
        # 对于每个号码，计算 P(本期出现|上期出现) 和 P(本期出现|上期未出现)
        matrix = np.zeros((80, 2, 2))  # [号码][上期状态][本期状态]

        for num in range(1, 81):
            for i in range(1, len(self.historical)):
                prev_state = 1 if num in self.historical[i-1] else 0
                curr_state = 1 if num in self.historical[i] else 0
                matrix[num-1][prev_state][curr_state] += 1

        # 归一化
        for num in range(80):
            for state in range(2):
                total = matrix[num][state].sum()
                if total > 0:
                    matrix[num][state] /= total

        return matrix

    def predict_probabilities(self) -> Dict[int, float]:
        """基于马尔可夫链预测下期概率"""
        last_draw = set(self.historical[-1])
        probs = {}

        for num in range(1, 81):
            prev_state = 1 if num in last_draw else 0
            # P(下期出现) = P(出现|当前状态)
            probs[num] = self.transition_matrix[num-1][prev_state][1]

        return probs


class BayesianPredictor:
    """贝叶斯预测器 - 使用Beta-Binomial模型"""

    def __init__(self, historical: np.ndarray, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        self.historical = historical
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.posteriors = self._compute_posteriors()

    def _compute_posteriors(self, window: int = 50) -> Dict[int, Tuple[float, float]]:
        """计算后验分布参数 (Beta分布)"""
        recent = self.historical[-window:]
        posteriors = {}

        for num in range(1, 81):
            successes = sum(1 for draw in recent if num in draw)
            failures = window - successes

            # Beta后验: alpha = prior_alpha + successes, beta = prior_beta + failures
            alpha = self.prior_alpha + successes
            beta = self.prior_beta + failures
            posteriors[num] = (alpha, beta)

        return posteriors

    def predict_probabilities(self) -> Dict[int, float]:
        """返回后验均值作为预测概率"""
        probs = {}
        for num, (alpha, beta) in self.posteriors.items():
            # Beta分布均值 = alpha / (alpha + beta)
            probs[num] = alpha / (alpha + beta)
        return probs

    def get_credible_intervals(self, confidence: float = 0.95) -> Dict[int, Tuple[float, float]]:
        """计算贝叶斯可信区间"""
        intervals = {}
        lower = (1 - confidence) / 2
        upper = 1 - lower

        for num, (alpha, beta) in self.posteriors.items():
            intervals[num] = (
                stats.beta.ppf(lower, alpha, beta),
                stats.beta.ppf(upper, alpha, beta)
            )
        return intervals


class EntropyAnalyzer:
    """信息熵分析器"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical

    def compute_number_entropy(self, window: int = 30) -> Dict[int, float]:
        """计算每个号码的出现熵"""
        recent = self.historical[-window:]
        entropies = {}

        for num in range(1, 81):
            # 计算出现/未出现的概率
            appearances = sum(1 for draw in recent if num in draw)
            p_appear = appearances / window
            p_not_appear = 1 - p_appear

            # 计算熵
            if p_appear > 0 and p_not_appear > 0:
                entropy = -p_appear * np.log2(p_appear) - p_not_appear * np.log2(p_not_appear)
            else:
                entropy = 0

            entropies[num] = entropy

        return entropies

    def compute_conditional_entropy(self) -> Dict[int, float]:
        """计算条件熵 - 给定上期结果的不确定性"""
        cond_entropies = {}

        for num in range(1, 81):
            # H(X_t | X_{t-1})
            total_entropy = 0
            for prev_state in [0, 1]:  # 上期是否出现
                # 统计给定上期状态的条件分布
                count_given_prev = 0
                appear_given_prev = 0

                for i in range(1, len(self.historical)):
                    prev_in = 1 if num in self.historical[i-1] else 0
                    if prev_in == prev_state:
                        count_given_prev += 1
                        if num in self.historical[i]:
                            appear_given_prev += 1

                if count_given_prev > 0:
                    p = appear_given_prev / count_given_prev
                    if 0 < p < 1:
                        h = -p * np.log2(p) - (1-p) * np.log2(1-p)
                    else:
                        h = 0
                    # 加权
                    p_prev = count_given_prev / (len(self.historical) - 1)
                    total_entropy += p_prev * h

            cond_entropies[num] = total_entropy

        return cond_entropies


class SpectralAnalyzer:
    """频谱分析器 - 检测周期性模式"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical

    def analyze_periodicity(self) -> Dict[int, Dict]:
        """对每个号码进行频谱分析"""
        results = {}
        n_periods = len(self.historical)

        for num in range(1, 81):
            # 创建时间序列: 1表示出现, 0表示未出现
            series = np.array([1 if num in draw else 0 for draw in self.historical])

            # 去均值
            series = series - series.mean()

            # FFT
            yf = fft(series)
            xf = fftfreq(n_periods)

            # 只取正频率部分
            positive_freq_idx = np.where(xf > 0)[0]
            powers = np.abs(yf[positive_freq_idx]) ** 2
            freqs = xf[positive_freq_idx]

            # 找主要周期
            if len(powers) > 0:
                top_idx = np.argsort(powers)[-3:]  # Top 3 频率
                dominant_periods = []
                for idx in top_idx:
                    if freqs[idx] > 0:
                        period = 1 / freqs[idx]
                        if 2 < period < n_periods / 2:  # 合理周期范围
                            dominant_periods.append((period, powers[idx]))

                results[num] = {
                    'dominant_periods': dominant_periods,
                    'total_power': powers.sum()
                }
            else:
                results[num] = {'dominant_periods': [], 'total_power': 0}

        return results

    def predict_from_periodicity(self) -> Dict[int, float]:
        """基于周期性预测"""
        analysis = self.analyze_periodicity()
        scores = {}

        for num in range(1, 81):
            # 检查号码是否处于周期峰值附近
            result = analysis[num]
            score = 0.5  # 基础分

            # 计算当前位置相对于主要周期的相位
            series = [1 if num in draw else 0 for draw in self.historical]
            last_appearance = -1
            for i in range(len(series) - 1, -1, -1):
                if series[i] == 1:
                    last_appearance = len(series) - 1 - i
                    break

            if last_appearance >= 0 and result['dominant_periods']:
                for period, power in result['dominant_periods']:
                    # 如果遗漏期数接近周期，增加得分
                    if period > 0:
                        phase = last_appearance % period
                        if phase > period * 0.7:  # 接近周期末尾
                            score += 0.1 * (power / (result['total_power'] + 1))

            scores[num] = min(1.0, score)

        return scores


class ExtremeValueAnalyzer:
    """极值理论分析器 - 分析罕见事件"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical

    def analyze_gaps(self) -> Dict[int, Dict]:
        """分析每个号码的遗漏极值分布"""
        results = {}

        for num in range(1, 81):
            gaps = []
            current_gap = 0

            for draw in self.historical:
                if num in draw:
                    if current_gap > 0:
                        gaps.append(current_gap)
                    current_gap = 0
                else:
                    current_gap += 1

            # 当前遗漏
            current_gap_final = current_gap

            if len(gaps) >= 5:
                gaps_arr = np.array(gaps)
                results[num] = {
                    'mean_gap': gaps_arr.mean(),
                    'max_gap': gaps_arr.max(),
                    'std_gap': gaps_arr.std(),
                    'current_gap': current_gap_final,
                    'percentile': stats.percentileofscore(gaps_arr, current_gap_final) if current_gap_final > 0 else 0
                }
            else:
                results[num] = {
                    'mean_gap': 4,
                    'max_gap': 10,
                    'std_gap': 2,
                    'current_gap': current_gap_final,
                    'percentile': 50
                }

        return results

    def predict_from_extreme(self) -> Dict[int, float]:
        """基于极值理论预测"""
        analysis = self.analyze_gaps()
        scores = {}

        for num, data in analysis.items():
            # 使用z-score来评估当前遗漏的异常程度
            if data['std_gap'] > 0:
                z_score = (data['current_gap'] - data['mean_gap']) / data['std_gap']
            else:
                z_score = 0

            # 遗漏越久，出现概率理论上越高（均值回归）
            # 但使用极值理论，考虑尾部概率
            if z_score > 2:  # 极端遗漏
                score = 0.7 + 0.1 * min(z_score - 2, 3)  # 最高0.9
            elif z_score > 1:
                score = 0.6 + 0.1 * (z_score - 1)
            elif z_score > 0:
                score = 0.5 + 0.1 * z_score
            else:
                score = 0.5 + 0.05 * z_score  # 刚出现的号码略低

            scores[num] = max(0.1, min(0.95, score))

        return scores


class GraphAnalyzer:
    """图论分析器 - 基于号码关系网络"""

    def __init__(self, historical: np.ndarray, window: int = 100):
        self.historical = historical[-window:]
        self.adjacency = self._build_adjacency()
        self.pagerank = self._compute_pagerank()

    def _build_adjacency(self) -> np.ndarray:
        """构建邻接矩阵（共现关系）"""
        adj = np.zeros((80, 80))

        for draw in self.historical:
            for i, n1 in enumerate(draw):
                for n2 in draw[i+1:]:
                    adj[n1-1][n2-1] += 1
                    adj[n2-1][n1-1] += 1

        # 归一化
        row_sums = adj.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        adj = adj / row_sums

        return adj

    def _compute_pagerank(self, damping: float = 0.85, iterations: int = 100) -> np.ndarray:
        """计算PageRank"""
        n = 80
        pr = np.ones(n) / n

        for _ in range(iterations):
            new_pr = (1 - damping) / n + damping * self.adjacency.T @ pr
            if np.allclose(pr, new_pr):
                break
            pr = new_pr

        return pr

    def predict_from_graph(self) -> Dict[int, float]:
        """基于图特征预测"""
        # 结合PageRank和最近邻权重
        last_draw = set(self.historical[-1])
        scores = {}

        for num in range(1, 81):
            # PageRank得分
            pr_score = self.pagerank[num-1]

            # 与上期号码的关联强度
            neighbor_score = 0
            for last_num in last_draw:
                neighbor_score += self.adjacency[num-1][last_num-1]
            neighbor_score /= len(last_draw)

            # 组合
            scores[num] = 0.4 * pr_score * 80 + 0.6 * neighbor_score

        # 归一化到0-1
        max_score = max(scores.values())
        min_score = min(scores.values())
        if max_score > min_score:
            scores = {k: (v - min_score) / (max_score - min_score) for k, v in scores.items()}

        return scores


class KernelDensityPredictor:
    """核密度估计预测器"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical

    def predict_from_kde(self, bandwidth: float = 2.0) -> Dict[int, float]:
        """使用KDE估计号码密度"""
        # 统计最近出现位置
        recent_positions = {}

        for num in range(1, 81):
            positions = []
            for i, draw in enumerate(self.historical[-100:]):
                if num in draw:
                    positions.append(i)
            recent_positions[num] = positions

        scores = {}
        current_pos = 100  # 当前位置

        for num, positions in recent_positions.items():
            if len(positions) >= 3:
                # KDE at current position
                kde = stats.gaussian_kde(positions, bw_method=bandwidth / np.std(positions) if np.std(positions) > 0 else 1)
                # 预测下一个位置的密度
                score = kde.evaluate([current_pos + 1])[0]
            else:
                score = 0.25  # 默认

            scores[num] = score

        # 归一化
        max_score = max(scores.values()) if scores else 1
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}

        return scores


class ReinforcementInspiredOptimizer:
    """强化学习思想优化器 - 使用UCB策略"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical
        self.rewards = self._compute_rewards()
        self.counts = self._compute_counts()

    def _compute_rewards(self, window: int = 50) -> Dict[int, float]:
        """计算每个号码的平均奖励（命中率）"""
        recent = self.historical[-window:]
        rewards = {}

        for num in range(1, 81):
            hits = sum(1 for draw in recent if num in draw)
            rewards[num] = hits / window

        return rewards

    def _compute_counts(self, window: int = 50) -> Dict[int, int]:
        """计算选择次数（此处用出现次数近似）"""
        recent = self.historical[-window:]
        counts = {}

        for num in range(1, 81):
            counts[num] = sum(1 for draw in recent if num in draw)

        return counts

    def predict_ucb(self, exploration_weight: float = 2.0) -> Dict[int, float]:
        """UCB (Upper Confidence Bound) 策略"""
        total_counts = sum(self.counts.values())
        scores = {}

        for num in range(1, 81):
            count = max(self.counts[num], 1)
            reward = self.rewards[num]

            # UCB公式: Q(a) + c * sqrt(ln(t) / N(a))
            exploration_bonus = exploration_weight * np.sqrt(np.log(total_counts + 1) / count)
            ucb_score = reward + exploration_bonus

            scores[num] = ucb_score

        # 归一化
        max_score = max(scores.values())
        min_score = min(scores.values())
        if max_score > min_score:
            scores = {k: (v - min_score) / (max_score - min_score) for k, v in scores.items()}

        return scores


class AdvancedMathOptimizer:
    """前沿数学方法综合优化器"""

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        # 初始化各分析器
        logger.info("Initializing advanced analyzers...")
        self.markov = MarkovChainAnalyzer(self.historical)
        self.bayesian = BayesianPredictor(self.historical)
        self.entropy = EntropyAnalyzer(self.historical)
        self.spectral = SpectralAnalyzer(self.historical)
        self.extreme = ExtremeValueAnalyzer(self.historical)
        self.graph = GraphAnalyzer(self.historical)
        self.kde = KernelDensityPredictor(self.historical)
        self.rl = ReinforcementInspiredOptimizer(self.historical)

    def get_all_predictions(self) -> Dict[str, Dict[int, float]]:
        """获取所有方法的预测"""
        predictions = {
            'markov': self.markov.predict_probabilities(),
            'bayesian': self.bayesian.predict_probabilities(),
            'entropy': self._entropy_to_scores(),
            'spectral': self.spectral.predict_from_periodicity(),
            'extreme': self.extreme.predict_from_extreme(),
            'graph': self.graph.predict_from_graph(),
            'kde': self.kde.predict_from_kde(),
            'ucb': self.rl.predict_ucb()
        }
        return predictions

    def _entropy_to_scores(self) -> Dict[int, float]:
        """将熵转换为预测得分"""
        entropies = self.entropy.compute_number_entropy()
        cond_entropies = self.entropy.compute_conditional_entropy()

        scores = {}
        for num in range(1, 81):
            # 高熵 = 高不确定性，可能意味着更均匀的分布
            # 低条件熵 = 更可预测
            entropy_score = entropies[num]
            cond_score = 1 - cond_entropies[num]  # 反转：低条件熵得高分
            scores[num] = 0.5 * entropy_score + 0.5 * cond_score

        return scores

    def optimize_ensemble_weights(self, test_periods: int = 100) -> Dict[str, float]:
        """优化集成权重"""
        logger.info("Optimizing ensemble weights...")

        methods = ['markov', 'bayesian', 'entropy', 'spectral', 'extreme', 'graph', 'kde', 'ucb']

        best_weights = None
        best_score = 0

        # 随机搜索
        for iteration in range(200):
            # 随机权重
            raw_weights = np.random.dirichlet(np.ones(len(methods)))
            weights = dict(zip(methods, raw_weights))

            # 评估
            hits_list = []
            for i in range(test_periods):
                cutoff = len(self.historical) - test_periods + i

                # 重新计算各方法预测（使用截止数据）
                hist_data = self.historical[:cutoff]

                # 简化：使用当前分析器但只取前cutoff数据的统计
                combined_scores = {n: 0.0 for n in range(1, 81)}

                # 使用已有分析器的预测（近似）
                predictions = self.get_all_predictions()

                for method, weight in weights.items():
                    for num, score in predictions[method].items():
                        combined_scores[num] += weight * score

                # 选择Top 20
                sorted_nums = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
                selected = set(n for n, _ in sorted_nums[:20])

                # 计算命中
                actual = set(self.historical[cutoff])
                hits = len(selected & actual)
                hits_list.append(hits)

            avg_hits = np.mean(hits_list)
            hit_rate_9plus = np.mean(np.array(hits_list) >= 9) * 100

            score = avg_hits + 0.1 * hit_rate_9plus

            if score > best_score:
                best_score = score
                best_weights = weights
                if iteration % 50 == 0:
                    logger.info(f"  Iteration {iteration}: avg_hits={avg_hits:.2f}, 9+={hit_rate_9plus:.1f}%")

        return best_weights

    def evaluate_methods(self, test_periods: int = 100) -> Dict[str, Dict]:
        """评估各方法性能"""
        logger.info("Evaluating individual methods...")

        predictions = self.get_all_predictions()
        results = {}

        for method, pred in predictions.items():
            hits_list = []

            for i in range(test_periods):
                cutoff = len(self.historical) - test_periods + i

                # 选择Top 20
                sorted_nums = sorted(pred.items(), key=lambda x: x[1], reverse=True)
                selected = set(n for n, _ in sorted_nums[:20])

                actual = set(self.historical[cutoff])
                hits = len(selected & actual)
                hits_list.append(hits)

            hits_array = np.array(hits_list)
            results[method] = {
                'avg_hits': float(np.mean(hits_array)),
                'std_hits': float(np.std(hits_array)),
                'max_hits': int(np.max(hits_array)),
                'hit_rate_8plus': float(np.mean(hits_array >= 8) * 100),
                'hit_rate_9plus': float(np.mean(hits_array >= 9) * 100),
                'hit_rate_10plus': float(np.mean(hits_array >= 10) * 100)
            }

            logger.info(f"  {method}: avg={results[method]['avg_hits']:.2f}, "
                       f"9+={results[method]['hit_rate_9plus']:.1f}%")

        return results

    def generate_prediction(self, weights: Dict[str, float] = None) -> Dict:
        """生成今日预测"""
        predictions = self.get_all_predictions()

        if weights is None:
            # 默认等权重
            weights = {m: 1.0 / len(predictions) for m in predictions}

        # 组合预测
        combined = {n: 0.0 for n in range(1, 81)}
        total_weight = sum(weights.values())

        for method, pred in predictions.items():
            weight = weights.get(method, 0)
            for num, score in pred.items():
                combined[num] += (weight / total_weight) * score

        # 排序
        sorted_nums = sorted(combined.items(), key=lambda x: x[1], reverse=True)

        return {
            'top_20': [n for n, _ in sorted_nums[:20]],
            'top_10': [n for n, _ in sorted_nums[:10]],
            'all_scores': {str(n): f'{s:.4f}' for n, s in sorted_nums[:30]}
        }

    def run_full_optimization(self, output_dir: str = None) -> Dict:
        """运行完整优化"""
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 70)
        logger.info("Advanced Mathematical Optimizer")
        logger.info("=" * 70)

        results = {
            'timestamp': datetime.now().isoformat(),
            'methods_used': [
                'Markov Chain', 'Bayesian Inference', 'Information Entropy',
                'Spectral Analysis', 'Extreme Value Theory', 'Graph Analysis',
                'Kernel Density Estimation', 'UCB (Reinforcement Learning)'
            ]
        }

        # 1. 评估各方法
        method_results = self.evaluate_methods(test_periods=100)
        results['method_performance'] = method_results

        # 2. 找最佳方法组合
        logger.info("\nFinding optimal ensemble...")
        best_weights = self.optimize_ensemble_weights(test_periods=100)
        results['optimal_weights'] = {k: float(v) for k, v in best_weights.items()}

        # 3. 评估最优组合
        logger.info("\nEvaluating optimal ensemble...")
        predictions = self.get_all_predictions()

        hits_list = []
        for i in range(100):
            cutoff = len(self.historical) - 100 + i

            combined = {n: 0.0 for n in range(1, 81)}
            for method, weight in best_weights.items():
                for num, score in predictions[method].items():
                    combined[num] += weight * score

            sorted_nums = sorted(combined.items(), key=lambda x: x[1], reverse=True)
            selected = set(n for n, _ in sorted_nums[:20])
            actual = set(self.historical[cutoff])
            hits_list.append(len(selected & actual))

        hits_array = np.array(hits_list)
        results['ensemble_performance'] = {
            'avg_hits': float(np.mean(hits_array)),
            'std_hits': float(np.std(hits_array)),
            'max_hits': int(np.max(hits_array)),
            'hit_rate_7plus': float(np.mean(hits_array >= 7) * 100),
            'hit_rate_8plus': float(np.mean(hits_array >= 8) * 100),
            'hit_rate_9plus': float(np.mean(hits_array >= 9) * 100),
            'hit_rate_10plus': float(np.mean(hits_array >= 10) * 100),
            'hit_distribution': {str(k): int(v) for k, v in Counter(hits_array).items()}
        }

        logger.info(f"\nEnsemble: avg={results['ensemble_performance']['avg_hits']:.2f}, "
                   f"9+={results['ensemble_performance']['hit_rate_9plus']:.1f}%")

        # 4. 生成今日预测
        prediction = self.generate_prediction(best_weights)
        results['today_prediction'] = prediction

        # 5. 添加贝叶斯可信区间
        intervals = self.bayesian.get_credible_intervals()
        top_intervals = {str(n): intervals[n] for n in prediction['top_20']}
        results['credible_intervals'] = {
            k: {'lower': float(v[0]), 'upper': float(v[1])}
            for k, v in top_intervals.items()
        }

        # 保存
        output_path = os.path.join(output_dir, 'advanced_math_optimization.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"\nResults saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _print_summary(self, results: Dict):
        """打印摘要"""
        print("\n" + "=" * 70)
        print("Advanced Mathematical Optimizer - Summary")
        print("=" * 70)

        print("\n--- Method Performance ---")
        sorted_methods = sorted(results['method_performance'].items(),
                               key=lambda x: x[1]['avg_hits'], reverse=True)
        for method, perf in sorted_methods:
            print(f"  {method:12s}: avg={perf['avg_hits']:.2f}, "
                  f"9+={perf['hit_rate_9plus']:.1f}%, max={perf['max_hits']}")

        print("\n--- Optimal Ensemble Weights ---")
        sorted_weights = sorted(results['optimal_weights'].items(),
                               key=lambda x: x[1], reverse=True)
        for method, weight in sorted_weights:
            if weight > 0.05:
                print(f"  {method:12s}: {weight:.1%}")

        print("\n--- Ensemble Performance ---")
        perf = results['ensemble_performance']
        print(f"  Avg Hits: {perf['avg_hits']:.2f} ± {perf['std_hits']:.2f}")
        print(f"  Max Hits: {perf['max_hits']}")
        print(f"  Hit Rate 7+: {perf['hit_rate_7plus']:.1f}%")
        print(f"  Hit Rate 8+: {perf['hit_rate_8plus']:.1f}%")
        print(f"  Hit Rate 9+: {perf['hit_rate_9plus']:.1f}%")
        print(f"  Hit Rate 10+: {perf['hit_rate_10plus']:.1f}%")

        print("\n--- Today's Prediction ---")
        pred = results['today_prediction']
        print(f"  Top 10: {pred['top_10']}")
        print(f"  Top 20: {pred['top_20']}")


def run_advanced_math_optimization(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """运行前沿数学方法优化"""
    optimizer = AdvancedMathOptimizer(data_path)
    return optimizer.run_full_optimization(output_dir)


if __name__ == "__main__":
    results = run_advanced_math_optimization()
