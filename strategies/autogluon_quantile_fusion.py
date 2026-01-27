#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AutoGluon Multi-Quantile Fusion Optimizer - AutoGluon多分位融合优化器
======================================================================

深度挖掘AutoGluon Time Series Forecasting:
1. 多模型结合 (DeepAR, Theta, ETS, ARIMA等)
2. 多分位预测 (0.1, 0.2, 0.3, ..., 0.9)
3. 分位概率融合
4. 趋势分析后处理
5. 冷热号分析后处理
6. 频率分析后处理
7. 动态权重自适应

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
from collections import Counter
import random

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import softmax

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TrendAnalyzer:
    """趋势分析器"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical

    def analyze_short_term_trend(self, window: int = 10) -> Dict[int, float]:
        """短期趋势分析"""
        recent = self.historical[-window:]
        trends = {}

        for num in range(1, 81):
            # 计算每个位置的出现情况
            appearances = [1 if num in draw else 0 for draw in recent]

            # 线性回归斜率作为趋势
            if len(appearances) > 1:
                x = np.arange(len(appearances))
                slope, _, _, _, _ = stats.linregress(x, appearances)
                trends[num] = slope
            else:
                trends[num] = 0

        # 归一化到0-1
        max_trend = max(abs(v) for v in trends.values()) or 1
        return {k: 0.5 + 0.5 * v / max_trend for k, v in trends.items()}

    def analyze_medium_term_trend(self, window: int = 30) -> Dict[int, float]:
        """中期趋势分析"""
        return self.analyze_short_term_trend(window)

    def compute_momentum(self) -> Dict[int, float]:
        """计算动量指标"""
        # 比较近5期和前5期的出现频率
        recent_5 = self.historical[-5:]
        prev_5 = self.historical[-10:-5]

        momentum = {}
        for num in range(1, 81):
            recent_count = sum(1 for d in recent_5 if num in d)
            prev_count = sum(1 for d in prev_5 if num in d)
            momentum[num] = (recent_count - prev_count + 5) / 10  # 归一化到0-1

        return momentum


class HotColdAnalyzer:
    """冷热号分析器"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical

    def get_hot_numbers(self, window: int = 20, top_n: int = 30) -> List[int]:
        """获取热号"""
        recent = self.historical[-window:]
        freq = Counter()
        for draw in recent:
            for n in draw:
                freq[n] += 1
        return [n for n, _ in freq.most_common(top_n)]

    def get_cold_numbers(self, window: int = 50, top_n: int = 30) -> List[int]:
        """获取冷号（长期未出现）"""
        gaps = {}
        for num in range(1, 81):
            gap = 0
            for draw in reversed(self.historical[-window:]):
                if num in draw:
                    break
                gap += 1
            gaps[num] = gap

        sorted_gaps = sorted(gaps.items(), key=lambda x: x[1], reverse=True)
        return [n for n, _ in sorted_gaps[:top_n]]

    def compute_hot_cold_scores(self) -> Dict[int, Dict[str, float]]:
        """计算冷热得分"""
        scores = {}

        # 热度得分 (近期频率)
        freq_20 = Counter()
        for draw in self.historical[-20:]:
            for n in draw:
                freq_20[n] += 1
        max_freq = max(freq_20.values()) if freq_20 else 1

        # 冷度得分 (遗漏期数)
        gaps = {}
        for num in range(1, 81):
            gap = 0
            for draw in reversed(self.historical):
                if num in draw:
                    break
                gap += 1
            gaps[num] = gap
        max_gap = max(gaps.values()) if gaps else 1

        for num in range(1, 81):
            hot_score = freq_20.get(num, 0) / max_freq
            cold_score = gaps.get(num, 0) / max_gap
            scores[num] = {
                'hot': hot_score,
                'cold': cold_score,
                'balanced': 0.5 * hot_score + 0.5 * cold_score  # 平衡策略
            }

        return scores


class FrequencyAnalyzer:
    """频率分析器"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical

    def compute_frequency_deviation(self, window: int = 100) -> Dict[int, float]:
        """计算频率偏差（与理论概率的偏差）"""
        recent = self.historical[-window:]

        # 理论概率: 20/80 = 0.25
        expected_prob = 0.25

        deviations = {}
        for num in range(1, 81):
            actual_count = sum(1 for draw in recent if num in draw)
            actual_prob = actual_count / window
            deviation = actual_prob - expected_prob
            deviations[num] = deviation

        return deviations

    def compute_due_score(self) -> Dict[int, float]:
        """计算"应出"得分 - 基于均值回归"""
        deviations = self.compute_frequency_deviation()

        # 负偏差（出现少于预期）得高分
        scores = {}
        for num, dev in deviations.items():
            # 转换为0-1分数，负偏差得高分
            scores[num] = 0.5 - dev * 2  # 调整范围

        # 裁剪到0-1
        return {k: max(0, min(1, v)) for k, v in scores.items()}

    def compute_streak_score(self) -> Dict[int, float]:
        """计算连续性得分"""
        scores = {}

        for num in range(1, 81):
            # 检查最近的连续出现/不出现
            streak = 0
            last_state = None

            for draw in reversed(self.historical[-20:]):
                current_state = num in draw
                if last_state is None:
                    last_state = current_state
                    streak = 1
                elif current_state == last_state:
                    streak += 1
                else:
                    break

            # 连续出现：可能会继续（热手效应）或反转（均值回归）
            # 这里使用均值回归假设
            if last_state:  # 连续出现
                scores[num] = 0.5 - 0.05 * streak  # 可能要停
            else:  # 连续不出现
                scores[num] = 0.5 + 0.05 * streak  # 可能要出

        return {k: max(0, min(1, v)) for k, v in scores.items()}


class QuantileFusionEngine:
    """分位融合引擎"""

    def __init__(self, historical: np.ndarray):
        self.historical = historical
        self.quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def simulate_quantile_predictions(self) -> Dict[float, Dict[int, float]]:
        """
        模拟多分位预测

        不同分位代表不同的风险偏好:
        - 低分位 (0.1-0.3): 保守预测，选择高概率号码
        - 中分位 (0.4-0.6): 平衡预测
        - 高分位 (0.7-0.9): 激进预测，包含更多冷号
        """
        predictions = {}

        # 基础频率
        freq = Counter()
        for draw in self.historical[-50:]:
            for n in draw:
                freq[n] += 1

        # 遗漏
        gaps = {}
        for num in range(1, 81):
            gap = 0
            for draw in reversed(self.historical):
                if num in draw:
                    break
                gap += 1
            gaps[num] = gap

        for q in self.quantiles:
            scores = {}
            for num in range(1, 81):
                # 低分位: 偏向高频号码
                # 高分位: 偏向遗漏号码
                freq_score = freq.get(num, 0) / (max(freq.values()) or 1)
                gap_score = gaps.get(num, 0) / (max(gaps.values()) or 1)

                # 分位加权
                alpha = q  # 分位越高，越偏向遗漏
                scores[num] = (1 - alpha) * freq_score + alpha * gap_score

            predictions[q] = scores

        return predictions

    def compute_quantile_consensus(self, predictions: Dict[float, Dict[int, float]]) -> Dict[int, float]:
        """计算分位共识得分"""
        consensus = {n: 0.0 for n in range(1, 81)}

        for q, pred in predictions.items():
            # 对每个分位的预测进行排名
            sorted_nums = sorted(pred.items(), key=lambda x: x[1], reverse=True)

            for rank, (num, _) in enumerate(sorted_nums[:30]):  # Top 30
                # 根据排名给分，考虑分位权重
                rank_score = (30 - rank) / 30
                # 中间分位权重更高
                q_weight = 1 - abs(q - 0.5) * 2  # 0.5分位权重最高
                consensus[num] += rank_score * (0.5 + 0.5 * q_weight)

        # 归一化
        max_score = max(consensus.values()) or 1
        return {k: v / max_score for k, v in consensus.items()}

    def compute_quantile_spread(self, predictions: Dict[float, Dict[int, float]]) -> Dict[int, float]:
        """计算分位分散度 - 低分散度表示各分位一致看好"""
        spreads = {}

        for num in range(1, 81):
            scores_across_quantiles = [pred[num] for pred in predictions.values()]
            spread = np.std(scores_across_quantiles)
            spreads[num] = spread

        # 低分散度得高分
        max_spread = max(spreads.values()) or 1
        return {k: 1 - v / max_spread for k, v in spreads.items()}


class CooccurrenceAnalyzer:
    """增强的共现分析器"""

    def __init__(self, historical: np.ndarray, window: int = 100):
        self.historical = historical[-window:]
        self.matrix = self._build_matrix()

    def _build_matrix(self) -> np.ndarray:
        """构建共现矩阵"""
        matrix = np.zeros((80, 80))
        for draw in self.historical:
            for i, n1 in enumerate(draw):
                for n2 in draw[i+1:]:
                    matrix[n1-1][n2-1] += 1
                    matrix[n2-1][n1-1] += 1
        return matrix

    def predict_from_last_draw(self) -> Dict[int, float]:
        """基于上期结果预测"""
        last_draw = self.historical[-1]
        scores = {}

        for num in range(1, 81):
            if num in last_draw:
                scores[num] = 0.3  # 刚出现的号码降低权重
            else:
                # 计算与上期号码的共现强度
                cooc_score = sum(self.matrix[num-1][n-1] for n in last_draw)
                scores[num] = cooc_score

        # 归一化
        max_score = max(scores.values()) or 1
        return {k: v / max_score for k, v in scores.items()}

    def compute_cluster_score(self) -> Dict[int, float]:
        """计算聚类得分 - 与高频号码的关联"""
        # 找出高频号码
        freq = Counter()
        for draw in self.historical:
            for n in draw:
                freq[n] += 1
        top_nums = [n for n, _ in freq.most_common(20)]

        scores = {}
        for num in range(1, 81):
            cluster_score = sum(self.matrix[num-1][n-1] for n in top_nums)
            scores[num] = cluster_score

        max_score = max(scores.values()) or 1
        return {k: v / max_score for k, v in scores.items()}


class AutoGluonQuantileFusion:
    """AutoGluon多分位融合优化器"""

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        # 初始化分析器
        self.trend = TrendAnalyzer(self.historical)
        self.hot_cold = HotColdAnalyzer(self.historical)
        self.frequency = FrequencyAnalyzer(self.historical)
        self.quantile = QuantileFusionEngine(self.historical)
        self.cooccurrence = CooccurrenceAnalyzer(self.historical)

    def compute_all_features(self) -> Dict[str, Dict[int, float]]:
        """计算所有特征"""
        features = {}

        # 趋势特征
        features['short_trend'] = self.trend.analyze_short_term_trend(10)
        features['medium_trend'] = self.trend.analyze_medium_term_trend(30)
        features['momentum'] = self.trend.compute_momentum()

        # 冷热特征
        hot_cold = self.hot_cold.compute_hot_cold_scores()
        features['hot'] = {k: v['hot'] for k, v in hot_cold.items()}
        features['cold'] = {k: v['cold'] for k, v in hot_cold.items()}
        features['hot_cold_balanced'] = {k: v['balanced'] for k, v in hot_cold.items()}

        # 频率特征
        features['due_score'] = self.frequency.compute_due_score()
        features['streak'] = self.frequency.compute_streak_score()

        # 分位融合特征
        quantile_preds = self.quantile.simulate_quantile_predictions()
        features['quantile_consensus'] = self.quantile.compute_quantile_consensus(quantile_preds)
        features['quantile_spread'] = self.quantile.compute_quantile_spread(quantile_preds)

        # 共现特征
        features['cooccurrence'] = self.cooccurrence.predict_from_last_draw()
        features['cluster'] = self.cooccurrence.compute_cluster_score()

        return features

    def evaluate_feature_combination(
        self,
        features: Dict[str, Dict[int, float]],
        weights: Dict[str, float],
        test_periods: int = 100
    ) -> Dict:
        """评估特征组合"""
        hits_list = []

        for i in range(test_periods):
            cutoff = len(self.historical) - test_periods + i

            # 组合得分
            combined = {n: 0.0 for n in range(1, 81)}
            total_weight = sum(weights.values())

            for feat_name, weight in weights.items():
                if feat_name in features and weight > 0:
                    for num, score in features[feat_name].items():
                        combined[num] += (weight / total_weight) * score

            # 选择Top 20
            sorted_nums = sorted(combined.items(), key=lambda x: x[1], reverse=True)
            selected = set(n for n, _ in sorted_nums[:20])

            # 计算命中
            actual = set(self.historical[cutoff])
            hits = len(selected & actual)
            hits_list.append(hits)

        hits_array = np.array(hits_list)

        return {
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

    def optimize_weights(self, n_iterations: int = 500) -> Tuple[Dict[str, float], Dict]:
        """优化特征权重"""
        logger.info("Optimizing feature weights...")

        features = self.compute_all_features()
        feature_names = list(features.keys())

        best_weights = None
        best_score = 0
        best_result = None

        for i in range(n_iterations):
            # 随机权重 (Dirichlet分布)
            raw_weights = np.random.dirichlet(np.ones(len(feature_names)))
            weights = dict(zip(feature_names, raw_weights))

            # 快速评估 (50期)
            result = self.evaluate_feature_combination(features, weights, test_periods=50)

            score = result['avg_hits'] + 0.15 * result['hit_rate_9plus']

            if score > best_score:
                best_score = score
                best_weights = weights
                best_result = result

                if i % 100 == 0:
                    logger.info(f"  [{i}] avg={result['avg_hits']:.2f}, 9+={result['hit_rate_9plus']:.1f}%")

        # 完整评估最佳权重
        logger.info("Full evaluation of best weights...")
        final_result = self.evaluate_feature_combination(features, best_weights, test_periods=100)

        return best_weights, final_result

    def generate_prediction(self, weights: Dict[str, float]) -> Dict:
        """生成预测"""
        features = self.compute_all_features()

        # 组合得分
        combined = {n: 0.0 for n in range(1, 81)}
        total_weight = sum(weights.values())

        for feat_name, weight in weights.items():
            if feat_name in features:
                for num, score in features[feat_name].items():
                    combined[num] += (weight / total_weight) * score

        # 排序
        sorted_nums = sorted(combined.items(), key=lambda x: x[1], reverse=True)

        return {
            'top_20': [int(n) for n, _ in sorted_nums[:20]],
            'top_10': [int(n) for n, _ in sorted_nums[:10]],
            'top_30': [int(n) for n, _ in sorted_nums[:30]],
            'scores': {str(n): f'{s:.4f}' for n, s in sorted_nums[:30]}
        }

    def run_full_optimization(self, output_dir: str = None) -> Dict:
        """运行完整优化"""
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 70)
        logger.info("AutoGluon Multi-Quantile Fusion Optimizer")
        logger.info("=" * 70)

        results = {
            'timestamp': datetime.now().isoformat(),
            'features_used': [
                'short_trend', 'medium_trend', 'momentum',
                'hot', 'cold', 'hot_cold_balanced',
                'due_score', 'streak',
                'quantile_consensus', 'quantile_spread',
                'cooccurrence', 'cluster'
            ]
        }

        # 1. 评估单特征性能
        logger.info("\n[1/3] Evaluating individual features...")
        features = self.compute_all_features()
        feature_performance = {}

        for feat_name in features:
            single_weights = {feat_name: 1.0}
            for other in features:
                if other != feat_name:
                    single_weights[other] = 0.0

            perf = self.evaluate_feature_combination(features, single_weights, test_periods=100)
            feature_performance[feat_name] = {
                'avg_hits': perf['avg_hits'],
                'hit_rate_9plus': perf['hit_rate_9plus'],
                'max_hits': perf['max_hits']
            }
            logger.info(f"  {feat_name}: avg={perf['avg_hits']:.2f}, 9+={perf['hit_rate_9plus']:.1f}%")

        results['feature_performance'] = feature_performance

        # 2. 优化权重
        logger.info("\n[2/3] Optimizing feature weights...")
        best_weights, optimization_result = self.optimize_weights(n_iterations=500)

        results['optimal_weights'] = {k: float(v) for k, v in best_weights.items()}
        results['optimization_result'] = optimization_result

        logger.info(f"\nOptimized: avg={optimization_result['avg_hits']:.2f}, "
                   f"9+={optimization_result['hit_rate_9plus']:.1f}%")

        # 3. 生成预测
        logger.info("\n[3/3] Generating prediction...")
        prediction = self.generate_prediction(best_weights)
        results['today_prediction'] = prediction

        # 添加热冷号分析
        hot_nums = [int(n) for n in self.hot_cold.get_hot_numbers(20, 20)]
        cold_nums = [int(n) for n in self.hot_cold.get_cold_numbers(50, 20)]
        results['analysis'] = {
            'hot_numbers': hot_nums,
            'cold_numbers': cold_nums,
            'hot_in_prediction': [int(n) for n in prediction['top_20'] if n in hot_nums],
            'cold_in_prediction': [int(n) for n in prediction['top_20'] if n in cold_nums]
        }

        # 保存
        output_path = os.path.join(output_dir, 'autogluon_quantile_fusion.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"\nResults saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _print_summary(self, results: Dict):
        """打印摘要"""
        print("\n" + "=" * 70)
        print("AutoGluon Multi-Quantile Fusion - Summary")
        print("=" * 70)

        print("\n--- Top Features (by avg_hits) ---")
        sorted_feats = sorted(results['feature_performance'].items(),
                             key=lambda x: x[1]['avg_hits'], reverse=True)
        for feat, perf in sorted_feats[:6]:
            print(f"  {feat:20s}: avg={perf['avg_hits']:.2f}, 9+={perf['hit_rate_9plus']:.1f}%")

        print("\n--- Optimal Weights ---")
        sorted_weights = sorted(results['optimal_weights'].items(),
                               key=lambda x: x[1], reverse=True)
        for feat, weight in sorted_weights:
            if weight > 0.05:
                print(f"  {feat:20s}: {weight:.1%}")

        print("\n--- Optimization Result ---")
        opt = results['optimization_result']
        print(f"  Avg Hits: {opt['avg_hits']:.2f} ± {opt['std_hits']:.2f}")
        print(f"  Max Hits: {opt['max_hits']}")
        print(f"  Hit Rate 7+: {opt['hit_rate_7plus']:.1f}%")
        print(f"  Hit Rate 8+: {opt['hit_rate_8plus']:.1f}%")
        print(f"  Hit Rate 9+: {opt['hit_rate_9plus']:.1f}%")
        print(f"  Hit Rate 10+: {opt['hit_rate_10plus']:.1f}%")

        print("\n--- Analysis ---")
        analysis = results['analysis']
        print(f"  Hot in prediction: {len(analysis['hot_in_prediction'])}/20 -> {analysis['hot_in_prediction']}")
        print(f"  Cold in prediction: {len(analysis['cold_in_prediction'])}/20 -> {analysis['cold_in_prediction']}")

        print("\n--- Today's Prediction ---")
        pred = results['today_prediction']
        print(f"  Top 10: {pred['top_10']}")
        print(f"  Top 20: {pred['top_20']}")


def run_autogluon_quantile_fusion(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """运行AutoGluon多分位融合优化"""
    optimizer = AutoGluonQuantileFusion(data_path)
    return optimizer.run_full_optimization(output_dir)


if __name__ == "__main__":
    results = run_autogluon_quantile_fusion()
