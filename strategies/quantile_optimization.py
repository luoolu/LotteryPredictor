#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced Quantile Analysis and Optimization - 高级分位分析与优化
================================================================

基于用户发现的20分位高命中现象，深入研究:
1. 分位选择优化 - 找到最佳分位阈值
2. 多分位组合策略 - 不同分位的融合
3. 图方法分析 - 号码关联网络
4. 可视化分析 - 热力图、趋势图
5. 短期/超期预测优化

用户观察: 20分位上选号经常能命中9-11个号码(20选10)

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
from typing import List, Dict, Tuple, Optional, Any, Callable
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class QuantilePerformance:
    """分位性能结果"""
    quantile: float
    avg_hits: float
    std_hits: float
    max_hits: int
    min_hits: int
    hit_rate_8plus: float
    hit_rate_9plus: float
    hit_rate_10plus: float
    hit_rate_11plus: float
    sharpe_ratio: float
    total_periods: int


@dataclass
class CombinationStrategy:
    """组合策略结果"""
    name: str
    quantiles: List[float]
    weights: List[float]
    avg_hits: float
    sharpe_ratio: float
    selected_numbers: List[int]


class QuantileAnalyzer:
    """
    分位分析器

    深度分析不同分位的预测性能
    """

    QUANTILE_LEVELS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data_path = data_path
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        # 预测结果存储
        self.predictions_by_quantile = {}
        self.performance_by_quantile = {}

    def prepare_autogluon_data(self) -> 'TimeSeriesDataFrame':
        """准备AutoGluon时间序列数据"""
        from autogluon.timeseries import TimeSeriesDataFrame

        # 构建80个号码的二元时间序列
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

        ts_data = TimeSeriesDataFrame.from_data_frame(
            long_df,
            id_column='item_id',
            timestamp_column='timestamp'
        )

        return ts_data

    def train_and_evaluate_quantiles(
        self,
        test_periods: int = 100,
        time_limit: int = 120
    ) -> Dict[float, QuantilePerformance]:
        """
        训练模型并评估各分位性能

        Args:
            test_periods: 测试期数
            time_limit: 训练时间限制
        """
        from autogluon.timeseries import TimeSeriesPredictor

        logger.info("Preparing data...")
        ts_data = self.prepare_autogluon_data()

        # 训练/测试划分
        train_data, test_data = ts_data.train_test_split(test_periods)

        logger.info(f"Training AutoGluon model with {len(self.QUANTILE_LEVELS)} quantiles...")

        predictor = TimeSeriesPredictor(
            prediction_length=1,
            eval_metric='WQL',
            quantile_levels=self.QUANTILE_LEVELS,
            path=f"checkpoints/quantile_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            verbosity=1
        )

        predictor.fit(
            train_data=train_data,
            time_limit=time_limit,
            presets='medium_quality'
        )

        # 逐期评估各分位性能
        results = {q: [] for q in self.QUANTILE_LEVELS}

        for period_offset in range(test_periods):
            cutoff_idx = len(self.data) - test_periods + period_offset
            actual_nums = set(self.historical[cutoff_idx])

            # 获取预测
            predictions = predictor.predict(ts_data.slice_by_timestep(None, cutoff_idx))

            # 评估每个分位
            for q in self.QUANTILE_LEVELS:
                q_col = str(q)
                if q_col in predictions.columns:
                    # 根据分位值选择Top 20号码
                    pred_values = {}
                    for num in range(1, 81):
                        item_id = f'num_{num:02d}'
                        try:
                            pred_values[num] = float(predictions.loc[item_id][q_col].values[-1])
                        except:
                            pred_values[num] = 0.0

                    # 选择分位值最高的20个号码
                    sorted_nums = sorted(pred_values.items(), key=lambda x: x[1], reverse=True)
                    selected = set(n for n, _ in sorted_nums[:20])

                    # 计算命中数
                    hits = len(selected & actual_nums)
                    results[q].append(hits)

        # 计算性能指标
        performance = {}
        for q, hits_list in results.items():
            if not hits_list:
                continue

            hits_array = np.array(hits_list)
            returns = hits_array - 5  # 基准: 20选10随机期望5个
            sharpe = np.mean(returns) / (np.std(returns) + 1e-6)

            performance[q] = QuantilePerformance(
                quantile=q,
                avg_hits=np.mean(hits_array),
                std_hits=np.std(hits_array),
                max_hits=int(np.max(hits_array)),
                min_hits=int(np.min(hits_array)),
                hit_rate_8plus=np.mean(hits_array >= 8) * 100,
                hit_rate_9plus=np.mean(hits_array >= 9) * 100,
                hit_rate_10plus=np.mean(hits_array >= 10) * 100,
                hit_rate_11plus=np.mean(hits_array >= 11) * 100,
                sharpe_ratio=sharpe,
                total_periods=len(hits_list)
            )

        self.performance_by_quantile = performance
        return performance

    def find_optimal_quantile(self) -> Tuple[float, QuantilePerformance]:
        """找到最优分位"""
        if not self.performance_by_quantile:
            self.train_and_evaluate_quantiles()

        # 按平均命中数排序
        sorted_perf = sorted(
            self.performance_by_quantile.items(),
            key=lambda x: x[1].avg_hits,
            reverse=True
        )

        best_q, best_perf = sorted_perf[0]
        logger.info(f"Optimal quantile: {best_q} with avg_hits={best_perf.avg_hits:.2f}")

        return best_q, best_perf


class QuantileCombinationOptimizer:
    """
    分位组合优化器

    寻找多分位最优组合策略
    """

    def __init__(self, analyzer: QuantileAnalyzer):
        self.analyzer = analyzer
        self.strategies = []

    def create_weighted_combination(
        self,
        quantiles: List[float],
        weights: List[float],
        predictions: Dict[float, Dict[int, float]]
    ) -> List[int]:
        """
        创建加权组合选号

        Args:
            quantiles: 使用的分位列表
            weights: 各分位权重
            predictions: 各分位的预测值
        """
        # 归一化权重
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]

        # 加权融合
        combined_scores = {n: 0.0 for n in range(1, 81)}

        for q, w in zip(quantiles, weights):
            if q in predictions:
                for num, score in predictions[q].items():
                    combined_scores[num] += w * score

        # 选择Top 20
        sorted_nums = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return [n for n, _ in sorted_nums[:20]]

    def optimize_weights(
        self,
        quantiles: List[float],
        test_periods: int = 50
    ) -> Tuple[List[float], float]:
        """
        优化分位权重

        使用贝叶斯优化或网格搜索找到最优权重
        """
        from autogluon.timeseries import TimeSeriesPredictor

        logger.info(f"Optimizing weights for quantiles: {quantiles}")

        # 准备数据
        ts_data = self.analyzer.prepare_autogluon_data()
        train_data, test_data = ts_data.train_test_split(test_periods)

        # 训练模型
        predictor = TimeSeriesPredictor(
            prediction_length=1,
            eval_metric='WQL',
            quantile_levels=quantiles,
            path=f"checkpoints/weight_opt_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            verbosity=0
        )

        predictor.fit(train_data=train_data, time_limit=60, presets='fast_training')

        # 网格搜索
        best_weights = None
        best_avg_hits = 0

        # 生成权重组合
        n_quantiles = len(quantiles)
        weight_candidates = []

        if n_quantiles == 2:
            for w1 in np.arange(0.1, 1.0, 0.1):
                weight_candidates.append([w1, 1-w1])
        elif n_quantiles == 3:
            for w1 in np.arange(0.1, 0.8, 0.1):
                for w2 in np.arange(0.1, 0.9-w1, 0.1):
                    weight_candidates.append([w1, w2, 1-w1-w2])
        else:
            # 使用随机采样
            for _ in range(100):
                w = np.random.dirichlet(np.ones(n_quantiles))
                weight_candidates.append(w.tolist())

        # 评估每个权重组合
        for weights in weight_candidates:
            total_hits = 0

            for period_offset in range(test_periods):
                cutoff_idx = len(self.analyzer.data) - test_periods + period_offset
                actual_nums = set(self.analyzer.historical[cutoff_idx])

                predictions = predictor.predict(ts_data.slice_by_timestep(None, cutoff_idx))

                # 获取各分位预测值
                q_predictions = {}
                for q in quantiles:
                    q_col = str(q)
                    if q_col in predictions.columns:
                        pred_values = {}
                        for num in range(1, 81):
                            item_id = f'num_{num:02d}'
                            try:
                                pred_values[num] = float(predictions.loc[item_id][q_col].values[-1])
                            except:
                                pred_values[num] = 0.0
                        q_predictions[q] = pred_values

                # 加权选号
                selected = set(self.create_weighted_combination(quantiles, weights, q_predictions))
                hits = len(selected & actual_nums)
                total_hits += hits

            avg_hits = total_hits / test_periods

            if avg_hits > best_avg_hits:
                best_avg_hits = avg_hits
                best_weights = weights

        logger.info(f"Optimal weights: {best_weights}, avg_hits: {best_avg_hits:.2f}")
        return best_weights, best_avg_hits

    def create_multi_quantile_strategy(
        self,
        name: str,
        quantiles: List[float],
        weights: List[float]
    ) -> CombinationStrategy:
        """创建多分位组合策略"""
        strategy = CombinationStrategy(
            name=name,
            quantiles=quantiles,
            weights=weights,
            avg_hits=0.0,
            sharpe_ratio=0.0,
            selected_numbers=[]
        )
        self.strategies.append(strategy)
        return strategy


class NumberRelationshipGraph:
    """
    号码关系图分析

    基于图论方法分析号码之间的关联
    """

    def __init__(self, historical_data: np.ndarray):
        self.historical = historical_data
        self.co_occurrence_matrix = None
        self.correlation_matrix = None
        self.graph = None

    def build_co_occurrence_matrix(self, window: int = 100) -> np.ndarray:
        """
        构建号码共现矩阵

        Args:
            window: 分析窗口大小
        """
        recent = self.historical[-window:]
        matrix = np.zeros((80, 80))

        for draw in recent:
            nums = [n for n in draw if 1 <= n <= 80]
            for i, n1 in enumerate(nums):
                for n2 in nums[i+1:]:
                    matrix[n1-1, n2-1] += 1
                    matrix[n2-1, n1-1] += 1

        # 归一化
        max_val = np.max(matrix)
        if max_val > 0:
            matrix = matrix / max_val

        self.co_occurrence_matrix = matrix
        return matrix

    def build_correlation_matrix(self, window: int = 200) -> np.ndarray:
        """
        构建号码相关性矩阵

        计算每对号码出现的Pearson相关系数
        """
        recent = self.historical[-window:]

        # 构建二元矩阵
        binary_matrix = np.zeros((window, 80))
        for i, draw in enumerate(recent):
            for n in draw:
                if 1 <= n <= 80:
                    binary_matrix[i, n-1] = 1

        # 计算相关矩阵
        self.correlation_matrix = np.corrcoef(binary_matrix.T)
        return self.correlation_matrix

    def find_number_clusters(self, n_clusters: int = 8) -> Dict[int, List[int]]:
        """
        使用聚类方法找到号码群组

        Args:
            n_clusters: 聚类数量
        """
        if self.correlation_matrix is None:
            self.build_correlation_matrix()

        from sklearn.cluster import KMeans

        # 使用相关矩阵作为特征
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(self.correlation_matrix)

        clusters = defaultdict(list)
        for num, label in enumerate(labels, 1):
            clusters[label].append(num)

        return dict(clusters)

    def get_strongly_connected_numbers(
        self,
        num: int,
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """
        获取与指定号码强关联的号码

        Args:
            num: 目标号码
            top_k: 返回数量
        """
        if self.co_occurrence_matrix is None:
            self.build_co_occurrence_matrix()

        row = self.co_occurrence_matrix[num-1]
        indices = np.argsort(row)[::-1][:top_k]

        return [(i+1, row[i]) for i in indices if i != num-1]

    def calculate_pagerank(self, damping: float = 0.85) -> Dict[int, float]:
        """
        计算号码的PageRank值

        高PageRank的号码在共现网络中更"重要"
        """
        if self.co_occurrence_matrix is None:
            self.build_co_occurrence_matrix()

        # 构建转移概率矩阵
        transition = self.co_occurrence_matrix.copy()
        row_sums = transition.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        transition = transition / row_sums

        # Power iteration
        n = 80
        pr = np.ones(n) / n

        for _ in range(100):
            new_pr = (1 - damping) / n + damping * transition.T @ pr
            if np.allclose(pr, new_pr, rtol=1e-6):
                break
            pr = new_pr

        return {i+1: pr[i] for i in range(n)}


class AdvancedVisualization:
    """
    高级可视化分析

    生成预测性能和号码关系的可视化
    """

    def __init__(self, output_dir: str = "results/kl8/visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_quantile_performance(
        self,
        performance: Dict[float, QuantilePerformance],
        save_path: str = None
    ):
        """绘制分位性能对比图"""
        import matplotlib.pyplot as plt

        quantiles = list(performance.keys())
        avg_hits = [performance[q].avg_hits for q in quantiles]
        hit_rate_9plus = [performance[q].hit_rate_9plus for q in quantiles]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 平均命中数
        ax1.bar(range(len(quantiles)), avg_hits, color='steelblue', alpha=0.8)
        ax1.set_xticks(range(len(quantiles)))
        ax1.set_xticklabels([f'{q:.2f}' for q in quantiles], rotation=45)
        ax1.set_xlabel('Quantile')
        ax1.set_ylabel('Average Hits')
        ax1.set_title('Average Hits by Quantile')
        ax1.axhline(y=5, color='r', linestyle='--', label='Random baseline (5)')
        ax1.legend()

        # 9+命中率
        ax2.bar(range(len(quantiles)), hit_rate_9plus, color='coral', alpha=0.8)
        ax2.set_xticks(range(len(quantiles)))
        ax2.set_xticklabels([f'{q:.2f}' for q in quantiles], rotation=45)
        ax2.set_xlabel('Quantile')
        ax2.set_ylabel('Hit Rate 9+ (%)')
        ax2.set_title('Hit Rate (9+ Numbers) by Quantile')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved quantile performance plot to {save_path}")

        plt.close()

    def plot_co_occurrence_heatmap(
        self,
        co_occurrence_matrix: np.ndarray,
        save_path: str = None
    ):
        """绘制号码共现热力图"""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 10))

        im = ax.imshow(co_occurrence_matrix, cmap='YlOrRd', aspect='auto')
        plt.colorbar(im, ax=ax, label='Co-occurrence Score')

        ax.set_xlabel('Number')
        ax.set_ylabel('Number')
        ax.set_title('Number Co-occurrence Heatmap')

        # 设置刻度
        tick_positions = [0, 19, 39, 59, 79]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([1, 20, 40, 60, 80])
        ax.set_yticks(tick_positions)
        ax.set_yticklabels([1, 20, 40, 60, 80])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved heatmap to {save_path}")

        plt.close()

    def plot_hit_distribution(
        self,
        hits_list: List[int],
        title: str = "Hit Distribution",
        save_path: str = None
    ):
        """绘制命中数分布图"""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))

        counts = Counter(hits_list)
        x = sorted(counts.keys())
        y = [counts[i] for i in x]

        bars = ax.bar(x, y, color='steelblue', alpha=0.8)

        # 标注关键阈值
        for i, (xi, yi) in enumerate(zip(x, y)):
            if xi >= 9:
                bars[i].set_color('coral')
            ax.annotate(f'{yi}', xy=(xi, yi), ha='center', va='bottom')

        ax.set_xlabel('Number of Hits')
        ax.set_ylabel('Frequency')
        ax.set_title(title)
        ax.axvline(x=5, color='green', linestyle='--', alpha=0.5, label='Random baseline')
        ax.axvline(x=9, color='red', linestyle='--', alpha=0.5, label='Target (9+)')
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.close()

    def plot_number_network(
        self,
        co_occurrence_matrix: np.ndarray,
        top_numbers: List[int] = None,
        save_path: str = None
    ):
        """绘制号码关系网络图"""
        try:
            import networkx as nx
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("networkx not available, skipping network plot")
            return

        if top_numbers is None:
            top_numbers = list(range(1, 81))

        G = nx.Graph()

        # 添加节点
        for num in top_numbers:
            G.add_node(num)

        # 添加边 (只保留强关联)
        threshold = np.percentile(co_occurrence_matrix, 90)
        for i, n1 in enumerate(top_numbers):
            for j, n2 in enumerate(top_numbers):
                if i < j:
                    weight = co_occurrence_matrix[n1-1, n2-1]
                    if weight > threshold:
                        G.add_edge(n1, n2, weight=weight)

        fig, ax = plt.subplots(figsize=(12, 12))

        pos = nx.spring_layout(G, k=2, iterations=50)
        edges = G.edges(data=True)
        weights = [e[2]['weight'] * 3 for e in edges]

        nx.draw_networkx_nodes(G, pos, node_size=300, node_color='lightblue', ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5, ax=ax)

        ax.set_title('Number Relationship Network')
        ax.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.close()


class AutoGluonQuantileOptimizer:
    """
    AutoGluon分位优化器

    整合分位分析、组合优化、图方法
    """

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data_path = data_path
        self.analyzer = QuantileAnalyzer(data_path)
        self.graph_analyzer = NumberRelationshipGraph(self.analyzer.historical)
        self.visualizer = AdvancedVisualization()

        self.optimal_quantile = None
        self.optimal_weights = None
        self.recommendations = {}

    def run_full_analysis(
        self,
        test_periods: int = 100,
        time_limit: int = 300,
        output_dir: str = None
    ) -> Dict:
        """
        运行完整分析

        Args:
            test_periods: 测试期数
            time_limit: 训练时间
            output_dir: 输出目录
        """
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 60)
        logger.info("AutoGluon Quantile Optimization Analysis")
        logger.info("=" * 60)

        results = {}

        # 1. 分位性能分析
        logger.info("\n[1/5] Analyzing quantile performance...")
        try:
            performance = self.analyzer.train_and_evaluate_quantiles(
                test_periods=test_periods,
                time_limit=time_limit
            )
            results['quantile_performance'] = {
                q: {
                    'avg_hits': p.avg_hits,
                    'std_hits': p.std_hits,
                    'hit_rate_9plus': p.hit_rate_9plus,
                    'hit_rate_10plus': p.hit_rate_10plus,
                    'sharpe_ratio': p.sharpe_ratio
                }
                for q, p in performance.items()
            }

            # 找最优分位
            self.optimal_quantile, best_perf = self.analyzer.find_optimal_quantile()
            results['optimal_quantile'] = {
                'quantile': self.optimal_quantile,
                'avg_hits': best_perf.avg_hits,
                'hit_rate_9plus': best_perf.hit_rate_9plus
            }

            # 可视化
            self.visualizer.plot_quantile_performance(
                performance,
                save_path=os.path.join(output_dir, 'quantile_performance.png')
            )

        except Exception as e:
            logger.error(f"Quantile analysis failed: {e}")
            results['quantile_performance'] = {'error': str(e)}

        # 2. 图分析
        logger.info("\n[2/5] Building number relationship graph...")
        try:
            co_matrix = self.graph_analyzer.build_co_occurrence_matrix(window=200)
            self.graph_analyzer.build_correlation_matrix(window=200)

            # PageRank
            pagerank = self.graph_analyzer.calculate_pagerank()
            top_pagerank = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:20]

            results['graph_analysis'] = {
                'top_pagerank_numbers': [(n, float(pr)) for n, pr in top_pagerank],
                'clusters': self.graph_analyzer.find_number_clusters(n_clusters=8)
            }

            # 可视化
            self.visualizer.plot_co_occurrence_heatmap(
                co_matrix,
                save_path=os.path.join(output_dir, 'co_occurrence_heatmap.png')
            )

        except Exception as e:
            logger.error(f"Graph analysis failed: {e}")
            results['graph_analysis'] = {'error': str(e)}

        # 3. 多分位组合优化
        logger.info("\n[3/5] Optimizing multi-quantile combination...")
        try:
            optimizer = QuantileCombinationOptimizer(self.analyzer)

            # 测试几种常用组合
            combinations_to_test = [
                ([0.2, 0.5], "Q20-Q50"),
                ([0.2, 0.8], "Q20-Q80"),
                ([0.1, 0.2, 0.3], "Q10-Q20-Q30"),
                ([0.2, 0.5, 0.8], "Q20-Q50-Q80"),
            ]

            best_combo = None
            best_combo_hits = 0

            for quantiles, name in combinations_to_test:
                try:
                    weights, avg_hits = optimizer.optimize_weights(
                        quantiles,
                        test_periods=min(50, test_periods)
                    )
                    logger.info(f"  {name}: weights={weights}, avg_hits={avg_hits:.2f}")

                    if avg_hits > best_combo_hits:
                        best_combo_hits = avg_hits
                        best_combo = {
                            'name': name,
                            'quantiles': quantiles,
                            'weights': weights,
                            'avg_hits': avg_hits
                        }
                except Exception as e:
                    logger.warning(f"  {name} failed: {e}")

            if best_combo:
                results['best_combination'] = best_combo
                self.optimal_weights = best_combo['weights']

        except Exception as e:
            logger.error(f"Combination optimization failed: {e}")
            results['best_combination'] = {'error': str(e)}

        # 4. 生成推荐
        logger.info("\n[4/5] Generating recommendations...")
        recommendations = self._generate_recommendations(results)
        results['recommendations'] = recommendations
        self.recommendations = recommendations

        # 5. 保存结果
        logger.info("\n[5/5] Saving results...")
        output_path = os.path.join(output_dir, 'quantile_optimization_results.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Results saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _generate_recommendations(self, analysis_results: Dict) -> Dict:
        """基于分析结果生成推荐"""
        recommendations = {}

        # 基于最优分位
        if 'optimal_quantile' in analysis_results:
            opt_q = analysis_results['optimal_quantile']['quantile']
            recommendations['optimal_quantile_strategy'] = {
                'quantile': opt_q,
                'description': f'使用{opt_q*100:.0f}分位进行选号'
            }

        # 基于PageRank
        if 'graph_analysis' in analysis_results and 'top_pagerank_numbers' in analysis_results['graph_analysis']:
            top_pr = analysis_results['graph_analysis']['top_pagerank_numbers']
            recommendations['pagerank_top10'] = [n for n, _ in top_pr[:10]]

        # 基于最优组合
        if 'best_combination' in analysis_results and 'quantiles' in analysis_results['best_combination']:
            combo = analysis_results['best_combination']
            recommendations['optimal_combination'] = {
                'quantiles': combo['quantiles'],
                'weights': combo['weights'],
                'expected_hits': combo['avg_hits']
            }

        return recommendations

    def _print_summary(self, results: Dict):
        """打印分析摘要"""
        print("\n" + "=" * 60)
        print("Quantile Optimization Analysis Summary")
        print("=" * 60)

        if 'optimal_quantile' in results:
            opt = results['optimal_quantile']
            print(f"\nOptimal Quantile: {opt['quantile']}")
            print(f"  Average Hits: {opt['avg_hits']:.2f}")
            print(f"  Hit Rate (9+): {opt['hit_rate_9plus']:.1f}%")

        if 'best_combination' in results and 'name' in results['best_combination']:
            combo = results['best_combination']
            print(f"\nBest Combination: {combo['name']}")
            print(f"  Quantiles: {combo['quantiles']}")
            print(f"  Weights: {[f'{w:.2f}' for w in combo['weights']]}")
            print(f"  Expected Hits: {combo['avg_hits']:.2f}")

        if 'graph_analysis' in results and 'top_pagerank_numbers' in results['graph_analysis']:
            top_pr = results['graph_analysis']['top_pagerank_numbers'][:10]
            print(f"\nTop PageRank Numbers: {[n for n, _ in top_pr]}")

        if 'recommendations' in results:
            print("\n--- Recommendations ---")
            for key, value in results['recommendations'].items():
                print(f"  {key}: {value}")


def run_quantile_optimization(
    data_path: str = "data/kl8/kl8_data.csv",
    test_periods: int = 100,
    time_limit: int = 300,
    output_dir: str = None
) -> Dict:
    """
    运行分位优化分析

    Args:
        data_path: 数据路径
        test_periods: 测试期数
        time_limit: 时间限制
        output_dir: 输出目录
    """
    optimizer = AutoGluonQuantileOptimizer(data_path)
    return optimizer.run_full_analysis(
        test_periods=test_periods,
        time_limit=time_limit,
        output_dir=output_dir
    )


if __name__ == "__main__":
    results = run_quantile_optimization(
        data_path="data/kl8/kl8_data.csv",
        test_periods=100,
        time_limit=300
    )
