#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced Visualization Analysis - 高级可视化分析
==============================================

KL8预测系统的全面可视化分析:
1. 分位性能热力图
2. 号码关系网络图
3. 命中分布直方图
4. 时间序列趋势图
5. ROI收益曲线
6. 策略对比雷达图

Author: LotteryPredictor Research Team
Date: 2026-01-25
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class KL8Visualizer:
    """
    KL8可视化分析器

    生成各种分析图表
    """

    def __init__(
        self,
        data_path: str = "data/kl8/kl8_data.csv",
        output_dir: str = None
    ):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}/visualizations"
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_frequency_heatmap(self, window: int = 100, save: bool = True) -> str:
        """
        绘制号码频率热力图

        Args:
            window: 分析窗口
            save: 是否保存
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
        except ImportError:
            logger.warning("matplotlib not available")
            return None

        recent = self.historical[-window:]

        # 计算频率矩阵 (8x10)
        freq = Counter()
        for draw in recent:
            for n in draw:
                freq[n] += 1

        # 重塑为8x10矩阵
        matrix = np.zeros((8, 10))
        for num in range(1, 81):
            row = (num - 1) // 10
            col = (num - 1) % 10
            matrix[row, col] = freq.get(num, 0)

        # 归一化
        matrix = matrix / window * 100

        fig, ax = plt.subplots(figsize=(12, 8))

        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
        plt.colorbar(im, ax=ax, label='Appearance Rate (%)')

        # 添加数字标签
        for i in range(8):
            for j in range(10):
                num = i * 10 + j + 1
                text = ax.text(j, i, f'{num}\n{matrix[i,j]:.1f}%',
                              ha='center', va='center', fontsize=8)

        ax.set_xticks(range(10))
        ax.set_xticklabels([f'{i}' for i in range(10)])
        ax.set_yticks(range(8))
        ax.set_yticklabels([f'{i*10+1}-{(i+1)*10}' for i in range(8)])

        ax.set_xlabel('Last Digit')
        ax.set_ylabel('Number Range')
        ax.set_title(f'Number Frequency Heatmap (Last {window} Draws)')

        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, 'frequency_heatmap.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved frequency heatmap to {path}")
            plt.close()
            return path

        plt.close()
        return None

    def plot_gap_distribution(self, save: bool = True) -> str:
        """绘制遗漏值分布图"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
        except ImportError:
            return None

        # 计算当前遗漏
        gaps = {}
        for num in range(1, 81):
            gap = 0
            for draw in reversed(self.historical):
                if num in draw:
                    break
                gap += 1
            gaps[num] = gap

        # 分区统计
        zones = {
            '1-20': [gaps[n] for n in range(1, 21)],
            '21-40': [gaps[n] for n in range(21, 41)],
            '41-60': [gaps[n] for n in range(41, 61)],
            '61-80': [gaps[n] for n in range(61, 81)]
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        for ax, (zone_name, zone_gaps) in zip(axes.flat, zones.items()):
            ax.bar(range(len(zone_gaps)), zone_gaps, color='steelblue', alpha=0.7)
            ax.axhline(y=np.mean(zone_gaps), color='red', linestyle='--',
                      label=f'Avg: {np.mean(zone_gaps):.1f}')
            ax.set_xlabel('Number (relative)')
            ax.set_ylabel('Gap (periods)')
            ax.set_title(f'Gap Distribution: {zone_name}')
            ax.legend()

        plt.suptitle('Current Gap Distribution by Zone', fontsize=14)
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, 'gap_distribution.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved gap distribution to {path}")
            plt.close()
            return path

        plt.close()
        return None

    def plot_hit_trend(self, predictions: List[List[int]], actuals: List[set], save: bool = True) -> str:
        """
        绘制命中趋势图

        Args:
            predictions: 预测号码列表
            actuals: 实际开奖号码列表
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
        except ImportError:
            return None

        hits = [len(set(pred) & actual) for pred, actual in zip(predictions, actuals)]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

        # 命中数趋势
        ax1.plot(hits, 'b-', alpha=0.7, label='Hits')
        ax1.axhline(y=5, color='green', linestyle='--', alpha=0.5, label='Random baseline')
        ax1.axhline(y=np.mean(hits), color='red', linestyle='-', alpha=0.7,
                   label=f'Average: {np.mean(hits):.2f}')
        ax1.fill_between(range(len(hits)), hits, 5, alpha=0.3,
                        where=[h > 5 for h in hits], color='green')
        ax1.fill_between(range(len(hits)), hits, 5, alpha=0.3,
                        where=[h < 5 for h in hits], color='red')
        ax1.set_xlabel('Period')
        ax1.set_ylabel('Hits')
        ax1.set_title('Hit Count Trend')
        ax1.legend()

        # 累计收益
        returns = [self._calculate_return(h) for h in hits]
        cumulative = np.cumsum(returns)

        ax2.plot(cumulative, 'g-', linewidth=2, label='Cumulative Return')
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax2.fill_between(range(len(cumulative)), cumulative, 0,
                        alpha=0.3, where=[c > 0 for c in cumulative], color='green')
        ax2.fill_between(range(len(cumulative)), cumulative, 0,
                        alpha=0.3, where=[c < 0 for c in cumulative], color='red')
        ax2.set_xlabel('Period')
        ax2.set_ylabel('Cumulative Return (元)')
        ax2.set_title('Cumulative Return Curve')
        ax2.legend()

        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, 'hit_trend.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved hit trend to {path}")
            plt.close()
            return path

        plt.close()
        return None

    def _calculate_return(self, hits: int) -> float:
        """计算收益"""
        prize_table = {10: 5000000, 9: 50000, 8: 2000, 7: 200, 6: 20, 5: 5, 0: 2}
        prize = prize_table.get(hits, 0)
        return prize - 2

    def plot_strategy_comparison(self, strategy_results: Dict[str, Dict], save: bool = True) -> str:
        """
        绘制策略对比雷达图

        Args:
            strategy_results: 各策略的结果字典
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
        except ImportError:
            return None

        # 准备数据
        categories = ['Avg Hits', 'Win Rate', 'ROI', 'Sharpe', 'Max Hit']
        num_vars = len(categories)

        # 计算角度
        angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

        colors = ['blue', 'green', 'red', 'purple', 'orange']

        for idx, (name, result) in enumerate(strategy_results.items()):
            # 归一化各指标
            values = [
                result.get('avg_hits', 0) / 10,  # 归一化到0-1
                result.get('win_rate', 0) / 100,
                min(1, max(0, (result.get('roi', 0) + 100) / 200)),  # -100%到100%映射到0-1
                min(1, max(0, (result.get('sharpe_ratio', 0) + 5) / 10)),
                result.get('best_hit', 0) / 10
            ]
            values += values[:1]

            ax.plot(angles, values, 'o-', linewidth=2, label=name, color=colors[idx % len(colors)])
            ax.fill(angles, values, alpha=0.1, color=colors[idx % len(colors)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.set_title('Strategy Comparison Radar Chart')

        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, 'strategy_comparison.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved strategy comparison to {path}")
            plt.close()
            return path

        plt.close()
        return None

    def plot_number_network(self, window: int = 100, top_n: int = 30, save: bool = True) -> str:
        """
        绘制号码关系网络图

        Args:
            window: 分析窗口
            top_n: 显示的号码数量
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
            import networkx as nx
        except ImportError:
            logger.warning("networkx or matplotlib not available")
            return None

        recent = self.historical[-window:]

        # 计算共现矩阵
        co_occurrence = defaultdict(lambda: defaultdict(int))
        freq = Counter()

        for draw in recent:
            nums = [n for n in draw if 1 <= n <= 80]
            for n in nums:
                freq[n] += 1
            for i, n1 in enumerate(nums):
                for n2 in nums[i+1:]:
                    co_occurrence[n1][n2] += 1
                    co_occurrence[n2][n1] += 1

        # 选择高频号码
        top_nums = [n for n, _ in freq.most_common(top_n)]

        # 构建图
        G = nx.Graph()
        for num in top_nums:
            G.add_node(num, weight=freq[num])

        # 添加边
        threshold = window * 0.02  # 共现阈值
        for n1 in top_nums:
            for n2 in top_nums:
                if n1 < n2:
                    weight = co_occurrence[n1][n2]
                    if weight > threshold:
                        G.add_edge(n1, n2, weight=weight)

        fig, ax = plt.subplots(figsize=(14, 14))

        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

        # 节点大小根据频率
        node_sizes = [freq[n] * 10 for n in G.nodes()]

        # 边宽度根据共现次数
        edge_weights = [G[u][v]['weight'] * 0.5 for u, v in G.edges()]

        # 节点颜色根据区域
        node_colors = [(n-1) // 20 for n in G.nodes()]

        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                              cmap=plt.cm.Set3, alpha=0.8, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        nx.draw_networkx_edges(G, pos, width=edge_weights, alpha=0.5, ax=ax)

        ax.set_title(f'Number Relationship Network (Top {top_n}, Last {window} Draws)')
        ax.axis('off')

        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, 'number_network.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved number network to {path}")
            plt.close()
            return path

        plt.close()
        return None

    def plot_quantile_comparison(self, quantile_performance: Dict[float, Dict], save: bool = True) -> str:
        """
        绘制分位性能对比图

        Args:
            quantile_performance: 各分位的性能数据
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
        except ImportError:
            return None

        quantiles = sorted(quantile_performance.keys())
        avg_hits = [quantile_performance[q].get('avg_hits', 0) for q in quantiles]
        hit_9plus = [quantile_performance[q].get('hit_rate_9plus', 0) for q in quantiles]
        sharpe = [quantile_performance[q].get('sharpe_ratio', 0) for q in quantiles]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 平均命中
        ax1 = axes[0]
        bars = ax1.bar(range(len(quantiles)), avg_hits, color='steelblue', alpha=0.8)
        ax1.axhline(y=5, color='red', linestyle='--', label='Random (5)')
        ax1.set_xticks(range(len(quantiles)))
        ax1.set_xticklabels([f'{q:.2f}' for q in quantiles], rotation=45)
        ax1.set_xlabel('Quantile')
        ax1.set_ylabel('Average Hits')
        ax1.set_title('Average Hits by Quantile')
        ax1.legend()

        # 高亮最佳
        best_idx = np.argmax(avg_hits)
        bars[best_idx].set_color('coral')

        # 9+命中率
        ax2 = axes[1]
        ax2.bar(range(len(quantiles)), hit_9plus, color='green', alpha=0.8)
        ax2.set_xticks(range(len(quantiles)))
        ax2.set_xticklabels([f'{q:.2f}' for q in quantiles], rotation=45)
        ax2.set_xlabel('Quantile')
        ax2.set_ylabel('Hit Rate 9+ (%)')
        ax2.set_title('Hit Rate (9+) by Quantile')

        # 夏普比率
        ax3 = axes[2]
        colors = ['green' if s > 0 else 'red' for s in sharpe]
        ax3.bar(range(len(quantiles)), sharpe, color=colors, alpha=0.8)
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax3.set_xticks(range(len(quantiles)))
        ax3.set_xticklabels([f'{q:.2f}' for q in quantiles], rotation=45)
        ax3.set_xlabel('Quantile')
        ax3.set_ylabel('Sharpe Ratio')
        ax3.set_title('Sharpe Ratio by Quantile')

        plt.suptitle('Quantile Performance Comparison', fontsize=14)
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_dir, 'quantile_comparison.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved quantile comparison to {path}")
            plt.close()
            return path

        plt.close()
        return None

    def generate_all_visualizations(self) -> Dict[str, str]:
        """生成所有可视化"""
        logger.info("Generating all visualizations...")

        paths = {}

        # 1. 频率热力图
        path = self.plot_frequency_heatmap()
        if path:
            paths['frequency_heatmap'] = path

        # 2. 遗漏分布图
        path = self.plot_gap_distribution()
        if path:
            paths['gap_distribution'] = path

        # 3. 号码网络图
        path = self.plot_number_network()
        if path:
            paths['number_network'] = path

        logger.info(f"Generated {len(paths)} visualizations")
        return paths


def run_visualization_analysis(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict[str, str]:
    """运行可视化分析"""
    visualizer = KL8Visualizer(data_path, output_dir)
    return visualizer.generate_all_visualizations()


if __name__ == "__main__":
    paths = run_visualization_analysis()
    print(f"Generated visualizations: {paths}")
