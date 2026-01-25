#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Enhanced Backtesting Framework - 增强回测评估框架
=================================================

提供全面的策略回测和评估功能:
1. 多窗口回测
2. 蒙特卡洛验证
3. 夏普比率计算
4. 提升比分析
5. 统计显著性检验
6. 策略对比报告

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
from typing import List, Dict, Tuple, Optional, Callable
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """回测结果"""
    strategy_name: str
    total_periods: int
    avg_hits: float
    std_hits: float
    max_hits: int
    min_hits: int
    hit_rate_5plus: float
    hit_rate_6plus: float
    hit_rate_7plus: float
    sharpe_ratio: float
    lift_ratio: float
    p_value: float
    confidence_level: str


class MonteCarloSimulator:
    """
    蒙特卡洛模拟器

    通过随机模拟评估策略的统计显著性
    """

    def __init__(self, total_numbers: int = 80, draw_size: int = 20):
        self.total_numbers = total_numbers
        self.draw_size = draw_size

    def random_selection(self, n_numbers: int = 10) -> List[int]:
        """生成随机选号"""
        return sorted(np.random.choice(range(1, self.total_numbers + 1), n_numbers, replace=False).tolist())

    def simulate_single_draw(self) -> set:
        """模拟单次开奖"""
        return set(np.random.choice(range(1, self.total_numbers + 1), self.draw_size, replace=False))

    def run_simulation(
        self,
        strategy_selection: List[int],
        n_simulations: int = 10000
    ) -> Dict:
        """
        运行蒙特卡洛模拟

        Args:
            strategy_selection: 策略选号
            n_simulations: 模拟次数

        Returns:
            模拟结果统计
        """
        hits_list = []
        strategy_set = set(strategy_selection)

        for _ in range(n_simulations):
            draw = self.simulate_single_draw()
            hits = len(strategy_set & draw)
            hits_list.append(hits)

        hits_array = np.array(hits_list)

        return {
            'mean': np.mean(hits_array),
            'std': np.std(hits_array),
            'median': np.median(hits_array),
            'min': np.min(hits_array),
            'max': np.max(hits_array),
            'hit_5_plus': np.mean(hits_array >= 5) * 100,
            'hit_6_plus': np.mean(hits_array >= 6) * 100,
            'hit_7_plus': np.mean(hits_array >= 7) * 100,
            'percentile_95': np.percentile(hits_array, 95),
            'distribution': dict(Counter(hits_array))
        }

    def compare_to_random(
        self,
        strategy_hits: List[int],
        n_simulations: int = 10000
    ) -> Dict:
        """
        与随机策略对比

        Args:
            strategy_hits: 策略的历史命中数列表
            n_simulations: 模拟次数
        """
        # 生成随机基准
        random_hits = []
        for _ in range(n_simulations):
            random_selection = self.random_selection(10)
            draw = self.simulate_single_draw()
            hits = len(set(random_selection) & draw)
            random_hits.append(hits)

        random_hits = np.array(random_hits)
        strategy_mean = np.mean(strategy_hits)
        random_mean = np.mean(random_hits)

        # t检验
        t_stat, p_value = stats.ttest_ind(strategy_hits, random_hits)

        # 效应量 (Cohen's d)
        pooled_std = np.sqrt((np.std(strategy_hits)**2 + np.std(random_hits)**2) / 2)
        cohens_d = (strategy_mean - random_mean) / pooled_std if pooled_std > 0 else 0

        return {
            'strategy_mean': strategy_mean,
            'random_mean': random_mean,
            'lift_ratio': strategy_mean / random_mean if random_mean > 0 else 1,
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'is_significant': p_value < 0.05,
            'significance_level': self._get_significance_level(p_value)
        }

    def _get_significance_level(self, p_value: float) -> str:
        """获取显著性等级"""
        if p_value < 0.001:
            return "***"
        elif p_value < 0.01:
            return "**"
        elif p_value < 0.05:
            return "*"
        else:
            return "ns"


class SharpeRatioCalculator:
    """
    夏普比率计算器

    评估策略的风险调整收益
    """

    # KL8奖金表 (选10玩法)
    PRIZE_TABLE_10 = {
        10: 5000000,  # 10中10
        9: 50000,     # 10中9
        8: 2000,      # 10中8
        7: 200,       # 10中7
        6: 20,        # 10中6
        5: 5,         # 10中5
        0: 2          # 10中0
    }

    TICKET_COST = 2  # 每注2元

    def calculate_return(self, hits: int) -> float:
        """计算单次回报"""
        prize = self.PRIZE_TABLE_10.get(hits, 0)
        return prize - self.TICKET_COST

    def calculate_sharpe_ratio(
        self,
        hits_list: List[int],
        risk_free_rate: float = 0.0
    ) -> float:
        """
        计算夏普比率

        Sharpe = (E[R] - Rf) / std(R)

        Args:
            hits_list: 命中数列表
            risk_free_rate: 无风险利率
        """
        returns = [self.calculate_return(h) for h in hits_list]
        returns = np.array(returns)

        mean_return = np.mean(returns)
        std_return = np.std(returns)

        if std_return == 0:
            return 0.0

        sharpe = (mean_return - risk_free_rate) / std_return
        return sharpe

    def calculate_sortino_ratio(
        self,
        hits_list: List[int],
        risk_free_rate: float = 0.0
    ) -> float:
        """
        计算索提诺比率（只考虑下行风险）

        Sortino = (E[R] - Rf) / downside_std
        """
        returns = [self.calculate_return(h) for h in hits_list]
        returns = np.array(returns)

        mean_return = np.mean(returns)

        # 计算下行标准差
        negative_returns = returns[returns < 0]
        if len(negative_returns) == 0:
            return float('inf')

        downside_std = np.std(negative_returns)

        if downside_std == 0:
            return 0.0

        sortino = (mean_return - risk_free_rate) / downside_std
        return sortino

    def calculate_max_drawdown(self, hits_list: List[int]) -> float:
        """计算最大回撤"""
        returns = [self.calculate_return(h) for h in hits_list]
        cumulative = np.cumsum(returns)

        peak = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - peak)

        max_drawdown = np.min(drawdown)
        return max_drawdown

    def calculate_win_rate(self, hits_list: List[int]) -> float:
        """计算胜率（回报>0的比例）"""
        returns = [self.calculate_return(h) for h in hits_list]
        wins = sum(1 for r in returns if r > 0)
        return wins / len(returns) if returns else 0


class EnhancedBacktester:
    """
    增强回测器

    提供全面的策略回测功能
    """

    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.mc_simulator = MonteCarloSimulator()
        self.sharpe_calculator = SharpeRatioCalculator()

    def get_actual_numbers(self, period_idx: int) -> set:
        """获取指定期的开奖号码"""
        row = self.data.iloc[period_idx]
        return set(int(row[col]) for col in self.number_cols)

    def backtest_strategy(
        self,
        strategy_func: Callable[[pd.DataFrame], List[int]],
        strategy_name: str,
        test_periods: int = 100,
        lookback: int = 50
    ) -> BacktestResult:
        """
        回测单个策略

        Args:
            strategy_func: 策略函数，输入历史数据，输出选号
            strategy_name: 策略名称
            test_periods: 测试期数
            lookback: 策略需要的回看期数
        """
        hits_list = []
        start_idx = len(self.data) - test_periods

        for i in range(start_idx, len(self.data)):
            # 使用截止到当前期之前的数据
            historical_data = self.data.iloc[:i]

            if len(historical_data) < lookback:
                continue

            # 生成选号
            try:
                selection = strategy_func(historical_data)
            except Exception as e:
                logger.warning(f"Strategy {strategy_name} failed at period {i}: {e}")
                continue

            # 计算命中
            actual = self.get_actual_numbers(i)
            hits = len(set(selection) & actual)
            hits_list.append(hits)

        if not hits_list:
            return None

        hits_array = np.array(hits_list)

        # 计算统计量
        avg_hits = np.mean(hits_array)
        std_hits = np.std(hits_array)

        # 计算夏普比率
        sharpe = self.sharpe_calculator.calculate_sharpe_ratio(hits_list)

        # 与随机对比
        comparison = self.mc_simulator.compare_to_random(hits_list)

        # 判断置信水平
        if comparison['p_value'] < 0.01:
            confidence = "高置信度"
        elif comparison['p_value'] < 0.05:
            confidence = "中等置信度"
        else:
            confidence = "低置信度"

        return BacktestResult(
            strategy_name=strategy_name,
            total_periods=len(hits_list),
            avg_hits=avg_hits,
            std_hits=std_hits,
            max_hits=int(np.max(hits_array)),
            min_hits=int(np.min(hits_array)),
            hit_rate_5plus=np.mean(hits_array >= 5) * 100,
            hit_rate_6plus=np.mean(hits_array >= 6) * 100,
            hit_rate_7plus=np.mean(hits_array >= 7) * 100,
            sharpe_ratio=sharpe,
            lift_ratio=comparison['lift_ratio'],
            p_value=comparison['p_value'],
            confidence_level=confidence
        )

    def backtest_multiple_strategies(
        self,
        strategies: Dict[str, Callable],
        test_periods: int = 100
    ) -> List[BacktestResult]:
        """
        回测多个策略

        Args:
            strategies: {策略名: 策略函数}
            test_periods: 测试期数
        """
        results = []

        for name, func in strategies.items():
            logger.info(f"Backtesting strategy: {name}")
            result = self.backtest_strategy(func, name, test_periods)
            if result:
                results.append(result)

        # 按平均命中排序
        results.sort(key=lambda x: x.avg_hits, reverse=True)

        return results

    def rolling_window_backtest(
        self,
        strategy_func: Callable,
        strategy_name: str,
        windows: List[int] = [7, 10, 15, 30]
    ) -> Dict[int, Dict]:
        """
        滚动窗口回测

        评估策略在不同时间窗口的表现
        """
        results = {}

        for window in windows:
            logger.info(f"Rolling backtest with window={window}")

            window_hits = []
            cumulative_hits = []

            start_idx = len(self.data) - max(windows) - 10

            for i in range(start_idx, len(self.data) - window):
                # 生成选号
                historical_data = self.data.iloc[:i]
                try:
                    selection = strategy_func(historical_data)
                except:
                    continue

                # 计算窗口内的累计命中
                period_hits = []
                for j in range(i, min(i + window, len(self.data))):
                    actual = self.get_actual_numbers(j)
                    hits = len(set(selection) & actual)
                    period_hits.append(hits)

                window_hits.append(np.mean(period_hits))
                cumulative_hits.append(sum(period_hits))

            if window_hits:
                results[window] = {
                    'avg_window_hits': np.mean(window_hits),
                    'std_window_hits': np.std(window_hits),
                    'avg_cumulative': np.mean(cumulative_hits),
                    'best_window': np.max(cumulative_hits),
                    'worst_window': np.min(cumulative_hits)
                }

        return results


class BacktestReportGenerator:
    """
    回测报告生成器
    """

    def __init__(self, backtester: EnhancedBacktester):
        self.backtester = backtester

    def generate_comparison_report(self, results: List[BacktestResult]) -> str:
        """生成策略对比报告"""
        report = f"""# 策略回测对比报告

*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*

---

## 策略表现汇总

| 策略 | 平均命中 | 标准差 | 最佳 | >=5率 | 夏普比率 | 提升比 | 置信度 |
|------|----------|--------|------|-------|----------|--------|--------|
"""

        for r in results:
            report += f"| {r.strategy_name} | {r.avg_hits:.2f} | {r.std_hits:.2f} | {r.max_hits} | {r.hit_rate_5plus:.1f}% | {r.sharpe_ratio:.3f} | {r.lift_ratio:.3f} | {r.confidence_level} |\n"

        report += f"""
---

## 详细分析

"""

        for r in results:
            report += f"""### {r.strategy_name}

| 指标 | 值 |
|------|-----|
| 测试期数 | {r.total_periods} |
| 平均命中 | {r.avg_hits:.2f} |
| 标准差 | {r.std_hits:.2f} |
| 最大命中 | {r.max_hits} |
| 最小命中 | {r.min_hits} |
| >=5命中率 | {r.hit_rate_5plus:.1f}% |
| >=6命中率 | {r.hit_rate_6plus:.1f}% |
| >=7命中率 | {r.hit_rate_7plus:.1f}% |
| 夏普比率 | {r.sharpe_ratio:.3f} |
| 提升比 | {r.lift_ratio:.3f} |
| p值 | {r.p_value:.4f} |
| 统计显著性 | {r.confidence_level} |

---

"""

        report += """## 评估指标说明

| 指标 | 含义 |
|------|------|
| 平均命中 | 每期平均命中号码数 |
| 夏普比率 | 风险调整收益，越高越好 |
| 提升比 | 相对随机选号的提升，>1表示优于随机 |
| p值 | 统计显著性检验，<0.05表示显著 |

---

## 重要提醒

1. **彩票本质随机**: 历史表现不保证未来结果
2. **统计波动**: 短期回测可能存在偶然性
3. **过拟合风险**: 策略可能过度拟合历史数据
4. **理性投注**: 仅供研究参考，请量力而行

---

**免责声明**: 本报告基于历史数据回测，仅供研究参考。
"""

        return report


def run_enhanced_backtest(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """
    运行增强回测

    Args:
        data_path: 数据路径
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"

    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    logger.info(f"Loading data from {data_path}")
    data = pd.read_csv(data_path, low_memory=False)
    logger.info(f"Loaded {len(data)} periods")

    # 初始化回测器
    backtester = EnhancedBacktester(data)
    number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

    # 定义策略
    def hot_number_strategy(df: pd.DataFrame) -> List[int]:
        """热号策略"""
        recent = df.tail(10)
        freq = Counter()
        for _, row in recent.iterrows():
            for col in number_cols:
                freq[int(row[col])] += 1
        return sorted([n for n, _ in freq.most_common(10)])

    def cold_number_strategy(df: pd.DataFrame) -> List[int]:
        """冷号策略"""
        recent = df.tail(30)
        freq = Counter()
        for _, row in recent.iterrows():
            for col in number_cols:
                freq[int(row[col])] += 1
        all_nums = {n: freq.get(n, 0) for n in range(1, 81)}
        sorted_nums = sorted(all_nums.items(), key=lambda x: x[1])
        return sorted([n for n, _ in sorted_nums[:10]])

    def balanced_strategy(df: pd.DataFrame) -> List[int]:
        """均衡策略（区间平衡）"""
        recent = df.tail(20)
        freq = Counter()
        for _, row in recent.iterrows():
            for col in number_cols:
                freq[int(row[col])] += 1

        zones = {1: [], 2: [], 3: [], 4: []}
        for num in range(1, 81):
            zone = (num - 1) // 20 + 1
            zones[zone].append((num, freq.get(num, 0)))

        selected = []
        for zone in [1, 2, 3, 4]:
            zones[zone].sort(key=lambda x: x[1], reverse=True)
            for num, _ in zones[zone][:3]:
                if len(selected) < 10:
                    selected.append(num)

        return sorted(selected[:10])

    def random_strategy(df: pd.DataFrame) -> List[int]:
        """随机策略（基准）"""
        return sorted(np.random.choice(range(1, 81), 10, replace=False).tolist())

    strategies = {
        '热号策略': hot_number_strategy,
        '冷号策略': cold_number_strategy,
        '均衡策略': balanced_strategy,
        '随机基准': random_strategy
    }

    # 运行回测
    results = backtester.backtest_multiple_strategies(strategies, test_periods=100)

    # 生成报告
    report_gen = BacktestReportGenerator(backtester)
    report = report_gen.generate_comparison_report(results)

    # 保存报告
    report_path = os.path.join(output_dir, "enhanced_backtest_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info(f"Report saved to {report_path}")

    # 保存结果数据
    results_data = [
        {
            'strategy': r.strategy_name,
            'avg_hits': r.avg_hits,
            'std_hits': r.std_hits,
            'max_hits': r.max_hits,
            'hit_rate_5plus': r.hit_rate_5plus,
            'sharpe_ratio': r.sharpe_ratio,
            'lift_ratio': r.lift_ratio,
            'p_value': r.p_value,
            'confidence': r.confidence_level
        }
        for r in results
    ]

    results_path = os.path.join(output_dir, "backtest_results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to {results_path}")

    return {
        'results': results,
        'report': report
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Enhanced Backtesting Framework")
    print("=" * 60)

    # 运行回测
    output = run_enhanced_backtest(
        data_path="data/kl8/kl8_data.csv"
    )

    # 打印结果
    print("\n策略回测结果:")
    print("-" * 80)
    print(f"{'策略':<15} {'平均命中':>10} {'夏普比率':>10} {'提升比':>10} {'置信度':<10}")
    print("-" * 80)

    for r in output['results']:
        print(f"{r.strategy_name:<15} {r.avg_hits:>10.2f} {r.sharpe_ratio:>10.3f} {r.lift_ratio:>10.3f} {r.confidence_level:<10}")
