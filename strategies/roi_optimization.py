#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Investment ROI Optimization - 投资收益优化策略
=============================================

基于分位分析优化投资收益:
1. 短期预测策略 (1-5期)
2. 超期预测策略 (遗漏号码追踪)
3. Kelly准则资金管理
4. 多档位投注策略
5. 动态止盈止损

核心目标: 在控制风险的前提下最大化ROI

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
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# KL8奖金表 (选10玩法)
KL8_PRIZE_TABLE = {
    10: 5000000,  # 10中10
    9: 50000,     # 10中9
    8: 2000,      # 10中8
    7: 200,       # 10中7
    6: 20,        # 10中6
    5: 5,         # 10中5
    0: 2,         # 10中0
}

TICKET_COST = 2  # 每注2元


@dataclass
class InvestmentResult:
    """投资结果"""
    strategy_name: str
    total_investment: float
    total_return: float
    net_profit: float
    roi: float
    win_rate: float
    max_drawdown: float
    sharpe_ratio: float
    best_hit: int
    periods: int


@dataclass
class BettingPlan:
    """投注计划"""
    numbers: List[int]
    bet_amount: int
    expected_return: float
    confidence: float
    strategy: str


class ShortTermPredictor:
    """
    短期预测器 (1-5期)

    专注于捕捉短期趋势和热号
    """

    def __init__(self, historical_data: np.ndarray):
        self.historical = historical_data

    def get_momentum_numbers(self, window: int = 5) -> List[Tuple[int, float]]:
        """
        获取动量号码 (近期上升趋势)

        Args:
            window: 观察窗口
        """
        recent = self.historical[-window*2:]

        # 前半段和后半段频率对比
        first_half = recent[:window]
        second_half = recent[window:]

        freq_first = Counter()
        freq_second = Counter()

        for draw in first_half:
            for n in draw:
                freq_first[n] += 1

        for draw in second_half:
            for n in draw:
                freq_second[n] += 1

        # 计算动量 (后半段 - 前半段)
        momentum = {}
        for num in range(1, 81):
            m = freq_second.get(num, 0) - freq_first.get(num, 0)
            momentum[num] = m

        sorted_nums = sorted(momentum.items(), key=lambda x: x[1], reverse=True)
        return sorted_nums

    def get_streak_numbers(self, streak_threshold: int = 3) -> List[int]:
        """
        获取连续出现的号码

        Args:
            streak_threshold: 连续出现阈值
        """
        recent = self.historical[-10:]
        streak_count = Counter()

        for num in range(1, 81):
            current_streak = 0
            for draw in reversed(recent):
                if num in draw:
                    current_streak += 1
                else:
                    break
            streak_count[num] = current_streak

        return [n for n, s in streak_count.items() if s >= streak_threshold]

    def get_short_term_prediction(self) -> Dict:
        """获取短期预测"""
        momentum_nums = self.get_momentum_numbers(window=5)
        streak_nums = self.get_streak_numbers(streak_threshold=2)

        # 融合：动量强 + 连续出现
        combined_score = Counter()
        for num, mom in momentum_nums[:30]:
            combined_score[num] += mom + 2

        for num in streak_nums:
            combined_score[num] += 3

        sorted_combined = sorted(combined_score.items(), key=lambda x: x[1], reverse=True)

        return {
            'top_10': [n for n, _ in sorted_combined[:10]],
            'top_20': [n for n, _ in sorted_combined[:20]],
            'momentum_top': [n for n, _ in momentum_nums[:10]],
            'streak_nums': streak_nums,
            'confidence': 'high' if len(streak_nums) >= 3 else 'medium'
        }


class OverduePredictor:
    """
    超期预测器 (遗漏号码追踪)

    专注于识别超期未出的号码
    """

    def __init__(self, historical_data: np.ndarray):
        self.historical = historical_data

    def calculate_gaps(self) -> Dict[int, int]:
        """计算每个号码的当前遗漏值"""
        gaps = {}

        for num in range(1, 81):
            gap = 0
            for draw in reversed(self.historical):
                if num in draw:
                    break
                gap += 1
            gaps[num] = gap

        return gaps

    def calculate_average_gaps(self, window: int = 500) -> Dict[int, float]:
        """计算平均遗漏周期"""
        recent = self.historical[-window:]
        appearance_periods = defaultdict(list)

        for i, draw in enumerate(recent):
            for num in draw:
                appearance_periods[num].append(i)

        avg_gaps = {}
        for num in range(1, 81):
            periods = appearance_periods.get(num, [])
            if len(periods) >= 2:
                gaps = [periods[i+1] - periods[i] for i in range(len(periods)-1)]
                avg_gaps[num] = np.mean(gaps)
            else:
                avg_gaps[num] = 100  # 默认大值

        return avg_gaps

    def get_overdue_numbers(self, threshold_multiplier: float = 1.5) -> List[Tuple[int, float]]:
        """
        获取超期号码

        Args:
            threshold_multiplier: 超期倍数阈值
        """
        current_gaps = self.calculate_gaps()
        avg_gaps = self.calculate_average_gaps()

        overdue_scores = {}
        for num in range(1, 81):
            current = current_gaps[num]
            avg = avg_gaps.get(num, 10)

            if avg > 0:
                overdue_ratio = current / avg
                if overdue_ratio >= threshold_multiplier:
                    overdue_scores[num] = overdue_ratio

        sorted_overdue = sorted(overdue_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_overdue

    def get_overdue_prediction(self) -> Dict:
        """获取超期预测"""
        overdue_nums = self.get_overdue_numbers(threshold_multiplier=1.3)
        current_gaps = self.calculate_gaps()

        # 按遗漏值排序
        sorted_by_gap = sorted(current_gaps.items(), key=lambda x: x[1], reverse=True)

        return {
            'overdue_top_10': [n for n, _ in overdue_nums[:10]],
            'max_gap_top_10': [n for n, _ in sorted_by_gap[:10]],
            'overdue_ratios': {n: r for n, r in overdue_nums[:20]},
            'current_gaps': {n: g for n, g in sorted_by_gap[:20]}
        }


class KellyBettingManager:
    """
    Kelly准则资金管理

    优化投注金额以最大化长期增长
    """

    def __init__(self, initial_bankroll: float = 1000):
        self.bankroll = initial_bankroll
        self.history = []

    def calculate_kelly_fraction(
        self,
        win_prob: float,
        avg_win_return: float,
        avg_loss: float = TICKET_COST
    ) -> float:
        """
        计算Kelly比例

        Kelly公式: f* = (bp - q) / b
        其中: b = 赔率, p = 胜率, q = 1-p

        Args:
            win_prob: 获胜概率
            avg_win_return: 平均获胜收益
            avg_loss: 平均损失
        """
        if win_prob <= 0 or avg_win_return <= 0:
            return 0

        b = (avg_win_return - avg_loss) / avg_loss  # 赔率
        p = win_prob
        q = 1 - p

        kelly = (b * p - q) / b

        # 使用半Kelly更保守
        kelly = kelly * 0.5

        # 限制最大投注比例
        kelly = max(0, min(kelly, 0.25))

        return kelly

    def get_bet_amount(
        self,
        confidence: float,
        expected_hits: float
    ) -> int:
        """
        获取投注金额

        Args:
            confidence: 置信度 (0-1)
            expected_hits: 预期命中数
        """
        # 估计获胜概率 (命中5个以上才盈利)
        if expected_hits >= 5:
            win_prob = min(0.5, confidence * 0.3)
        else:
            win_prob = 0.05

        # 估计平均收益
        if expected_hits >= 7:
            avg_return = 200  # 10中7奖金
        elif expected_hits >= 6:
            avg_return = 20
        else:
            avg_return = 5

        kelly = self.calculate_kelly_fraction(win_prob, avg_return)

        bet_amount = int(self.bankroll * kelly / TICKET_COST) * TICKET_COST
        bet_amount = max(TICKET_COST, min(bet_amount, 100))  # 2-100元

        return bet_amount

    def update_bankroll(self, bet_amount: float, return_amount: float):
        """更新资金"""
        self.bankroll = self.bankroll - bet_amount + return_amount
        self.history.append({
            'bankroll': self.bankroll,
            'bet': bet_amount,
            'return': return_amount,
            'profit': return_amount - bet_amount
        })


class MultiTierBettingStrategy:
    """
    多档位投注策略

    根据置信度分配不同档位的投注
    """

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        self.short_term = ShortTermPredictor(self.historical)
        self.overdue = OverduePredictor(self.historical)
        self.kelly = KellyBettingManager()

    def generate_tier_plans(self) -> List[BettingPlan]:
        """
        生成多档位投注计划

        Tier 1: 高置信度 - 保守选号
        Tier 2: 中置信度 - 融合选号
        Tier 3: 低置信度 - 激进选号
        """
        short_pred = self.short_term.get_short_term_prediction()
        overdue_pred = self.overdue.get_overdue_prediction()

        plans = []

        # Tier 1: 保守 - 动量+连续
        tier1_nums = sorted(short_pred['momentum_top'][:5] +
                           short_pred['streak_nums'][:5])[:10]
        plans.append(BettingPlan(
            numbers=tier1_nums,
            bet_amount=self.kelly.get_bet_amount(0.7, 5.5),
            expected_return=20,
            confidence=0.7,
            strategy='conservative'
        ))

        # Tier 2: 融合 - 短期+超期
        tier2_set = set(short_pred['top_10']) | set(overdue_pred['overdue_top_10'][:5])
        tier2_nums = sorted(list(tier2_set)[:10])
        plans.append(BettingPlan(
            numbers=tier2_nums,
            bet_amount=self.kelly.get_bet_amount(0.5, 5.0),
            expected_return=15,
            confidence=0.5,
            strategy='fusion'
        ))

        # Tier 3: 激进 - 主打超期
        tier3_nums = sorted(overdue_pred['max_gap_top_10'])
        plans.append(BettingPlan(
            numbers=tier3_nums,
            bet_amount=self.kelly.get_bet_amount(0.3, 4.5),
            expected_return=50,
            confidence=0.3,
            strategy='aggressive'
        ))

        return plans

    def backtest_strategy(
        self,
        test_periods: int = 100
    ) -> Dict[str, InvestmentResult]:
        """
        回测投注策略

        Args:
            test_periods: 测试期数
        """
        results = {}
        strategies = ['conservative', 'fusion', 'aggressive']

        for strategy in strategies:
            total_investment = 0
            total_return = 0
            hits_list = []
            returns_list = []

            for i in range(test_periods):
                # 使用历史数据生成预测
                cutoff = len(self.historical) - test_periods + i
                hist_data = self.historical[:cutoff]

                short_pred = ShortTermPredictor(hist_data).get_short_term_prediction()
                overdue_pred = OverduePredictor(hist_data).get_overdue_prediction()

                # 根据策略选号
                if strategy == 'conservative':
                    nums = sorted(short_pred['momentum_top'][:5] +
                                 short_pred['streak_nums'][:5])[:10]
                elif strategy == 'fusion':
                    nums_set = set(short_pred['top_10']) | set(overdue_pred['overdue_top_10'][:5])
                    nums = sorted(list(nums_set)[:10])
                else:  # aggressive
                    nums = sorted(overdue_pred['max_gap_top_10'])

                # 计算命中
                actual = set(self.historical[cutoff])
                hits = len(set(nums) & actual)
                hits_list.append(hits)

                # 计算收益
                prize = KL8_PRIZE_TABLE.get(hits, 0)
                bet = TICKET_COST
                total_investment += bet
                total_return += prize
                returns_list.append(prize - bet)

            # 计算指标
            returns_array = np.array(returns_list)
            cumulative = np.cumsum(returns_array)
            peak = np.maximum.accumulate(cumulative)
            drawdown = cumulative - peak
            max_drawdown = np.min(drawdown)

            sharpe = np.mean(returns_array) / (np.std(returns_array) + 1e-6) * np.sqrt(365)

            results[strategy] = InvestmentResult(
                strategy_name=strategy,
                total_investment=total_investment,
                total_return=total_return,
                net_profit=total_return - total_investment,
                roi=(total_return - total_investment) / total_investment * 100,
                win_rate=np.mean(np.array(hits_list) >= 5) * 100,
                max_drawdown=max_drawdown,
                sharpe_ratio=sharpe,
                best_hit=max(hits_list),
                periods=test_periods
            )

        return results


class ROIOptimizer:
    """
    ROI优化器

    整合所有策略优化投资收益
    """

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data_path = data_path
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        self.betting_strategy = MultiTierBettingStrategy(data_path)

    def run_optimization(
        self,
        test_periods: int = 100,
        output_dir: str = None
    ) -> Dict:
        """
        运行ROI优化

        Args:
            test_periods: 测试期数
            output_dir: 输出目录
        """
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 60)
        logger.info("ROI Optimization Analysis")
        logger.info("=" * 60)

        results = {}

        # 1. 回测各策略
        logger.info("\n[1/3] Backtesting strategies...")
        backtest_results = self.betting_strategy.backtest_strategy(test_periods)

        results['backtest'] = {
            name: {
                'total_investment': r.total_investment,
                'total_return': r.total_return,
                'net_profit': r.net_profit,
                'roi': r.roi,
                'win_rate': r.win_rate,
                'max_drawdown': r.max_drawdown,
                'sharpe_ratio': r.sharpe_ratio,
                'best_hit': r.best_hit
            }
            for name, r in backtest_results.items()
        }

        # 2. 生成今日投注计划
        logger.info("\n[2/3] Generating today's betting plans...")
        plans = self.betting_strategy.generate_tier_plans()

        results['today_plans'] = [
            {
                'strategy': p.strategy,
                'numbers': p.numbers,
                'bet_amount': p.bet_amount,
                'expected_return': p.expected_return,
                'confidence': p.confidence
            }
            for p in plans
        ]

        # 3. 综合推荐
        logger.info("\n[3/3] Generating recommendations...")

        # 找最佳策略
        best_strategy = max(backtest_results.items(), key=lambda x: x[1].roi)

        short_pred = self.betting_strategy.short_term.get_short_term_prediction()
        overdue_pred = self.betting_strategy.overdue.get_overdue_prediction()

        results['recommendations'] = {
            'best_strategy': best_strategy[0],
            'best_roi': best_strategy[1].roi,
            'short_term_top10': short_pred['top_10'],
            'overdue_top10': overdue_pred['overdue_top_10'],
            'momentum_nums': short_pred['momentum_top'][:5],
            'streak_nums': short_pred['streak_nums']
        }

        # 保存结果
        output_path = os.path.join(output_dir, 'roi_optimization.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Results saved to {output_path}")

        # 打印摘要
        self._print_summary(results, backtest_results)

        return results

    def _print_summary(self, results: Dict, backtest_results: Dict):
        """打印摘要"""
        print("\n" + "=" * 60)
        print("ROI Optimization Summary")
        print("=" * 60)

        print("\n--- Strategy Backtest Results ---")
        print(f"{'Strategy':<15} {'ROI':>8} {'Win Rate':>10} {'Best Hit':>10} {'Sharpe':>8}")
        print("-" * 55)

        for name, r in backtest_results.items():
            print(f"{name:<15} {r.roi:>7.1f}% {r.win_rate:>9.1f}% {r.best_hit:>10} {r.sharpe_ratio:>8.2f}")

        print("\n--- Today's Betting Plans ---")
        for plan in results['today_plans']:
            print(f"\n{plan['strategy'].upper()}:")
            print(f"  Numbers: {plan['numbers']}")
            print(f"  Bet: {plan['bet_amount']}元, Confidence: {plan['confidence']:.0%}")

        print("\n--- Recommendations ---")
        print(f"Best Strategy: {results['recommendations']['best_strategy']}")
        print(f"Short-term Top 10: {results['recommendations']['short_term_top10']}")
        print(f"Overdue Top 10: {results['recommendations']['overdue_top10']}")


def run_roi_optimization(
    data_path: str = "data/kl8/kl8_data.csv",
    test_periods: int = 100,
    output_dir: str = None
) -> Dict:
    """运行ROI优化"""
    optimizer = ROIOptimizer(data_path)
    return optimizer.run_optimization(test_periods, output_dir)


if __name__ == "__main__":
    results = run_roi_optimization(
        data_path="data/kl8/kl8_data.csv",
        test_periods=100
    )
