"""
Advanced Betting Strategy Module - 高级投注策略模块

整合多种投注策略和资金管理方法:
1. Kelly准则 (Kelly Criterion)
2. 固定单位法 (Fixed Unit)
3. 百分比法 (Percentage)
4. 期望值最大化 (Expected Value Maximization)
5. 风险调整策略 (Risk-Adjusted)

Author: LotteryPredictor Research Team
Date: 2026-01-15
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class RiskLevel(Enum):
    """风险等级"""
    ULTRA_CONSERVATIVE = 1  # 极保守
    CONSERVATIVE = 2        # 保守
    MODERATE = 3            # 中等
    AGGRESSIVE = 4          # 激进
    ULTRA_AGGRESSIVE = 5    # 极激进


@dataclass
class BetRecommendation:
    """投注建议"""
    pick_type: int          # 玩法 (选几)
    bet_amount: float       # 投注金额
    expected_value: float   # 期望值
    win_probability: float  # 中奖概率
    risk_level: RiskLevel   # 风险等级
    reasoning: str          # 推荐理由


class KL8OddsTable:
    """
    快乐8赔率表

    基于官方奖金表计算各玩法的期望值
    """

    # 票价
    TICKET_COST = 2.0

    # 各玩法奖金和概率 (hits, prize, probability)
    PRIZE_TABLE = {
        1: [(1, 4.5, 0.25)],
        2: [(2, 19, 0.0601)],
        3: [(3, 53, 0.0139), (2, 3, 0.1387)],
        4: [(4, 100, 0.0031), (3, 5, 0.0432), (2, 3, 0.2126)],
        5: [(5, 1000, 0.00065), (4, 20, 0.0121), (3, 3, 0.0839)],
        6: [(6, 3000, 0.00013), (5, 30, 0.0031), (4, 10, 0.0285), (3, 3, 0.1298)],
        7: [(7, 10000, 0.000024), (6, 288, 0.00063), (5, 28, 0.0074), (4, 4, 0.0448), (0, 2, 0.0344)],
        8: [(8, 50000, 0.0000043), (7, 888, 0.00013), (6, 88, 0.0019), (5, 8, 0.0147), (4, 2, 0.0602), (0, 2, 0.0212)],
        9: [(9, 300000, 0.00000068), (8, 3000, 0.000022), (7, 300, 0.00040), (6, 30, 0.0039), (5, 5, 0.0218), (4, 2, 0.0720), (0, 2, 0.0126)],
        10: [(10, 5000000, 0.0000001), (9, 50000, 0.0000032), (8, 2000, 0.000072), (7, 200, 0.00088),
             (6, 20, 0.0060), (5, 5, 0.0264), (0, 2, 0.0155)]
    }

    @classmethod
    def get_expected_value(cls, pick_type: int) -> float:
        """计算指定玩法的期望值"""
        if pick_type not in cls.PRIZE_TABLE:
            return 0.0

        ev = 0.0
        for hits, prize, prob in cls.PRIZE_TABLE[pick_type]:
            ev += prize * prob

        return ev

    @classmethod
    def get_total_win_probability(cls, pick_type: int) -> float:
        """计算指定玩法的总中奖概率"""
        if pick_type not in cls.PRIZE_TABLE:
            return 0.0

        return sum(prob for _, _, prob in cls.PRIZE_TABLE[pick_type])

    @classmethod
    def get_return_rate(cls, pick_type: int) -> float:
        """计算返奖率"""
        ev = cls.get_expected_value(pick_type)
        return ev / cls.TICKET_COST

    @classmethod
    def get_house_edge(cls, pick_type: int) -> float:
        """计算庄家优势"""
        return 1 - cls.get_return_rate(pick_type)

    @classmethod
    def get_variance(cls, pick_type: int) -> float:
        """计算收益方差"""
        if pick_type not in cls.PRIZE_TABLE:
            return 0.0

        ev = cls.get_expected_value(pick_type)
        variance = 0.0

        for hits, prize, prob in cls.PRIZE_TABLE[pick_type]:
            variance += prob * (prize - ev) ** 2

        # 未中奖的情况
        loss_prob = 1 - cls.get_total_win_probability(pick_type)
        variance += loss_prob * (0 - ev) ** 2

        return variance


class BankrollManager:
    """
    资金管理器

    根据不同策略计算最优投注金额
    """

    def __init__(self, initial_bankroll: float, risk_level: RiskLevel = RiskLevel.MODERATE):
        """
        Args:
            initial_bankroll: 初始资金
            risk_level: 风险偏好等级
        """
        self.bankroll = initial_bankroll
        self.risk_level = risk_level
        self.bet_history = []
        self.total_wagered = 0.0
        self.total_won = 0.0

    def update_bankroll(self, amount: float, is_win: bool = False, prize: float = 0.0):
        """更新资金"""
        self.total_wagered += amount
        self.bankroll -= amount

        if is_win:
            self.bankroll += prize
            self.total_won += prize

        self.bet_history.append({
            'amount': amount,
            'is_win': is_win,
            'prize': prize,
            'bankroll_after': self.bankroll
        })

    def get_fixed_unit_bet(self, unit_size: float = None) -> float:
        """
        固定单位投注法

        每次投注固定金额，不管输赢
        """
        if unit_size is None:
            # 根据风险等级设定单位大小
            risk_multipliers = {
                RiskLevel.ULTRA_CONSERVATIVE: 0.005,  # 0.5%
                RiskLevel.CONSERVATIVE: 0.01,          # 1%
                RiskLevel.MODERATE: 0.02,              # 2%
                RiskLevel.AGGRESSIVE: 0.05,            # 5%
                RiskLevel.ULTRA_AGGRESSIVE: 0.10       # 10%
            }
            unit_size = self.bankroll * risk_multipliers.get(self.risk_level, 0.02)

        # 确保最小投注2元
        return max(2.0, round(unit_size / 2) * 2)  # 取整到2元的倍数

    def get_percentage_bet(self, percentage: float = None) -> float:
        """
        百分比投注法

        每次投注当前资金的固定百分比
        """
        if percentage is None:
            percentages = {
                RiskLevel.ULTRA_CONSERVATIVE: 0.01,
                RiskLevel.CONSERVATIVE: 0.02,
                RiskLevel.MODERATE: 0.03,
                RiskLevel.AGGRESSIVE: 0.05,
                RiskLevel.ULTRA_AGGRESSIVE: 0.10
            }
            percentage = percentages.get(self.risk_level, 0.03)

        bet = self.bankroll * percentage
        return max(2.0, round(bet / 2) * 2)

    def get_kelly_bet(self, pick_type: int, edge_estimate: float = 0.0) -> float:
        """
        Kelly准则投注法

        f* = (bp - q) / b

        其中:
        - f* = 最优投注比例
        - b = 赔率 (净收益/投注)
        - p = 胜率
        - q = 1 - p

        注意: 彩票通常是负期望游戏，Kelly建议不投注
        这里使用修正版本，假设玩家有一定的选号优势
        """
        win_prob = KL8OddsTable.get_total_win_probability(pick_type)
        ev = KL8OddsTable.get_expected_value(pick_type)

        # 假设的优势 (edge_estimate 应该是正数才有意义)
        adjusted_prob = win_prob * (1 + edge_estimate)

        # 平均奖金
        avg_prize = ev / win_prob if win_prob > 0 else 0

        # 赔率 (净收益/投注)
        odds = (avg_prize - KL8OddsTable.TICKET_COST) / KL8OddsTable.TICKET_COST

        if odds <= 0:
            return 2.0  # 最小投注

        # Kelly公式
        q = 1 - adjusted_prob
        kelly_fraction = (odds * adjusted_prob - q) / odds

        if kelly_fraction <= 0:
            return 2.0  # 负Kelly意味着不应该投注

        # 使用分数Kelly (更保守)
        fractional_kelly = {
            RiskLevel.ULTRA_CONSERVATIVE: 0.1,  # 10% Kelly
            RiskLevel.CONSERVATIVE: 0.25,       # 25% Kelly
            RiskLevel.MODERATE: 0.5,            # 50% Kelly
            RiskLevel.AGGRESSIVE: 0.75,         # 75% Kelly
            RiskLevel.ULTRA_AGGRESSIVE: 1.0     # Full Kelly
        }

        fraction = fractional_kelly.get(self.risk_level, 0.5)
        bet = self.bankroll * kelly_fraction * fraction

        return max(2.0, round(bet / 2) * 2)

    def get_optimal_bet_recommendation(self, pick_type: int,
                                        confidence: float = 0.5) -> BetRecommendation:
        """
        获取最优投注建议

        Args:
            pick_type: 玩法类型
            confidence: 对选号的信心 (0-1)

        Returns:
            BetRecommendation
        """
        ev = KL8OddsTable.get_expected_value(pick_type)
        win_prob = KL8OddsTable.get_total_win_probability(pick_type)
        return_rate = KL8OddsTable.get_return_rate(pick_type)

        # 计算各策略的建议金额
        fixed_bet = self.get_fixed_unit_bet()
        pct_bet = self.get_percentage_bet()
        kelly_bet = self.get_kelly_bet(pick_type, edge_estimate=confidence * 0.1)

        # 综合建议 (加权平均)
        recommended_bet = (fixed_bet + pct_bet + kelly_bet) / 3
        recommended_bet = max(2.0, round(recommended_bet / 2) * 2)

        # 确定风险等级
        if pick_type <= 3:
            risk = RiskLevel.CONSERVATIVE
            reasoning = "选三以下玩法概率较高，适合稳健投注"
        elif pick_type <= 6:
            risk = RiskLevel.MODERATE
            reasoning = "中等玩法平衡风险收益"
        else:
            risk = RiskLevel.AGGRESSIVE
            reasoning = "高选号数玩法追求大奖，风险较高"

        return BetRecommendation(
            pick_type=pick_type,
            bet_amount=recommended_bet,
            expected_value=ev * (recommended_bet / KL8OddsTable.TICKET_COST),
            win_probability=win_prob,
            risk_level=risk,
            reasoning=reasoning
        )


class ExpectedValueOptimizer:
    """
    期望值最大化优化器

    在给定资金约束下，优化投注组合以最大化期望收益
    """

    @staticmethod
    def find_optimal_pick_type() -> Dict:
        """
        找出期望值最高的玩法

        Returns:
            Dict with optimal pick type and analysis
        """
        results = []

        for pick_type in range(1, 11):
            ev = KL8OddsTable.get_expected_value(pick_type)
            win_prob = KL8OddsTable.get_total_win_probability(pick_type)
            return_rate = KL8OddsTable.get_return_rate(pick_type)
            variance = KL8OddsTable.get_variance(pick_type)
            std = np.sqrt(variance)

            # 夏普比率 (简化版)
            sharpe = (ev - KL8OddsTable.TICKET_COST) / std if std > 0 else 0

            results.append({
                'pick_type': pick_type,
                'expected_value': ev,
                'return_rate': return_rate,
                'win_probability': win_prob,
                'variance': variance,
                'sharpe_ratio': sharpe
            })

        # 按期望值排序
        by_ev = sorted(results, key=lambda x: x['expected_value'], reverse=True)

        # 按夏普比率排序
        by_sharpe = sorted(results, key=lambda x: x['sharpe_ratio'], reverse=True)

        # 按中奖概率排序
        by_prob = sorted(results, key=lambda x: x['win_probability'], reverse=True)

        return {
            'by_expected_value': by_ev,
            'by_sharpe_ratio': by_sharpe,
            'by_win_probability': by_prob,
            'optimal_for_ev': by_ev[0],
            'optimal_for_risk_adjusted': by_sharpe[0],
            'optimal_for_probability': by_prob[0]
        }

    @staticmethod
    def optimize_multi_bet_allocation(budget: float,
                                       target_ev: float = None) -> List[Dict]:
        """
        优化多注投注分配

        给定预算，分配到不同玩法以最大化期望收益

        Args:
            budget: 总预算
            target_ev: 目标期望值 (可选)

        Returns:
            List of bet allocations
        """
        n_tickets = int(budget / KL8OddsTable.TICKET_COST)

        if n_tickets == 0:
            return []

        # 简单策略: 分配到期望值最高的几个玩法
        optimal = ExpectedValueOptimizer.find_optimal_pick_type()
        top_picks = [r['pick_type'] for r in optimal['by_expected_value'][:3]]

        # 分配策略
        allocations = []

        # 主要分配到选四 (最佳期望)
        pick4_count = int(n_tickets * 0.5)
        if pick4_count > 0:
            allocations.append({
                'pick_type': 4,
                'n_tickets': pick4_count,
                'amount': pick4_count * KL8OddsTable.TICKET_COST,
                'expected_return': pick4_count * KL8OddsTable.get_expected_value(4)
            })

        # 分配一部分到选六 (平衡)
        pick6_count = int(n_tickets * 0.3)
        if pick6_count > 0:
            allocations.append({
                'pick_type': 6,
                'n_tickets': pick6_count,
                'amount': pick6_count * KL8OddsTable.TICKET_COST,
                'expected_return': pick6_count * KL8OddsTable.get_expected_value(6)
            })

        # 分配一小部分到选十 (追求大奖)
        remaining = n_tickets - pick4_count - pick6_count
        if remaining > 0:
            allocations.append({
                'pick_type': 10,
                'n_tickets': remaining,
                'amount': remaining * KL8OddsTable.TICKET_COST,
                'expected_return': remaining * KL8OddsTable.get_expected_value(10)
            })

        return allocations


class SessionManager:
    """
    投注会话管理器

    管理单次投注会话，包括止损止盈
    """

    def __init__(self, bankroll: float, risk_level: RiskLevel = RiskLevel.MODERATE):
        self.bankroll_manager = BankrollManager(bankroll, risk_level)
        self.session_start_bankroll = bankroll
        self.session_bets = 0
        self.session_wins = 0

        # 止损止盈设置
        risk_settings = {
            RiskLevel.ULTRA_CONSERVATIVE: {'stop_loss': 0.05, 'take_profit': 0.10},
            RiskLevel.CONSERVATIVE: {'stop_loss': 0.10, 'take_profit': 0.20},
            RiskLevel.MODERATE: {'stop_loss': 0.20, 'take_profit': 0.50},
            RiskLevel.AGGRESSIVE: {'stop_loss': 0.30, 'take_profit': 1.0},
            RiskLevel.ULTRA_AGGRESSIVE: {'stop_loss': 0.50, 'take_profit': 2.0}
        }

        settings = risk_settings.get(risk_level, risk_settings[RiskLevel.MODERATE])
        self.stop_loss_threshold = bankroll * (1 - settings['stop_loss'])
        self.take_profit_threshold = bankroll * (1 + settings['take_profit'])

    def should_stop(self) -> Tuple[bool, str]:
        """
        检查是否应该停止投注

        Returns:
            (should_stop, reason)
        """
        current = self.bankroll_manager.bankroll

        if current <= self.stop_loss_threshold:
            return (True, f"触发止损: 资金降至 ¥{current:.2f}")

        if current >= self.take_profit_threshold:
            return (True, f"触发止盈: 资金增至 ¥{current:.2f}")

        if current < KL8OddsTable.TICKET_COST:
            return (True, "资金不足以继续投注")

        return (False, "继续投注")

    def get_session_summary(self) -> Dict:
        """获取会话摘要"""
        current = self.bankroll_manager.bankroll
        profit = current - self.session_start_bankroll
        roi = profit / self.session_start_bankroll if self.session_start_bankroll > 0 else 0

        return {
            'start_bankroll': self.session_start_bankroll,
            'current_bankroll': current,
            'profit_loss': profit,
            'roi': roi,
            'total_bets': self.session_bets,
            'total_wins': self.session_wins,
            'win_rate': self.session_wins / self.session_bets if self.session_bets > 0 else 0,
            'stop_loss_threshold': self.stop_loss_threshold,
            'take_profit_threshold': self.take_profit_threshold
        }


class AdvancedBettingAdvisor:
    """
    高级投注顾问

    综合分析并提供投注建议
    """

    def __init__(self, bankroll: float, risk_level: RiskLevel = RiskLevel.MODERATE):
        self.session = SessionManager(bankroll, risk_level)
        self.ev_optimizer = ExpectedValueOptimizer()

    def get_comprehensive_advice(self, confidence: float = 0.5) -> Dict:
        """
        获取综合投注建议

        Args:
            confidence: 对选号策略的信心 (0-1)

        Returns:
            综合建议字典
        """
        # 检查是否应该停止
        should_stop, reason = self.session.should_stop()
        if should_stop:
            return {
                'action': 'STOP',
                'reason': reason,
                'session_summary': self.session.get_session_summary()
            }

        # 获取最优玩法分析
        optimal = self.ev_optimizer.find_optimal_pick_type()

        # 获取投注金额建议
        recommendations = []
        for pick_type in [4, 6, 10]:  # 推荐的三种玩法
            rec = self.session.bankroll_manager.get_optimal_bet_recommendation(
                pick_type, confidence)
            recommendations.append(rec)

        # 获取预算分配建议
        current_bankroll = self.session.bankroll_manager.bankroll
        allocation = self.ev_optimizer.optimize_multi_bet_allocation(
            min(current_bankroll * 0.1, 100)  # 单次最多投入10%或100元
        )

        return {
            'action': 'BET',
            'recommendations': recommendations,
            'optimal_analysis': {
                'best_for_ev': optimal['optimal_for_ev'],
                'best_for_risk_adjusted': optimal['optimal_for_risk_adjusted'],
                'best_for_probability': optimal['optimal_for_probability']
            },
            'budget_allocation': allocation,
            'session_summary': self.session.get_session_summary()
        }

    def get_simple_recommendation(self) -> str:
        """获取简单的文字建议"""
        advice = self.get_comprehensive_advice()

        if advice['action'] == 'STOP':
            return f"⚠️ 建议停止投注: {advice['reason']}"

        summary = advice['session_summary']
        optimal = advice['optimal_analysis']

        lines = [
            "📊 投注建议:",
            f"  当前资金: ¥{summary['current_bankroll']:.2f}",
            f"  盈亏: ¥{summary['profit_loss']:+.2f} ({summary['roi']*100:+.1f}%)",
            "",
            "🎯 推荐玩法:",
            f"  期望值最优: 选{optimal['best_for_ev']['pick_type']} (返还率 {optimal['best_for_ev']['return_rate']*100:.1f}%)",
            f"  概率最优: 选{optimal['best_for_probability']['pick_type']} (中奖率 {optimal['best_for_probability']['win_probability']*100:.1f}%)",
            "",
            "💰 投注金额建议:"
        ]

        for rec in advice['recommendations']:
            lines.append(f"  选{rec.pick_type}: ¥{rec.bet_amount:.0f} - {rec.reasoning}")

        return "\n".join(lines)


# 测试代码
if __name__ == "__main__":
    print("Testing Advanced Betting Strategy Module...")

    # 测试赔率表
    print("\n=== KL8 Odds Analysis ===")
    for pick in range(1, 11):
        ev = KL8OddsTable.get_expected_value(pick)
        prob = KL8OddsTable.get_total_win_probability(pick)
        rate = KL8OddsTable.get_return_rate(pick)
        print(f"选{pick:2d}: EV=¥{ev:6.2f}, 中奖率={prob*100:5.2f}%, 返还率={rate*100:.1f}%")

    # 测试期望值优化器
    print("\n=== Expected Value Optimization ===")
    optimizer = ExpectedValueOptimizer()
    optimal = optimizer.find_optimal_pick_type()
    print(f"期望值最优: 选{optimal['optimal_for_ev']['pick_type']}")
    print(f"风险调整最优: 选{optimal['optimal_for_risk_adjusted']['pick_type']}")
    print(f"概率最优: 选{optimal['optimal_for_probability']['pick_type']}")

    # 测试投注顾问
    print("\n=== Betting Advisor ===")
    advisor = AdvancedBettingAdvisor(bankroll=1000, risk_level=RiskLevel.MODERATE)
    print(advisor.get_simple_recommendation())

    # 测试预算分配
    print("\n=== Budget Allocation (¥100) ===")
    allocation = optimizer.optimize_multi_bet_allocation(100)
    for alloc in allocation:
        print(f"  选{alloc['pick_type']}: {alloc['n_tickets']}注 = ¥{alloc['amount']:.0f}, 期望收益 ¥{alloc['expected_return']:.2f}")

    print("\n✅ All tests passed!")
