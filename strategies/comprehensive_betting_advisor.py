"""
Comprehensive Betting Advisor Module - 综合投注推荐

提供 KL8 快乐8 彩票选一到选十的完整投注建议，综合考虑:
1. 返奖率 (Payout Rate)
2. 中奖概率 (Hit Probability)
3. 期望值 (Expected Value)
4. 风险收益比 (Risk/Reward Ratio)

基于官方奖金表和概率数据分析

Author: LotteryPredictor Team
Date: 2026-01-11
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class PrizeLevel:
    """单个奖级信息"""
    hits: int           # 命中个数
    prize: float        # 奖金 (元)
    probability: float  # 中奖概率


@dataclass
class PickTypeInfo:
    """玩法信息"""
    pick_count: int                    # 选号个数 (1-10)
    prize_levels: List[PrizeLevel]     # 各奖级
    total_win_prob: float              # 综合中奖概率
    expected_value: float              # 期望值 (每2元投入)
    risk_level: str                    # 风险等级 (低/中/高)
    description: str                   # 玩法描述


class KL8PrizeTable:
    """
    KL8 快乐8 官方奖金表
    
    数据来源: 中国福利彩票快乐8游戏规则
    每注投注金额: 2元
    返奖率: 58%
    """
    
    # 每注投注成本
    TICKET_COST = 2.0
    
    # 总返奖率
    PAYOUT_RATE = 0.58
    
    def __init__(self):
        self._init_prize_tables()
    
    def _init_prize_tables(self):
        """初始化各玩法奖金表"""
        
        # 选一: 中1个得4.5元
        self.pick_1 = PickTypeInfo(
            pick_count=1,
            prize_levels=[
                PrizeLevel(hits=1, prize=4.5, probability=0.25),
            ],
            total_win_prob=0.25,
            expected_value=1.125,  # 4.5 * 0.25 = 1.125
            risk_level="极低",
            description="最简单的玩法，25%中奖率，收益稳定但较低"
        )
        
        # 选二: 中2个得19元
        self.pick_2 = PickTypeInfo(
            pick_count=2,
            prize_levels=[
                PrizeLevel(hits=2, prize=19, probability=0.0601),
            ],
            total_win_prob=0.0601,
            expected_value=1.142,  # 19 * 0.0601 = 1.142
            risk_level="低",
            description="中奖概率最低的玩法，但单注奖金较高"
        )
        
        # 选三: 中3得53元，中2得3元
        self.pick_3 = PickTypeInfo(
            pick_count=3,
            prize_levels=[
                PrizeLevel(hits=3, prize=53, probability=0.0139),
                PrizeLevel(hits=2, prize=3, probability=0.1387),
            ],
            total_win_prob=0.1526,
            expected_value=1.153,  # 53*0.0139 + 3*0.1387 = 0.737 + 0.416 = 1.153
            risk_level="低",
            description="两个奖级，平衡风险与收益"
        )
        
        # 选四: 中4得100元，中3得5元，中2得3元
        self.pick_4 = PickTypeInfo(
            pick_count=4,
            prize_levels=[
                PrizeLevel(hits=4, prize=100, probability=0.0031),
                PrizeLevel(hits=3, prize=5, probability=0.0432),
                PrizeLevel(hits=2, prize=3, probability=0.2126),
            ],
            total_win_prob=0.2589,
            expected_value=1.164,  # 100*0.0031 + 5*0.0432 + 3*0.2126 = 0.31 + 0.216 + 0.638 = 1.164
            risk_level="低",
            description="🏆 最高中奖概率玩法 (25.9%)，性价比最高"
        )
        
        # 选五: 中5得1000元，中4得20元，中3得3元
        self.pick_5 = PickTypeInfo(
            pick_count=5,
            prize_levels=[
                PrizeLevel(hits=5, prize=1000, probability=0.00065),
                PrizeLevel(hits=4, prize=20, probability=0.0121),
                PrizeLevel(hits=3, prize=3, probability=0.0839),
            ],
            total_win_prob=0.0967,
            expected_value=1.144,  # 1000*0.00065 + 20*0.0121 + 3*0.0839 = 0.65 + 0.242 + 0.252 = 1.144
            risk_level="中",
            description="中等风险，追求千元大奖"
        )
        
        # 选六: 中6得3000元，中5得30元，中4得10元，中3得3元
        self.pick_6 = PickTypeInfo(
            pick_count=6,
            prize_levels=[
                PrizeLevel(hits=6, prize=3000, probability=0.00013),
                PrizeLevel(hits=5, prize=30, probability=0.0031),
                PrizeLevel(hits=4, prize=10, probability=0.0285),
                PrizeLevel(hits=3, prize=3, probability=0.1298),
            ],
            total_win_prob=0.1615,
            expected_value=1.163,  # 3000*0.00013 + 30*0.0031 + 10*0.0285 + 3*0.1298 = 0.39 + 0.093 + 0.285 + 0.389 = 1.157
            risk_level="中",
            description="多奖级平衡型玩法"
        )
        
        # 选七: 中7得10000元，中6得288元，中5得28元，中4得4元，中0得2元
        self.pick_7 = PickTypeInfo(
            pick_count=7,
            prize_levels=[
                PrizeLevel(hits=7, prize=10000, probability=0.000024),
                PrizeLevel(hits=6, prize=288, probability=0.00073),
                PrizeLevel(hits=5, prize=28, probability=0.0090),
                PrizeLevel(hits=4, prize=4, probability=0.0570),
                PrizeLevel(hits=0, prize=2, probability=0.1165),  # 选零保本
            ],
            total_win_prob=0.1833,
            expected_value=1.158,
            risk_level="中",
            description="含选零保本，万元大奖之选"
        )
        
        # 选八: 中8得50000元，中7得800元，中6得88元，中5得10元，中4得3元，中0得2元
        self.pick_8 = PickTypeInfo(
            pick_count=8,
            prize_levels=[
                PrizeLevel(hits=8, prize=50000, probability=0.0000043),
                PrizeLevel(hits=7, prize=800, probability=0.00016),
                PrizeLevel(hits=6, prize=88, probability=0.0026),
                PrizeLevel(hits=5, prize=10, probability=0.0215),
                PrizeLevel(hits=4, prize=3, probability=0.0943),
                PrizeLevel(hits=0, prize=2, probability=0.0716),  # 选零保本
            ],
            total_win_prob=0.1906,
            expected_value=1.160,
            risk_level="中高",
            description="含选零保本，五万大奖冲刺"
        )
        
        # 选九: 中9得30万，中8得2000元，中7得200元，中6得20元，中5得5元，中4得3元，中0得2元
        self.pick_9 = PickTypeInfo(
            pick_count=9,
            prize_levels=[
                PrizeLevel(hits=9, prize=300000, probability=0.0000007),
                PrizeLevel(hits=8, prize=2000, probability=0.00003),
                PrizeLevel(hits=7, prize=200, probability=0.0006),
                PrizeLevel(hits=6, prize=20, probability=0.0065),
                PrizeLevel(hits=5, prize=5, probability=0.0416),
                PrizeLevel(hits=4, prize=3, probability=0.16),
                PrizeLevel(hits=0, prize=2, probability=0.0074),  # 选零保本
            ],
            total_win_prob=0.2168,
            expected_value=1.157,
            risk_level="高",
            description="含选零保本，30万大奖追逐"
        )
        
        # 选十: 中10得500万(浮动)，中9得8000元，中8得800元，中7得80元，中6得5元，中5得3元，中0得2元
        self.pick_10 = PickTypeInfo(
            pick_count=10,
            prize_levels=[
                PrizeLevel(hits=10, prize=5000000, probability=0.000000112),
                PrizeLevel(hits=9, prize=8000, probability=0.000006),
                PrizeLevel(hits=8, prize=800, probability=0.00014),
                PrizeLevel(hits=7, prize=80, probability=0.0018),
                PrizeLevel(hits=6, prize=5, probability=0.0148),
                PrizeLevel(hits=5, prize=3, probability=0.0821),
                PrizeLevel(hits=0, prize=2, probability=0.0122),  # 选零保本
            ],
            total_win_prob=0.1110,
            expected_value=1.159,
            risk_level="极高",
            description="🎯 500万最高大奖，含选零保本"
        )
    
    def get_pick_type(self, n: int) -> Optional[PickTypeInfo]:
        """获取选N玩法信息"""
        pick_map = {
            1: self.pick_1, 2: self.pick_2, 3: self.pick_3,
            4: self.pick_4, 5: self.pick_5, 6: self.pick_6,
            7: self.pick_7, 8: self.pick_8, 9: self.pick_9,
            10: self.pick_10
        }
        return pick_map.get(n)
    
    def get_all_pick_types(self) -> Dict[int, PickTypeInfo]:
        """获取所有玩法信息"""
        return {
            1: self.pick_1, 2: self.pick_2, 3: self.pick_3,
            4: self.pick_4, 5: self.pick_5, 6: self.pick_6,
            7: self.pick_7, 8: self.pick_8, 9: self.pick_9,
            10: self.pick_10
        }


class ComprehensiveBettingAdvisor:
    """
    综合投注顾问
    
    整合多种策略，为选一到选十提供完整的投注建议
    """
    
    def __init__(self, data_processor=None):
        """
        初始化投注顾问
        
        Args:
            data_processor: 数据处理器，用于获取历史数据
        """
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        # 初始化奖金表
        self.prize_table = KL8PrizeTable()
        
        # 初始化子策略 (尝试加载已有策略)
        self._init_sub_strategies()
    
    def _init_sub_strategies(self):
        """初始化子策略"""
        try:
            from strategies.jackpot_strategy import OverdueJackpotStrategy, ShortTermJackpotStrategy
            self.overdue_strategy = OverdueJackpotStrategy(self.data_processor)
            self.short_term_strategy = ShortTermJackpotStrategy(self.data_processor)
            self.has_strategies = True
        except Exception as e:
            self.has_strategies = False
        
        try:
            from strategies.statistics_17500 import Statistics17500Analyzer
            self.stats_17500 = Statistics17500Analyzer(self.df)
            self.has_stats_17500 = True
        except Exception:
            self.has_stats_17500 = False
    
    def get_pick_n_recommendations(self, n: int, top_count: int = None) -> Dict:
        """
        获取选N玩法的推荐号码
        
        Args:
            n: 玩法类型 (1-10)
            top_count: 返回的候选号码数量 (用于复式投注参考)
        
        Returns:
            包含推荐号码和分析的字典
        """
        if n < 1 or n > 10:
            return {'error': f'无效玩法: 选{n}'}
        
        if top_count is None:
            top_count = n + 4  # 默认多提供几个备选
        
        pick_info = self.prize_table.get_pick_type(n)
        
        # 获取候选号码
        candidates = self._get_scored_candidates()
        
        # 按得分排序取前N个作为主推荐
        sorted_nums = sorted(candidates.keys(), key=lambda x: candidates[x], reverse=True)
        primary = sorted_nums[:n]
        backup = sorted_nums[n:top_count]
        
        # 分析推荐号码
        analysis = self._analyze_selection(primary, n)
        
        return {
            'pick_type': n,
            'pick_info': pick_info,
            'primary_numbers': sorted(primary),
            'backup_numbers': sorted(backup),
            'analysis': analysis,
            'scores': {num: round(candidates[num], 3) for num in sorted_nums[:top_count]}
        }
    
    def _get_scored_candidates(self) -> Dict[int, float]:
        """获取所有号码的综合评分"""
        scores = {n: 0.0 for n in range(1, 81)}
        
        # Factor 1: 超期策略 (权重 0.35)
        if self.has_strategies:
            try:
                overdue_rec, _ = self.overdue_strategy.get_jackpot_recommendation(20)
                for i, num in enumerate(overdue_rec):
                    scores[num] += 0.35 * (1 - i * 0.04)  # 排名越靠前得分越高
            except Exception:
                pass
        
        # Factor 2: 短期热号 (权重 0.25)
        if self.has_strategies:
            try:
                short_rec, _ = self.short_term_strategy.get_short_term_recommendation(5, 20)
                for i, num in enumerate(short_rec):
                    scores[num] += 0.25 * (1 - i * 0.04)
            except Exception:
                pass
        
        # Factor 3: 欲出几率 (权重 0.25)
        if self.has_stats_17500:
            try:
                exp_nums = self.stats_17500.get_top_expectation_numbers(20)
                for i, num in enumerate(exp_nums):
                    scores[num] += 0.25 * (1 - i * 0.04)
            except Exception:
                pass
        
        # Factor 4: 近期频率 (权重 0.15)
        try:
            recent_30 = self.all_numbers[-30:]
            from collections import Counter
            freq = Counter()
            for draw in recent_30:
                freq.update(draw)
            max_freq = max(freq.values()) if freq else 1
            for num in range(1, 81):
                scores[num] += 0.15 * (freq.get(num, 0) / max_freq)
        except Exception:
            pass
        
        return scores
    
    def _analyze_selection(self, numbers: List[int], pick_type: int) -> Dict:
        """分析选号组合"""
        numbers = sorted(numbers)
        
        # 基础统计
        sum_value = sum(numbers)
        odd_count = sum(1 for n in numbers if n % 2 == 1)
        even_count = len(numbers) - odd_count
        
        # 区间分布
        zones = [0, 0, 0, 0]
        for n in numbers:
            zones[(n - 1) // 20] += 1
        
        # 尾数分布
        tails = [n % 10 for n in numbers]
        unique_tails = len(set(tails))
        
        # 获取玩法信息
        pick_info = self.prize_table.get_pick_type(pick_type)
        
        # 风险评估
        risk_score = self._calculate_risk_score(numbers, pick_type)
        
        return {
            'sum_value': sum_value,
            'odd_even_ratio': f'{odd_count}:{even_count}',
            'zone_distribution': zones,
            'unique_tails': unique_tails,
            'win_probability': pick_info.total_win_prob if pick_info else 0,
            'expected_value': pick_info.expected_value if pick_info else 0,
            'risk_level': pick_info.risk_level if pick_info else 'unknown',
            'risk_score': risk_score
        }
    
    def _calculate_risk_score(self, numbers: List[int], pick_type: int) -> float:
        """
        计算风险评分 (0-1, 越高风险越大)
        """
        base_risk = {
            1: 0.1, 2: 0.2, 3: 0.25, 4: 0.2, 5: 0.4,
            6: 0.5, 7: 0.55, 8: 0.65, 9: 0.75, 10: 0.9
        }.get(pick_type, 0.5)
        
        # 号码集中度增加风险
        if len(numbers) >= 3:
            span = max(numbers) - min(numbers)
            concentration_penalty = max(0, 0.1 - span / 80 * 0.1)
            base_risk += concentration_penalty
        
        return min(1.0, round(base_risk, 2))
    
    def get_all_recommendations(self) -> Dict[int, Dict]:
        """获取所有玩法的推荐"""
        recommendations = {}
        for n in range(1, 11):
            recommendations[n] = self.get_pick_n_recommendations(n)
        return recommendations
    
    def get_optimal_betting_scheme(self) -> Dict:
        """
        获取最优投注方案
        
        综合考虑中奖概率、期望值和风险，推荐不同风险偏好的方案
        """
        all_rec = self.get_all_recommendations()
        
        # 方案1: 保守型 - 选四 (最高中奖率)
        conservative_pick = 4
        conservative = all_rec[conservative_pick]
        
        # 方案2: 平衡型 - 选七 (含保本，万元大奖)
        balanced_pick = 7
        balanced = all_rec[balanced_pick]
        
        # 方案3: 激进型 - 选十 (500万大奖)
        aggressive_pick = 10
        aggressive = all_rec[aggressive_pick]
        
        # 方案4: 极简型 - 选一 (最稳定)
        simple_pick = 1
        simple = all_rec[simple_pick]
        
        return {
            'conservative': {
                'name': '🛡️ 保守型 (选四)',
                'pick_type': conservative_pick,
                'numbers': conservative['primary_numbers'],
                'win_prob': f"{conservative['pick_info'].total_win_prob * 100:.1f}%",
                'max_prize': '100元',
                'description': '中奖概率最高 (25.9%)，稳定获利之选',
                'recommended_budget': '每期10-20元'
            },
            'balanced': {
                'name': '⚖️ 平衡型 (选七)',
                'pick_type': balanced_pick,
                'numbers': balanced['primary_numbers'],
                'win_prob': f"{balanced['pick_info'].total_win_prob * 100:.1f}%",
                'max_prize': '10,000元',
                'description': '含选零保本，万元大奖与稳定性兼顾',
                'recommended_budget': '每期4-10元'
            },
            'aggressive': {
                'name': '🎯 激进型 (选十)',
                'pick_type': aggressive_pick,
                'numbers': aggressive['primary_numbers'],
                'win_prob': f"{aggressive['pick_info'].total_win_prob * 100:.1f}%",
                'max_prize': '500万元',
                'description': '追逐头奖，含选零保本降低损失',
                'recommended_budget': '每期2-4元'
            },
            'simple': {
                'name': '🎲 极简型 (选一)',
                'pick_type': simple_pick,
                'numbers': simple['primary_numbers'],
                'win_prob': f"{simple['pick_info'].total_win_prob * 100:.1f}%",
                'max_prize': '4.5元',
                'description': '最简单直接，25%中奖率',
                'recommended_budget': '随意'
            }
        }
    
    def format_comprehensive_report(self) -> str:
        """生成完整的综合投注报告"""
        lines = []
        lines.append("## 🎰 综合投注推荐 (选一至选十)\n")
        lines.append("> 综合考虑返奖率、命中率、期望值的完整投注策略\n")
        
        # 玩法概览表
        lines.append("### 📊 玩法概览\n")
        lines.append("| 玩法 | 综合中奖率 | 最高奖金 | 期望值 | 风险等级 | 推荐度 |")
        lines.append("|------|-----------|----------|--------|----------|--------|")
        
        pick_types = self.prize_table.get_all_pick_types()
        
        # 根据性价比排序
        sorted_types = sorted(
            pick_types.items(),
            key=lambda x: x[1].total_win_prob * x[1].expected_value,
            reverse=True
        )
        
        for n, info in sorted_types:
            max_prize = info.prize_levels[0].prize
            if max_prize >= 1000000:
                prize_str = f"{max_prize/10000:.0f}万"
            elif max_prize >= 1000:
                prize_str = f"{max_prize:.0f}元"
            else:
                prize_str = f"{max_prize:.1f}元"
            
            # 推荐度 (基于期望值和中奖概率)
            score = info.total_win_prob * info.expected_value
            if score > 0.25:
                recommend = "⭐⭐⭐⭐⭐"
            elif score > 0.20:
                recommend = "⭐⭐⭐⭐"
            elif score > 0.15:
                recommend = "⭐⭐⭐"
            elif score > 0.10:
                recommend = "⭐⭐"
            else:
                recommend = "⭐"
            
            lines.append(
                f"| 选{n} | {info.total_win_prob*100:.1f}% | {prize_str} | "
                f"{info.expected_value:.2f} | {info.risk_level} | {recommend} |"
            )
        
        lines.append("")
        
        # 获取所有推荐
        all_rec = self.get_all_recommendations()
        
        # 各玩法详细推荐
        lines.append("### 🎯 各玩法推荐号码\n")
        
        for n in range(1, 11):
            rec = all_rec[n]
            info = rec['pick_info']
            primary = rec['primary_numbers']
            backup = rec['backup_numbers']
            analysis = rec['analysis']
            
            lines.append(f"#### 选{n} - {info.description}\n")
            lines.append(f"**主推荐**: `{primary}`\n")
            if backup:
                lines.append(f"**备选号**: `{backup}`\n")
            lines.append(f"- 中奖概率: {info.total_win_prob*100:.2f}%")
            lines.append(f"- 期望回报: {info.expected_value:.3f}元/2元投入")
            lines.append(f"- 奇偶比: {analysis['odd_even_ratio']}")
            lines.append(f"- 尾数覆盖: {analysis['unique_tails']}个\n")
        
        # 最优方案推荐
        lines.append("### 🏆 最优投注方案\n")
        optimal = self.get_optimal_betting_scheme()
        
        for scheme_type, scheme in optimal.items():
            lines.append(f"#### {scheme['name']}\n")
            lines.append(f"**推荐号码**: `{scheme['numbers']}`\n")
            lines.append(f"- 综合中奖率: {scheme['win_prob']}")
            lines.append(f"- 最高奖金: {scheme['max_prize']}")
            lines.append(f"- 建议预算: {scheme['recommended_budget']}")
            lines.append(f"- {scheme['description']}\n")
        
        # 理性投注提醒
        lines.append("### ⚠️ 理性投注提醒\n")
        lines.append("1. **返奖率**: 快乐8总返奖率为58%，长期投注必然亏损")
        lines.append("2. **期望值**: 所有玩法期望值均小于投注成本 (每2元回报约1.15元)")
        lines.append("3. **选四最优**: 从中奖概率角度，选四是性价比最高的玩法 (25.9%中奖率)")
        lines.append('4. **保本机制**: 选七至选十含"选零"保本，全不中也能收回本金')
        lines.append("5. **预算控制**: 建议每月投注不超过可支配收入的5%\n")
        
        return "\n".join(lines)


if __name__ == "__main__":
    # 测试
    advisor = ComprehensiveBettingAdvisor()
    
    print("=" * 60)
    print("KL8 综合投注顾问测试")
    print("=" * 60)
    
    # 测试单个玩法
    for n in [1, 4, 7, 10]:
        rec = advisor.get_pick_n_recommendations(n)
        print(f"\n选{n} 推荐: {rec['primary_numbers']}")
        print(f"  中奖概率: {rec['pick_info'].total_win_prob*100:.2f}%")
    
    # 测试最优方案
    print("\n" + "=" * 60)
    print("最优投注方案:")
    optimal = advisor.get_optimal_betting_scheme()
    for scheme_type, scheme in optimal.items():
        print(f"  {scheme['name']}: {scheme['numbers']} ({scheme['win_prob']})")
    
    # 生成报告
    print("\n" + "=" * 60)
    print(advisor.format_comprehensive_report())
