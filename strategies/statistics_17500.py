"""
17500.cn 统计分析方法模块 (Statistics 17500 Analyzer)

基于 17500.cn 网站的 KL8 预测方法实现，包含：
1. 欲出几率 (Expectation Probability) - 当前遗漏 / 平均遗漏
2. 热号欲出得分 (Hot Number Expectation Score) - 频率 + 遗漏
3. 同尾组合分析 (Same Tail Grouping) - 按尾数分组预测
4. 投资价值 (Investment Value) - 评估投注性价比
5. 连出号追踪 (Consecutive Appearance) - 追踪连续出现的号码

Reference: https://www.17500.cn/tool/kl8-yc.html, kl8-hot.html
"""

import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass
import config


@dataclass
class ExpectationNumber:
    """欲出号码信息"""
    number: int
    current_omission: int
    average_omission: float
    expectation_probability: float  # 欲出几率 = current / average
    is_overdue: bool  # > 1.0
    is_critical: bool  # > 2.0


@dataclass
class HotExpectationNumber:
    """热号欲出信息"""
    number: int
    frequency: int  # 近N期频率
    current_omission: int
    hot_expectation_score: float  # frequency + omission
    category: str  # 'hot', 'warm', 'cold'


@dataclass
class TailGroup:
    """尾数组信息"""
    tail: int  # 0-9
    numbers: List[int]  # 8个号码
    recent_appearances: int  # 近期出现次数
    omission: int  # 当前遗漏
    is_cold: bool  # 冷门尾数
    explosion_probability: float  # 爆发概率


class Statistics17500Analyzer:
    """
    17500.cn 统计分析方法集成
    
    实现 17500.cn 网站上的核心 KL8 预测方法。
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        初始化分析器
        
        Args:
            df: 包含开奖数据的 DataFrame，需要有 k01-k20 列
        """
        self.df = df
        self.number_columns = [f'k{i:02d}' for i in range(1, 21)]
        
        # 提取所有开奖号码列表
        self.all_numbers = []
        for idx, row in self.df.iterrows():
            numbers = [int(row[col]) for col in self.number_columns if pd.notna(row[col])]
            self.all_numbers.append(numbers)
        
        # 预计算统计数据
        self._compute_base_statistics()
    
    def _compute_base_statistics(self):
        """预计算基础统计数据"""
        self.total_draws = len(self.all_numbers)
        
        # 每个号码的出现次数
        self.appearances = Counter()
        for draw in self.all_numbers:
            self.appearances.update(draw)
        
        # 每个号码的当前遗漏
        self.current_omissions = {}
        for num in range(1, 81):
            omission = 0
            for i in range(len(self.all_numbers) - 1, -1, -1):
                if num in self.all_numbers[i]:
                    break
                omission += 1
            self.current_omissions[num] = omission
        
        # 每个号码的平均遗漏
        self.average_omissions = {}
        for num in range(1, 81):
            if self.appearances[num] > 0:
                self.average_omissions[num] = self.total_draws / self.appearances[num]
            else:
                self.average_omissions[num] = float('inf')
        
        # 尾数分组 (0-9)
        self.tail_groups = {i: [n for n in range(1, 81) if n % 10 == i] for i in range(10)}
        # 特殊处理尾数0: 10, 20, 30, 40, 50, 60, 70, 80
        self.tail_groups[0] = [10, 20, 30, 40, 50, 60, 70, 80]
    
    # ========== 核心方法 1: 欲出几率 ==========
    
    def calculate_expectation_probability(self) -> List[ExpectationNumber]:
        """
        计算所有号码的欲出几率
        
        公式: 欲出几率 = 当前遗漏 / 平均遗漏
        - 欲出几率 > 1.0: 号码过期，应该出现
        - 欲出几率 > 2.0: 严重过期，高概率即将出现
        
        Returns:
            按欲出几率降序排列的号码列表
        """
        results = []
        
        for num in range(1, 81):
            current = self.current_omissions[num]
            average = self.average_omissions[num]
            
            if average > 0 and average != float('inf'):
                prob = current / average
            else:
                prob = 0.0
            
            results.append(ExpectationNumber(
                number=num,
                current_omission=current,
                average_omission=round(average, 2),
                expectation_probability=round(prob, 3),
                is_overdue=(prob > 1.0),
                is_critical=(prob > 2.0)
            ))
        
        # 按欲出几率降序排列
        results.sort(key=lambda x: x.expectation_probability, reverse=True)
        return results
    
    def get_top_expectation_numbers(self, top_n: int = 10) -> List[int]:
        """获取欲出几率最高的N个号码"""
        all_exp = self.calculate_expectation_probability()
        return [x.number for x in all_exp[:top_n]]
    
    # ========== 核心方法 2: 热号欲出得分 ==========
    
    def calculate_hot_expectation_score(self, lookback: int = 30) -> List[HotExpectationNumber]:
        """
        计算热号欲出得分
        
        公式: 热号欲出得分 = 频率 + 当前遗漏
        
        这个指标综合考虑了号码的历史热度和当前遗漏，
        高分号码是那些历史频繁但最近未出现的号码。
        
        Args:
            lookback: 计算频率的回溯期数
            
        Returns:
            按热号欲出得分降序排列的号码列表
        """
        # 计算近N期频率
        recent_draws = self.all_numbers[-lookback:]
        frequency = Counter()
        for draw in recent_draws:
            frequency.update(draw)
        
        results = []
        
        for num in range(1, 81):
            freq = frequency[num]
            omission = self.current_omissions[num]
            score = freq + omission
            
            # 分类
            if freq >= lookback * 0.4:  # 出现率 >= 40%
                category = 'hot'
            elif freq >= lookback * 0.2:  # 出现率 >= 20%
                category = 'warm'
            else:
                category = 'cold'
            
            results.append(HotExpectationNumber(
                number=num,
                frequency=freq,
                current_omission=omission,
                hot_expectation_score=score,
                category=category
            ))
        
        # 按得分降序排列
        results.sort(key=lambda x: x.hot_expectation_score, reverse=True)
        return results
    
    def get_top_hot_expectation_numbers(self, top_n: int = 10, lookback: int = 30) -> List[int]:
        """获取热号欲出得分最高的N个号码"""
        all_scores = self.calculate_hot_expectation_score(lookback)
        return [x.number for x in all_scores[:top_n]]
    
    # ========== 核心方法 3: 同尾组合分析 ==========
    
    def analyze_same_tail_groups(self, lookback: int = 10) -> List[TailGroup]:
        """
        同尾组合分析
        
        将80个号码按尾数分为10组（每组8个号码），
        分析各尾数组的出现规律，预测可能爆发的尾数。
        
        - 尾数0: 10, 20, 30, 40, 50, 60, 70, 80
        - 尾数1: 1, 11, 21, 31, 41, 51, 61, 71
        - ...
        - 尾数9: 9, 19, 29, 39, 49, 59, 69, 79
        
        Args:
            lookback: 分析的回溯期数
            
        Returns:
            按爆发概率降序排列的尾数组列表
        """
        recent_draws = self.all_numbers[-lookback:]
        
        results = []
        
        for tail in range(10):
            numbers = self.tail_groups[tail]
            
            # 统计该尾数组在近期的出现次数
            appearances = 0
            last_appearance_idx = -1
            
            for i, draw in enumerate(recent_draws):
                for num in numbers:
                    if num in draw:
                        appearances += 1
                        last_appearance_idx = i
            
            # 当前遗漏（从最近一期开始）
            omission = 0
            for i in range(len(recent_draws) - 1, -1, -1):
                found = any(num in recent_draws[i] for num in numbers)
                if found:
                    break
                omission += 1
            
            # 判断是否冷门（近期出现次数很少）
            # 理论上每期应该有 20 * 0.1 = 2 个该尾数的号码
            expected = lookback * 2
            is_cold = appearances < expected * 0.5
            
            # 爆发概率：冷门尾数更可能爆发
            if is_cold and omission >= 3:
                explosion_prob = min(1.0, (omission / 3) * 0.5 + (1 - appearances / expected) * 0.5)
            else:
                explosion_prob = max(0.0, 1 - appearances / expected) * 0.3
            
            results.append(TailGroup(
                tail=tail,
                numbers=numbers,
                recent_appearances=appearances,
                omission=omission,
                is_cold=is_cold,
                explosion_probability=round(explosion_prob, 3)
            ))
        
        # 按爆发概率降序排列
        results.sort(key=lambda x: x.explosion_probability, reverse=True)
        return results
    
    def get_explosion_tail_numbers(self, top_tails: int = 3) -> List[int]:
        """
        获取可能爆发的尾数中的推荐号码
        
        Args:
            top_tails: 选择前N个可能爆发的尾数
            
        Returns:
            推荐号码列表
        """
        tail_groups = self.analyze_same_tail_groups()
        recommended = []
        
        for tg in tail_groups[:top_tails]:
            # 从该尾数组中选择遗漏较高的号码
            tail_nums = tg.numbers
            num_omissions = [(n, self.current_omissions[n]) for n in tail_nums]
            num_omissions.sort(key=lambda x: x[1], reverse=True)
            # 取遗漏最高的2-3个
            recommended.extend([n for n, _ in num_omissions[:3]])
        
        return recommended
    
    # ========== 核心方法 4: 投资价值 ==========
    
    def calculate_investment_value(self) -> Dict[int, float]:
        """
        计算每个号码的投资价值
        
        公式: 投资价值 = 当前遗漏 / (总期数 / 理论概率)
        
        理论概率: 每期20个号码从80个中选出，每个号码概率 = 20/80 = 0.25
        
        投资价值 > 1.0 表示该号码的遗漏已超过理论预期，
        具有较高的"投资价值"。
        
        Returns:
            {号码: 投资价值} 字典
        """
        theoretical_prob = 20 / 80  # 0.25
        expected_period = 1 / theoretical_prob  # 4 期应该出现一次
        
        values = {}
        for num in range(1, 81):
            current = self.current_omissions[num]
            value = current / expected_period
            values[num] = round(value, 3)
        
        return values
    
    def get_high_investment_value_numbers(self, top_n: int = 10) -> List[Tuple[int, float]]:
        """获取投资价值最高的N个号码"""
        values = self.calculate_investment_value()
        sorted_values = sorted(values.items(), key=lambda x: x[1], reverse=True)
        return sorted_values[:top_n]
    
    # ========== 核心方法 5: 连出号追踪 ==========
    
    def track_consecutive_appearances(self, min_streak: int = 2) -> Dict[int, int]:
        """
        追踪连续出现的号码
        
        识别在近期连续多期出现的号码，这些号码有更高的重复概率。
        
        Args:
            min_streak: 最小连续期数
            
        Returns:
            {号码: 连续出现期数} 字典，仅包含满足条件的号码
        """
        streaks = {}
        
        for num in range(1, 81):
            streak = 0
            for i in range(len(self.all_numbers) - 1, -1, -1):
                if num in self.all_numbers[i]:
                    streak += 1
                else:
                    break
            
            if streak >= min_streak:
                streaks[num] = streak
        
        return streaks
    
    def get_consecutive_numbers(self, min_streak: int = 2) -> List[int]:
        """获取连续出现的号码列表"""
        streaks = self.track_consecutive_appearances(min_streak)
        return sorted(streaks.keys(), key=lambda x: streaks[x], reverse=True)
    
    # ========== 综合分析 ==========
    
    def get_comprehensive_17500_analysis(self) -> Dict:
        """
        获取 17500.cn 方法的综合分析结果
        
        Returns:
            包含所有分析结果的字典
        """
        # 欲出几率分析
        exp_probs = self.calculate_expectation_probability()
        
        # 热号欲出分析
        hot_exp = self.calculate_hot_expectation_score(lookback=30)
        
        # 同尾组合分析
        tail_groups = self.analyze_same_tail_groups(lookback=10)
        
        # 投资价值分析
        investment = self.get_high_investment_value_numbers(top_n=10)
        
        # 连出号追踪
        consecutive = self.track_consecutive_appearances(min_streak=2)
        
        # 综合推荐号码（多策略交集）
        exp_top = set(self.get_top_expectation_numbers(top_n=15))
        hot_top = set(self.get_top_hot_expectation_numbers(top_n=15))
        inv_top = set([n for n, _ in investment])
        
        # 交集优先
        intersection_2 = (exp_top & hot_top) | (exp_top & inv_top) | (hot_top & inv_top)
        
        return {
            'expectation_probability': {
                'top_10': [(x.number, x.expectation_probability) for x in exp_probs[:10]],
                # Include full details for display purposes
                'top_10_details': [
                    {'number': x.number, 'probability': x.expectation_probability,
                     'current_omission': x.current_omission, 'average_omission': x.average_omission}
                    for x in exp_probs[:10]
                ],
                'critical_numbers': [x.number for x in exp_probs if x.is_critical],
                'overdue_numbers': [x.number for x in exp_probs if x.is_overdue and not x.is_critical]
            },
            'hot_expectation': {
                'top_10': [(x.number, x.hot_expectation_score) for x in hot_exp[:10]],
                'hot_category': [x.number for x in hot_exp if x.category == 'hot'][:10],
                'warm_category': [x.number for x in hot_exp if x.category == 'warm'][:10]
            },
            'same_tail_groups': {
                'cold_tails': [(tg.tail, tg.explosion_probability) for tg in tail_groups if tg.is_cold],
                'explosion_candidates': self.get_explosion_tail_numbers(top_tails=3),
                'tail_distribution': {tg.tail: tg.recent_appearances for tg in tail_groups}
            },
            'investment_value': {
                'top_10': investment,
                'high_value_count': sum(1 for _, v in investment if v > 1.0)
            },
            'consecutive_numbers': consecutive,
            'multi_strategy_intersection': sorted(list(intersection_2))
        }
    
    # ========== 回测验证 ==========
    
    def backtest(self, test_periods: int = 50) -> Dict:
        """
        回测 17500.cn 方法的有效性
        
        Args:
            test_periods: 测试期数
            
        Returns:
            包含各方法命中率的字典
        """
        if len(self.all_numbers) < test_periods + 30:
            test_periods = len(self.all_numbers) - 30
        
        exp_hits = []
        hot_hits = []
        tail_hits = []
        
        for i in range(test_periods):
            idx = len(self.all_numbers) - test_periods + i
            actual_draw = set(self.all_numbers[idx])
            
            # 使用历史数据创建临时分析器
            temp_df = self.df.iloc[:idx].copy()
            temp_analyzer = Statistics17500Analyzer(temp_df)
            
            # 欲出几率 Top 10 命中率
            exp_top = set(temp_analyzer.get_top_expectation_numbers(top_n=10))
            exp_hits.append(len(exp_top & actual_draw))
            
            # 热号欲出 Top 10 命中率
            hot_top = set(temp_analyzer.get_top_hot_expectation_numbers(top_n=10))
            hot_hits.append(len(hot_top & actual_draw))
            
            # 同尾爆发命中率
            tail_nums = set(temp_analyzer.get_explosion_tail_numbers(top_tails=3))
            tail_hits.append(len(tail_nums & actual_draw))
        
        # 随机基线: 10个号码命中20个中奖号的期望 = 10 * 20 / 80 = 2.5
        baseline = 2.5
        
        return {
            'test_periods': test_periods,
            'expectation_hit_rate': {
                'avg_hits': round(np.mean(exp_hits), 2),
                'max_hits': max(exp_hits),
                'baseline': baseline,
                'improvement': round(np.mean(exp_hits) - baseline, 2)
            },
            'hot_expectation_hit_rate': {
                'avg_hits': round(np.mean(hot_hits), 2),
                'max_hits': max(hot_hits),
                'baseline': baseline,
                'improvement': round(np.mean(hot_hits) - baseline, 2)
            },
            'tail_explosion_hit_rate': {
                'avg_hits': round(np.mean(tail_hits), 2),
                'max_hits': max(tail_hits),
                'baseline': baseline * 0.9,  # 稍低基线，因为选择更少号码
                'improvement': round(np.mean(tail_hits) - baseline * 0.9, 2)
            }
        }
