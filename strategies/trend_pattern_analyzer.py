"""
Trend Pattern Analyzer Module - 17500.cn 走势图方法集成

实现以下高价值分析方法:
1. TrendPatternAnalyzer - 升平降趋势分析
2. SpecialNumberAnalyzer - 对子号/对望号分析
3. MeanTailAnalyzer - 均值尾分析
4. RowColumnAnalyzer - 行列分布分析
5. TensDigitAnalyzer - 字头分析

Author: LotteryPredictor Team
Date: 2026-01-02
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter
from dataclasses import dataclass
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class TrendResult:
    """升平降趋势结果"""
    rises: int          # 升的数量
    flats: int          # 平的数量  
    falls: int          # 降的数量
    trend_pattern: str  # 如 "升升降平升..."
    momentum: float     # 动量评分 (-1 to 1)


@dataclass
class SpecialNumberResult:
    """特殊号码分析结果"""
    twin_numbers: List[int]        # 对子号
    mirror_numbers: List[int]      # 对望号
    twin_hit_rate: float           # 对子号命中率
    mirror_hit_rate: float         # 对望号命中率
    hot_twins: List[int]           # 热门对子号
    hot_mirrors: List[int]         # 热门对望号


class TrendPatternAnalyzer:
    """
    升平降趋势分析器 (Rise/Fall/Flat Trend Analyzer)
    
    分析每期开奖号码中每个排序位置相对于上期的变化趋势:
    - 升 (Rise): 本期号码 > 上期同位置号码
    - 平 (Flat): 本期号码 = 上期同位置号码
    - 降 (Fall): 本期号码 < 上期同位置号码
    
    基于 17500.cn 升平降走势图方法
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        self._compute_trends()
    
    def _compute_trends(self):
        """预计算所有期次的升平降趋势"""
        n_draws = len(self.all_draws)
        # 存储每期每个位置的趋势 (1=升, 0=平, -1=降)
        self.position_trends = np.zeros((n_draws - 1, 20), dtype=int)
        
        for i in range(1, n_draws):
            current = np.sort(self.all_draws[i])
            previous = np.sort(self.all_draws[i-1])
            
            for pos in range(20):
                if current[pos] > previous[pos]:
                    self.position_trends[i-1, pos] = 1   # 升
                elif current[pos] < previous[pos]:
                    self.position_trends[i-1, pos] = -1  # 降
                # else 平 (0)
    
    def analyze_recent_trends(self, lookback: int = 30) -> Dict:
        """
        分析近期升平降趋势
        
        Returns:
            包含趋势统计和预测的字典
        """
        recent = self.position_trends[-lookback:]
        
        # 统计总体趋势
        total_rises = np.sum(recent == 1)
        total_flats = np.sum(recent == 0)
        total_falls = np.sum(recent == -1)
        
        # 计算每个位置的趋势倾向
        position_bias = {}
        for pos in range(20):
            pos_trends = recent[:, pos]
            rises = np.sum(pos_trends == 1)
            flats = np.sum(pos_trends == 0)
            falls = np.sum(pos_trends == -1)
            
            # 趋势动量: 正值表示上升趋势，负值表示下降趋势
            momentum = (rises - falls) / lookback
            
            # 预测下一期趋势 (基于惯性)
            last_trend = pos_trends[-1] if len(pos_trends) > 0 else 0
            
            position_bias[pos + 1] = {
                'rises': int(rises),
                'flats': int(flats),
                'falls': int(falls),
                'momentum': round(momentum, 3),
                'last_trend': int(last_trend),
                'predicted': 'rise' if momentum > 0.2 else ('fall' if momentum < -0.2 else 'neutral')
            }
        
        # 识别连续趋势模式
        streak_positions = self._find_trend_streaks(recent)
        
        return {
            'summary': {
                'total_rises': int(total_rises),
                'total_flats': int(total_flats),
                'total_falls': int(total_falls),
                'overall_momentum': round((total_rises - total_falls) / (lookback * 20), 3)
            },
            'position_analysis': position_bias,
            'streak_positions': streak_positions
        }
    
    def _find_trend_streaks(self, trends: np.ndarray) -> Dict:
        """找出具有连续趋势的位置"""
        streaks = {}
        
        for pos in range(20):
            pos_trends = trends[:, pos]
            
            # 检查最近连续相同趋势
            current_streak = 1
            last = pos_trends[-1]
            
            for i in range(len(pos_trends) - 2, -1, -1):
                if pos_trends[i] == last:
                    current_streak += 1
                else:
                    break
            
            if current_streak >= 3:  # 3期以上连续
                trend_name = 'rise' if last == 1 else ('fall' if last == -1 else 'flat')
                streaks[pos + 1] = {
                    'streak_length': current_streak,
                    'trend': trend_name
                }
        
        return streaks
    
    def get_trend_based_candidates(self) -> Dict[str, List[int]]:
        """
        基于趋势分析获取候选号码
        
        Returns:
            分类的候选号码列表
        """
        analysis = self.analyze_recent_trends(30)
        
        # 上升趋势位置倾向选择较大号码
        # 下降趋势位置倾向选择较小号码
        
        rising_positions = []
        falling_positions = []
        
        for pos, data in analysis['position_analysis'].items():
            if data['predicted'] == 'rise':
                rising_positions.append(pos)
            elif data['predicted'] == 'fall':
                falling_positions.append(pos)
        
        # 获取最近一期的排序号码
        last_draw = np.sort(self.all_draws[-1])
        
        candidates = {
            'trend_favor_high': [],  # 趋势偏向高位
            'trend_favor_low': [],   # 趋势偏向低位
            'streak_break_candidates': []  # 连续趋势可能反转的候选
        }
        
        # 基于上升趋势位置，推荐比当前位置号码大的候选
        for pos in rising_positions:
            current_num = last_draw[pos - 1]
            # 推荐比当前大5-15的号码
            for offset in range(5, 16):
                candidate = current_num + offset
                if 1 <= candidate <= 80:
                    candidates['trend_favor_high'].append(candidate)
        
        # 基于下降趋势位置，推荐比当前位置号码小的候选
        for pos in falling_positions:
            current_num = last_draw[pos - 1]
            for offset in range(5, 16):
                candidate = current_num - offset
                if 1 <= candidate <= 80:
                    candidates['trend_favor_low'].append(candidate)
        
        # 去重并限制数量
        candidates['trend_favor_high'] = list(set(candidates['trend_favor_high']))[:20]
        candidates['trend_favor_low'] = list(set(candidates['trend_favor_low']))[:20]
        
        return candidates


class SpecialNumberAnalyzer:
    """
    对子号/对望号分析器 (Twin/Mirror Number Analyzer)
    
    分析特殊号码类型的出现规律:
    - 对子号 (Twin): 11, 22, 33, 44, 55, 66, 77 (十位=个位)
    - 对望号 (Mirror): 18, 27, 36, 45, 54, 63, 72, 81 (十位+个位=9), KL8中有效: 18,27,36,45
    
    基于 17500.cn 对子号分布图/对望分布图
    """
    
    # KL8 中的对子号 (1-80范围内)
    TWIN_NUMBERS = [11, 22, 33, 44, 55, 66, 77]
    
    # KL8 中的对望号 (两位数字之和为9, 1-80范围内)  
    MIRROR_NUMBERS = [18, 27, 36, 45, 54, 63, 72]
    
    # 非对非望号码
    NON_SPECIAL = [n for n in range(1, 81) 
                   if n not in [11, 22, 33, 44, 55, 66, 77, 18, 27, 36, 45, 54, 63, 72]]
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        self._compute_special_stats()
    
    def _compute_special_stats(self):
        """预计算特殊号码统计"""
        n_draws = len(self.all_draws)
        
        # 统计每种特殊号码的出现次数
        self.twin_counts = Counter()
        self.mirror_counts = Counter()
        self.twin_per_draw = []  # 每期对子号数量
        self.mirror_per_draw = []  # 每期对望号数量
        
        for draw in self.all_draws:
            draw_set = set(draw)
            
            # 统计对子号
            twin_in_draw = draw_set.intersection(self.TWIN_NUMBERS)
            self.twin_per_draw.append(len(twin_in_draw))
            for num in twin_in_draw:
                self.twin_counts[num] += 1
            
            # 统计对望号
            mirror_in_draw = draw_set.intersection(self.MIRROR_NUMBERS)
            self.mirror_per_draw.append(len(mirror_in_draw))
            for num in mirror_in_draw:
                self.mirror_counts[num] += 1
    
    def analyze_special_numbers(self, lookback: int = 50) -> SpecialNumberResult:
        """
        分析特殊号码出现规律
        
        Returns:
            SpecialNumberResult 包含分析结果
        """
        recent_draws = self.all_draws[-lookback:]
        
        # 近期统计
        recent_twin_counts = Counter()
        recent_mirror_counts = Counter()
        
        for draw in recent_draws:
            draw_set = set(draw)
            for num in draw_set.intersection(self.TWIN_NUMBERS):
                recent_twin_counts[num] += 1
            for num in draw_set.intersection(self.MIRROR_NUMBERS):
                recent_mirror_counts[num] += 1
        
        # 计算命中率 (每期平均出现几个)
        twin_hit_rate = sum(self.twin_per_draw[-lookback:]) / lookback
        mirror_hit_rate = sum(self.mirror_per_draw[-lookback:]) / lookback
        
        # 热门特殊号码
        hot_twins = [num for num, _ in recent_twin_counts.most_common(3)]
        hot_mirrors = [num for num, _ in recent_mirror_counts.most_common(2)]
        
        return SpecialNumberResult(
            twin_numbers=self.TWIN_NUMBERS,
            mirror_numbers=self.MIRROR_NUMBERS,
            twin_hit_rate=round(twin_hit_rate, 2),
            mirror_hit_rate=round(mirror_hit_rate, 2),
            hot_twins=hot_twins,
            hot_mirrors=hot_mirrors
        )
    
    def get_omission_stats(self) -> Dict:
        """获取特殊号码的遗漏统计"""
        last_draw = set(self.all_draws[-1])
        
        omission = {}
        
        # 对子号遗漏
        for num in self.TWIN_NUMBERS:
            count = 0
            for draw in reversed(self.all_draws):
                if num in draw:
                    break
                count += 1
            omission[num] = count
        
        # 对望号遗漏
        for num in self.MIRROR_NUMBERS:
            count = 0
            for draw in reversed(self.all_draws):
                if num in draw:
                    break
                count += 1
            omission[num] = count
        
        return {
            'twin_omission': {k: v for k, v in omission.items() if k in self.TWIN_NUMBERS},
            'mirror_omission': {k: v for k, v in omission.items() if k in self.MIRROR_NUMBERS},
            'overdue_twins': [k for k, v in omission.items() if k in self.TWIN_NUMBERS and v >= 5],
            'overdue_mirrors': [k for k, v in omission.items() if k in self.MIRROR_NUMBERS and v >= 8]
        }
    
    def get_special_candidates(self) -> Dict[str, List[int]]:
        """
        获取推荐的特殊号码
        
        基于遗漏值和热度综合评估
        """
        analysis = self.analyze_special_numbers(50)
        omission = self.get_omission_stats()
        
        candidates = {
            'recommended_twins': [],
            'recommended_mirrors': [],
            'avoid_twins': [],  # 刚出现的，短期内不推荐
        }
        
        # 推荐遗漏值较高的对子号
        candidates['recommended_twins'] = omission['overdue_twins'][:3]
        if not candidates['recommended_twins']:
            # 如果没有高遗漏的，选择热门的
            candidates['recommended_twins'] = analysis.hot_twins[:2]
        
        # 推荐遗漏值较高的对望号
        candidates['recommended_mirrors'] = omission['overdue_mirrors'][:2]
        if not candidates['recommended_mirrors']:
            candidates['recommended_mirrors'] = analysis.hot_mirrors[:1]
        
        # 刚出现的不推荐
        candidates['avoid_twins'] = [k for k, v in omission['twin_omission'].items() if v == 0]
        
        return candidates


class MeanTailAnalyzer:
    """
    均值尾分析器 (Mean Tail Analyzer)
    
    分析每期20个号码平均值的尾数趋势:
    均值 = sum(20个号码) / 20
    均值尾 = 均值 % 10 (取个位数)
    
    基于 17500.cn 均值尾走势图
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        self._compute_mean_tails()
    
    def _compute_mean_tails(self):
        """预计算所有期次的均值尾"""
        self.mean_values = []
        self.mean_tails = []
        
        for draw in self.all_draws:
            mean_val = np.mean(draw)
            self.mean_values.append(mean_val)
            self.mean_tails.append(int(mean_val) % 10)
    
    def analyze_mean_tail(self, lookback: int = 30) -> Dict:
        """
        分析均值尾趋势
        
        Returns:
            包含均值尾统计和预测的字典
        """
        recent_tails = self.mean_tails[-lookback:]
        recent_means = self.mean_values[-lookback:]
        
        # 尾数分布
        tail_counts = Counter(recent_tails)
        
        # 冷热尾数
        hot_tails = [t for t, _ in tail_counts.most_common(3)]
        cold_tails = [t for t in range(10) if tail_counts[t] <= lookback // 15]
        
        # 趋势分析
        mean_trend = 'rising' if recent_means[-1] > np.mean(recent_means) else 'falling'
        
        # 连续相同尾数
        streak = 1
        last_tail = recent_tails[-1]
        for i in range(len(recent_tails) - 2, -1, -1):
            if recent_tails[i] == last_tail:
                streak += 1
            else:
                break
        
        return {
            'current_mean': round(recent_means[-1], 2),
            'current_tail': recent_tails[-1],
            'tail_distribution': dict(tail_counts),
            'hot_tails': hot_tails,
            'cold_tails': cold_tails,
            'mean_trend': mean_trend,
            'tail_streak': streak,
            'avg_mean': round(np.mean(recent_means), 2)
        }
    
    def get_tail_based_candidates(self) -> Dict:
        """
        基于均值尾分析获取候选号码评分
        
        如果均值尾偏高(5-9)，可能下期偏低
        如果均值尾偏低(0-4)，可能下期偏高
        """
        analysis = self.analyze_mean_tail(30)
        
        # 基于当前均值预测下期范围倾向
        candidates = {
            'predicted_mean_range': '',
            'favor_high': False,
            'favor_low': False
        }
        
        current_mean = analysis['current_mean']
        avg_mean = analysis['avg_mean']
        
        if current_mean > avg_mean + 2:
            candidates['predicted_mean_range'] = 'likely_lower'
            candidates['favor_low'] = True
        elif current_mean < avg_mean - 2:
            candidates['predicted_mean_range'] = 'likely_higher'
            candidates['favor_high'] = True
        else:
            candidates['predicted_mean_range'] = 'neutral'
        
        return candidates


class SumSpanTailAnalyzer:
    """
    和跨和尾/差尾分析器 (Sum-Span Tail Analyzer)
    
    分析复合指标:
    - 和跨和尾: (和值尾 + 跨度尾) % 10
    - 和跨差尾: abs(和值尾 - 跨度尾)
    
    基于 17500.cn 和跨和尾/和跨差尾走势图
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
        self._compute_tails()
    
    def _compute_tails(self):
        """预计算所有复合尾数"""
        self.sum_tails = []
        self.span_tails = []
        self.sum_span_add_tails = []
        self.sum_span_diff_tails = []
        
        for draw in self.all_draws:
            sorted_draw = np.sort(draw)
            sum_val = np.sum(draw)
            span_val = sorted_draw[-1] - sorted_draw[0]
            
            sum_tail = sum_val % 10
            span_tail = span_val % 10
            
            self.sum_tails.append(sum_tail)
            self.span_tails.append(span_tail)
            self.sum_span_add_tails.append((sum_tail + span_tail) % 10)
            self.sum_span_diff_tails.append(abs(sum_tail - span_tail))
    
    def analyze_compound_tails(self, lookback: int = 30) -> Dict:
        """分析复合尾数"""
        return {
            'sum_tail': {
                'current': self.sum_tails[-1],
                'distribution': dict(Counter(self.sum_tails[-lookback:])),
                'hot': Counter(self.sum_tails[-lookback:]).most_common(3)
            },
            'span_tail': {
                'current': self.span_tails[-1],
                'distribution': dict(Counter(self.span_tails[-lookback:])),
                'hot': Counter(self.span_tails[-lookback:]).most_common(3)
            },
            'sum_span_add_tail': {
                'current': self.sum_span_add_tails[-1],
                'distribution': dict(Counter(self.sum_span_add_tails[-lookback:])),
                'hot': Counter(self.sum_span_add_tails[-lookback:]).most_common(3)
            },
            'sum_span_diff_tail': {
                'current': self.sum_span_diff_tails[-1],
                'distribution': dict(Counter(self.sum_span_diff_tails[-lookback:])),
                'hot': Counter(self.sum_span_diff_tails[-lookback:]).most_common(3)
            }
        }


class TensDigitAnalyzer:
    """
    字头分析器 (Tens Digit / Header Analyzer)
    
    分析号码的十位数字(0-7)分布:
    字头0: 1-9
    字头1: 10-19
    ...
    字头7: 70-79
    字头8: 80 (仅1个号码)
    
    基于 17500.cn 字头走势图
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
    
    def _get_tens_digit(self, num: int) -> int:
        """获取号码的字头 (十位数字)"""
        if num < 10:
            return 0
        return num // 10
    
    def analyze_tens_digits(self, lookback: int = 30) -> Dict:
        """分析字头分布"""
        recent = self.all_draws[-lookback:]
        
        # 统计每个字头的出现频率
        digit_counts = Counter()
        digit_per_draw = {d: [] for d in range(9)}  # 0-8
        
        for draw in recent:
            draw_digits = Counter()
            for num in draw:
                d = self._get_tens_digit(num)
                digit_counts[d] += 1
                draw_digits[d] += 1
            
            for d in range(9):
                digit_per_draw[d].append(draw_digits.get(d, 0))
        
        # 计算期望值和偏差
        # 理论期望: 字头0-6各9个号码, 字头7有10个(70-79), 字头8有1个(80)
        expected = {0: 9, 1: 10, 2: 10, 3: 10, 4: 10, 5: 10, 6: 10, 7: 10, 8: 1}
        total_pool = 80
        
        analysis = {}
        for d in range(9):
            count = digit_counts[d]
            # 期望每期命中数 = 20 * (该字头号码数/80)
            expected_per_draw = 20 * expected[d] / total_pool
            actual_per_draw = count / lookback
            
            analysis[d] = {
                'total_hits': count,
                'avg_per_draw': round(actual_per_draw, 2),
                'expected_per_draw': round(expected_per_draw, 2),
                'deviation': round(actual_per_draw - expected_per_draw, 2),
                'is_hot': actual_per_draw > expected_per_draw * 1.15,
                'is_cold': actual_per_draw < expected_per_draw * 0.85
            }
        
        hot_digits = [d for d, v in analysis.items() if v['is_hot']]
        cold_digits = [d for d, v in analysis.items() if v['is_cold']]
        
        return {
            'digit_analysis': analysis,
            'hot_digits': hot_digits,
            'cold_digits': cold_digits
        }
    
    def get_digit_based_candidates(self) -> Dict:
        """获取基于字头分析的候选号码"""
        analysis = self.analyze_tens_digits(30)
        
        candidates = {
            'favor_digits': analysis['cold_digits'],  # 冷字头可能回暖
            'avoid_digits': [],  # 过热字头
            'recommended_numbers': []
        }
        
        # 推荐冷字头的号码
        for d in analysis['cold_digits'][:2]:
            start = d * 10 if d > 0 else 1
            end = min((d + 1) * 10, 80)
            candidates['recommended_numbers'].extend(range(start, end + 1))
        
        return candidates


class TailBigSmallAnalyzer:
    """
    尾数大小分析器 (Tail Big/Small Analyzer)
    
    分析尾数(0-9)的大小分布:
    - 小尾: 0, 1, 2, 3, 4
    - 大尾: 5, 6, 7, 8, 9
    
    基于 17500.cn 尾数大小走势图
    """
    
    SMALL_TAILS = {0, 1, 2, 3, 4}
    BIG_TAILS = {5, 6, 7, 8, 9}
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.all_draws = df[config.NUMBER_COLUMNS].values
    
    def analyze_tail_size(self, lookback: int = 30) -> Dict:
        """分析尾数大小分布"""
        recent = self.all_draws[-lookback:]
        
        small_counts = []
        big_counts = []
        ratios = []
        
        for draw in recent:
            small = sum(1 for num in draw if num % 10 in self.SMALL_TAILS)
            big = 20 - small
            small_counts.append(small)
            big_counts.append(big)
            ratios.append(f"{small}:{big}")
        
        # 理论上应该是10:10平衡
        avg_small = np.mean(small_counts)
        avg_big = np.mean(big_counts)
        
        # 趋势判断
        recent_small = np.mean(small_counts[-5:])
        trend = 'small_hot' if recent_small > 10.5 else ('big_hot' if recent_small < 9.5 else 'balanced')
        
        return {
            'avg_small': round(avg_small, 2),
            'avg_big': round(avg_big, 2),
            'current_ratio': ratios[-1],
            'trend': trend,
            'small_streak': self._count_streak(small_counts, lambda x: x > 10),
            'big_streak': self._count_streak(small_counts, lambda x: x < 10)
        }
    
    def _count_streak(self, counts: List[int], condition) -> int:
        """计算连续满足条件的期数"""
        streak = 0
        for c in reversed(counts):
            if condition(c):
                streak += 1
            else:
                break
        return streak


# =============================================================================
# Integrated Analyzer
# =============================================================================

class TrendPatternIntegrator:
    """
    趋势分析集成器 - 整合所有17500.cn走势图分析方法
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        
        # 初始化所有分析器
        self.trend_analyzer = TrendPatternAnalyzer(df)
        self.special_analyzer = SpecialNumberAnalyzer(df)
        self.mean_tail_analyzer = MeanTailAnalyzer(df)
        self.sum_span_analyzer = SumSpanTailAnalyzer(df)
        self.tens_digit_analyzer = TensDigitAnalyzer(df)
        self.tail_size_analyzer = TailBigSmallAnalyzer(df)
    
    def get_comprehensive_trend_analysis(self) -> Dict:
        """获取综合趋势分析"""
        return {
            'trend_patterns': self.trend_analyzer.analyze_recent_trends(30),
            'special_numbers': self.special_analyzer.analyze_special_numbers(50).__dict__,
            'special_omission': self.special_analyzer.get_omission_stats(),
            'mean_tail': self.mean_tail_analyzer.analyze_mean_tail(30),
            'compound_tails': self.sum_span_analyzer.analyze_compound_tails(30),
            'tens_digit': self.tens_digit_analyzer.analyze_tens_digits(30),
            'tail_size': self.tail_size_analyzer.analyze_tail_size(30)
        }
    
    def get_trend_candidates(self) -> Dict:
        """获取趋势分析候选号码"""
        return {
            'trend_based': self.trend_analyzer.get_trend_based_candidates(),
            'special_numbers': self.special_analyzer.get_special_candidates(),
            'mean_tail': self.mean_tail_analyzer.get_tail_based_candidates(),
            'tens_digit': self.tens_digit_analyzer.get_digit_based_candidates()
        }
    
    def format_trend_report(self) -> str:
        """生成趋势分析报告"""
        analysis = self.get_comprehensive_trend_analysis()
        candidates = self.get_trend_candidates()
        
        report = []
        report.append("## 17500.cn 走势图分析\n")
        
        # 升平降趋势
        trend = analysis['trend_patterns']
        report.append("### 升平降趋势分析")
        report.append(f"- 总体动量: {trend['summary']['overall_momentum']}")
        report.append(f"- 升/平/降: {trend['summary']['total_rises']}/{trend['summary']['total_flats']}/{trend['summary']['total_falls']}")
        
        if trend['streak_positions']:
            report.append(f"- 连续趋势位置: {trend['streak_positions']}")
        report.append("")
        
        # 特殊号码
        special = analysis['special_numbers']
        omission = analysis['special_omission']
        report.append("### 对子号/对望号分析")
        report.append(f"- 对子号命中率: {special['twin_hit_rate']}/期")
        report.append(f"- 对望号命中率: {special['mirror_hit_rate']}/期")
        report.append(f"- 热门对子号: {special['hot_twins']}")
        report.append(f"- 超期对子号: {omission['overdue_twins']}")
        report.append(f"- 推荐对子号: {candidates['special_numbers']['recommended_twins']}")
        report.append("")
        
        # 均值尾
        mean_tail = analysis['mean_tail']
        report.append("### 均值尾分析")
        report.append(f"- 当前均值: {mean_tail['current_mean']} (尾数: {mean_tail['current_tail']})")
        report.append(f"- 热门尾数: {mean_tail['hot_tails']}")
        report.append(f"- 均值趋势: {mean_tail['mean_trend']}")
        report.append("")
        
        # 字头分析
        tens = analysis['tens_digit']
        report.append("### 字头分析")
        report.append(f"- 热门字头: {tens['hot_digits']}")
        report.append(f"- 冷门字头: {tens['cold_digits']}")
        report.append("")
        
        # 尾数大小
        tail_size = analysis['tail_size']
        report.append("### 尾数大小分析")
        report.append(f"- 当前比例: {tail_size['current_ratio']} (小:大)")
        report.append(f"- 趋势: {tail_size['trend']}")
        
        return "\n".join(report)
