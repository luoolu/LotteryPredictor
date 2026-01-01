"""
Zhihu Strategy Optimizer Module - 知乎策略优化器

基于知乎文章《普通人也能学会的彩票中奖技巧：科学提升概率的5个方法》
实现以下优化策略：
1. ColdHotRatioOptimizer - 冷热号码3:2比例优化
2. OddEvenBalancer - 奇偶平衡过滤器
3. TailDiversifier - 尾数分散优化器
4. ZoneCoverageOptimizer - 区间覆盖优化器
5. RationalBettingAdvisor - 理性投注建议

来源: https://zhuanlan.zhihu.com/p/30101110108
"""

import numpy as np
from typing import Dict, List, Tuple, Set, Optional
from collections import Counter
from dataclasses import dataclass
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class OptimizationResult:
    """优化结果"""
    optimized_numbers: List[int]
    cold_count: int
    hot_count: int
    odd_count: int
    even_count: int
    tail_diversity: float
    zone_coverage: int
    optimization_score: float
    warnings: List[str]


class ColdHotRatioOptimizer:
    """
    冷热号码3:2比例优化器
    
    核心思想：冷号反弹理论 - 遗漏值较高的号码有更高概率出现
    策略：选择约60%冷号 + 40%热号，按遗漏值和频率动态判断
    
    阈值说明：
    - COLD_THRESHOLD: 基于平均遗漏期数动态计算，约为平均值的2倍
    - HOT_THRESHOLD: 近10期出现4次以上视为热号（概率25%的2倍以上）
    """
    
    COLD_THRESHOLD = 10  # 超过10期未出现视为冷号（适应实际数据分布）
    HOT_THRESHOLD = 4    # 近10期出现4次以上视为热号
    
    def __init__(self, all_numbers: np.ndarray):
        """
        Args:
            all_numbers: 历史开奖数据 shape=(n_draws, 20)
        """
        self.all_numbers = all_numbers
        self._compute_cold_hot_status()
    
    def _compute_cold_hot_status(self):
        """计算每个号码的冷热状态"""
        n_draws = len(self.all_numbers)
        
        # 计算当前遗漏值
        self.current_omission = {}
        last_seen = {num: -1 for num in range(1, 81)}
        
        for i, draw in enumerate(self.all_numbers):
            for num in draw:
                last_seen[num] = i
        
        for num in range(1, 81):
            if last_seen[num] >= 0:
                self.current_omission[num] = n_draws - 1 - last_seen[num]
            else:
                self.current_omission[num] = n_draws
        
        # 计算近10期频率
        recent_draws = self.all_numbers[-10:]
        freq_counter = Counter()
        for draw in recent_draws:
            freq_counter.update(draw)
        
        self.recent_frequency = {num: freq_counter.get(num, 0) for num in range(1, 81)}
        
        # 分类冷热号
        self.cold_numbers = [
            num for num in range(1, 81) 
            if self.current_omission[num] >= self.COLD_THRESHOLD
        ]
        self.hot_numbers = [
            num for num in range(1, 81)
            if self.recent_frequency[num] >= self.HOT_THRESHOLD
        ]
        self.neutral_numbers = [
            num for num in range(1, 81)
            if num not in self.cold_numbers and num not in self.hot_numbers
        ]
    
    def optimize(self, candidates: List[int], pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        按3:2比例优化候选号码
        
        Args:
            candidates: 候选号码列表
            pick_count: 最终选择数量
        
        Returns:
            (优化后的号码列表, 分析详情)
        """
        # 计算目标比例: 约60%冷号, 40%热号
        target_cold = int(pick_count * 0.6)
        target_hot = pick_count - target_cold
        
        # 从候选中分离冷热号
        cold_candidates = [n for n in candidates if n in self.cold_numbers]
        hot_candidates = [n for n in candidates if n in self.hot_numbers]
        neutral_candidates = [n for n in candidates if n in self.neutral_numbers]
        
        # 按遗漏值排序冷号（遗漏越大越优先）
        cold_candidates.sort(key=lambda x: self.current_omission[x], reverse=True)
        # 按频率排序热号（频率越高越优先）
        hot_candidates.sort(key=lambda x: self.recent_frequency[x], reverse=True)
        
        result = []
        
        # 选择冷号
        result.extend(cold_candidates[:target_cold])
        
        # 选择热号
        result.extend(hot_candidates[:target_hot])
        
        # 如果不够，用中性号补充
        if len(result) < pick_count:
            remaining = pick_count - len(result)
            available_neutral = [n for n in neutral_candidates if n not in result]
            result.extend(available_neutral[:remaining])
        
        # 如果还不够，从原候选补充
        if len(result) < pick_count:
            remaining = pick_count - len(result)
            available = [n for n in candidates if n not in result]
            result.extend(available[:remaining])
        
        # 统计实际冷热比例
        actual_cold = len([n for n in result if n in self.cold_numbers])
        actual_hot = len([n for n in result if n in self.hot_numbers])
        
        analysis = {
            'target_cold': target_cold,
            'target_hot': target_hot,
            'actual_cold': actual_cold,
            'actual_hot': actual_hot,
            'cold_numbers_selected': [n for n in result if n in self.cold_numbers],
            'hot_numbers_selected': [n for n in result if n in self.hot_numbers],
            'ratio_achieved': f"{actual_cold}:{actual_hot}",
            'total_cold_available': len(self.cold_numbers),
            'total_hot_available': len(self.hot_numbers)
        }
        
        return sorted(result[:pick_count]), analysis


class OddEvenBalancer:
    """
    奇偶平衡过滤器
    
    核心思想：70%的中奖组合奇偶比为3:2或2:3
    策略：过滤不符合理想比例的组合
    """
    
    # 理想奇偶比例 (以5选5为基准)
    IDEAL_RATIOS_5 = [(3, 2), (2, 3)]
    IDEAL_RATIOS_10 = [(6, 4), (5, 5), (4, 6)]
    
    def __init__(self):
        pass
    
    def optimize(self, candidates: List[int], pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        优化候选号码的奇偶比例
        
        Args:
            candidates: 候选号码列表
            pick_count: 最终选择数量
        
        Returns:
            (优化后的号码列表, 分析详情)
        """
        odd_candidates = [n for n in candidates if n % 2 == 1]
        even_candidates = [n for n in candidates if n % 2 == 0]
        
        # 确定目标比例
        if pick_count <= 5:
            target_odd = 3
            target_even = pick_count - target_odd
        elif pick_count <= 10:
            # 目标5:5或6:4
            target_odd = pick_count // 2 + (1 if pick_count % 2 == 1 else 0)
            target_even = pick_count - target_odd
        else:
            # 按比例
            target_odd = int(pick_count * 0.5)
            target_even = pick_count - target_odd
        
        result = []
        
        # 选择奇数
        result.extend(odd_candidates[:target_odd])
        
        # 选择偶数
        result.extend(even_candidates[:target_even])
        
        # 补充不足
        if len(result) < pick_count:
            remaining = pick_count - len(result)
            # 优先从较多的类别补充
            if len(odd_candidates) > len(result):
                available = [n for n in odd_candidates if n not in result]
                result.extend(available[:remaining])
            if len(result) < pick_count:
                remaining = pick_count - len(result)
                available = [n for n in even_candidates if n not in result]
                result.extend(available[:remaining])
        
        actual_odd = len([n for n in result if n % 2 == 1])
        actual_even = len(result) - actual_odd
        
        analysis = {
            'target_odd': target_odd,
            'target_even': target_even,
            'actual_odd': actual_odd,
            'actual_even': actual_even,
            'ratio': f"{actual_odd}:{actual_even}",
            'is_balanced': (actual_odd, actual_even) in self.IDEAL_RATIOS_10 if pick_count == 10 else True
        }
        
        return sorted(result[:pick_count]), analysis


class TailDiversifier:
    """
    尾数分散优化器
    
    核心思想：选择尾数不重复的号码，避免与大众选号重合
    策略：尽量覆盖不同尾数(0-9)
    """
    
    def __init__(self):
        pass
    
    def _get_tail(self, num: int) -> int:
        """获取号码尾数"""
        return num % 10
    
    def optimize(self, candidates: List[int], pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        优化候选号码的尾数分散度
        
        Args:
            candidates: 候选号码列表
            pick_count: 最终选择数量
        
        Returns:
            (优化后的号码列表, 分析详情)
        """
        # 按尾数分组
        by_tail = {t: [] for t in range(10)}
        for num in candidates:
            by_tail[self._get_tail(num)].append(num)
        
        result = []
        used_tails = set()
        
        # 第一轮：每个尾数选一个
        for tail in range(10):
            if len(result) >= pick_count:
                break
            if by_tail[tail]:
                # 选择该尾数中的第一个号码（假设候选已按分数排序）
                result.append(by_tail[tail][0])
                used_tails.add(tail)
        
        # 第二轮：如果不够，允许尾数重复
        if len(result) < pick_count:
            remaining = pick_count - len(result)
            for tail in range(10):
                for num in by_tail[tail][1:]:  # 跳过已选的
                    if num not in result:
                        result.append(num)
                        if len(result) >= pick_count:
                            break
                if len(result) >= pick_count:
                    break
        
        # 计算尾数分散度
        final_tails = [self._get_tail(n) for n in result]
        unique_tails = len(set(final_tails))
        diversity_score = unique_tails / min(pick_count, 10)
        
        tail_distribution = Counter(final_tails)
        
        analysis = {
            'unique_tails': unique_tails,
            'total_numbers': len(result),
            'diversity_score': diversity_score,
            'tail_distribution': dict(tail_distribution),
            'is_diverse': unique_tails >= pick_count * 0.7
        }
        
        return sorted(result[:pick_count]), analysis


class ZoneCoverageOptimizer:
    """
    区间覆盖优化器
    
    核心思想：跨不同区间选号，最大化覆盖
    策略：确保号码分布在多个区间(1-20, 21-40, 41-60, 61-80)
    """
    
    ZONES = [(1, 20), (21, 40), (41, 60), (61, 80)]
    
    def __init__(self):
        pass
    
    def _get_zone(self, num: int) -> int:
        """获取号码所在区间索引"""
        for i, (low, high) in enumerate(self.ZONES):
            if low <= num <= high:
                return i
        return 0
    
    def optimize(self, candidates: List[int], pick_count: int = 10) -> Tuple[List[int], Dict]:
        """
        优化候选号码的区间覆盖
        
        Args:
            candidates: 候选号码列表
            pick_count: 最终选择数量
        
        Returns:
            (优化后的号码列表, 分析详情)
        """
        # 按区间分组
        by_zone = {i: [] for i in range(4)}
        for num in candidates:
            by_zone[self._get_zone(num)].append(num)
        
        # 目标：每个区间选 pick_count/4 个
        target_per_zone = max(1, pick_count // 4)
        
        result = []
        zone_counts = {i: 0 for i in range(4)}
        
        # 第一轮：每个区间选目标数量
        for zone in range(4):
            available = by_zone[zone][:target_per_zone]
            result.extend(available)
            zone_counts[zone] = len(available)
        
        # 第二轮：从有剩余的区间补充
        if len(result) < pick_count:
            for zone in range(4):
                remaining_needed = pick_count - len(result)
                if remaining_needed <= 0:
                    break
                available = [n for n in by_zone[zone] if n not in result]
                to_add = available[:remaining_needed]
                result.extend(to_add)
                zone_counts[zone] += len(to_add)
        
        # 计算覆盖统计
        covered_zones = sum(1 for z in range(4) if zone_counts[z] > 0)
        
        analysis = {
            'zones_covered': covered_zones,
            'total_zones': 4,
            'zone_distribution': {
                f"区间{i+1} ({self.ZONES[i][0]}-{self.ZONES[i][1]})": zone_counts[i]
                for i in range(4)
            },
            'is_well_covered': covered_zones >= 3,
            'coverage_score': covered_zones / 4
        }
        
        return sorted(result[:pick_count]), analysis


class RationalBettingAdvisor:
    """
    理性投注建议器
    
    核心思想：控制投注金额，设置止损机制
    提供：
    - 10%月收入规则
    - 5期未中小奖止损提醒
    - 避免生日号码建议
    """
    
    def __init__(self, consecutive_losses: int = 0):
        """
        Args:
            consecutive_losses: 连续未中奖期数
        """
        self.consecutive_losses = consecutive_losses
    
    def get_advice(self, monthly_budget: float = None) -> Dict:
        """
        获取理性投注建议
        
        Args:
            monthly_budget: 月度预算（可选）
        
        Returns:
            建议字典
        """
        warnings = []
        suggestions = []
        
        # 止损警告
        if self.consecutive_losses >= 5:
            warnings.append("⚠️ 已连续5期以上未中小奖，建议暂停1个月后再投注")
        elif self.consecutive_losses >= 3:
            warnings.append("⚡ 连续3期未中，建议减少投注金额")
        
        # 通用建议
        suggestions.extend([
            "💰 每期投注金额不应超过月收入的10%",
            "🎂 避免使用生日号码（1-31），这些号码中奖后分奖人数更多",
            "📊 保持投注记录，定期评估策略效果",
            "🎯 考虑二等奖（概率1:118万）而非仅追求头奖（1:1772万）"
        ])
        
        # 预算建议
        if monthly_budget:
            suggested_per_draw = monthly_budget * 0.1 / 30  # 假设每天一期
            suggestions.append(f"💵 基于您的月预算，建议每期投注不超过 ¥{suggested_per_draw:.2f}")
        
        return {
            'warnings': warnings,
            'suggestions': suggestions,
            'consecutive_losses': self.consecutive_losses,
            'should_pause': self.consecutive_losses >= 5,
            'risk_level': 'HIGH' if self.consecutive_losses >= 5 else 
                         'MEDIUM' if self.consecutive_losses >= 3 else 'LOW'
        }


class ZhihuStrategyOptimizer:
    """
    知乎策略综合优化器
    
    整合所有知乎文章策略，提供一站式优化
    """
    
    def __init__(self, all_numbers: np.ndarray, consecutive_losses: int = 0):
        """
        Args:
            all_numbers: 历史开奖数据
            consecutive_losses: 连续未中奖期数
        """
        self.all_numbers = all_numbers
        self.cold_hot_optimizer = ColdHotRatioOptimizer(all_numbers)
        self.odd_even_balancer = OddEvenBalancer()
        self.tail_diversifier = TailDiversifier()
        self.zone_coverage_optimizer = ZoneCoverageOptimizer()
        self.betting_advisor = RationalBettingAdvisor(consecutive_losses)
    
    def optimize(self, candidates: List[int], pick_count: int = 10) -> OptimizationResult:
        """
        综合优化号码选择
        
        按顺序应用：
        1. 冷热比例优化
        2. 奇偶平衡
        3. 尾数分散
        4. 区间覆盖
        
        Args:
            candidates: 候选号码列表
            pick_count: 最终选择数量
        
        Returns:
            OptimizationResult 优化结果
        """
        warnings = []
        
        # Step 1: 冷热优化
        step1_result, cold_hot_analysis = self.cold_hot_optimizer.optimize(
            candidates, pick_count
        )
        
        # Step 2: 奇偶平衡（在冷热优化结果基础上）
        step2_result, odd_even_analysis = self.odd_even_balancer.optimize(
            step1_result, pick_count
        )
        
        # Step 3: 尾数分散检查
        _, tail_analysis = self.tail_diversifier.optimize(step2_result, pick_count)
        
        # Step 4: 区间覆盖检查
        final_result, zone_analysis = self.zone_coverage_optimizer.optimize(
            step2_result, pick_count
        )
        
        # 生成警告
        if not odd_even_analysis['is_balanced']:
            warnings.append(f"奇偶比例 {odd_even_analysis['ratio']} 不在理想范围")
        
        if not tail_analysis['is_diverse']:
            warnings.append(f"尾数分散度较低 ({tail_analysis['unique_tails']}/{pick_count})")
        
        if not zone_analysis['is_well_covered']:
            warnings.append(f"区间覆盖不足，仅覆盖 {zone_analysis['zones_covered']}/4 个区间")
        
        # 添加投注建议警告
        betting_advice = self.betting_advisor.get_advice()
        warnings.extend(betting_advice['warnings'])
        
        # 计算综合优化分数
        optimization_score = (
            0.25 * (cold_hot_analysis['actual_cold'] / max(cold_hot_analysis['target_cold'], 1)) +
            0.25 * (1.0 if odd_even_analysis['is_balanced'] else 0.7) +
            0.25 * tail_analysis['diversity_score'] +
            0.25 * zone_analysis['coverage_score']
        )
        
        return OptimizationResult(
            optimized_numbers=final_result,
            cold_count=cold_hot_analysis['actual_cold'],
            hot_count=cold_hot_analysis['actual_hot'],
            odd_count=odd_even_analysis['actual_odd'],
            even_count=odd_even_analysis['actual_even'],
            tail_diversity=tail_analysis['diversity_score'],
            zone_coverage=zone_analysis['zones_covered'],
            optimization_score=optimization_score,
            warnings=warnings
        )
    
    def get_optimization_report(self, candidates: List[int], pick_count: int = 10) -> str:
        """
        生成优化报告文本
        
        Args:
            candidates: 候选号码列表
            pick_count: 最终选择数量
        
        Returns:
            格式化的报告字符串
        """
        result = self.optimize(candidates, pick_count)
        
        report = []
        report.append("=" * 50)
        report.append("知乎策略优化报告")
        report.append("=" * 50)
        report.append(f"\n优化后号码: {result.optimized_numbers}")
        report.append(f"\n冷热比例: {result.cold_count}冷 : {result.hot_count}热")
        report.append(f"奇偶比例: {result.odd_count}奇 : {result.even_count}偶")
        report.append(f"尾数分散度: {result.tail_diversity:.1%}")
        report.append(f"区间覆盖: {result.zone_coverage}/4")
        report.append(f"综合优化分: {result.optimization_score:.2f}")
        
        if result.warnings:
            report.append("\n⚠️ 警告:")
            for w in result.warnings:
                report.append(f"  - {w}")
        
        # 添加投注建议
        betting_advice = self.betting_advisor.get_advice()
        report.append("\n💡 理性投注建议:")
        for s in betting_advice['suggestions'][:3]:
            report.append(f"  {s}")
        
        report.append("=" * 50)
        
        return "\n".join(report)
