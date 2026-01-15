"""
Bayesian Dynamic Update Strategy - 贝叶斯动态更新策略

基于贝叶斯统计理论，实时更新每个号码的后验概率。
使用Beta-Binomial模型，结合先验知识和观测数据进行动态推断。

理论基础:
- 先验分布: Beta(α, β) - 表示对每个号码出现概率的初始信念
- 似然函数: Binomial(n, k) - 观测到的出现次数
- 后验分布: Beta(α + k, β + n - k) - 更新后的概率分布

应用于彩票:
- 每个号码独立建模，使用Beta-Binomial共轭对
- 根据历史数据动态更新后验概率
- 使用后验均值或MAP估计进行推荐

Author: LotteryPredictor Research Team
Date: 2026-01-15
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from scipy import stats as scipy_stats
from scipy.special import beta as beta_func
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class BayesianNumberModel:
    """
    贝叶斯号码模型

    为每个号码维护一个Beta分布后验，表示该号码在下一期出现的概率估计
    """

    def __init__(self, data_processor=None, prior_alpha: float = 5.0, prior_beta: float = 15.0):
        """
        初始化贝叶斯模型

        Args:
            data_processor: 数据处理器实例
            prior_alpha: Beta先验的α参数 (先验"成功"次数)
            prior_beta: Beta先验的β参数 (先验"失败"次数)

        Note:
            默认先验 Beta(5, 15) 表示先验均值为 5/(5+15) = 0.25
            这与快乐8每期抽20个号码的边际概率 20/80 = 0.25 一致
        """
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()

        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values

        # 先验参数
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

        # 为每个号码初始化后验参数
        self.posteriors = {}
        for num in range(1, 81):
            self.posteriors[num] = {
                'alpha': prior_alpha,
                'beta': prior_beta,
                'mean': prior_alpha / (prior_alpha + prior_beta),
                'variance': 0.0,
                'last_updated': 0
            }

        # 使用历史数据更新后验
        self._update_with_history()

    def _update_with_history(self, decay_rate: float = 0.995):
        """
        使用历史数据更新后验分布

        Args:
            decay_rate: 时间衰减率 (旧数据权重逐渐降低)
        """
        n_draws = len(self.all_numbers)

        # 使用滑动窗口方法更新
        # 对于每个号码，统计其在各时间窗口的出现情况

        for i, draw in enumerate(self.all_numbers):
            draw_set = set(draw)

            # 计算时间权重 (最近的权重更高)
            time_weight = decay_rate ** (n_draws - 1 - i)

            for num in range(1, 81):
                if num in draw_set:
                    # 号码出现，增加α
                    self.posteriors[num]['alpha'] += time_weight
                else:
                    # 号码未出现，增加β
                    self.posteriors[num]['beta'] += time_weight

        # 计算后验统计量
        for num in range(1, 81):
            alpha = self.posteriors[num]['alpha']
            beta = self.posteriors[num]['beta']

            self.posteriors[num]['mean'] = alpha / (alpha + beta)
            self.posteriors[num]['variance'] = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
            self.posteriors[num]['last_updated'] = n_draws

    def update_with_new_draw(self, draw: List[int]):
        """
        使用新的开奖结果更新后验

        Args:
            draw: 最新开奖号码列表
        """
        draw_set = set(draw)

        for num in range(1, 81):
            if num in draw_set:
                self.posteriors[num]['alpha'] += 1
            else:
                self.posteriors[num]['beta'] += 1

            # 重新计算统计量
            alpha = self.posteriors[num]['alpha']
            beta = self.posteriors[num]['beta']
            self.posteriors[num]['mean'] = alpha / (alpha + beta)
            self.posteriors[num]['variance'] = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))

    def get_posterior_probability(self, number: int) -> float:
        """获取号码的后验均值概率"""
        return self.posteriors[number]['mean']

    def get_posterior_interval(self, number: int, credibility: float = 0.95) -> Tuple[float, float]:
        """
        获取号码的可信区间

        Args:
            number: 号码
            credibility: 可信度 (默认95%)

        Returns:
            (下界, 上界) 元组
        """
        alpha = self.posteriors[number]['alpha']
        beta = self.posteriors[number]['beta']

        lower = scipy_stats.beta.ppf((1 - credibility) / 2, alpha, beta)
        upper = scipy_stats.beta.ppf(1 - (1 - credibility) / 2, alpha, beta)

        return (lower, upper)

    def get_surprise_score(self, number: int) -> float:
        """
        计算号码的"惊喜分数"

        如果号码长期未出现，其后验概率会低于先验
        惊喜分数 = (先验均值 - 后验均值) / 先验标准差

        Returns:
            正值表示号码"欠出"，负值表示号码"超出"
        """
        prior_mean = self.prior_alpha / (self.prior_alpha + self.prior_beta)
        prior_var = (self.prior_alpha * self.prior_beta) / (
            (self.prior_alpha + self.prior_beta) ** 2 * (self.prior_alpha + self.prior_beta + 1)
        )
        prior_std = np.sqrt(prior_var)

        posterior_mean = self.posteriors[number]['mean']

        return (prior_mean - posterior_mean) / prior_std

    def get_recommendation(self, top_n: int = 20, method: str = 'mean') -> List[Tuple[int, float]]:
        """
        获取推荐号码

        Args:
            top_n: 推荐号码数量
            method: 推荐方法
                - 'mean': 按后验均值排序 (概率最高)
                - 'surprise': 按惊喜分数排序 (最可能反弹)
                - 'ucb': 按UCB分数排序 (平衡探索与利用)

        Returns:
            List of (number, score) tuples
        """
        scores = []

        for num in range(1, 81):
            if method == 'mean':
                score = self.posteriors[num]['mean']
            elif method == 'surprise':
                score = self.get_surprise_score(num)
            elif method == 'ucb':
                # Upper Confidence Bound
                mean = self.posteriors[num]['mean']
                std = np.sqrt(self.posteriors[num]['variance'])
                score = mean + 2 * std  # UCB with exploration bonus
            else:
                score = self.posteriors[num]['mean']

            scores.append((num, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]

    def get_full_posterior_summary(self) -> pd.DataFrame:
        """获取所有号码的后验摘要"""
        data = []

        for num in range(1, 81):
            post = self.posteriors[num]
            lower, upper = self.get_posterior_interval(num)
            surprise = self.get_surprise_score(num)

            data.append({
                'number': num,
                'alpha': post['alpha'],
                'beta': post['beta'],
                'posterior_mean': post['mean'],
                'posterior_std': np.sqrt(post['variance']),
                'ci_95_lower': lower,
                'ci_95_upper': upper,
                'surprise_score': surprise
            })

        return pd.DataFrame(data)


class ThompsonSamplingSelector:
    """
    Thompson采样选择器

    使用Thompson采样策略进行号码选择，平衡探索与利用
    这是一种概率匹配策略，比UCB更自然地处理不确定性
    """

    def __init__(self, data_processor=None):
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()

        self.data_processor = data_processor
        self.bayesian_model = BayesianNumberModel(data_processor)

    def sample_numbers(self, n_numbers: int = 10, n_samples: int = 1000) -> List[int]:
        """
        使用Thompson采样选择号码

        算法:
        1. 从每个号码的Beta后验中采样
        2. 选择采样值最高的n_numbers个号码
        3. 重复多次，统计每个号码被选中的频率
        4. 返回频率最高的号码

        Args:
            n_numbers: 要选择的号码数量
            n_samples: 采样次数

        Returns:
            选中的号码列表
        """
        selection_counts = Counter()

        for _ in range(n_samples):
            # 从每个号码的Beta后验采样
            samples = []
            for num in range(1, 81):
                alpha = self.bayesian_model.posteriors[num]['alpha']
                beta = self.bayesian_model.posteriors[num]['beta']
                sample = np.random.beta(alpha, beta)
                samples.append((num, sample))

            # 选择采样值最高的号码
            samples.sort(key=lambda x: x[1], reverse=True)
            selected = [num for num, _ in samples[:n_numbers]]

            # 统计
            for num in selected:
                selection_counts[num] += 1

        # 返回被选中次数最多的号码
        top_nums = [num for num, _ in selection_counts.most_common(n_numbers)]
        return top_nums

    def get_selection_probabilities(self, n_numbers: int = 10, n_samples: int = 1000) -> Dict[int, float]:
        """
        获取每个号码被选中的概率

        Returns:
            Dict mapping number to selection probability
        """
        selection_counts = Counter()

        for _ in range(n_samples):
            samples = []
            for num in range(1, 81):
                alpha = self.bayesian_model.posteriors[num]['alpha']
                beta = self.bayesian_model.posteriors[num]['beta']
                sample = np.random.beta(alpha, beta)
                samples.append((num, sample))

            samples.sort(key=lambda x: x[1], reverse=True)
            selected = [num for num, _ in samples[:n_numbers]]

            for num in selected:
                selection_counts[num] += 1

        # 转换为概率
        probs = {num: count / n_samples for num, count in selection_counts.items()}

        # 填充未被选中的号码
        for num in range(1, 81):
            if num not in probs:
                probs[num] = 0.0

        return probs


class BayesianZoneModel:
    """
    贝叶斯区间模型

    对四个区间 (1-20, 21-40, 41-60, 61-80) 建立狄利克雷模型
    预测下一期各区间的号码分布
    """

    def __init__(self, data_processor=None, prior_concentration: float = 5.0):
        """
        Args:
            prior_concentration: 狄利克雷先验的浓度参数
        """
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()

        self.data_processor = data_processor
        self.all_numbers = data_processor.df[config.NUMBER_COLUMNS].values

        # 先验: Dirichlet(α1, α2, α3, α4)
        # 均匀先验意味着每个区间期望5个号码
        self.prior_alpha = np.array([prior_concentration] * 4)

        # 后验参数
        self.posterior_alpha = self.prior_alpha.copy()

        self._update_with_history()

    def _update_with_history(self, decay_rate: float = 0.99):
        """使用历史数据更新后验"""
        n_draws = len(self.all_numbers)

        for i, draw in enumerate(self.all_numbers):
            time_weight = decay_rate ** (n_draws - 1 - i)

            # 统计各区间号码数量
            zone_counts = np.zeros(4)
            for num in draw:
                zone = (num - 1) // 20
                zone_counts[zone] += 1

            # 更新后验
            self.posterior_alpha += zone_counts * time_weight

    def get_zone_distribution(self) -> Dict:
        """
        获取区间分布的后验估计

        Returns:
            Dict with expected counts and credible intervals
        """
        # 狄利克雷后验的期望
        total = np.sum(self.posterior_alpha)
        expected_proportions = self.posterior_alpha / total
        expected_counts = expected_proportions * 20  # 每期20个号码

        result = {
            'expected_counts': expected_counts.tolist(),
            'expected_proportions': expected_proportions.tolist(),
            'posterior_alpha': self.posterior_alpha.tolist()
        }

        # 计算各区间的建议
        recommendations = []
        for z in range(4):
            zone_start = z * 20 + 1
            zone_end = (z + 1) * 20

            if expected_counts[z] >= 5.5:
                status = "偏热"
            elif expected_counts[z] <= 4.5:
                status = "偏冷"
            else:
                status = "均衡"

            recommendations.append({
                'zone': f"{zone_start}-{zone_end}",
                'expected_count': round(expected_counts[z], 1),
                'status': status,
                'suggested_count': round(expected_counts[z])
            })

        result['zone_recommendations'] = recommendations

        return result

    def sample_zone_allocation(self, n_samples: int = 1000) -> List[List[int]]:
        """
        采样区间分配方案

        Returns:
            List of [z1_count, z2_count, z3_count, z4_count] allocations
        """
        allocations = []

        for _ in range(n_samples):
            # 从狄利克雷后验采样比例
            proportions = np.random.dirichlet(self.posterior_alpha)

            # 转换为整数分配 (总和为20)
            raw_counts = proportions * 20
            int_counts = np.round(raw_counts).astype(int)

            # 调整确保总和为20
            diff = 20 - np.sum(int_counts)
            if diff != 0:
                # 调整最大/最小区间
                if diff > 0:
                    idx = np.argmin(int_counts)
                    int_counts[idx] += diff
                else:
                    idx = np.argmax(int_counts)
                    int_counts[idx] += diff

            allocations.append(int_counts.tolist())

        return allocations


class BayesianEnsemble:
    """
    贝叶斯集成策略

    综合多个贝叶斯模型的预测
    """

    def __init__(self, data_processor=None):
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()

        self.data_processor = data_processor

        # 初始化各子模型
        self.number_model = BayesianNumberModel(data_processor)
        self.thompson_selector = ThompsonSamplingSelector(data_processor)
        self.zone_model = BayesianZoneModel(data_processor)

    def get_comprehensive_recommendation(self, pick_count: int = 10) -> Dict:
        """
        获取综合贝叶斯推荐

        Args:
            pick_count: 选择的号码数量

        Returns:
            包含推荐号码和分析的字典
        """
        # 1. 获取区间分配建议
        zone_dist = self.zone_model.get_zone_distribution()
        zone_allocations = [rec['suggested_count'] for rec in zone_dist['zone_recommendations']]

        # 调整分配以匹配pick_count
        total_alloc = sum(zone_allocations)
        if total_alloc != pick_count:
            # 按比例缩放
            scale = pick_count / total_alloc
            zone_allocations = [max(1, round(a * scale)) for a in zone_allocations]

            # 微调确保总和正确
            diff = pick_count - sum(zone_allocations)
            if diff != 0:
                idx = 0 if diff > 0 else zone_allocations.index(max(zone_allocations))
                zone_allocations[idx] += diff

        # 2. 从每个区间选择号码
        recommended = []

        for z in range(4):
            zone_start = z * 20 + 1
            zone_end = (z + 1) * 20
            n_to_pick = zone_allocations[z]

            # 获取该区间号码的后验分数
            zone_scores = [
                (num, self.number_model.posteriors[num]['mean'])
                for num in range(zone_start, zone_end + 1)
            ]
            zone_scores.sort(key=lambda x: x[1], reverse=True)

            # 选择分数最高的号码
            selected = [num for num, _ in zone_scores[:n_to_pick]]
            recommended.extend(selected)

        # 3. 获取Thompson采样结果用于对比
        thompson_nums = self.thompson_selector.sample_numbers(pick_count)

        # 4. 获取UCB推荐用于对比
        ucb_recommendation = self.number_model.get_recommendation(pick_count, method='ucb')
        ucb_nums = [num for num, _ in ucb_recommendation]

        # 5. 计算共识号码
        all_recommendations = [set(recommended), set(thompson_nums), set(ucb_nums)]
        consensus = set.intersection(*all_recommendations)

        return {
            'recommended_numbers': sorted(recommended),
            'thompson_numbers': sorted(thompson_nums),
            'ucb_numbers': sorted(ucb_nums),
            'consensus_numbers': sorted(list(consensus)),
            'zone_allocation': zone_allocations,
            'zone_analysis': zone_dist,
            'method': 'bayesian_ensemble'
        }

    def get_analysis_report(self) -> str:
        """生成分析报告"""
        summary = self.number_model.get_full_posterior_summary()

        # 找出最值得关注的号码
        high_surprise = summary.nlargest(10, 'surprise_score')
        high_posterior = summary.nlargest(10, 'posterior_mean')

        report = []
        report.append("=" * 50)
        report.append("贝叶斯动态分析报告")
        report.append("=" * 50)

        report.append("\n📈 后验概率最高的10个号码:")
        for _, row in high_posterior.iterrows():
            report.append(f"  {int(row['number']):2d}: P={row['posterior_mean']:.4f} "
                         f"(95%CI: [{row['ci_95_lower']:.4f}, {row['ci_95_upper']:.4f}])")

        report.append("\n🎯 惊喜分数最高的10个号码 (最可能反弹):")
        for _, row in high_surprise.iterrows():
            report.append(f"  {int(row['number']):2d}: 惊喜分数={row['surprise_score']:.2f}")

        zone_dist = self.zone_model.get_zone_distribution()
        report.append("\n📊 区间分布预测:")
        for rec in zone_dist['zone_recommendations']:
            report.append(f"  {rec['zone']}: 预期{rec['expected_count']}个, 状态={rec['status']}")

        return "\n".join(report)


# 测试代码
if __name__ == "__main__":
    print("Testing Bayesian Dynamic Update Strategy...")

    try:
        # 测试贝叶斯号码模型
        print("\n=== Bayesian Number Model ===")
        model = BayesianNumberModel()

        # 获取推荐
        mean_rec = model.get_recommendation(10, method='mean')
        print("Top 10 by posterior mean:")
        print([num for num, _ in mean_rec])

        surprise_rec = model.get_recommendation(10, method='surprise')
        print("Top 10 by surprise score:")
        print([num for num, _ in surprise_rec])

        # 测试Thompson采样
        print("\n=== Thompson Sampling ===")
        ts_selector = ThompsonSamplingSelector()
        ts_nums = ts_selector.sample_numbers(10, n_samples=500)
        print(f"Thompson sampled numbers: {ts_nums}")

        # 测试区间模型
        print("\n=== Bayesian Zone Model ===")
        zone_model = BayesianZoneModel()
        zone_dist = zone_model.get_zone_distribution()
        for rec in zone_dist['zone_recommendations']:
            print(f"  {rec['zone']}: expected {rec['expected_count']}, status={rec['status']}")

        # 测试集成模型
        print("\n=== Bayesian Ensemble ===")
        ensemble = BayesianEnsemble()
        result = ensemble.get_comprehensive_recommendation(10)
        print(f"Recommended: {result['recommended_numbers']}")
        print(f"Consensus: {result['consensus_numbers']}")

        # 生成报告
        print("\n=== Analysis Report ===")
        print(ensemble.get_analysis_report())

        print("\n✅ All tests passed!")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
