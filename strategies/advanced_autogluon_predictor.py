#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced AutoGluon KL8 Predictor v3.0
=====================================
深度挖掘AutoGluon性能的高级时间序列预测系统

核心特性:
1. 多预设配置对比 (medium_quality, high_quality, best_quality)
2. 多模型集成与优势互补
3. 多窗口回测深度分析
4. 扩展分位数 (11分位: 0.05-0.95)
5. 概率分布分析与置信区间
6. 融合知乎/17500策略 (5热+3冷+2温)
7. Jackpot覆盖策略
8. 连号、尾数、奇偶分析

参考:
- AutoGluon官方文档
- 知乎KL8策略讨论
- CSDN多模型融合研究
"""

import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import pandas as pd

# AutoGluon imports
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AdvancedKL8Predictor:
    """
    高级KL8彩票预测器

    融合多种方法:
    - AutoGluon时间序列预测 (多模型集成)
    - 统计分析 (热冷温号、遗漏分析)
    - 知乎策略 (5热+3冷+2温组合)
    - Jackpot策略 (覆盖率、连号分析)
    """

    # 扩展分位数配置 (11分位)
    EXTENDED_QUANTILES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

    # 默认9分位数
    DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(
        self,
        data_path: str = "data/kl8/kl8_data.csv",
        prediction_length: int = 1,
        use_extended_quantiles: bool = True,
        model_path: str = None
    ):
        self.data_path = data_path
        self.prediction_length = prediction_length
        self.quantile_levels = self.EXTENDED_QUANTILES if use_extended_quantiles else self.DEFAULT_QUANTILES
        self.model_path = model_path or f"checkpoints/advanced_kl8_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.raw_data = None
        self.ts_data = None
        self.predictors = {}  # 多个预测器
        self.predictions = {}
        self.backtest_results = {}
        self.model_scores = {}

        # KL8参数
        self.number_range = range(1, 81)
        self.zones = {1: range(1, 21), 2: range(21, 41), 3: range(41, 61), 4: range(61, 81)}

    def load_and_prepare_data(self) -> TimeSeriesDataFrame:
        """加载数据并转换为时间序列格式"""
        logger.info(f"Loading data from {self.data_path}")

        df = pd.read_csv(self.data_path, low_memory=False)
        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        df['date'] = pd.to_datetime(df['Date'])
        df['numbers'] = df[number_cols].apply(lambda x: set(x.values), axis=1)

        self.raw_data = df[['date', 'numbers']].sort_values('date').reset_index(drop=True)
        logger.info(f"Loaded {len(self.raw_data)} periods")

        # 创建时间序列数据
        records = []
        for idx, row in self.raw_data.iterrows():
            for num in self.number_range:
                records.append({
                    'item_id': f'num_{num:02d}',
                    'timestamp': idx,
                    'target': 1.0 if num in row['numbers'] else 0.0
                })

        ts_df = pd.DataFrame(records)
        self.ts_data = TimeSeriesDataFrame.from_data_frame(
            ts_df, id_column='item_id', timestamp_column='timestamp'
        )

        logger.info(f"Created TimeSeriesDataFrame: {self.ts_data.shape}")
        return self.ts_data

    def train_multi_preset(
        self,
        presets: List[str] = ['medium_quality', 'high_quality'],
        time_limits: Dict[str, int] = None,
        num_val_windows: int = 5
    ) -> Dict[str, TimeSeriesPredictor]:
        """
        使用多种预设配置训练模型

        Args:
            presets: 预设配置列表
            time_limits: 各预设的时间限制
            num_val_windows: 验证窗口数
        """
        if time_limits is None:
            time_limits = {
                'fast_training': 60,
                'medium_quality': 180,
                'high_quality': 300,
                'best_quality': 600
            }

        # 划分训练/测试数据
        test_length = num_val_windows * self.prediction_length
        train_data, test_data = self.ts_data.train_test_split(test_length)
        self.train_data = train_data
        self.test_data = test_data

        for preset in presets:
            logger.info(f"\n{'='*60}")
            logger.info(f"Training with preset: {preset}")
            logger.info(f"{'='*60}")

            time_limit = time_limits.get(preset, 180)
            model_path = f"{self.model_path}_{preset}"

            predictor = TimeSeriesPredictor(
                prediction_length=self.prediction_length,
                eval_metric='WQL',
                quantile_levels=self.quantile_levels,
                path=model_path,
                verbosity=2
            )

            # 根据预设选择超参数
            hyperparameters = self._get_hyperparameters(preset)

            predictor.fit(
                train_data=train_data,
                time_limit=time_limit,
                presets=preset,
                hyperparameters=hyperparameters,
                num_val_windows=min(num_val_windows, 3),
            )

            self.predictors[preset] = predictor

            # 获取排行榜
            leaderboard = predictor.leaderboard()
            logger.info(f"\n{preset} Leaderboard:\n{leaderboard.to_string()}")

            # 保存最佳模型分数
            best_score = leaderboard.iloc[0]['score_val']
            self.model_scores[preset] = {
                'best_score': best_score,
                'best_model': leaderboard.iloc[0]['model'],
                'all_models': leaderboard.to_dict('records')
            }

        return self.predictors

    def _get_hyperparameters(self, preset: str) -> Dict:
        """获取优化的超参数配置"""
        if preset == 'high_quality':
            return {
                'DirectTabular': {},
                'RecursiveTabular': {},
                'TemporalFusionTransformer': {
                    'max_epochs': 50,
                    'early_stopping_patience': 10
                },
                'Chronos2': [
                    {'model_path': 'autogluon/chronos-2-small'},
                ],
            }
        elif preset == 'best_quality':
            return {
                'DirectTabular': {},
                'RecursiveTabular': {},
                'TemporalFusionTransformer': {
                    'max_epochs': 100,
                    'early_stopping_patience': 15
                },
                'DeepAR': {
                    'num_layers': 2,
                    'hidden_size': 40,
                },
                'Chronos2': [
                    {'model_path': 'autogluon/chronos-2-small'},
                ],
            }
        return None  # 使用默认配置

    def multi_window_backtest(self, num_windows: int = 10) -> pd.DataFrame:
        """
        多窗口深度回测分析

        Args:
            num_windows: 回测窗口数量
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Running multi-window backtest ({num_windows} windows)")
        logger.info(f"{'='*60}")

        all_results = []

        for preset, predictor in self.predictors.items():
            logger.info(f"\nBacktesting {preset}...")

            for i in range(num_windows):
                cutoff = -(num_windows - i) * self.prediction_length
                if cutoff >= 0:
                    continue

                try:
                    score_dict = predictor.evaluate(self.test_data, cutoff=cutoff)
                    wql_score = score_dict.get('WQL', list(score_dict.values())[0])

                    all_results.append({
                        'preset': preset,
                        'window': i + 1,
                        'cutoff': cutoff,
                        'wql_score': wql_score,
                        'all_metrics': score_dict
                    })
                except Exception as e:
                    logger.warning(f"  Window {i+1} error: {e}")

        self.backtest_results = pd.DataFrame(all_results)

        # 分析结果
        if len(self.backtest_results) > 0:
            summary = self.backtest_results.groupby('preset')['wql_score'].agg(['mean', 'std', 'min', 'max'])
            logger.info(f"\nBacktest Summary:\n{summary}")

        return self.backtest_results

    def predict_with_ensemble(self) -> Dict[int, Dict]:
        """
        使用多模型集成预测

        融合多个预设的预测结果
        """
        logger.info("\nGenerating ensemble predictions...")

        all_predictions = {}

        for preset, predictor in self.predictors.items():
            predictions = predictor.predict(self.ts_data)
            all_predictions[preset] = predictions

        # 融合预测
        ensemble_results = {}

        for num in self.number_range:
            item_id = f'num_{num:02d}'

            # 收集各模型的预测
            model_preds = {}
            for preset, preds in all_predictions.items():
                pred = preds.loc[item_id]
                model_preds[preset] = {
                    'mean': float(pred['mean'].values[0]) if 'mean' in pred.columns else 0,
                    'quantiles': {q: float(pred[str(q)].values[0]) for q in self.quantile_levels if str(q) in pred.columns}
                }

            # 加权融合 (基于验证分数)
            weights = {}
            total_weight = 0
            for preset in model_preds:
                score = abs(self.model_scores[preset]['best_score'])
                weight = 1 / max(score, 0.001)  # 分数越低(越好)权重越高
                weights[preset] = weight
                total_weight += weight

            # 归一化权重
            for preset in weights:
                weights[preset] /= total_weight

            # 计算加权平均
            ensemble_mean = sum(
                model_preds[p]['mean'] * weights[p]
                for p in model_preds
            )

            ensemble_quantiles = {}
            for q in self.quantile_levels:
                q_values = [model_preds[p]['quantiles'].get(q, 0) for p in model_preds]
                ensemble_quantiles[q] = sum(
                    model_preds[p]['quantiles'].get(q, 0) * weights[p]
                    for p in model_preds
                )

            # 计算置信区间
            ci_lower = ensemble_quantiles.get(0.1, 0)
            ci_upper = ensemble_quantiles.get(0.9, 0)
            ci_width = ci_upper - ci_lower

            # 计算综合概率得分
            prob_score = self._calculate_advanced_score(
                num, ensemble_mean, ensemble_quantiles, ci_width
            )

            ensemble_results[num] = {
                'mean': ensemble_mean,
                'quantiles': ensemble_quantiles,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'ci_width': ci_width,
                'prob_score': prob_score,
                'model_weights': weights,
                'model_predictions': model_preds
            }

        self.predictions = ensemble_results
        return ensemble_results

    def _calculate_advanced_score(
        self,
        num: int,
        mean_pred: float,
        quantiles: Dict[float, float],
        ci_width: float
    ) -> float:
        """
        计算高级概率得分

        综合考虑:
        - 均值预测
        - 分位数分布
        - 置信区间宽度
        - 历史统计
        """
        # 基础分数
        base_score = mean_pred * 100

        # P90加成 (上尾概率)
        p90_bonus = quantiles.get(0.9, 0) * 15

        # P95加成 (极端情况)
        p95_bonus = quantiles.get(0.95, 0) * 5

        # 确定性加成 (区间越窄越确定)
        certainty_bonus = max(0, (1 - ci_width) * 10)

        # 历史统计调整
        stats_adjustment = self._get_historical_adjustment(num)

        return base_score + p90_bonus + p95_bonus + certainty_bonus + stats_adjustment

    def _get_historical_adjustment(self, num: int) -> float:
        """获取历史统计调整分数"""
        if self.raw_data is None:
            return 0

        # 计算近10期频率
        recent_10 = self.raw_data.tail(10)
        freq = sum(1 for nums in recent_10['numbers'] if num in nums) / 10

        # 计算当前遗漏
        gap = 0
        for i in range(len(self.raw_data) - 1, -1, -1):
            if num in self.raw_data.iloc[i]['numbers']:
                break
            gap += 1

        # 热号加成
        hot_bonus = freq * 5

        # 超期加成 (遗漏>5期)
        overdue_bonus = min(gap - 5, 10) * 0.5 if gap > 5 else 0

        return hot_bonus + overdue_bonus

    def apply_zhihu_strategy(self) -> Dict[str, List[int]]:
        """
        应用知乎策略: 5热+3冷+2温组合

        热号: 近10期出现≥4次
        冷号: 近30期出现≤3次
        温号: 介于热冷之间
        """
        logger.info("\nApplying Zhihu Strategy (5热+3冷+2温)...")

        # 计算近期频率
        recent_10 = self.raw_data.tail(10)
        recent_30 = self.raw_data.tail(30)

        freq_10 = defaultdict(int)
        freq_30 = defaultdict(int)

        for nums in recent_10['numbers']:
            for n in nums:
                freq_10[n] += 1

        for nums in recent_30['numbers']:
            for n in nums:
                freq_30[n] += 1

        # 分类
        hot_nums = [(n, freq_10[n]) for n in self.number_range if freq_10[n] >= 4]
        cold_nums = [(n, freq_30[n]) for n in self.number_range if freq_30[n] <= 3]
        warm_nums = [(n, freq_10[n]) for n in self.number_range
                     if 1 <= freq_10[n] <= 3 and freq_30[n] > 3]

        # 按频率排序
        hot_nums.sort(key=lambda x: x[1], reverse=True)
        cold_nums.sort(key=lambda x: x[1])
        warm_nums.sort(key=lambda x: x[1], reverse=True)

        # 选择
        selected_hot = [n for n, f in hot_nums[:5]]
        selected_cold = [n for n, f in cold_nums[:3]]
        selected_warm = [n for n, f in warm_nums[:2]]

        strategy = {
            'hot_5': selected_hot,
            'cold_3': selected_cold,
            'warm_2': selected_warm,
            'zhihu_10': sorted(selected_hot + selected_cold + selected_warm),
            'all_hot': [n for n, f in hot_nums],
            'all_cold': [n for n, f in cold_nums],
        }

        logger.info(f"  Hot (5): {selected_hot}")
        logger.info(f"  Cold (3): {selected_cold}")
        logger.info(f"  Warm (2): {selected_warm}")
        logger.info(f"  Combined: {strategy['zhihu_10']}")

        return strategy

    def apply_jackpot_strategy(self) -> Dict[str, Any]:
        """
        应用Jackpot覆盖策略

        包括:
        - 覆盖率分析
        - 连号预测
        - 尾数分析
        - 奇偶平衡
        """
        logger.info("\nApplying Jackpot Coverage Strategy...")

        # 1. 连号分析
        consecutive_analysis = self._analyze_consecutive()

        # 2. 尾数分析
        tail_analysis = self._analyze_tails()

        # 3. 奇偶分析
        odd_even_analysis = self._analyze_odd_even()

        # 4. 区间覆盖分析
        zone_analysis = self._analyze_zones()

        # 5. 生成覆盖策略号码
        coverage_nums = self._generate_coverage_selection(
            consecutive_analysis,
            tail_analysis,
            odd_even_analysis,
            zone_analysis
        )

        return {
            'consecutive': consecutive_analysis,
            'tails': tail_analysis,
            'odd_even': odd_even_analysis,
            'zones': zone_analysis,
            'coverage_selection': coverage_nums
        }

    def _analyze_consecutive(self) -> Dict:
        """分析连号模式"""
        recent_20 = self.raw_data.tail(20)

        consecutive_counts = []
        consecutive_pairs = defaultdict(int)

        for nums in recent_20['numbers']:
            sorted_nums = sorted(nums)
            count = 0
            for i in range(len(sorted_nums) - 1):
                if sorted_nums[i + 1] - sorted_nums[i] == 1:
                    count += 1
                    pair = (sorted_nums[i], sorted_nums[i + 1])
                    consecutive_pairs[pair] += 1
            consecutive_counts.append(count)

        # 预测下期连号数
        avg_consecutive = np.mean(consecutive_counts)
        predicted_consecutive = int(round(avg_consecutive))

        # 热门连号对
        hot_pairs = sorted(consecutive_pairs.items(), key=lambda x: x[1], reverse=True)[:10]

        return {
            'avg_consecutive': avg_consecutive,
            'predicted_consecutive': predicted_consecutive,
            'recent_counts': consecutive_counts[-5:],
            'hot_pairs': hot_pairs
        }

    def _analyze_tails(self) -> Dict:
        """分析尾数分布"""
        recent_20 = self.raw_data.tail(20)

        tail_counts = defaultdict(int)
        for nums in recent_20['numbers']:
            for n in nums:
                tail = n % 10
                tail_counts[tail] += 1

        # 理论期望: 每个尾数出现 20*20/10 = 40次
        expected = 40

        # 计算偏差
        tail_stats = {}
        for tail in range(10):
            count = tail_counts[tail]
            deviation = count - expected
            tail_stats[tail] = {
                'count': count,
                'deviation': deviation,
                'hot': deviation > 5,
                'cold': deviation < -5
            }

        # 热门尾数
        hot_tails = [t for t, s in tail_stats.items() if s['hot']]
        cold_tails = [t for t, s in tail_stats.items() if s['cold']]

        return {
            'tail_stats': tail_stats,
            'hot_tails': hot_tails,
            'cold_tails': cold_tails
        }

    def _analyze_odd_even(self) -> Dict:
        """分析奇偶比例"""
        recent_20 = self.raw_data.tail(20)

        odd_counts = []
        for nums in recent_20['numbers']:
            odd = len([n for n in nums if n % 2 == 1])
            odd_counts.append(odd)

        avg_odd = np.mean(odd_counts)
        predicted_odd = int(round(avg_odd))

        return {
            'avg_odd': avg_odd,
            'predicted_odd': predicted_odd,
            'recent_counts': odd_counts[-5:],
            'recommended_range': (predicted_odd - 2, predicted_odd + 2)
        }

    def _analyze_zones(self) -> Dict:
        """分析区间分布"""
        recent_20 = self.raw_data.tail(20)

        zone_counts = {1: [], 2: [], 3: [], 4: []}
        for nums in recent_20['numbers']:
            for zone, rng in self.zones.items():
                count = len([n for n in nums if n in rng])
                zone_counts[zone].append(count)

        zone_stats = {}
        for zone, counts in zone_counts.items():
            avg = np.mean(counts)
            zone_stats[zone] = {
                'avg': avg,
                'predicted': int(round(avg)),
                'recent': counts[-5:]
            }

        return zone_stats

    def _generate_coverage_selection(
        self,
        consecutive: Dict,
        tails: Dict,
        odd_even: Dict,
        zones: Dict
    ) -> List[int]:
        """生成覆盖策略选号"""
        # 基于预测综合得分选择
        if self.predictions:
            sorted_nums = sorted(
                self.predictions.items(),
                key=lambda x: x[1]['prob_score'],
                reverse=True
            )
            base_pool = [n for n, _ in sorted_nums[:30]]
        else:
            base_pool = list(self.number_range)

        selected = []

        # 1. 按区间配额选择
        zone_quota = {
            zone: stats['predicted']
            for zone, stats in zones.items()
        }

        for zone, quota in zone_quota.items():
            zone_nums = [n for n in base_pool if n in self.zones[zone]]
            selected.extend(zone_nums[:quota])

        # 2. 确保连号 (如果预测有连号)
        if consecutive['predicted_consecutive'] > 0:
            for pair, count in consecutive['hot_pairs'][:3]:
                if pair[0] not in selected and len(selected) < 10:
                    selected.append(pair[0])
                if pair[1] not in selected and len(selected) < 10:
                    selected.append(pair[1])

        # 3. 确保尾数覆盖
        covered_tails = set(n % 10 for n in selected)
        for tail in tails['hot_tails']:
            if tail not in covered_tails and len(selected) < 10:
                candidates = [n for n in base_pool if n % 10 == tail and n not in selected]
                if candidates:
                    selected.append(candidates[0])

        # 4. 调整奇偶比例
        current_odd = len([n for n in selected if n % 2 == 1])
        target_odd = odd_even['predicted_odd']

        if current_odd < target_odd - 1:
            # 需要更多奇数
            odd_candidates = [n for n in base_pool if n % 2 == 1 and n not in selected]
            while current_odd < target_odd and odd_candidates and len(selected) < 10:
                selected.append(odd_candidates.pop(0))
                current_odd += 1

        return sorted(selected[:10])

    def generate_fusion_recommendations(self) -> Dict[str, List[int]]:
        """
        生成融合推荐

        综合:
        - AutoGluon集成预测
        - 知乎策略
        - Jackpot策略
        """
        logger.info("\nGenerating Fusion Recommendations...")

        # 1. AutoGluon预测
        if self.predictions:
            ag_sorted = sorted(
                self.predictions.items(),
                key=lambda x: x[1]['prob_score'],
                reverse=True
            )
            ag_top10 = [n for n, _ in ag_sorted[:10]]
            ag_top20 = [n for n, _ in ag_sorted[:20]]
        else:
            ag_top10 = []
            ag_top20 = []

        # 2. 知乎策略
        zhihu = self.apply_zhihu_strategy()

        # 3. Jackpot策略
        jackpot = self.apply_jackpot_strategy()

        # 4. 生成融合方案
        recommendations = {}

        # 方案A: AutoGluon纯策略
        recommendations['autogluon_10'] = sorted(ag_top10)

        # 方案B: 知乎策略
        recommendations['zhihu_10'] = zhihu['zhihu_10']

        # 方案C: Jackpot覆盖策略
        recommendations['jackpot_10'] = jackpot['coverage_selection']

        # 方案D: 深度融合 (投票机制)
        all_nums = ag_top20 + zhihu['zhihu_10'] + jackpot['coverage_selection']
        vote_counts = defaultdict(int)
        for n in all_nums:
            vote_counts[n] += 1

        sorted_by_votes = sorted(vote_counts.items(), key=lambda x: (-x[1], -self.predictions.get(x[0], {}).get('prob_score', 0)))
        fusion_10 = [n for n, v in sorted_by_votes[:10]]
        recommendations['fusion_10'] = sorted(fusion_10)

        # 方案E: 保守融合 (交集优先)
        intersection = set(ag_top10) & set(zhihu['zhihu_10'])
        conservative = list(intersection)
        # 补充高分号码
        for n, _ in ag_sorted:
            if n not in conservative and len(conservative) < 10:
                conservative.append(n)
        recommendations['conservative_10'] = sorted(conservative[:10])

        # 方案F: 激进融合 (并集覆盖)
        union = set(ag_top10) | set(zhihu['zhihu_10'])
        aggressive = sorted(union, key=lambda n: self.predictions.get(n, {}).get('prob_score', 0), reverse=True)
        recommendations['aggressive_10'] = sorted(aggressive[:10])

        # 核心号码 (多策略共识)
        core_nums = [n for n, v in vote_counts.items() if v >= 2]
        recommendations['core_5'] = sorted(core_nums[:5])

        # 多档位推荐
        for i in range(9, 4, -1):
            recommendations[f'fusion_{i}'] = sorted(fusion_10[:i])

        return recommendations

    def generate_probability_report(self) -> str:
        """生成概率分布报告"""
        report = []
        report.append("=" * 80)
        report.append("Advanced AutoGluon KL8 Prediction Report")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 80)

        # 模型性能
        report.append("\n--- Model Performance ---")
        for preset, scores in self.model_scores.items():
            report.append(f"{preset}: Best={scores['best_model']}, Score={scores['best_score']:.4f}")

        # 回测结果
        if len(self.backtest_results) > 0:
            report.append("\n--- Multi-Window Backtest Results ---")
            summary = self.backtest_results.groupby('preset')['wql_score'].agg(['mean', 'std'])
            for preset, row in summary.iterrows():
                report.append(f"{preset}: Mean={row['mean']:.4f}, Std={row['std']:.4f}")

        # Top 20预测 (带置信区间)
        report.append("\n--- Top 20 Numbers with Confidence Intervals ---")
        report.append(f"{'Num':^6}{'Score':^10}{'Mean':^10}{'P05':^8}{'P50':^8}{'P95':^8}{'CI Width':^10}")
        report.append("-" * 70)

        sorted_preds = sorted(self.predictions.items(), key=lambda x: x[1]['prob_score'], reverse=True)
        for num, data in sorted_preds[:20]:
            q = data['quantiles']
            report.append(
                f"{num:^6}{data['prob_score']:^10.2f}{data['mean']:^10.3f}"
                f"{q.get(0.05, 0):^8.3f}{q.get(0.5, 0):^8.3f}{q.get(0.95, 0):^8.3f}"
                f"{data['ci_width']:^10.3f}"
            )

        return "\n".join(report)

    def save_results(self, output_dir: str) -> None:
        """保存所有结果"""
        os.makedirs(output_dir, exist_ok=True)

        # 保存预测
        if self.predictions:
            pred_data = {
                str(num): {
                    'prob_score': data['prob_score'],
                    'mean': data['mean'],
                    'quantiles': {str(k): v for k, v in data['quantiles'].items()},
                    'ci_lower': data['ci_lower'],
                    'ci_upper': data['ci_upper'],
                }
                for num, data in self.predictions.items()
            }

            with open(os.path.join(output_dir, 'advanced_predictions.json'), 'w') as f:
                json.dump(pred_data, f, indent=2)

        # 保存报告
        report = self.generate_probability_report()
        with open(os.path.join(output_dir, 'advanced_report.txt'), 'w') as f:
            f.write(report)

        logger.info(f"Results saved to {output_dir}")


def run_advanced_experiment(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None,
    presets: List[str] = ['medium_quality', 'high_quality'],
    time_limits: Dict[str, int] = None
) -> Dict[str, Any]:
    """
    运行高级预测实验
    """
    logger.info("=" * 80)
    logger.info("Starting Advanced AutoGluon KL8 Prediction")
    logger.info("=" * 80)

    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"

    if time_limits is None:
        time_limits = {
            'medium_quality': 120,
            'high_quality': 240,
        }

    # 初始化预测器
    predictor = AdvancedKL8Predictor(
        data_path=data_path,
        use_extended_quantiles=True
    )

    # 加载数据
    predictor.load_and_prepare_data()

    # 多预设训练
    predictor.train_multi_preset(
        presets=presets,
        time_limits=time_limits,
        num_val_windows=5
    )

    # 多窗口回测
    backtest_results = predictor.multi_window_backtest(num_windows=10)

    # 集成预测
    predictions = predictor.predict_with_ensemble()

    # 生成融合推荐
    recommendations = predictor.generate_fusion_recommendations()

    # 保存结果
    predictor.save_results(output_dir)

    # 打印推荐
    print("\n" + "=" * 80)
    print("Final Recommendations")
    print("=" * 80)
    for name, nums in recommendations.items():
        print(f"{name}: {nums}")

    return {
        'predictor': predictor,
        'predictions': predictions,
        'recommendations': recommendations,
        'backtest_results': backtest_results
    }


if __name__ == '__main__':
    results = run_advanced_experiment(
        data_path='data/kl8/kl8_data.csv',
        output_dir='results/kl8/20260117',
        presets=['medium_quality', 'high_quality'],
        time_limits={'medium_quality': 120, 'high_quality': 240}
    )
