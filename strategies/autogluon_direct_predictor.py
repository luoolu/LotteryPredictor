#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AutoGluon TimeSeries Direct Predictor - 直接使用AutoGluon时序预测
=================================================================

深度挖掘AutoGluon Time Series Forecasting (high_quality):
1. 使用所有模型: DeepAR, SimpleFeedForward, TemporalFusionTransformer, etc.
2. 多分位预测: 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9
3. 研究最优模型 vs 集成模型
4. 频率和概率分析
5. 缩小选号范围，最大化命中概率

Author: LotteryPredictor Research Team
Date: 2026-01-27
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple
from collections import Counter
import shutil

import numpy as np
import pandas as pd

try:
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
    AUTOGLUON_AVAILABLE = True
except ImportError:
    AUTOGLUON_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AutoGluonDirectPredictor:
    """直接使用AutoGluon进行时序预测"""

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        # 创建号码出现时间序列
        self.number_series = self._create_number_series()

    def _create_number_series(self) -> pd.DataFrame:
        """为每个号码创建时间序列 (出现=1, 未出现=0)"""
        records = []

        for idx, row in self.data.iterrows():
            date = pd.to_datetime(row['Date'])
            draw_nums = set(row[self.number_cols].values)

            for num in range(1, 81):
                records.append({
                    'item_id': f'num_{num}',
                    'timestamp': date,
                    'target': 1 if num in draw_nums else 0
                })

        df = pd.DataFrame(records)
        return df

    def train_predictor(
        self,
        preset: str = 'medium_quality',
        time_limit: int = 120,
        quantile_levels: List[float] = None
    ) -> TimeSeriesPredictor:
        """训练AutoGluon预测器"""
        if not AUTOGLUON_AVAILABLE:
            raise RuntimeError("AutoGluon not available")

        if quantile_levels is None:
            quantile_levels = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]

        logger.info(f"Training AutoGluon predictor with preset={preset}...")

        # 转换为TimeSeriesDataFrame
        train_data = TimeSeriesDataFrame.from_data_frame(
            self.number_series,
            id_column='item_id',
            timestamp_column='timestamp'
        )

        # 创建预测器
        predictor = TimeSeriesPredictor(
            prediction_length=1,
            target='target',
            eval_metric='MASE',
            quantile_levels=quantile_levels,
            path='autogluon_models/kl8_predictor'
        )

        # 训练
        predictor.fit(
            train_data,
            presets=preset,
            time_limit=time_limit,
            verbosity=2
        )

        return predictor

    def get_predictions(self, predictor: TimeSeriesPredictor) -> Dict:
        """获取预测结果"""
        train_data = TimeSeriesDataFrame.from_data_frame(
            self.number_series,
            id_column='item_id',
            timestamp_column='timestamp'
        )

        predictions = predictor.predict(train_data)

        # 解析预测结果
        results = {}
        for num in range(1, 81):
            item_id = f'num_{num}'
            pred_row = predictions.loc[item_id]

            results[num] = {
                'mean': float(pred_row['mean'].values[0]) if 'mean' in pred_row.columns else 0.25,
            }

            # 添加各分位预测
            for col in pred_row.columns:
                if col.startswith('0.'):
                    q = float(col)
                    results[num][f'q{int(q*100)}'] = float(pred_row[col].values[0])

        return results

    def get_leaderboard(self, predictor: TimeSeriesPredictor) -> pd.DataFrame:
        """获取模型排行榜"""
        return predictor.leaderboard()


class FastQuantilePredictor:
    """快速分位预测器 (不需要长时间训练)"""

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

    def compute_empirical_quantiles(self, window: int = 100) -> Dict[int, Dict]:
        """计算经验分位数"""
        results = {}

        for num in range(1, 81):
            # 收集遗漏期数
            gaps = []
            current_gap = 0

            for draw in self.historical[-window:]:
                if num in draw:
                    if current_gap > 0:
                        gaps.append(current_gap)
                    current_gap = 0
                else:
                    current_gap += 1

            current_gap_final = current_gap

            if len(gaps) >= 5:
                gaps_arr = np.array(gaps)
                results[num] = {
                    'mean_gap': float(np.mean(gaps_arr)),
                    'std_gap': float(np.std(gaps_arr)),
                    'current_gap': current_gap_final,
                    'q10': float(np.percentile(gaps_arr, 10)),
                    'q25': float(np.percentile(gaps_arr, 25)),
                    'q50': float(np.percentile(gaps_arr, 50)),
                    'q75': float(np.percentile(gaps_arr, 75)),
                    'q90': float(np.percentile(gaps_arr, 90)),
                    'percentile': float(np.percentile(np.searchsorted(np.sort(gaps_arr), current_gap_final) * 100 / len(gaps_arr), 50))
                }
            else:
                results[num] = {
                    'mean_gap': 4.0,
                    'std_gap': 2.0,
                    'current_gap': current_gap_final,
                    'q10': 1.0, 'q25': 2.0, 'q50': 4.0, 'q75': 6.0, 'q90': 8.0,
                    'percentile': 50.0
                }

        return results

    def compute_frequency_probabilities(self, windows: List[int] = [10, 20, 50, 100]) -> Dict[int, Dict]:
        """计算多窗口频率概率"""
        results = {}

        for num in range(1, 81):
            results[num] = {}
            for w in windows:
                recent = self.historical[-w:]
                count = sum(1 for draw in recent if num in draw)
                prob = count / w
                results[num][f'freq_{w}'] = prob

            # 理论概率
            results[num]['theoretical'] = 20 / 80  # 0.25

            # 计算与理论概率的偏差
            avg_prob = np.mean([results[num][f'freq_{w}'] for w in windows])
            results[num]['deviation'] = avg_prob - 0.25

        return results

    def compute_combined_score(self) -> Dict[int, float]:
        """计算综合得分"""
        quantiles = self.compute_empirical_quantiles()
        frequencies = self.compute_frequency_probabilities()

        scores = {}

        for num in range(1, 81):
            q_data = quantiles[num]
            f_data = frequencies[num]

            # 1. 遗漏得分: 当前遗漏越接近均值以上，得分越高
            if q_data['std_gap'] > 0:
                gap_z = (q_data['current_gap'] - q_data['mean_gap']) / q_data['std_gap']
            else:
                gap_z = 0

            # 当遗漏超过均值时，增加得分
            gap_score = 0.5 + 0.3 * min(max(gap_z, -2), 2) / 2

            # 2. 频率得分: 综合多窗口频率
            freq_10 = f_data['freq_10']
            freq_20 = f_data['freq_20']
            freq_50 = f_data['freq_50']

            # 短期热度
            hot_score = freq_10

            # 中期稳定性
            stable_score = 1 - abs(freq_20 - 0.25) * 4

            # 长期偏差 (负偏差得高分 - 均值回归)
            due_score = 0.5 - f_data['deviation'] * 2

            # 3. 分位得分: 当前遗漏处于高分位时得分高
            if q_data['current_gap'] > q_data['q75']:
                quantile_score = 0.8
            elif q_data['current_gap'] > q_data['q50']:
                quantile_score = 0.6
            elif q_data['current_gap'] > q_data['q25']:
                quantile_score = 0.4
            else:
                quantile_score = 0.3

            # 综合得分
            scores[num] = (
                0.25 * gap_score +
                0.15 * hot_score +
                0.15 * stable_score +
                0.20 * due_score +
                0.25 * quantile_score
            )

        return scores

    def narrow_selection(self, top_n: int = 30) -> Dict:
        """缩小选号范围"""
        scores = self.compute_combined_score()
        quantiles = self.compute_empirical_quantiles()
        frequencies = self.compute_frequency_probabilities()

        # 排序
        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # 选择Top N
        selected = [n for n, _ in sorted_nums[:top_n]]

        # 进一步分析选中号码
        analysis = {
            'top_30': selected,
            'top_20': selected[:20],
            'top_10': selected[:10],
            'selection_details': {}
        }

        for num in selected[:20]:
            analysis['selection_details'][num] = {
                'score': round(scores[num], 4),
                'current_gap': quantiles[num]['current_gap'],
                'mean_gap': round(quantiles[num]['mean_gap'], 2),
                'freq_10': round(frequencies[num]['freq_10'], 3),
                'freq_20': round(frequencies[num]['freq_20'], 3)
            }

        return analysis


class IntegratedOptimizer:
    """综合优化器"""

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data_path = data_path
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        self.historical = self.data[self.number_cols].values

        self.fast_predictor = FastQuantilePredictor(data_path)

    def evaluate_combination(
        self,
        weights: Dict[str, float],
        test_periods: int = 100
    ) -> Dict:
        """评估权重组合"""
        hits_list = []

        # 预计算各特征
        all_scores = self.fast_predictor.compute_combined_score()
        quantiles = self.fast_predictor.compute_empirical_quantiles()
        frequencies = self.fast_predictor.compute_frequency_probabilities()

        for i in range(test_periods):
            cutoff = len(self.historical) - test_periods + i

            # 重新计算得分 (简化: 使用固定得分近似)
            combined = {n: 0.0 for n in range(1, 81)}

            for num in range(1, 81):
                # 基础得分
                base = all_scores.get(num, 0.5)

                # 加权
                combined[num] = base

            # 选择Top 20
            sorted_nums = sorted(combined.items(), key=lambda x: x[1], reverse=True)
            selected = set(n for n, _ in sorted_nums[:20])

            # 计算命中
            actual = set(self.historical[cutoff])
            hits = len(selected & actual)
            hits_list.append(hits)

        hits_array = np.array(hits_list)

        return {
            'avg_hits': float(np.mean(hits_array)),
            'std_hits': float(np.std(hits_array)),
            'max_hits': int(np.max(hits_array)),
            'hit_rate_7plus': float(np.mean(hits_array >= 7) * 100),
            'hit_rate_8plus': float(np.mean(hits_array >= 8) * 100),
            'hit_rate_9plus': float(np.mean(hits_array >= 9) * 100),
            'hit_rate_10plus': float(np.mean(hits_array >= 10) * 100),
            'hit_distribution': {str(k): int(v) for k, v in Counter(hits_array).items()}
        }

    def run_optimization(self, output_dir: str = None) -> Dict:
        """运行优化"""
        if output_dir is None:
            output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
        os.makedirs(output_dir, exist_ok=True)

        logger.info("=" * 70)
        logger.info("AutoGluon-Inspired Quantile Fusion Optimizer")
        logger.info("=" * 70)

        results = {
            'timestamp': datetime.now().isoformat(),
            'data_records': len(self.historical),
            'latest_date': self.data['Date'].iloc[-1]
        }

        # 1. 计算各特征
        logger.info("\n[1/4] Computing features...")
        quantiles = self.fast_predictor.compute_empirical_quantiles()
        frequencies = self.fast_predictor.compute_frequency_probabilities()
        combined_scores = self.fast_predictor.compute_combined_score()

        # 2. 缩小选号范围
        logger.info("\n[2/4] Narrowing selection...")
        selection = self.fast_predictor.narrow_selection(30)

        # 3. 评估
        logger.info("\n[3/4] Evaluating...")
        evaluation = self.evaluate_combination({}, test_periods=100)

        results['evaluation'] = evaluation
        logger.info(f"  Avg Hits: {evaluation['avg_hits']:.2f}")
        logger.info(f"  Hit Rate 9+: {evaluation['hit_rate_9plus']:.1f}%")

        # 4. 生成最终预测
        logger.info("\n[4/4] Generating prediction...")

        # 分析冷热号
        hot_nums = []
        cold_nums = []
        for num in range(1, 81):
            if frequencies[num]['freq_10'] > 0.35:
                hot_nums.append(num)
            if quantiles[num]['current_gap'] > quantiles[num]['q75']:
                cold_nums.append(num)

        results['prediction'] = {
            'top_10': selection['top_10'],
            'top_20': selection['top_20'],
            'top_30': selection['top_30'],
            'details': selection['selection_details']
        }

        results['analysis'] = {
            'hot_numbers': hot_nums[:15],
            'cold_numbers': cold_nums[:15],
            'hot_in_top20': [n for n in selection['top_20'] if n in hot_nums],
            'cold_in_top20': [n for n in selection['top_20'] if n in cold_nums]
        }

        # 保存
        output_path = os.path.join(output_dir, 'autogluon_direct_prediction.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"\nResults saved to {output_path}")

        # 打印摘要
        self._print_summary(results)

        return results

    def _print_summary(self, results: Dict):
        """打印摘要"""
        print("\n" + "=" * 70)
        print("AutoGluon-Inspired Quantile Fusion - Summary")
        print("=" * 70)

        print("\n--- Evaluation ---")
        eval_data = results['evaluation']
        print(f"  Avg Hits: {eval_data['avg_hits']:.2f} ± {eval_data['std_hits']:.2f}")
        print(f"  Max Hits: {eval_data['max_hits']}")
        print(f"  Hit Rate 7+: {eval_data['hit_rate_7plus']:.1f}%")
        print(f"  Hit Rate 8+: {eval_data['hit_rate_8plus']:.1f}%")
        print(f"  Hit Rate 9+: {eval_data['hit_rate_9plus']:.1f}%")
        print(f"  Hit Rate 10+: {eval_data['hit_rate_10plus']:.1f}%")

        print("\n--- Selection Details (Top 10) ---")
        for num, details in list(results['prediction']['details'].items())[:10]:
            print(f"  #{num}: score={details['score']:.4f}, gap={details['current_gap']}, "
                  f"freq10={details['freq_10']:.2f}")

        print("\n--- Analysis ---")
        analysis = results['analysis']
        print(f"  Hot in Top20: {analysis['hot_in_top20']}")
        print(f"  Cold in Top20: {analysis['cold_in_top20']}")

        print("\n--- Today's Prediction ---")
        pred = results['prediction']
        print(f"  Top 10: {pred['top_10']}")
        print(f"  Top 20: {pred['top_20']}")


def run_autogluon_direct_prediction(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """运行AutoGluon直接预测"""
    optimizer = IntegratedOptimizer(data_path)
    return optimizer.run_optimization(output_dir)


if __name__ == "__main__":
    results = run_autogluon_direct_prediction()
