#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AutoGluon Time Series Probabilistic Predictor for KL8
=====================================================
使用AutoGluon 1.5.0的时间序列模块进行概率预测

核心思想:
1. 将每个号码(1-80)的历史出现情况建模为时间序列
2. 使用分位数回归学习概率分布
3. 通过Chronos-2等模型进行概率预测
4. 综合多指标生成最优选号方案

Features:
- 多维特征: 出现频率、遗漏值、动量、区间热度
- 分位数预测: P10, P25, P50, P75, P90
- 概率分布学习
- 模型融合
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

# AutoGluon imports
try:
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
    AUTOGLUON_AVAILABLE = True
except ImportError:
    AUTOGLUON_AVAILABLE = False
    print("AutoGluon TimeSeries not available")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class KL8TimeSeriesPredictor:
    """KL8彩票时间序列概率预测器"""

    def __init__(self, data_path: str = None):
        """
        初始化预测器

        Args:
            data_path: 数据文件路径
        """
        self.data_path = data_path or "data/kl8/kl8_data.csv"
        self.raw_data = None
        self.ts_data = None
        self.predictor = None
        self.predictions = None
        self.number_range = range(1, 81)  # KL8号码范围1-80
        self.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]  # 分位数

    def load_data(self) -> pd.DataFrame:
        """加载原始开奖数据"""
        logger.info(f"Loading data from {self.data_path}")

        # 读取数据
        df = pd.read_csv(self.data_path, low_memory=False)

        # 提取日期和号码列
        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        # 确保日期列存在
        if 'Date' in df.columns:
            df['date'] = pd.to_datetime(df['Date'])
        elif '开奖日期' in df.columns:
            df['date'] = pd.to_datetime(df['开奖日期'])
        else:
            # 尝试从第二列获取日期
            df['date'] = pd.to_datetime(df.iloc[:, 1])

        # 提取号码
        df['numbers'] = df[number_cols].values.tolist()

        self.raw_data = df[['date', 'numbers']].copy()
        self.raw_data = self.raw_data.sort_values('date').reset_index(drop=True)

        logger.info(f"Loaded {len(self.raw_data)} records, date range: {self.raw_data['date'].min()} to {self.raw_data['date'].max()}")

        return self.raw_data

    def create_number_features(self, window_sizes: List[int] = [5, 10, 20, 50]) -> pd.DataFrame:
        """
        为每个号码创建时间序列特征

        Features:
        - appearance: 当期是否出现 (0/1)
        - gap: 距离上次出现的期数(遗漏值)
        - frequency_N: 最近N期出现次数
        - momentum: 出现动量(短期频率-长期频率)
        - zone_heat: 所在区间热度
        """
        logger.info("Creating number features...")

        records = []

        for idx, row in self.raw_data.iterrows():
            date = row['date']
            numbers_set = set(row['numbers'])

            for num in self.number_range:
                record = {
                    'date': date,
                    'item_id': f'num_{num}',
                    'number': num,
                    'appearance': 1 if num in numbers_set else 0
                }
                records.append(record)

        df = pd.DataFrame(records)

        # 计算滚动特征
        for num in self.number_range:
            mask = df['item_id'] == f'num_{num}'
            num_data = df.loc[mask, 'appearance'].copy()

            # 遗漏值 (gap)
            gaps = []
            last_appear = -1
            for i, (idx, val) in enumerate(num_data.items()):
                if val == 1:
                    gaps.append(0)
                    last_appear = i
                else:
                    gaps.append(i - last_appear if last_appear >= 0 else i + 1)
            df.loc[mask, 'gap'] = gaps

            # 滚动频率
            for window in window_sizes:
                df.loc[mask, f'freq_{window}'] = num_data.rolling(window=window, min_periods=1).sum()

            # 动量 (短期 - 长期)
            df.loc[mask, 'momentum'] = df.loc[mask, 'freq_5'] / 5 - df.loc[mask, 'freq_50'] / 50

        # 区间热度
        df['zone'] = pd.cut(df['number'], bins=[0, 20, 40, 60, 80], labels=[1, 2, 3, 4])

        self.feature_df = df
        logger.info(f"Created features for {len(df)} records")

        return df

    def prepare_timeseries_data(self, target_col: str = 'gap') -> TimeSeriesDataFrame:
        """
        准备AutoGluon TimeSeriesDataFrame格式的数据

        Args:
            target_col: 预测目标列 ('gap', 'appearance', 'freq_5', etc.)
        """
        logger.info(f"Preparing TimeSeriesDataFrame with target: {target_col}")

        # 选择需要的列
        ts_df = self.feature_df[['date', 'item_id', target_col]].copy()
        ts_df = ts_df.rename(columns={target_col: 'target'})

        # 转换为TimeSeriesDataFrame
        self.ts_data = TimeSeriesDataFrame.from_data_frame(
            ts_df,
            id_column='item_id',
            timestamp_column='date'
        )

        logger.info(f"TimeSeriesDataFrame shape: {self.ts_data.shape}")
        logger.info(f"Number of time series: {len(self.ts_data.item_ids)}")

        return self.ts_data

    def train_predictor(
        self,
        prediction_length: int = 1,
        time_limit: int = 300,
        presets: str = 'medium_quality',
        eval_metric: str = 'WQL'
    ) -> TimeSeriesPredictor:
        """
        训练时间序列预测器

        Args:
            prediction_length: 预测步长
            time_limit: 训练时间限制(秒)
            presets: 预设配置 ('fast_training', 'medium_quality', 'high_quality', 'best_quality')
            eval_metric: 评估指标 ('WQL' for quantile loss, 'MASE', 'RMSE', etc.)
        """
        logger.info(f"Training predictor with presets={presets}, time_limit={time_limit}s")

        # 创建预测器
        self.predictor = TimeSeriesPredictor(
            prediction_length=prediction_length,
            eval_metric=eval_metric,
            quantile_levels=self.quantiles,
            path=f'checkpoints/autogluon_ts_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        )

        # 训练
        self.predictor.fit(
            train_data=self.ts_data,
            time_limit=time_limit,
            presets=presets,
            verbosity=2
        )

        # 显示排行榜
        leaderboard = self.predictor.leaderboard()
        logger.info(f"Training completed. Best model: {leaderboard.iloc[0]['model']}")

        return self.predictor

    def predict_probabilities(self) -> Dict[int, Dict]:
        """
        预测每个号码的出现概率

        Returns:
            Dict[number] -> {
                'prob': 出现概率,
                'quantiles': {0.1: val, 0.25: val, ...},
                'expected_gap': 预期遗漏值,
                'score': 综合得分
            }
        """
        logger.info("Predicting probabilities for each number...")

        # 获取预测
        predictions = self.predictor.predict(self.ts_data)

        results = {}

        for num in self.number_range:
            item_id = f'num_{num}'
            pred = predictions.loc[item_id]

            # 获取分位数预测
            quantile_cols = [c for c in pred.columns if c.startswith('0.')]
            quantile_values = {float(c): pred[c].values[0] for c in quantile_cols}

            # 获取点预测 (中位数)
            median_pred = pred['mean'].values[0] if 'mean' in pred.columns else quantile_values.get(0.5, 0)

            # 计算出现概率 (基于遗漏值预测)
            # 如果预测的遗漏值接近0，说明即将出现
            current_gap = self.feature_df[self.feature_df['item_id'] == item_id]['gap'].iloc[-1]

            # 概率计算: 使用遗漏值分布
            # P(出现) ≈ 1 - P(继续遗漏)
            expected_gap = median_pred

            # 使用分位数估计概率
            # 如果当前遗漏值已超过P75预测，出现概率高
            p25 = quantile_values.get(0.25, median_pred * 0.8)
            p75 = quantile_values.get(0.75, median_pred * 1.2)

            if current_gap >= p75:
                prob = 0.75  # 高概率出现
            elif current_gap >= median_pred:
                prob = 0.5
            elif current_gap >= p25:
                prob = 0.35
            else:
                prob = 0.25  # 低概率

            # 综合得分
            score = prob * 100 + (current_gap / max(expected_gap, 1)) * 10

            results[num] = {
                'prob': prob,
                'quantiles': quantile_values,
                'expected_gap': expected_gap,
                'current_gap': current_gap,
                'score': score
            }

        self.predictions = results
        logger.info("Prediction completed")

        return results

    def generate_recommendations(
        self,
        n_select: int = 10,
        strategy: str = 'balanced'
    ) -> Dict[str, List[int]]:
        """
        生成选号推荐

        Args:
            n_select: 选择号码数量
            strategy: 策略类型
                - 'high_prob': 选择概率最高的
                - 'balanced': 平衡区间分布
                - 'quantile_spread': 分位数分散策略
        """
        logger.info(f"Generating recommendations with strategy={strategy}")

        if self.predictions is None:
            raise ValueError("Please run predict_probabilities first")

        # 按得分排序
        sorted_nums = sorted(
            self.predictions.items(),
            key=lambda x: x[1]['score'],
            reverse=True
        )

        recommendations = {}

        if strategy == 'high_prob':
            # 直接选最高得分的
            selected = [num for num, _ in sorted_nums[:n_select]]
            recommendations['high_prob'] = sorted(selected)

        elif strategy == 'balanced':
            # 平衡四个区间
            zones = {1: [], 2: [], 3: [], 4: []}
            for num, data in sorted_nums:
                zone = (num - 1) // 20 + 1
                if len(zones[zone]) < 3:  # 每区间最多3个
                    zones[zone].append(num)

            selected = []
            per_zone = n_select // 4
            for zone in [1, 2, 3, 4]:
                selected.extend(zones[zone][:per_zone + (1 if zone <= n_select % 4 else 0)])

            recommendations['balanced'] = sorted(selected[:n_select])

        elif strategy == 'quantile_spread':
            # 根据分位数分散选择
            # 选择P10最低(即将出现)和P90最高(稳定性)的号码
            p10_sorted = sorted(
                self.predictions.items(),
                key=lambda x: x[1]['quantiles'].get(0.1, 0)
            )
            p90_sorted = sorted(
                self.predictions.items(),
                key=lambda x: x[1]['quantiles'].get(0.9, 0),
                reverse=True
            )

            # 混合选择
            selected = []
            for i in range(n_select // 2):
                if p10_sorted[i][0] not in selected:
                    selected.append(p10_sorted[i][0])
            for i in range(n_select - len(selected)):
                if p90_sorted[i][0] not in selected:
                    selected.append(p90_sorted[i][0])

            recommendations['quantile_spread'] = sorted(selected[:n_select])

        # 添加不同数量的推荐
        top_scores = [num for num, _ in sorted_nums]
        recommendations['top_10'] = sorted(top_scores[:10])
        recommendations['top_9'] = sorted(top_scores[:9])
        recommendations['top_8'] = sorted(top_scores[:8])
        recommendations['top_7'] = sorted(top_scores[:7])
        recommendations['top_6'] = sorted(top_scores[:6])
        recommendations['top_5'] = sorted(top_scores[:5])

        return recommendations

    def get_probability_report(self) -> pd.DataFrame:
        """生成概率分析报告"""
        if self.predictions is None:
            raise ValueError("Please run predict_probabilities first")

        records = []
        for num, data in self.predictions.items():
            record = {
                '号码': num,
                '出现概率': f"{data['prob']:.1%}",
                '综合得分': f"{data['score']:.1f}",
                '当前遗漏': data['current_gap'],
                '预期遗漏': f"{data['expected_gap']:.1f}",
                'P10': f"{data['quantiles'].get(0.1, 0):.1f}",
                'P50': f"{data['quantiles'].get(0.5, 0):.1f}",
                'P90': f"{data['quantiles'].get(0.9, 0):.1f}",
            }
            records.append(record)

        df = pd.DataFrame(records)
        df = df.sort_values('综合得分', ascending=False, key=lambda x: x.str.replace('%', '').astype(float))

        return df


def run_full_prediction(data_path: str = None, time_limit: int = 180) -> Dict:
    """
    运行完整预测流程

    Args:
        data_path: 数据路径
        time_limit: 训练时间限制

    Returns:
        预测结果字典
    """
    logger.info("="*60)
    logger.info("Starting AutoGluon Time Series Prediction")
    logger.info("="*60)

    # 初始化预测器
    predictor = KL8TimeSeriesPredictor(data_path)

    # 加载数据
    predictor.load_data()

    # 创建特征
    predictor.create_number_features()

    # 准备时间序列数据 (使用遗漏值作为目标)
    predictor.prepare_timeseries_data(target_col='gap')

    # 训练模型
    predictor.train_predictor(
        prediction_length=1,
        time_limit=time_limit,
        presets='medium_quality',
        eval_metric='WQL'  # Weighted Quantile Loss
    )

    # 预测概率
    probabilities = predictor.predict_probabilities()

    # 生成推荐
    recommendations = predictor.generate_recommendations(n_select=10, strategy='balanced')

    # 生成报告
    report_df = predictor.get_probability_report()

    return {
        'predictor': predictor,
        'probabilities': probabilities,
        'recommendations': recommendations,
        'report': report_df
    }


if __name__ == '__main__':
    # 运行预测
    results = run_full_prediction(
        data_path='data/kl8/kl8_data.csv',
        time_limit=180
    )

    # 显示Top 20
    print("\n" + "="*60)
    print("Top 20 Numbers by Probability Score")
    print("="*60)
    print(results['report'].head(20).to_string(index=False))

    # 显示推荐
    print("\n" + "="*60)
    print("Recommendations")
    print("="*60)
    for strategy, numbers in results['recommendations'].items():
        print(f"{strategy}: {numbers}")
