#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AutoGluon TimeSeries KL8 Predictor (v2.0)
==========================================
基于AutoGluon 1.5.0官方文档的完整时间序列预测实现

核心特性:
1. 标准分位数: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
2. 多窗口回测 (Multiple Cutoff Backtesting)
3. 概率分布预测
4. WQL (Weighted Quantile Loss) 评估
5. Chronos-2 基础模型支持

参考文档:
- https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-indepth.html
- https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-quickstart.html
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


class KL8AutoGluonPredictor:
    """
    KL8彩票AutoGluon时间序列预测器

    基于官方文档实现的完整功能:
    - 标准9分位数概率预测
    - 多窗口回测验证
    - 模型排行榜评估
    """

    # 官方默认分位数
    DEFAULT_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(
        self,
        data_path: str = "data/kl8/kl8_data.csv",
        prediction_length: int = 1,
        quantile_levels: List[float] = None,
        eval_metric: str = "WQL",
        model_path: str = None
    ):
        """
        初始化预测器

        Args:
            data_path: 数据文件路径
            prediction_length: 预测步长
            quantile_levels: 分位数级别，默认[0.1-0.9]
            eval_metric: 评估指标 (WQL, SQL, MASE, RMSE等)
            model_path: 模型保存路径
        """
        self.data_path = data_path
        self.prediction_length = prediction_length
        self.quantile_levels = quantile_levels or self.DEFAULT_QUANTILE_LEVELS
        self.eval_metric = eval_metric
        self.model_path = model_path or f"checkpoints/autogluon_kl8_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.raw_data = None
        self.ts_data = None
        self.train_data = None
        self.test_data = None
        self.predictor = None
        self.predictions = None
        self.backtest_results = None

        # KL8号码范围
        self.number_range = range(1, 81)

    def load_and_prepare_data(self) -> TimeSeriesDataFrame:
        """
        加载数据并转换为TimeSeriesDataFrame格式
        """
        logger.info(f"Loading data from {self.data_path}")

        # 读取原始数据
        df = pd.read_csv(self.data_path, low_memory=False)
        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        # 提取日期和号码
        df['date'] = pd.to_datetime(df['Date'])
        df['numbers'] = df[number_cols].apply(lambda x: set(x.values), axis=1)

        self.raw_data = df[['date', 'numbers']].sort_values('date').reset_index(drop=True)
        logger.info(f"Loaded {len(self.raw_data)} periods")

        # 为每个号码创建时间序列
        # 特征: 出现(1)/未出现(0)的二元序列
        records = []
        for idx, row in self.raw_data.iterrows():
            timestamp = idx  # 使用索引作为时间戳
            for num in self.number_range:
                records.append({
                    'item_id': f'num_{num:02d}',
                    'timestamp': timestamp,
                    'target': 1.0 if num in row['numbers'] else 0.0
                })

        ts_df = pd.DataFrame(records)

        # 转换为TimeSeriesDataFrame
        self.ts_data = TimeSeriesDataFrame.from_data_frame(
            ts_df,
            id_column='item_id',
            timestamp_column='timestamp'
        )

        logger.info(f"Created TimeSeriesDataFrame: {self.ts_data.shape}")
        logger.info(f"Number of time series: {len(self.ts_data.item_ids)}")
        logger.info(f"Time series length: {len(self.ts_data) // len(self.ts_data.item_ids)}")

        return self.ts_data

    def split_data(self, num_test_windows: int = 3) -> Tuple[TimeSeriesDataFrame, TimeSeriesDataFrame]:
        """
        划分训练和测试数据用于回测

        Args:
            num_test_windows: 测试窗口数量

        Returns:
            (train_data, test_data)
        """
        if self.ts_data is None:
            raise ValueError("Please load data first")

        # 根据官方文档方法划分数据
        test_length = num_test_windows * self.prediction_length
        self.train_data, self.test_data = self.ts_data.train_test_split(test_length)

        logger.info(f"Train data shape: {self.train_data.shape}")
        logger.info(f"Test data shape: {self.test_data.shape}")

        return self.train_data, self.test_data

    def train(
        self,
        time_limit: int = 300,
        presets: str = "medium_quality",
        hyperparameters: Dict = None,
        excluded_model_types: List[str] = None
    ) -> TimeSeriesPredictor:
        """
        训练时间序列预测模型

        Args:
            time_limit: 训练时间限制(秒)
            presets: 预设配置
                - 'fast_training': 快速训练
                - 'medium_quality': 中等质量(默认)
                - 'high_quality': 高质量
                - 'best_quality': 最佳质量
            hyperparameters: 自定义超参数
            excluded_model_types: 排除的模型类型
        """
        if self.train_data is None:
            raise ValueError("Please split data first")

        logger.info(f"Training with presets={presets}, time_limit={time_limit}s")
        logger.info(f"Quantile levels: {self.quantile_levels}")

        # 创建预测器
        self.predictor = TimeSeriesPredictor(
            prediction_length=self.prediction_length,
            eval_metric=self.eval_metric,
            quantile_levels=self.quantile_levels,
            path=self.model_path,
            verbosity=2
        )

        # 准备训练参数
        fit_kwargs = {
            'train_data': self.train_data,
            'time_limit': time_limit,
            'presets': presets,
        }

        if hyperparameters:
            fit_kwargs['hyperparameters'] = hyperparameters
        if excluded_model_types:
            fit_kwargs['excluded_model_types'] = excluded_model_types

        # 训练模型
        self.predictor.fit(**fit_kwargs)

        # 显示排行榜
        leaderboard = self.predictor.leaderboard()
        logger.info(f"\nModel Leaderboard:\n{leaderboard.to_string()}")

        return self.predictor

    def backtest(self, num_windows: int = 3) -> pd.DataFrame:
        """
        多窗口回测评估

        根据官方文档实现:
        https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-indepth.html#backtesting-using-multiple-cutoffs

        Args:
            num_windows: 回测窗口数量

        Returns:
            回测结果DataFrame
        """
        if self.predictor is None:
            raise ValueError("Please train model first")
        if self.test_data is None:
            raise ValueError("Please split data first")

        logger.info(f"Running backtest with {num_windows} windows...")

        results = []

        # 多cutoff回测
        for i, cutoff in enumerate(range(-num_windows * self.prediction_length, 0, self.prediction_length)):
            logger.info(f"Evaluating window {i+1}/{num_windows}, cutoff={cutoff}")

            try:
                # evaluate() 返回 dict[str, float]，提取主要指标
                score_dict = self.predictor.evaluate(self.test_data, cutoff=cutoff)
                # 获取主评估指标的分数
                metric_score = score_dict.get(self.eval_metric, list(score_dict.values())[0])
                results.append({
                    'window': i + 1,
                    'cutoff': cutoff,
                    'score': metric_score,
                    'all_metrics': score_dict
                })
                logger.info(f"  Score ({self.eval_metric}): {metric_score:.4f}")
            except Exception as e:
                logger.warning(f"  Error: {e}")

        self.backtest_results = pd.DataFrame(results)

        # 计算平均分数
        if len(self.backtest_results) > 0:
            avg_score = self.backtest_results['score'].mean()
            logger.info(f"\nAverage backtest score: {avg_score:.4f}")

        return self.backtest_results

    def predict(self) -> Dict[int, Dict]:
        """
        生成预测并计算每个号码的概率

        Returns:
            Dict[number] -> {
                'quantiles': {0.1: val, ..., 0.9: val},
                'mean': 均值预测,
                'prob_score': 概率得分
            }
        """
        if self.predictor is None:
            raise ValueError("Please train model first")

        logger.info("Generating predictions...")

        # 获取预测
        predictions = self.predictor.predict(self.ts_data)

        results = {}

        for num in self.number_range:
            item_id = f'num_{num:02d}'
            pred = predictions.loc[item_id]

            # 提取分位数预测
            quantiles = {}
            for q in self.quantile_levels:
                col = str(q)
                if col in pred.columns:
                    quantiles[q] = float(pred[col].values[0])

            # 均值预测
            mean_pred = float(pred['mean'].values[0]) if 'mean' in pred.columns else quantiles.get(0.5, 0.25)

            # 计算概率得分
            # 基于预测值和分位数分布
            prob_score = self._calculate_prob_score(num, mean_pred, quantiles)

            results[num] = {
                'quantiles': quantiles,
                'mean': mean_pred,
                'prob_score': prob_score
            }

        self.predictions = results
        logger.info("Predictions generated")

        return results

    def _calculate_prob_score(self, num: int, mean_pred: float, quantiles: Dict[float, float]) -> float:
        """
        计算综合概率得分

        综合考虑:
        - 均值预测 (出现概率)
        - 分位数分布宽度 (预测确定性)
        - 上尾概率 (P90)
        """
        # 基础分数: 均值预测
        base_score = mean_pred * 100

        # 确定性调整: 分位数区间越窄越确定
        if 0.1 in quantiles and 0.9 in quantiles:
            spread = quantiles[0.9] - quantiles[0.1]
            certainty_bonus = max(0, (1 - spread) * 10)
        else:
            certainty_bonus = 0

        # 上尾调整: P90越高越可能出现
        if 0.9 in quantiles:
            upper_bonus = quantiles[0.9] * 10
        else:
            upper_bonus = 0

        return base_score + certainty_bonus + upper_bonus

    def get_recommendations(self, top_n: int = 10) -> Dict[str, List[int]]:
        """
        生成选号推荐

        Args:
            top_n: 推荐号码数量

        Returns:
            多种策略的推荐
        """
        if self.predictions is None:
            raise ValueError("Please run predict first")

        # 按概率得分排序
        sorted_nums = sorted(
            self.predictions.items(),
            key=lambda x: x[1]['prob_score'],
            reverse=True
        )

        recommendations = {}

        # 策略1: 高概率选号
        high_prob = sorted([num for num, _ in sorted_nums[:top_n]])
        recommendations['high_prob_10'] = high_prob
        recommendations['high_prob_9'] = sorted([num for num, _ in sorted_nums[:9]])
        recommendations['high_prob_8'] = sorted([num for num, _ in sorted_nums[:8]])
        recommendations['high_prob_7'] = sorted([num for num, _ in sorted_nums[:7]])
        recommendations['high_prob_6'] = sorted([num for num, _ in sorted_nums[:6]])
        recommendations['high_prob_5'] = sorted([num for num, _ in sorted_nums[:5]])

        # 策略2: 区间平衡
        zones = {1: [], 2: [], 3: [], 4: []}
        for num, data in sorted_nums:
            zone = (num - 1) // 20 + 1
            if len(zones[zone]) < 4:
                zones[zone].append(num)

        balanced = []
        zone_quota = [3, 3, 2, 2]
        for i, zone in enumerate([1, 2, 3, 4]):
            balanced.extend(zones[zone][:zone_quota[i]])
        recommendations['balanced_10'] = sorted(balanced[:10])

        # 策略3: 高P90选号 (上尾概率高)
        sorted_by_p90 = sorted(
            [(num, data['quantiles'].get(0.9, 0)) for num, data in self.predictions.items()],
            key=lambda x: x[1],
            reverse=True
        )
        recommendations['high_p90_10'] = sorted([num for num, _ in sorted_by_p90[:10]])

        return recommendations

    def generate_report(self) -> str:
        """生成完整的预测报告"""
        if self.predictions is None:
            raise ValueError("Please run predict first")

        report = []
        report.append("=" * 80)
        report.append("AutoGluon TimeSeries KL8 Prediction Report")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 80)

        # 分位数配置
        report.append(f"\nQuantile Levels: {self.quantile_levels}")
        report.append(f"Evaluation Metric: {self.eval_metric}")

        # 回测结果
        if self.backtest_results is not None:
            report.append("\n--- Backtest Results ---")
            for _, row in self.backtest_results.iterrows():
                report.append(f"Window {row['window']}: {row['score']:.4f}")
            report.append(f"Average: {self.backtest_results['score'].mean():.4f}")

        # Top 20预测
        sorted_preds = sorted(
            self.predictions.items(),
            key=lambda x: x[1]['prob_score'],
            reverse=True
        )

        report.append("\n--- Top 20 Numbers by Probability Score ---")
        report.append(f"{'Num':^6} {'Score':^10} {'Mean':^10} {'P10':^8} {'P50':^8} {'P90':^8}")
        report.append("-" * 60)

        for num, data in sorted_preds[:20]:
            q = data['quantiles']
            report.append(
                f"{num:^6} {data['prob_score']:^10.2f} {data['mean']:^10.3f} "
                f"{q.get(0.1, 0):^8.3f} {q.get(0.5, 0):^8.3f} {q.get(0.9, 0):^8.3f}"
            )

        # 推荐
        recs = self.get_recommendations()
        report.append("\n--- Recommendations ---")
        for strategy, numbers in recs.items():
            report.append(f"{strategy}: {numbers}")

        return "\n".join(report)

    def save_results(self, output_dir: str) -> None:
        """保存结果到文件"""
        os.makedirs(output_dir, exist_ok=True)

        # 保存预测数据
        if self.predictions:
            pred_file = os.path.join(output_dir, "autogluon_predictions.json")
            save_data = {
                'quantile_levels': self.quantile_levels,
                'predictions': {
                    str(num): {
                        'quantiles': {str(k): v for k, v in data['quantiles'].items()},
                        'mean': data['mean'],
                        'prob_score': data['prob_score']
                    }
                    for num, data in self.predictions.items()
                },
                'recommendations': self.get_recommendations()
            }
            with open(pred_file, 'w') as f:
                json.dump(save_data, f, indent=2)
            logger.info(f"Saved predictions to {pred_file}")

        # 保存报告
        report_file = os.path.join(output_dir, "autogluon_report.txt")
        with open(report_file, 'w') as f:
            f.write(self.generate_report())
        logger.info(f"Saved report to {report_file}")


def run_full_experiment(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None,
    time_limit: int = 180,
    presets: str = "medium_quality",
    num_backtest_windows: int = 3
) -> Dict[str, Any]:
    """
    运行完整实验

    Args:
        data_path: 数据路径
        output_dir: 输出目录
        time_limit: 训练时间限制
        presets: 预设配置
        num_backtest_windows: 回测窗口数

    Returns:
        实验结果字典
    """
    logger.info("=" * 60)
    logger.info("Starting AutoGluon TimeSeries Experiment")
    logger.info("=" * 60)

    # 设置输出目录
    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"

    # 初始化预测器
    predictor = KL8AutoGluonPredictor(
        data_path=data_path,
        prediction_length=1,
        # 使用官方默认的9分位数
        quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        eval_metric="WQL"
    )

    # 加载数据
    predictor.load_and_prepare_data()

    # 划分数据
    predictor.split_data(num_test_windows=num_backtest_windows)

    # 训练模型
    predictor.train(
        time_limit=time_limit,
        presets=presets
    )

    # 回测评估
    backtest_results = predictor.backtest(num_windows=num_backtest_windows)

    # 生成预测
    predictions = predictor.predict()

    # 获取推荐
    recommendations = predictor.get_recommendations()

    # 生成报告
    report = predictor.generate_report()
    print("\n" + report)

    # 保存结果
    predictor.save_results(output_dir)

    return {
        'predictor': predictor,
        'backtest_results': backtest_results,
        'predictions': predictions,
        'recommendations': recommendations,
        'report': report
    }


if __name__ == '__main__':
    # 运行完整实验
    results = run_full_experiment(
        data_path='data/kl8/kl8_data.csv',
        output_dir='results/kl8/20260116',
        time_limit=180,  # 3分钟
        presets='medium_quality',
        num_backtest_windows=3
    )

    print("\n" + "=" * 60)
    print("Experiment completed!")
    print("=" * 60)
    print(f"\nRecommendations:")
    for strategy, numbers in results['recommendations'].items():
        print(f"  {strategy}: {numbers}")
