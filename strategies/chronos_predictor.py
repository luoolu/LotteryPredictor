#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Chronos Foundation Model Predictor - 时间序列基础模型预测器
============================================================

集成Amazon Chronos预训练模型进行零样本时间序列预测

Chronos特点:
1. 基于LLM架构的时间序列模型
2. 在大规模多领域数据上预训练
3. 支持零样本预测（无需训练）
4. 输出概率分布而非点估计

Reference: https://github.com/amazon-science/chronos-forecasting

Author: LotteryPredictor Research Team
Date: 2026-01-25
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
from collections import Counter

import numpy as np
import pandas as pd
import torch

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ChronosPredictor:
    """
    Chronos时间序列基础模型预测器

    使用预训练的Chronos模型进行彩票号码概率预测
    """

    # 可用模型
    AVAILABLE_MODELS = {
        'tiny': 'amazon/chronos-t5-tiny',      # 8M params
        'mini': 'amazon/chronos-t5-mini',      # 20M params
        'small': 'amazon/chronos-t5-small',    # 46M params
        'base': 'amazon/chronos-t5-base',      # 200M params
        'large': 'amazon/chronos-t5-large',    # 710M params
    }

    def __init__(
        self,
        model_size: str = 'small',
        device: str = 'auto',
        prediction_length: int = 1,
        num_samples: int = 100
    ):
        """
        初始化Chronos预测器

        Args:
            model_size: 模型大小 ('tiny', 'mini', 'small', 'base', 'large')
            device: 设备 ('auto', 'cuda', 'cpu')
            prediction_length: 预测长度
            num_samples: 采样数量
        """
        self.model_size = model_size
        self.model_name = self.AVAILABLE_MODELS.get(model_size, self.AVAILABLE_MODELS['small'])
        self.prediction_length = prediction_length
        self.num_samples = num_samples

        # 设备设置
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        self.pipeline = None
        self.is_loaded = False

        # KL8参数
        self.total_numbers = 80
        self.draw_size = 20

    def load_model(self) -> bool:
        """
        加载Chronos模型

        Returns:
            是否加载成功
        """
        try:
            from chronos import ChronosPipeline

            logger.info(f"Loading Chronos model: {self.model_name} on {self.device}")

            self.pipeline = ChronosPipeline.from_pretrained(
                self.model_name,
                device_map=self.device,
                torch_dtype=torch.float32 if self.device == 'cpu' else torch.bfloat16
            )

            self.is_loaded = True
            logger.info("Chronos model loaded successfully")
            return True

        except ImportError:
            logger.warning("Chronos not installed. Install with: pip install chronos-forecasting")
            return False
        except Exception as e:
            logger.error(f"Failed to load Chronos model: {e}")
            return False

    def prepare_number_series(self, data: pd.DataFrame) -> Dict[int, torch.Tensor]:
        """
        为每个号码准备时间序列数据

        将KL8开奖数据转换为80个二元时间序列（每个号码是否出现）
        """
        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        # 创建每个号码的出现序列
        series_dict = {}

        for num in range(1, self.total_numbers + 1):
            # 构建二元序列：1=出现，0=未出现
            occurrence = []
            for _, row in data.iterrows():
                drawn_numbers = set(row[number_cols].values)
                occurrence.append(1.0 if num in drawn_numbers else 0.0)

            series_dict[num] = torch.tensor(occurrence, dtype=torch.float32)

        return series_dict

    def predict_probabilities(
        self,
        data: pd.DataFrame,
        context_length: int = 100
    ) -> Dict[int, Dict]:
        """
        使用Chronos预测每个号码的出现概率

        Args:
            data: 历史数据
            context_length: 上下文长度

        Returns:
            每个号码的预测结果
        """
        if not self.is_loaded:
            if not self.load_model():
                return self._fallback_prediction(data)

        logger.info("Preparing number series...")
        series_dict = self.prepare_number_series(data)

        results = {}

        logger.info(f"Predicting with Chronos ({self.model_size})...")

        for num in range(1, self.total_numbers + 1):
            series = series_dict[num]

            # 使用最近的context_length期数据
            context = series[-context_length:].unsqueeze(0)  # [1, context_length]

            try:
                # Chronos预测
                forecast = self.pipeline.predict(
                    context,
                    prediction_length=self.prediction_length,
                    num_samples=self.num_samples
                )

                # forecast shape: [1, num_samples, prediction_length]
                samples = forecast[0, :, 0].numpy()  # [num_samples]

                # 计算统计量
                mean_pred = np.mean(samples)
                std_pred = np.std(samples)
                median_pred = np.median(samples)

                # 计算概率（样本中预测值>0.5的比例）
                prob = np.mean(samples > 0.5)

                # 计算分位数
                quantiles = {
                    0.1: np.percentile(samples, 10),
                    0.25: np.percentile(samples, 25),
                    0.5: np.percentile(samples, 50),
                    0.75: np.percentile(samples, 75),
                    0.9: np.percentile(samples, 90),
                }

                results[num] = {
                    'mean': float(mean_pred),
                    'std': float(std_pred),
                    'median': float(median_pred),
                    'probability': float(prob),
                    'quantiles': quantiles,
                    'samples': samples.tolist()[:10]  # 只保存前10个样本
                }

            except Exception as e:
                logger.warning(f"Prediction failed for number {num}: {e}")
                results[num] = {
                    'mean': 0.25,
                    'std': 0.1,
                    'median': 0.25,
                    'probability': 0.25,
                    'quantiles': {0.1: 0.1, 0.25: 0.2, 0.5: 0.25, 0.75: 0.3, 0.9: 0.4},
                    'samples': []
                }

        return results

    def _fallback_prediction(self, data: pd.DataFrame) -> Dict[int, Dict]:
        """
        备用预测方法（当Chronos不可用时）

        使用历史频率估计
        """
        logger.info("Using fallback prediction (historical frequency)")

        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        recent = data.tail(50)

        freq = Counter()
        for _, row in recent.iterrows():
            for col in number_cols:
                freq[int(row[col])] += 1

        total_draws = len(recent) * self.draw_size
        results = {}

        for num in range(1, self.total_numbers + 1):
            count = freq.get(num, 0)
            prob = count / len(recent)
            expected_prob = self.draw_size / self.total_numbers  # 0.25

            results[num] = {
                'mean': prob,
                'std': 0.1,
                'median': prob,
                'probability': prob,
                'quantiles': {
                    0.1: max(0, prob - 0.1),
                    0.25: max(0, prob - 0.05),
                    0.5: prob,
                    0.75: min(1, prob + 0.05),
                    0.9: min(1, prob + 0.1),
                },
                'samples': [],
                'fallback': True
            }

        return results

    def get_top_numbers(self, predictions: Dict[int, Dict], top_n: int = 20) -> List[Tuple[int, float]]:
        """
        获取概率最高的号码
        """
        sorted_nums = sorted(
            predictions.items(),
            key=lambda x: x[1]['probability'],
            reverse=True
        )
        return [(num, pred['probability']) for num, pred in sorted_nums[:top_n]]

    def generate_selection(
        self,
        predictions: Dict[int, Dict],
        n_numbers: int = 10,
        strategy: str = 'top_prob'
    ) -> List[int]:
        """
        基于预测生成选号

        Args:
            predictions: 预测结果
            n_numbers: 选择数量
            strategy: 策略 ('top_prob', 'balanced', 'diverse')
        """
        if strategy == 'top_prob':
            # 直接选择概率最高的
            top = self.get_top_numbers(predictions, n_numbers)
            return sorted([num for num, _ in top])

        elif strategy == 'balanced':
            # 区间平衡策略
            zones = {1: [], 2: [], 3: [], 4: []}
            for num, pred in predictions.items():
                zone = (num - 1) // 20 + 1
                zones[zone].append((num, pred['probability']))

            # 每个区间按概率排序
            for zone in zones:
                zones[zone].sort(key=lambda x: x[1], reverse=True)

            # 从每个区间选择
            selected = []
            per_zone = n_numbers // 4
            remainder = n_numbers % 4

            for zone in [1, 2, 3, 4]:
                count = per_zone + (1 if zone <= remainder else 0)
                for num, _ in zones[zone][:count]:
                    selected.append(num)

            return sorted(selected[:n_numbers])

        elif strategy == 'diverse':
            # 多样化策略：考虑尾数分散
            sorted_by_prob = sorted(predictions.items(), key=lambda x: x[1]['probability'], reverse=True)

            selected = []
            tails_used = set()

            for num, pred in sorted_by_prob:
                if len(selected) >= n_numbers:
                    break

                tail = num % 10
                if tail not in tails_used or len(tails_used) >= 8:
                    selected.append(num)
                    tails_used.add(tail)

            return sorted(selected[:n_numbers])

        return sorted([num for num, _ in self.get_top_numbers(predictions, n_numbers)])

    def get_prediction(self, historical_data: np.ndarray) -> 'ModelPrediction':
        """
        获取预测结果（兼容MultiModelFusion接口）

        Args:
            historical_data: 历史数据 (n_periods, 20)

        Returns:
            ModelPrediction对象
        """
        from dataclasses import dataclass
        from typing import Dict, List, Any

        @dataclass
        class ModelPrediction:
            """模型预测结果"""
            model_name: str
            number_scores: Dict[int, float]
            top_numbers: List[int]
            confidence: float
            metadata: Dict[str, Any]

        # 将numpy数组转换为DataFrame
        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]
        df = pd.DataFrame(historical_data, columns=number_cols)

        # 运行预测
        predictions = self.predict_probabilities(df)

        # 提取分数
        number_scores = {num: pred['probability'] for num, pred in predictions.items()}

        # 归一化
        total = sum(number_scores.values())
        if total > 0:
            number_scores = {k: v/total for k, v in number_scores.items()}

        # Top numbers
        sorted_nums = sorted(number_scores.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        # 计算置信度
        top_probs = [predictions[num]['probability'] for num in top_numbers[:10]]
        confidence = np.mean(top_probs) / 0.25 if predictions else 0.5  # 0.25是期望概率
        confidence = min(1.0, max(0.0, confidence))

        return ModelPrediction(
            model_name=f"Chronos-{self.model_size}",
            number_scores=number_scores,
            top_numbers=top_numbers,
            confidence=confidence,
            metadata={
                "model_size": self.model_size,
                "model_name": self.model_name,
                "is_loaded": self.is_loaded
            }
        )

    @property
    def is_available(self) -> bool:
        """检查模型是否可用"""
        if self.is_loaded:
            return True
        # 尝试加载
        return self.load_model()


class ChronosKL8Analyzer:
    """
    Chronos KL8分析器

    整合Chronos预测与其他策略
    """

    def __init__(self, data_path: str = "data/kl8/kl8_data.csv"):
        self.data_path = data_path
        self.data = None
        self.predictor = None
        self.predictions = None

    def load_data(self) -> pd.DataFrame:
        """加载数据"""
        logger.info(f"Loading data from {self.data_path}")
        self.data = pd.read_csv(self.data_path, low_memory=False)
        logger.info(f"Loaded {len(self.data)} periods")
        return self.data

    def run_analysis(self, model_size: str = 'small') -> Dict:
        """
        运行完整分析

        Args:
            model_size: Chronos模型大小
        """
        if self.data is None:
            self.load_data()

        # 初始化预测器
        self.predictor = ChronosPredictor(model_size=model_size)

        # 预测
        self.predictions = self.predictor.predict_probabilities(self.data)

        # 生成多种策略的选号
        results = {
            'predictions': self.predictions,
            'selections': {}
        }

        # 策略1: 概率最高
        results['selections']['top_probability'] = self.predictor.generate_selection(
            self.predictions, 10, 'top_prob'
        )

        # 策略2: 区间平衡
        results['selections']['balanced'] = self.predictor.generate_selection(
            self.predictions, 10, 'balanced'
        )

        # 策略3: 多样化
        results['selections']['diverse'] = self.predictor.generate_selection(
            self.predictions, 10, 'diverse'
        )

        # Top 20号码
        results['top_20'] = self.predictor.get_top_numbers(self.predictions, 20)

        return results

    def generate_report(self, results: Dict) -> str:
        """生成分析报告"""
        report = f"""# Chronos时间序列基础模型预测报告

*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*模型: {self.predictor.model_name if self.predictor else 'N/A'}*

---

## 模型简介

Chronos是Amazon开源的预训练时间序列基础模型：
- 基于T5 LLM架构
- 在大规模多领域数据上预训练
- 支持零样本预测
- 输出概率分布

---

## 预测结果

### Top 20 高概率号码

| 排名 | 号码 | 预测概率 | 置信区间 |
|------|------|----------|----------|
"""

        for i, (num, prob) in enumerate(results['top_20'], 1):
            pred = results['predictions'][num]
            ci_low = pred['quantiles'].get(0.1, 0)
            ci_high = pred['quantiles'].get(0.9, 1)
            report += f"| {i} | {num} | {prob:.3f} | [{ci_low:.3f}, {ci_high:.3f}] |\n"

        report += f"""
---

## 推荐选号方案

### 方案1: 高概率策略

**选号**: `{results['selections']['top_probability']}`

*直接选择预测概率最高的号码*

### 方案2: 区间平衡策略

**选号**: `{results['selections']['balanced']}`

*确保每个区间都有覆盖*

### 方案3: 多样化策略

**选号**: `{results['selections']['diverse']}`

*确保尾数分散*

---

## 技术说明

### Chronos模型特点

1. **零样本能力**: 无需针对彩票数据训练
2. **概率预测**: 输出完整概率分布而非点估计
3. **不确定性量化**: 提供预测置信区间

### 局限性

1. **彩票本质随机**: 任何模型都无法预测真随机
2. **数据独立性**: 历史开奖不影响未来结果
3. **研究目的**: 本系统仅供研究学习

---

## 重要提醒

**免责声明**: 彩票是随机游戏，任何预测方法都无法保证中奖。
本报告仅供研究参考，请理性投注，量力而行。
"""

        return report


def run_chronos_prediction(
    data_path: str = "data/kl8/kl8_data.csv",
    model_size: str = 'small',
    output_dir: str = None
) -> Dict:
    """
    运行Chronos预测并保存结果

    Args:
        data_path: 数据路径
        model_size: 模型大小
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"

    os.makedirs(output_dir, exist_ok=True)

    # 运行分析
    analyzer = ChronosKL8Analyzer(data_path)
    results = analyzer.run_analysis(model_size)

    # 生成报告
    report = analyzer.generate_report(results)

    # 保存报告
    report_path = os.path.join(output_dir, "chronos_prediction_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info(f"Report saved to {report_path}")

    # 保存预测数据
    pred_data = {
        'selections': results['selections'],
        'top_20': results['top_20'],
        'generated_at': datetime.now().isoformat()
    }

    pred_path = os.path.join(output_dir, "chronos_predictions.json")
    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(pred_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Predictions saved to {pred_path}")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Chronos Foundation Model KL8 Predictor")
    print("=" * 60)

    # 运行预测
    results = run_chronos_prediction(
        data_path="data/kl8/kl8_data.csv",
        model_size='small'
    )

    # 打印结果
    print("\n推荐选号方案:")
    for name, nums in results['selections'].items():
        print(f"  {name}: {nums}")

    print("\nTop 10 高概率号码:")
    for num, prob in results['top_20'][:10]:
        print(f"  {num}: {prob:.3f}")
