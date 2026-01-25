#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Foundation Models Integration - 时间序列基础模型集成
====================================================

集成多个预训练时间序列基础模型:
1. Google TimesFM 2.5 - 200M参数
2. Tsinghua Sundial - 128M参数
3. Amazon Chronos - 已有集成

支持:
- 零样本预测
- 概率分布输出
- 多模型融合
- GPU加速

Author: LotteryPredictor Research Team
Date: 2026-01-25

References:
- TimesFM: https://github.com/google-research/timesfm
- Sundial: https://github.com/thuml/Sundial
- Chronos: https://github.com/amazon-science/chronos-forecasting
"""

import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ModelPrediction:
    """模型预测结果"""
    model_name: str
    number_scores: Dict[int, float]
    top_numbers: List[int]
    confidence: float
    metadata: Dict[str, Any]


class TimesFMPredictor:
    """
    Google TimesFM 2.5 预测器

    基于Google Research开发的时间序列基础模型
    ICML 2024论文: "A decoder-only foundation model for time-series forecasting"

    特点:
    - 200M/500M参数
    - 支持零样本预测
    - 输出分位数估计
    - 最大上下文长度4096（v2.5）
    """

    def __init__(self, model_size: str = "200m"):
        """
        初始化TimesFM预测器

        Args:
            model_size: 模型大小 ("200m" 或 "500m")
        """
        self.model_size = model_size
        self.model = None
        self.is_available = False

        # 尝试加载模型
        self._load_model()

    def _load_model(self):
        """加载TimesFM模型"""
        try:
            import torch
            import timesfm

            logger.info(f"Loading TimesFM {self.model_size}...")

            # 设置精度
            torch.set_float32_matmul_precision("high")

            if self.model_size == "200m":
                self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                    "google/timesfm-2.5-200m-pytorch"
                )
            else:
                logger.warning(f"Model size {self.model_size} not directly supported, using 200m")
                self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                    "google/timesfm-2.5-200m-pytorch"
                )

            # 编译模型
            self.model.compile(
                timesfm.ForecastConfig(
                    max_context=1024,
                    max_horizon=256,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=True,
                    infer_is_positive=True,
                    fix_quantile_crossing=True,
                )
            )

            self.is_available = True
            logger.info("TimesFM loaded successfully")

        except ImportError:
            logger.warning("TimesFM not installed. Install with: pip install timesfm")
            self.is_available = False
        except Exception as e:
            logger.warning(f"Failed to load TimesFM: {e}")
            self.is_available = False

    def predict_number_probabilities(
        self,
        historical_data: np.ndarray,
        horizon: int = 1
    ) -> Dict[int, float]:
        """
        预测每个号码的概率

        Args:
            historical_data: 历史数据 (n_periods, 20)
            horizon: 预测步长

        Returns:
            每个号码的概率得分
        """
        if not self.is_available:
            logger.warning("TimesFM not available, returning uniform distribution")
            return {i: 1/80 for i in range(1, 81)}

        try:
            import torch

            scores = {}

            # 为每个号码构建时间序列
            for num in range(1, 81):
                # 构建该号码的出现序列
                series = np.array([1 if num in draw else 0 for draw in historical_data])

                # 使用滑动窗口平滑
                window_size = 10
                if len(series) > window_size:
                    smoothed = np.convolve(series, np.ones(window_size)/window_size, mode='valid')
                else:
                    smoothed = series

                # 预测
                point_forecast, quantile_forecast = self.model.forecast(
                    horizon=horizon,
                    inputs=[smoothed.astype(np.float32)]
                )

                # 取预测值的平均作为得分
                scores[num] = float(np.mean(point_forecast[0]))

            # 归一化
            total = sum(scores.values())
            if total > 0:
                scores = {k: v/total for k, v in scores.items()}

            return scores

        except Exception as e:
            logger.error(f"TimesFM prediction error: {e}")
            return {i: 1/80 for i in range(1, 81)}

    def get_prediction(self, historical_data: np.ndarray) -> ModelPrediction:
        """获取完整预测结果"""
        scores = self.predict_number_probabilities(historical_data)

        # Top numbers
        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        # 计算置信度
        top_scores = [s for _, s in sorted_nums[:10]]
        confidence = sum(top_scores) / (10 * max(scores.values())) if scores else 0.5

        return ModelPrediction(
            model_name="TimesFM-2.5",
            number_scores=scores,
            top_numbers=top_numbers,
            confidence=confidence,
            metadata={
                "model_size": self.model_size,
                "is_available": self.is_available
            }
        )


class SundialPredictor:
    """
    Tsinghua Sundial 预测器

    清华大学开发的生成式时间序列基础模型
    ICML 2025 Oral (Top 1%)

    特点:
    - 基于Flow Matching的TimeFlow Loss
    - 原生支持连续值时序
    - 输出完整概率分布
    - GIFT-Eval Benchmark第一名
    """

    def __init__(self, model_name: str = "thuml/sundial-base-128m"):
        """
        初始化Sundial预测器

        Args:
            model_name: HuggingFace模型名称
        """
        self.model_name = model_name
        self.model = None
        self.is_available = False

        self._load_model()

    def _load_model(self):
        """加载Sundial模型"""
        try:
            import torch
            from transformers import AutoModelForCausalLM

            logger.info(f"Loading Sundial from {self.model_name}...")

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )

            # 移动到GPU如果可用
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                logger.info("Sundial loaded on GPU")
            else:
                logger.info("Sundial loaded on CPU")

            self.is_available = True

        except ImportError:
            logger.warning("Transformers not installed or Sundial not available")
            self.is_available = False
        except Exception as e:
            logger.warning(f"Failed to load Sundial: {e}")
            self.is_available = False

    def predict_number_probabilities(
        self,
        historical_data: np.ndarray,
        num_samples: int = 50
    ) -> Dict[int, float]:
        """
        预测每个号码的概率

        Args:
            historical_data: 历史数据
            num_samples: 生成样本数

        Returns:
            每个号码的概率得分
        """
        if not self.is_available:
            logger.warning("Sundial not available, returning uniform distribution")
            return {i: 1/80 for i in range(1, 81)}

        try:
            import torch

            scores = Counter()

            # 为每个号码预测
            for num in range(1, 81):
                # 构建出现序列
                series = np.array([1 if num in draw else 0 for draw in historical_data])

                # 转换为tensor
                seqs = torch.tensor(series, dtype=torch.float32).unsqueeze(0)

                if torch.cuda.is_available():
                    seqs = seqs.cuda()

                # 生成预测
                with torch.no_grad():
                    output = self.model.generate(
                        seqs,
                        max_new_tokens=1,
                        num_samples=num_samples
                    )

                # 取最后一个时间步的平均值作为概率
                predictions = output[:, -1, :].cpu().numpy()
                avg_prob = np.mean(predictions)

                # 将原始输出转换为0-1范围的概率
                prob = 1 / (1 + np.exp(-avg_prob))  # sigmoid
                scores[num] = prob

            # 归一化
            total = sum(scores.values())
            if total > 0:
                scores = {k: v/total for k, v in scores.items()}

            return dict(scores)

        except Exception as e:
            logger.error(f"Sundial prediction error: {e}")
            return {i: 1/80 for i in range(1, 81)}

    def get_prediction(self, historical_data: np.ndarray) -> ModelPrediction:
        """获取完整预测结果"""
        scores = self.predict_number_probabilities(historical_data)

        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        top_scores = [s for _, s in sorted_nums[:10]]
        confidence = sum(top_scores) / (10 * max(scores.values())) if scores else 0.5

        return ModelPrediction(
            model_name="Sundial-128M",
            number_scores=scores,
            top_numbers=top_numbers,
            confidence=confidence,
            metadata={
                "model_name": self.model_name,
                "is_available": self.is_available
            }
        )


class FallbackTimeSeriesPredictor:
    """
    后备时间序列预测器

    当基础模型不可用时使用的轻量级预测器
    基于简单的统计方法
    """

    def __init__(self):
        self.is_available = True

    def predict_with_arima(self, series: np.ndarray) -> float:
        """简化的ARIMA预测"""
        try:
            from statsmodels.tsa.arima.model import ARIMA

            if len(series) < 10:
                return np.mean(series)

            model = ARIMA(series, order=(1, 0, 1))
            fitted = model.fit()
            forecast = fitted.forecast(steps=1)
            return float(forecast[0])

        except Exception:
            # 使用简单移动平均
            return float(np.mean(series[-10:]))

    def predict_with_exponential_smoothing(self, series: np.ndarray, alpha: float = 0.3) -> float:
        """指数平滑预测"""
        if len(series) < 2:
            return float(np.mean(series)) if len(series) > 0 else 0.5

        # 简单指数平滑
        result = series[0]
        for val in series[1:]:
            result = alpha * val + (1 - alpha) * result

        return float(result)

    def predict_number_probabilities(self, historical_data: np.ndarray) -> Dict[int, float]:
        """预测每个号码的概率"""
        scores = {}

        for num in range(1, 81):
            series = np.array([1 if num in draw else 0 for draw in historical_data])

            # 使用指数平滑
            prob = self.predict_with_exponential_smoothing(series)
            scores[num] = max(0, min(1, prob))  # 裁剪到0-1

        # 归一化
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}

        return scores

    def get_prediction(self, historical_data: np.ndarray) -> ModelPrediction:
        """获取完整预测结果"""
        scores = self.predict_number_probabilities(historical_data)

        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_numbers = [num for num, _ in sorted_nums[:20]]

        return ModelPrediction(
            model_name="Fallback-ExpSmoothing",
            number_scores=scores,
            top_numbers=top_numbers,
            confidence=0.3,
            metadata={"method": "exponential_smoothing"}
        )


class MultiModelFusion:
    """
    多模型融合

    融合多个时间序列模型的预测结果
    支持动态权重调整
    """

    def __init__(self):
        self.models = {}
        self.weights = {}
        self.fallback = FallbackTimeSeriesPredictor()

    def add_model(self, name: str, model, weight: float = 1.0):
        """添加模型"""
        self.models[name] = model
        self.weights[name] = weight

    def initialize_default_models(self):
        """初始化默认模型集"""
        # TimesFM
        timesfm_pred = TimesFMPredictor()
        if timesfm_pred.is_available:
            self.add_model("timesfm", timesfm_pred, weight=0.35)

        # Sundial
        sundial_pred = SundialPredictor()
        if sundial_pred.is_available:
            self.add_model("sundial", sundial_pred, weight=0.35)

        # Chronos (如果已安装)
        try:
            from strategies.chronos_predictor import ChronosPredictor
            chronos_pred = ChronosPredictor()
            self.add_model("chronos", chronos_pred, weight=0.30)
        except ImportError:
            pass

        # 如果没有可用模型，使用后备
        if not self.models:
            self.add_model("fallback", self.fallback, weight=1.0)
            logger.warning("No foundation models available, using fallback predictor")

    def normalize_weights(self):
        """归一化权重"""
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v/total for k, v in self.weights.items()}

    def fusion_predict(self, historical_data: np.ndarray) -> Dict[int, float]:
        """
        融合预测

        Args:
            historical_data: 历史数据

        Returns:
            融合后的概率得分
        """
        if not self.models:
            self.initialize_default_models()

        self.normalize_weights()

        # 收集所有预测
        all_predictions = {}
        for name, model in self.models.items():
            try:
                pred = model.get_prediction(historical_data)
                all_predictions[name] = pred.number_scores
                logger.info(f"{name}: confidence={pred.confidence:.3f}")
            except Exception as e:
                logger.warning(f"Model {name} failed: {e}")

        # 加权融合
        fusion_scores = {i: 0.0 for i in range(1, 81)}

        for name, scores in all_predictions.items():
            weight = self.weights.get(name, 0)
            for num, score in scores.items():
                fusion_scores[num] += weight * score

        # 归一化
        total = sum(fusion_scores.values())
        if total > 0:
            fusion_scores = {k: v/total for k, v in fusion_scores.items()}

        return fusion_scores

    def get_top_numbers(
        self,
        historical_data: np.ndarray,
        n: int = 10
    ) -> List[Tuple[int, float]]:
        """获取Top N号码"""
        scores = self.fusion_predict(historical_data)
        sorted_nums = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_nums[:n]


class KL8FoundationModelPipeline:
    """
    KL8基础模型预测流水线

    整合所有基础模型进行KL8预测
    """

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.data = pd.read_csv(data_path, low_memory=False)
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        # 提取历史数据
        self.historical = self.data[self.number_cols].values

        # 初始化多模型融合
        self.fusion = MultiModelFusion()
        self.fusion.initialize_default_models()

    def run_prediction(self) -> Dict:
        """运行预测"""
        logger.info("=" * 60)
        logger.info("KL8 Foundation Model Pipeline")
        logger.info("=" * 60)

        # 获取融合预测
        fusion_scores = self.fusion.fusion_predict(self.historical)

        # Top 20
        sorted_nums = sorted(fusion_scores.items(), key=lambda x: x[1], reverse=True)
        top_20 = sorted_nums[:20]

        # 生成推荐组合
        top_pool = [num for num, _ in top_20]
        recommended_picks = self._generate_diverse_picks(top_pool, n_picks=5)

        results = {
            'fusion_scores': fusion_scores,
            'top_20': top_20,
            'recommended_picks': recommended_picks,
            'model_info': {
                name: {
                    'weight': self.fusion.weights.get(name, 0),
                    'available': getattr(model, 'is_available', True)
                }
                for name, model in self.fusion.models.items()
            }
        }

        self._print_results(results)
        return results

    def _generate_diverse_picks(self, pool: List[int], n_picks: int = 5) -> List[List[int]]:
        """生成多样化的投注组合"""
        picks = []

        # 第一组：Top 10
        picks.append(sorted(pool[:10]))

        # 第二组：奇偶均衡
        odd = [n for n in pool if n % 2 == 1][:5]
        even = [n for n in pool if n % 2 == 0][:5]
        picks.append(sorted(odd + even))

        # 第三组：区域均衡
        zones = {i: [] for i in range(4)}
        for n in pool:
            zone = (n - 1) // 20
            if len(zones[zone]) < 3:
                zones[zone].append(n)
        zone_pick = []
        for z in range(4):
            zone_pick.extend(zones[z][:3])
        picks.append(sorted(zone_pick[:10]))

        # 第四组：间隔选取
        picks.append(sorted(pool[::2][:10]))

        # 第五组：随机组合
        import random
        random.seed(42)
        picks.append(sorted(random.sample(pool, 10)))

        return picks[:n_picks]

    def _print_results(self, results: Dict):
        """打印结果"""
        print("\n" + "=" * 60)
        print("基础模型融合预测结果")
        print("=" * 60)

        print("\n--- 模型信息 ---")
        for name, info in results['model_info'].items():
            status = "OK" if info['available'] else "N/A"
            print(f"  {name}: weight={info['weight']:.2f}, status={status}")

        print("\n--- Top 20 推荐号码 ---")
        for i, (num, score) in enumerate(results['top_20'], 1):
            print(f"  {i:2d}. 号码 {num:2d} - 得分: {score:.4f}")

        print("\n--- 推荐投注组合 ---")
        for i, pick in enumerate(results['recommended_picks'], 1):
            print(f"  第{i}组: {pick}")


def run_foundation_models_analysis(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None
) -> Dict:
    """
    运行基础模型分析

    Args:
        data_path: 数据路径
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"
    os.makedirs(output_dir, exist_ok=True)

    # 运行流水线
    pipeline = KL8FoundationModelPipeline(data_path)
    results = pipeline.run_prediction()

    # 保存结果
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'top_20': [(int(n), float(s)) for n, s in results['top_20']],
        'recommended_picks': results['recommended_picks'],
        'model_info': results['model_info']
    }

    output_path = os.path.join(output_dir, "foundation_models_prediction.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output_path}")
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Foundation Models Integration for KL8 Prediction")
    print("=" * 60)

    results = run_foundation_models_analysis(
        data_path="data/kl8/kl8_data.csv"
    )
