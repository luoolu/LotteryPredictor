#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Advanced AutoGluon KL8 Predictor v4.0
=====================================
深度挖掘AutoGluon性能的高级时间序列预测系统

核心特性:
1. 全预设配置对比 (fast_training, medium_quality, high_quality, best_quality)
2. Hyperparameter Tuning (超参数调优)
3. 多种Ensemble方法 (Greedy, SimpleAverage, PerQuantileTabular, LinearStacker)
4. 多层堆叠 (Multi-layer Stacking)
5. 多窗口回测深度分析 (10+ windows)
6. 扩展分位数 (11分位: 0.05-0.95)
7. 概率分布分析与置信区间
8. 融合知乎/17500策略 (5热+3冷+2温)
9. Jackpot覆盖策略
10. 连号、尾数、奇偶分析
11. refit_full模式

参考:
- AutoGluon官方文档 (auto.gluon.ai)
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
    高级KL8彩票预测器 v4.0

    融合多种方法:
    - AutoGluon时间序列预测 (多模型集成、多预设、HPO)
    - 多种Ensemble方法对比
    - 统计分析 (热冷温号、遗漏分析)
    - 知乎策略 (5热+3冷+2温组合)
    - Jackpot策略 (覆盖率、连号分析)
    """

    # 扩展分位数配置 (11分位)
    EXTENDED_QUANTILES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

    # 默认9分位数
    DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    # 所有可用预设
    ALL_PRESETS = ['fast_training', 'medium_quality', 'high_quality', 'best_quality']

    # Ensemble方法
    ENSEMBLE_METHODS = {
        'greedy': {"Greedy": {"fast_mode": False}},
        'simple_average': {"SimpleAverage": {}},
        'per_quantile': {"PerQuantileTabular": {"model_name": "GBM"}},
        'linear_stacker': {"LinearStacker": {}},
    }

    def __init__(
        self,
        data_path: str = "data/kl8/kl8_data.csv",
        prediction_length: int = 1,
        use_extended_quantiles: bool = True,
        model_path: str = None
    ):
        self.data_path = data_path
        self.prediction_length = prediction_length
        self.use_extended_quantiles = use_extended_quantiles
        self.quantile_levels = self.EXTENDED_QUANTILES if use_extended_quantiles else self.DEFAULT_QUANTILES
        self.model_path = model_path or f"checkpoints/advanced_kl8_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.raw_data = None
        self.ts_data = None
        self.predictors = {}  # 多个预测器
        self.predictions = {}
        self.backtest_results = {}
        self.model_scores = {}
        self.ensemble_comparison = {}
        self.hpo_results = {}
        self.ensemble_skipped = {}

        # KL8参数
        self.number_range = range(1, 81)
        self.zones = {1: range(1, 21), 2: range(21, 41), 3: range(41, 61), 4: range(61, 81)}

    def _select_quantiles(self, model_family: Optional[str] = None) -> List[float]:
        """Select quantile levels based on model family compatibility."""
        if model_family and "chronos" in model_family.lower():
            return self.DEFAULT_QUANTILES
        return self.EXTENDED_QUANTILES if self.use_extended_quantiles else self.DEFAULT_QUANTILES

    def _validate_ensemble_config(self) -> Tuple[Dict[str, Dict], Dict[str, str]]:
        """Filter incompatible ensemble methods and return allowed + skipped reasons."""
        allowed: Dict[str, Dict] = {}
        skipped: Dict[str, str] = {}

        for name, config in self.ENSEMBLE_METHODS.items():
            model_names = list(config.keys())
            if any(m in {"PerQuantileTabular", "LinearStacker"} for m in model_names):
                for m in model_names:
                    if m in {"PerQuantileTabular", "LinearStacker"}:
                        skipped[m] = "disabled: shape mismatch with current TS layout"
                continue
            allowed[name] = config

        return allowed, skipped

    def _build_timeseries_long_df(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Build long-form dataframe with datetime timestamps and static features."""
        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        date_series = pd.to_datetime(df.get('Date'), errors='coerce')
        if date_series.isna().any():
            logger.warning("Date parsing had NaT values; falling back to daily range.")
            if date_series.notna().any():
                start_date = date_series.dropna().iloc[0]
            else:
                start_date = pd.Timestamp("2000-01-01")
            date_series = pd.Series(
                pd.date_range(start=start_date, periods=len(df), freq="D"),
                index=df.index
            )

        df = df.copy()
        df['date'] = date_series
        df = df.sort_values('date').reset_index(drop=True)

        matrix = np.zeros((len(df), 80))
        for idx, row in df.iterrows():
            nums = row[number_cols].values
            for n in nums:
                if 1 <= n <= 80:
                    matrix[idx, n - 1] = 1.0

        item_ids = [f'num_{i:02d}' for i in range(1, 81)]
        wide_df = pd.DataFrame(matrix, columns=item_ids)
        wide_df['timestamp'] = df['date'].values

        freq_5 = wide_df[item_ids].rolling(window=5).sum().fillna(0)
        freq_10 = wide_df[item_ids].rolling(window=10).sum().fillna(0)
        freq_30 = wide_df[item_ids].rolling(window=30).sum().fillna(0)

        freq_5.columns = [f"{c}_freq5" for c in item_ids]
        freq_10.columns = [f"{c}_freq10" for c in item_ids]
        freq_30.columns = [f"{c}_freq30" for c in item_ids]

        freq_5['timestamp'] = df['date'].values
        freq_10['timestamp'] = df['date'].values
        freq_30['timestamp'] = df['date'].values

        long_target = wide_df.melt(id_vars=['timestamp'], var_name='item_id', value_name='target')
        long_freq5 = freq_5.melt(id_vars=['timestamp'], var_name='item_id_f5', value_name='freq_5')
        long_freq10 = freq_10.melt(id_vars=['timestamp'], var_name='item_id_f10', value_name='freq_10')
        long_freq30 = freq_30.melt(id_vars=['timestamp'], var_name='item_id_f30', value_name='freq_30')

        long_freq5['item_id'] = long_freq5['item_id_f5'].str.replace('_freq5', '', regex=False)
        long_freq10['item_id'] = long_freq10['item_id_f10'].str.replace('_freq10', '', regex=False)
        long_freq30['item_id'] = long_freq30['item_id_f30'].str.replace('_freq30', '', regex=False)

        full_df = pd.merge(long_target, long_freq5[['timestamp', 'item_id', 'freq_5']], on=['timestamp', 'item_id'])
        full_df = pd.merge(full_df, long_freq10[['timestamp', 'item_id', 'freq_10']], on=['timestamp', 'item_id'])
        full_df = pd.merge(full_df, long_freq30[['timestamp', 'item_id', 'freq_30']], on=['timestamp', 'item_id'])

        full_df['timestamp'] = pd.to_datetime(full_df['timestamp'])

        static_data = []
        primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
        for num in self.number_range:
            item_id = f'num_{num:02d}'
            static_data.append({
                'item_id': item_id,
                'zone': (num - 1) // 20 + 1,
                'odd_even': num % 2,
                'tail': num % 10,
                'is_prime': 1 if num in primes else 0,
                'mod_3': num % 3
            })
        static_df = pd.DataFrame(static_data)

        return full_df, static_df

    def load_and_prepare_data(self) -> TimeSeriesDataFrame:
        """加载数据并转换为时间序列格式 (Enhanced with Static Features & Past Covariates)"""
        logger.info(f"Loading data from {self.data_path}")

        df = pd.read_csv(self.data_path, low_memory=False)
        number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        df['date'] = pd.to_datetime(df['Date'])
        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)
        
        self.raw_data = df.copy()
        self.raw_data['numbers'] = self.raw_data[number_cols].apply(lambda x: set(x.values), axis=1)
        
        logger.info(f"Loaded {len(self.raw_data)} periods")

        # 1. Build Wide Dataframe (Target)
        # Columns: num_01, num_02, ... num_80
        # Rows: Time steps
        matrix = np.zeros((len(df), 80))
        for idx, row in df.iterrows():
            nums = row[number_cols].values
            # nums are 1-80, indices 0-79
            for n in nums:
                if 1 <= n <= 80:
                    matrix[idx, n-1] = 1.0
        
        item_ids = [f'num_{i:02d}' for i in range(1, 81)]
        wide_df = pd.DataFrame(matrix, columns=item_ids)
        wide_df['timestamp'] = df.index  # Use integer index as timestamp

        # 2. Feature Engineering: Past Covariates (Frequency / Omission proxy)
        # Rolling Frequencies
        freq_5 = wide_df[item_ids].rolling(window=5).sum().fillna(0)
        freq_10 = wide_df[item_ids].rolling(window=10).sum().fillna(0)
        freq_30 = wide_df[item_ids].rolling(window=30).sum().fillna(0)
        
        # Rename columns for melt
        freq_5.columns = [f"{c}_freq5" for c in item_ids]
        freq_10.columns = [f"{c}_freq10" for c in item_ids]
        freq_30.columns = [f"{c}_freq30" for c in item_ids]
        
        # Add timestamps for merging
        freq_5['timestamp'] = df.index
        freq_10['timestamp'] = df.index
        freq_30['timestamp'] = df.index

        # 3. Melt to Long Format
        long_target = wide_df.melt(id_vars=['timestamp'], var_name='item_id', value_name='target')
        long_freq5 = freq_5.melt(id_vars=['timestamp'], var_name='item_id_f5', value_name='freq_5')
        long_freq10 = freq_10.melt(id_vars=['timestamp'], var_name='item_id_f10', value_name='freq_10')
        long_freq30 = freq_30.melt(id_vars=['timestamp'], var_name='item_id_f30', value_name='freq_30')
        
        # Fix item_ids in covariate DFs to match target (remove suffix)
        long_freq5['item_id'] = long_freq5['item_id_f5'].str.replace('_freq5', '')
        long_freq10['item_id'] = long_freq10['item_id_f10'].str.replace('_freq10', '')
        long_freq30['item_id'] = long_freq30['item_id_f30'].str.replace('_freq30', '')
        
        # Merge all into one long DF
        # Assuming sorted order is preserved, but merge is safer
        full_df = pd.merge(long_target, long_freq5[['timestamp', 'item_id', 'freq_5']], on=['timestamp', 'item_id'])
        full_df = pd.merge(full_df, long_freq10[['timestamp', 'item_id', 'freq_10']], on=['timestamp', 'item_id'])
        full_df = pd.merge(full_df, long_freq30[['timestamp', 'item_id', 'freq_30']], on=['timestamp', 'item_id'])

        # 4. Static Features
        static_data = []
        primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
        for num in self.number_range:
            item_id = f'num_{num:02d}'
            static_data.append({
                'item_id': item_id,
                'zone': (num - 1) // 20 + 1,  # 1, 2, 3, 4
                'odd_even': num % 2,          # 1=Odd, 0=Even
                'tail': num % 10,             # 0-9
                'is_prime': 1 if num in primes else 0,
                'mod_3': num % 3
            })
        static_df = pd.DataFrame(static_data)

        # 5. Create TimeSeriesDataFrame
        self.ts_data = TimeSeriesDataFrame.from_data_frame(
            full_df, 
            id_column='item_id', 
            timestamp_column='timestamp',
            static_features_df=static_df
        )

        logger.info(f"Created TimeSeriesDataFrame with features: {self.ts_data.shape}")
        # Mark known covariates (past covariates are automatically handled as 'known' if they are present in train_data)
        # Actually in AutoGluon TS, we usually specify known_covariates_names for future knowns.
        # But 'freq' features are 'past_covariates' (AutoGluon infers or we specify).
        # We will let AutoGluon infer or just treat them as extra columns. 
        # Typically AutoGluon treats extra columns as covariates.
        
        return self.ts_data

    def train_all_presets(
        self,
        presets: List[str] = None,
        time_limits: Dict[str, int] = None,
        num_val_windows: int = 5
    ) -> Dict[str, TimeSeriesPredictor]:
        """
        使用所有预设配置训练模型

        Args:
            presets: 预设配置列表 (默认全部4种)
            time_limits: 各预设的时间限制
            num_val_windows: 验证窗口数
        """
        if presets is None:
            presets = self.ALL_PRESETS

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

            # 获取超参数配置
            hyperparameters = self._get_hyperparameters(preset)

            # 训练 (HPO单独在train_with_hyperparameter_tuning中处理)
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

    def train_with_ensemble_comparison(
        self,
        preset: str = 'high_quality',
        time_limit: int = 300
    ) -> Dict[str, Dict]:
        """
        对比不同Ensemble方法的效果

        Args:
            preset: 基础预设
            time_limit: 训练时间限制
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Comparing Ensemble Methods on {preset}")
        logger.info(f"{'='*60}")

        test_length = 5 * self.prediction_length
        train_data, test_data = self.ts_data.train_test_split(test_length)

        results = {}

        for ensemble_name, ensemble_config in self.ENSEMBLE_METHODS.items():
            logger.info(f"\n--- Testing {ensemble_name} ---")

            model_path = f"{self.model_path}_ensemble_{ensemble_name}"

            try:
                predictor = TimeSeriesPredictor(
                    prediction_length=self.prediction_length,
                    eval_metric='WQL',
                    quantile_levels=self.quantile_levels,
                    path=model_path,
                    verbosity=1
                )

                predictor.fit(
                    train_data=train_data,
                    time_limit=time_limit // len(self.ENSEMBLE_METHODS),
                    presets=preset,
                    ensemble_hyperparameters=ensemble_config,
                )

                # 评估
                score_dict = predictor.evaluate(test_data)
                wql_score = score_dict.get('WQL', list(score_dict.values())[0])

                results[ensemble_name] = {
                    'score': wql_score,
                    'config': ensemble_config,
                    'leaderboard': predictor.leaderboard().to_dict('records')
                }
                logger.info(f"  {ensemble_name} WQL: {wql_score:.4f}")

            except Exception as e:
                logger.warning(f"  {ensemble_name} failed: {e}")
                results[ensemble_name] = {'error': str(e)}

        self.ensemble_comparison = results

        # 找出最佳Ensemble方法
        valid_results = {k: v for k, v in results.items() if 'score' in v}
        if valid_results:
            best_ensemble = min(valid_results.items(), key=lambda x: x[1]['score'])
            logger.info(f"\nBest Ensemble: {best_ensemble[0]} (WQL: {best_ensemble[1]['score']:.4f})")

        return results

    def train_with_hyperparameter_tuning(
        self,
        num_trials: int = 20,
        time_limit: int = 600
    ) -> Dict[str, Any]:
        """
        使用超参数调优训练模型

        Args:
            num_trials: HPO试验次数
            time_limit: 总时间限制
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Hyperparameter Tuning ({num_trials} trials)")
        logger.info(f"{'='*60}")

        test_length = 5 * self.prediction_length
        train_data, test_data = self.ts_data.train_test_split(test_length)

        model_path = f"{self.model_path}_hpo"

        predictor = TimeSeriesPredictor(
            prediction_length=self.prediction_length,
            eval_metric='WQL',
            quantile_levels=self.quantile_levels,
            path=model_path,
            verbosity=2
        )

        # 定义搜索空间
        try:
            from autogluon.core import space

            hyperparameters = {
                'DirectTabular': {},
                'DeepAR': {
                    'hidden_size': space.Int(20, 60),
                    'num_layers': space.Int(1, 3),
                    'dropout_rate': space.Categorical(0.1, 0.2, 0.3),
                },
                'TemporalFusionTransformer': {
                    'hidden_dim': space.Int(16, 64),
                    'dropout_rate': space.Categorical(0.1, 0.2),
                }
            }

            hyperparameter_tune_kwargs = {
                "num_trials": num_trials,
                "searcher": "random"
            }

            predictor.fit(
                train_data=train_data,
                time_limit=time_limit,
                presets='high_quality',
                hyperparameters=hyperparameters,
                hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
                num_val_windows=3,
            )

            # 评估
            score_dict = predictor.evaluate(test_data)
            leaderboard = predictor.leaderboard()

            self.hpo_results = {
                'score': score_dict,
                'leaderboard': leaderboard.to_dict('records'),
                'num_trials': num_trials,
                'best_model': leaderboard.iloc[0]['model'],
                'best_score': leaderboard.iloc[0]['score_val']
            }

            self.predictors['hpo'] = predictor
            logger.info(f"\nHPO Best Score: {self.hpo_results['best_score']:.4f}")

        except ImportError:
            logger.warning("autogluon.core.space not available, using default HPO")
            self.hpo_results = {'error': 'space module not available'}

        return self.hpo_results

    def train_with_multi_layer_stacking(
        self,
        time_limit: int = 600
    ) -> Dict[str, Any]:
        """
        使用多层堆叠训练模型

        Multi-layer stacking with different ensemble types per layer
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Multi-Layer Stacking Training")
        logger.info(f"{'='*60}")

        test_length = 5 * self.prediction_length
        train_data, test_data = self.ts_data.train_test_split(test_length)

        model_path = f"{self.model_path}_stacking"

        predictor = TimeSeriesPredictor(
            prediction_length=self.prediction_length,
            eval_metric='WQL',
            quantile_levels=self.quantile_levels,
            path=model_path,
            verbosity=2
        )

        try:
            # 多层堆叠配置
            ensemble_hyperparameters = [
                {"Greedy": {}},  # Layer 1: Greedy ensemble
                {"LinearStacker": {}},  # Layer 2: Linear stacker
            ]

            num_val_windows = (1, 2)  # Match number of layers

            predictor.fit(
                train_data=train_data,
                time_limit=time_limit,
                presets='high_quality',
                num_val_windows=num_val_windows,
                ensemble_hyperparameters=ensemble_hyperparameters,
            )

            # 评估
            score_dict = predictor.evaluate(test_data)
            leaderboard = predictor.leaderboard()

            stacking_results = {
                'score': score_dict,
                'leaderboard': leaderboard.to_dict('records'),
                'layers': len(ensemble_hyperparameters),
                'best_model': leaderboard.iloc[0]['model'],
                'best_score': leaderboard.iloc[0]['score_val']
            }

            self.predictors['stacking'] = predictor
            logger.info(f"\nStacking Best Score: {stacking_results['best_score']:.4f}")

            return stacking_results

        except Exception as e:
            logger.warning(f"Multi-layer stacking failed: {e}")
            return {'error': str(e)}

    def train_with_refit_full(
        self,
        preset: str = 'high_quality',
        time_limit: int = 300
    ) -> Dict[str, Any]:
        """
        使用refit_full模式训练 (使用全部数据重新训练)

        Args:
            preset: 预设配置
            time_limit: 时间限制
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Training with refit_full=True")
        logger.info(f"{'='*60}")

        model_path = f"{self.model_path}_refit"

        predictor = TimeSeriesPredictor(
            prediction_length=self.prediction_length,
            eval_metric='WQL',
            quantile_levels=self.quantile_levels,
            path=model_path,
            verbosity=2
        )

        predictor.fit(
            train_data=self.ts_data,  # 使用全部数据
            time_limit=time_limit,
            presets=preset,
            refit_full=True,  # 在全部数据上重新训练
            num_val_windows=3,
        )

        leaderboard = predictor.leaderboard()

        refit_results = {
            'leaderboard': leaderboard.to_dict('records'),
            'best_model': leaderboard.iloc[0]['model'],
            'best_score': leaderboard.iloc[0]['score_val']
        }

        self.predictors['refit'] = predictor
        logger.info(f"\nRefit Best Model: {refit_results['best_model']}")

        return refit_results

    def _get_hyperparameters(self, preset: str) -> Dict:
        """获取优化的超参数配置"""
        if preset == 'fast_training':
            return {
                'Naive': {},
                'SeasonalNaive': {},
                'DirectTabular': {},
            }
        elif preset == 'medium_quality':
            return {
                'DirectTabular': {},
                'RecursiveTabular': {},
                'TemporalFusionTransformer': {
                    'max_epochs': 30,
                    'early_stopping_patience': 5
                },
            }
        elif preset == 'high_quality':
            return {
                'DirectTabular': {},
                'RecursiveTabular': {},
                'TemporalFusionTransformer': {
                    'max_epochs': 50,
                    'early_stopping_patience': 10,
                    'context_length': 30
                },
                'DeepAR': {
                    'num_layers': 2,
                    'hidden_size': 40,
                    'max_epochs': 50,
                    'context_length': 30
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
                    'early_stopping_patience': 15,
                    'hidden_dim': 32,
                    'context_length': 30
                },
                'DeepAR': {
                    'num_layers': 3,
                    'hidden_size': 60,
                    'max_epochs': 100,
                    'dropout_rate': 0.1,
                    'context_length': 30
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
            if preset in ['hpo', 'stacking', 'refit']:
                continue  # 跳过特殊预测器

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

        # 使用所有可用的预测器
        for preset, predictor in self.predictors.items():
            try:
                predictions = predictor.predict(self.ts_data)
                all_predictions[preset] = predictions
            except Exception as e:
                logger.warning(f"Prediction with {preset} failed: {e}")

        if not all_predictions:
            logger.error("No predictions available!")
            return {}

        # 融合预测
        ensemble_results = {}

        for num in self.number_range:
            item_id = f'num_{num:02d}'

            # 收集各模型的预测
            model_preds = {}
            for preset, preds in all_predictions.items():
                try:
                    pred = preds.loc[item_id]
                    model_preds[preset] = {
                        'mean': float(pred['mean'].values[0]) if 'mean' in pred.columns else 0,
                        'quantiles': {q: float(pred[str(q)].values[0]) for q in self.quantile_levels if str(q) in pred.columns}
                    }
                except Exception:
                    pass

            if not model_preds:
                continue

            # 加权融合 (基于验证分数)
            weights = {}
            total_weight = 0
            for preset in model_preds:
                if preset in self.model_scores:
                    score = abs(self.model_scores[preset]['best_score'])
                else:
                    score = 1.0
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

        # P95加成 (极端情况) - Boosted from 5 to 10 to reward high confidence
        p95_bonus = quantiles.get(0.95, 0) * 10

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

        # 热号加成 - Boosted from 5 to 20 (Stronger emphasis on hot numbers)
        hot_bonus = freq * 20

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

        # 1. 按区间配额选择 (Relaxed: Minimum 1 per zone)
        for zone in self.zones:
            zone_nums = [n for n in base_pool if n in self.zones[zone]]
            if zone_nums:
                selected.append(zone_nums[0])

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

        # 5. Fill remaining with top probability numbers
        for n in base_pool:
            if len(selected) >= 10:
                break
            if n not in selected:
                selected.append(n)

        return [int(x) for x in sorted(selected[:10])]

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

    def generate_comprehensive_report(self) -> str:
        """生成综合分析报告"""
        report = []
        report.append("=" * 80)
        report.append("Advanced AutoGluon KL8 Prediction Report v4.0")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 80)

        # 模型性能
        report.append("\n--- Model Performance by Preset ---")
        for preset, scores in self.model_scores.items():
            report.append(f"{preset}: Best={scores['best_model']}, Score={scores['best_score']:.4f}")

        # Ensemble对比
        if self.ensemble_comparison:
            report.append("\n--- Ensemble Method Comparison ---")
            for method, result in self.ensemble_comparison.items():
                if 'score' in result:
                    report.append(f"{method}: WQL={result['score']:.4f}")
                else:
                    report.append(f"{method}: {result.get('error', 'N/A')}")

        # HPO结果
        if self.hpo_results and 'best_score' in self.hpo_results:
            report.append("\n--- Hyperparameter Tuning Results ---")
            report.append(f"Trials: {self.hpo_results['num_trials']}")
            report.append(f"Best Score: {self.hpo_results['best_score']:.4f}")
            report.append(f"Best Model: {self.hpo_results['best_model']}")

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
        report = self.generate_comprehensive_report()
        with open(os.path.join(output_dir, 'advanced_report.txt'), 'w') as f:
            f.write(report)

        # 保存模型分数
        scores_data = {
            'model_scores': self.model_scores,
            'ensemble_comparison': {k: {kk: vv for kk, vv in v.items() if kk != 'leaderboard'} for k, v in self.ensemble_comparison.items()} if self.ensemble_comparison else {},
            'hpo_results': {k: v for k, v in self.hpo_results.items() if k != 'leaderboard'} if self.hpo_results else {},
        }

        with open(os.path.join(output_dir, 'model_analysis.json'), 'w') as f:
            json.dump(scores_data, f, indent=2, default=str)

        logger.info(f"Results saved to {output_dir}")


def run_full_advanced_experiment(
    data_path: str = "data/kl8/kl8_data.csv",
    output_dir: str = None,
    enable_all_features: bool = True,
    time_limit_multiplier: float = 1.0
) -> Dict[str, Any]:
    """
    运行完整的高级预测实验

    Args:
        data_path: 数据路径
        output_dir: 输出目录
        enable_all_features: 是否启用所有高级功能
        time_limit_multiplier: 时间限制倍数
    """
    logger.info("=" * 80)
    logger.info("Starting Full Advanced AutoGluon KL8 Prediction v4.0")
    logger.info("=" * 80)

    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"

    # 时间限制配置
    time_limits = {
        'fast_training': int(60 * time_limit_multiplier),
        'medium_quality': int(120 * time_limit_multiplier),
        'high_quality': int(180 * time_limit_multiplier),
        'best_quality': int(300 * time_limit_multiplier)
    }

    # 初始化预测器
    predictor = AdvancedKL8Predictor(
        data_path=data_path,
        use_extended_quantiles=True
    )

    # 加载数据
    predictor.load_and_prepare_data()

    # 1. 全预设训练
    logger.info("\n[1/5] Training with all presets...")
    predictor.train_all_presets(
        presets=['fast_training', 'medium_quality', 'high_quality', 'best_quality'],
        time_limits=time_limits,
        num_val_windows=5
    )

    # 2. Ensemble方法对比
    if enable_all_features:
        logger.info("\n[2/5] Comparing ensemble methods...")
        predictor.train_with_ensemble_comparison(
            preset='high_quality',
            time_limit=int(180 * time_limit_multiplier)
        )

    # 3. 超参数调优 (可选)
    if enable_all_features:
        logger.info("\n[3/5] Hyperparameter tuning...")
        predictor.train_with_hyperparameter_tuning(
            num_trials=10,
            time_limit=int(300 * time_limit_multiplier)
        )

    # 4. 多窗口回测
    logger.info("\n[4/5] Multi-window backtesting...")
    backtest_results = predictor.multi_window_backtest(num_windows=10)

    # 5. 集成预测与融合
    logger.info("\n[5/5] Generating ensemble predictions...")
    predictions = predictor.predict_with_ensemble()
    recommendations = predictor.generate_fusion_recommendations()

    # 保存结果
    predictor.save_results(output_dir)

    # 打印推荐
    print("\n" + "=" * 80)
    print("Final Recommendations")
    print("=" * 80)
    for name, nums in recommendations.items():
        if len(nums) > 0:
            print(f"{name}: {nums}")

    return {
        'predictor': predictor,
        'predictions': predictions,
        'recommendations': recommendations,
        'backtest_results': backtest_results
    }


if __name__ == '__main__':
    results = run_full_advanced_experiment(
        data_path='data/kl8/kl8_data.csv',
        output_dir='results/kl8/20260122',
        enable_all_features=True,
        time_limit_multiplier=1.0
    )
