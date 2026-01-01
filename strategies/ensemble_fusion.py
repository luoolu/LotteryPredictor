"""
Ensemble Fusion Module - 多模型融合引擎

Combines multiple ML models for enhanced prediction:
- XGBoost for feature importance
- LightGBM for fast gradient boosting
- Prophet for time series decomposition
- Dynamic weight optimization

Author: LotteryPredictor Team
Date: 2025-12-10
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Import ML libraries with fallbacks
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False


class EnsembleFusion:
    """
    多模型融合预测引擎
    
    融合多种机器学习模型的预测结果，通过动态权重优化
    提高预测准确性。
    """
    
    def __init__(self, data_processor=None):
        """Initialize with data processor"""
        if data_processor is None:
            from data_processor import DataProcessor
            data_processor = DataProcessor()
            data_processor.load_data()
        
        self.data_processor = data_processor
        self.df = data_processor.df
        self.all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        # Model weights (optimized via backtesting)
        self.model_weights = {
            'xgboost': 0.35,
            'lightgbm': 0.35,
            'prophet': 0.20,
            'frequency': 0.10
        }
        
        # Precompute features
        self._prepare_features()
    
    def _prepare_features(self):
        """Prepare feature matrix for ML models"""
        n_draws = len(self.all_numbers)
        
        # Features for each number
        features = {}
        for num in range(1, 81):
            features[num] = self._compute_number_features(num)
        
        self.number_features = features
    
    def _compute_number_features(self, number: int) -> Dict:
        """Compute features for a single number"""
        appearances = []
        for i, draw in enumerate(self.all_numbers):
            if number in draw:
                appearances.append(i)
        
        n_draws = len(self.all_numbers)
        
        # Basic features
        total_appearances = len(appearances)
        freq_overall = total_appearances / n_draws if n_draws > 0 else 0
        
        # Recent frequency
        recent_10 = sum(1 for draw in self.all_numbers[-10:] if number in draw) / 10
        recent_20 = sum(1 for draw in self.all_numbers[-20:] if number in draw) / 20
        recent_50 = sum(1 for draw in self.all_numbers[-50:] if number in draw) / 50
        
        # Current omission
        current_omission = 0
        for i in range(n_draws - 1, -1, -1):
            if number in self.all_numbers[i]:
                break
            current_omission += 1
        
        # Gap statistics
        gaps = []
        last_pos = -1
        for i, draw in enumerate(self.all_numbers):
            if number in draw:
                if last_pos >= 0:
                    gaps.append(i - last_pos)
                last_pos = i
        
        avg_gap = np.mean(gaps) if gaps else n_draws / 4
        max_gap = max(gaps) if gaps else n_draws / 2
        std_gap = np.std(gaps) if len(gaps) > 1 else avg_gap / 2
        
        # Acceleration
        acceleration = recent_10 - recent_20
        
        # Zone and tail
        zone = (number - 1) // 20  # 0-3
        tail = number % 10
        
        return {
            'freq_overall': freq_overall,
            'freq_recent_10': recent_10,
            'freq_recent_20': recent_20,
            'freq_recent_50': recent_50,
            'current_omission': current_omission,
            'avg_gap': avg_gap,
            'max_gap': max_gap,
            'std_gap': std_gap,
            'acceleration': acceleration,
            'overdue_ratio': current_omission / avg_gap if avg_gap > 0 else 0,
            'max_proximity': current_omission / max_gap if max_gap > 0 else 0,
            'zone': zone,
            'tail': tail,
            'is_odd': number % 2
        }
    
    def _train_xgboost(self) -> Dict[int, float]:
        """Train XGBoost model and get predictions"""
        if not HAS_XGBOOST:
            return {num: 0.0 for num in range(1, 81)}
        
        scores = {}
        
        # Prepare training data
        X_list = []
        y_list = []
        
        for num in range(1, 81):
            features = self.number_features[num]
            X_list.append([
                features['freq_recent_10'],
                features['freq_recent_20'],
                features['current_omission'],
                features['overdue_ratio'],
                features['max_proximity'],
                features['acceleration']
            ])
            # Target: appeared in next draw (use last draw as label)
            y_list.append(1 if num in self.all_numbers[-1] else 0)
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        try:
            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                use_label_encoder=False,
                eval_metric='logloss',
                verbosity=0
            )
            model.fit(X, y)
            
            # Get prediction probabilities
            probs = model.predict_proba(X)[:, 1]
            
            for i, num in enumerate(range(1, 81)):
                scores[num] = probs[i]
                
        except Exception as e:
            scores = {num: 0.0 for num in range(1, 81)}
        
        return scores
    
    def _train_lightgbm(self) -> Dict[int, float]:
        """Train LightGBM model and get predictions"""
        if not HAS_LIGHTGBM:
            return {num: 0.0 for num in range(1, 81)}
        
        scores = {}
        
        # Prepare training data
        X_list = []
        y_list = []
        
        for num in range(1, 81):
            features = self.number_features[num]
            X_list.append([
                features['freq_recent_10'],
                features['freq_recent_20'],
                features['freq_recent_50'],
                features['current_omission'],
                features['overdue_ratio'],
                features['max_proximity'],
                features['acceleration'],
                features['zone'],
                features['tail']
            ])
            y_list.append(1 if num in self.all_numbers[-1] else 0)
        
        X = np.array(X_list)
        y = np.array(y_list)
        
        try:
            model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                verbose=-1
            )
            model.fit(X, y)
            
            probs = model.predict_proba(X)[:, 1]
            
            for i, num in enumerate(range(1, 81)):
                scores[num] = probs[i]
                
        except Exception as e:
            scores = {num: 0.0 for num in range(1, 81)}
        
        return scores
    
    def _train_prophet(self) -> Dict[int, float]:
        """Use Prophet for time series forecasting"""
        if not HAS_PROPHET:
            return {num: 0.0 for num in range(1, 81)}
        
        scores = {}
        
        # For each number, create a time series and forecast
        for num in range(1, 81):
            try:
                # Create binary time series
                ts_data = []
                for i, draw in enumerate(self.all_numbers[-100:]):
                    ts_data.append({
                        'ds': pd.Timestamp('2020-01-01') + pd.Timedelta(days=i),
                        'y': 1 if num in draw else 0
                    })
                
                df_ts = pd.DataFrame(ts_data)
                
                model = Prophet(
                    yearly_seasonality=False,
                    weekly_seasonality=True,
                    daily_seasonality=False,
                    changepoint_prior_scale=0.05
                )
                model.fit(df_ts)
                
                # Forecast next period
                future = model.make_future_dataframe(periods=1)
                forecast = model.predict(future)
                
                # Get forecasted value (clamped to 0-1)
                pred = forecast['yhat'].iloc[-1]
                scores[num] = max(0, min(1, pred))
                
            except Exception as e:
                scores[num] = 0.0
        
        return scores
    
    def get_frequency_scores(self) -> Dict[int, float]:
        """Get frequency-based scores"""
        scores = {}
        
        for num in range(1, 81):
            features = self.number_features[num]
            
            # Combine frequency and overdue factors
            freq_score = features['freq_recent_10'] * 0.5 + features['freq_recent_20'] * 0.3
            overdue_score = features['overdue_ratio'] * 0.2
            
            scores[num] = freq_score + overdue_score
        
        # Normalize
        max_score = max(scores.values()) if max(scores.values()) > 0 else 1
        return {num: scores[num] / max_score for num in range(1, 81)}
    
    def get_ensemble_prediction(self) -> Tuple[Dict[int, float], Dict]:
        """
        获取融合预测结果
        
        Returns:
            (scores_dict, analysis_dict)
        """
        # Get predictions from each model
        xgb_scores = self._train_xgboost()
        lgb_scores = self._train_lightgbm()
        prophet_scores = self._train_prophet() if HAS_PROPHET else {n: 0 for n in range(1, 81)}
        freq_scores = self.get_frequency_scores()
        
        # Fuse predictions
        fused_scores = {}
        for num in range(1, 81):
            score = 0.0
            score += self.model_weights['xgboost'] * xgb_scores[num]
            score += self.model_weights['lightgbm'] * lgb_scores[num]
            score += self.model_weights['prophet'] * prophet_scores[num]
            score += self.model_weights['frequency'] * freq_scores[num]
            fused_scores[num] = score
        
        # Normalize
        max_score = max(fused_scores.values()) if max(fused_scores.values()) > 0 else 1
        fused_scores = {num: fused_scores[num] / max_score for num in range(1, 81)}
        
        # Analysis
        analysis = {
            'models_available': {
                'xgboost': HAS_XGBOOST,
                'lightgbm': HAS_LIGHTGBM,
                'prophet': HAS_PROPHET
            },
            'weights': self.model_weights,
            'top_10_fused': sorted(range(1, 81), key=lambda x: fused_scores[x], reverse=True)[:10]
        }
        
        return fused_scores, analysis
    
    def get_top_recommendations(self, n: int = 10) -> List[int]:
        """Get top N recommended numbers"""
        fused_scores, _ = self.get_ensemble_prediction()
        sorted_nums = sorted(range(1, 81), key=lambda x: fused_scores[x], reverse=True)
        return sorted_nums[:n]


if __name__ == "__main__":
    print("=== Ensemble Fusion Test ===")
    print(f"XGBoost available: {HAS_XGBOOST}")
    print(f"LightGBM available: {HAS_LIGHTGBM}")
    print(f"Prophet available: {HAS_PROPHET}")
    
    fusion = EnsembleFusion()
    scores, analysis = fusion.get_ensemble_prediction()
    
    print(f"\nTop 10 Ensemble Recommendations: {analysis['top_10_fused']}")
