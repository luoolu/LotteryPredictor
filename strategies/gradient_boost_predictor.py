"""
Gradient Boosting Predictor Module for KL8 Lottery
XGBoost/LightGBM集成预测模块

Advanced gradient boosting models for:
- Multi-position probability prediction
- Feature importance analysis
- Non-linear pattern capture
- Ensemble integration
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("Warning: XGBoost not installed. Using fallback.")

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("Warning: LightGBM not installed. Using fallback.")

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import config


class GradientBoostPredictor:
    """
    Gradient Boosting based prediction for lottery numbers
    Uses XGBoost/LightGBM for each number position
    """
    
    def __init__(self, use_xgboost: bool = True, use_lightgbm: bool = True):
        self.use_xgboost = use_xgboost and HAS_XGBOOST
        self.use_lightgbm = use_lightgbm and HAS_LIGHTGBM
        
        self.models = {}  # {position: {'xgb': model, 'lgb': model}}
        self.feature_importance = {}
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # Model parameters optimized for lottery prediction
        self.xgb_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }
        
        self.lgb_params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Prepare features for gradient boosting models
        """
        feature_cols = []
        
        # Temporal features
        if 'dayofweek' in df.columns:
            feature_cols.extend(['dayofweek', 'month', 'quarter'])
        
        # Macro features
        macro_cols = [c for c in df.columns if c.startswith(('sum_', 'odd_', 'big_', 'Omission_'))]
        feature_cols.extend(macro_cols)
        
        # Statistical features
        stat_cols = [c for c in df.columns if any(x in c for x in ['rolling', 'lag', 'mean', 'std'])]
        feature_cols.extend(stat_cols)
        
        # Filter existing columns
        feature_cols = [c for c in feature_cols if c in df.columns]
        
        if not feature_cols:
            # Fallback: use number columns as features
            feature_cols = config.NUMBER_COLUMNS
        
        X = df[feature_cols].values
        
        # Target: each position's number
        targets = {}
        for col in config.NUMBER_COLUMNS:
            if col in df.columns:
                targets[col] = df[col].values
        
        return X, targets
    
    def fit(self, df: pd.DataFrame, validation_split: float = 0.1):
        """
        Train gradient boosting models for each position
        """
        print("Training Gradient Boosting models...")
        
        X, targets = self.prepare_features(df)
        
        # Remove rows with NaN
        valid_mask = ~np.isnan(X).any(axis=1)
        X = X[valid_mask]
        targets = {k: v[valid_mask] for k, v in targets.items()}
        
        # Scale features
        X = self.scaler.fit_transform(X)
        
        # Split data
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        
        # Train model for each position
        for i, col in enumerate(config.NUMBER_COLUMNS):
            if col not in targets:
                continue
                
            y_train = targets[col][:split_idx]
            y_val = targets[col][split_idx:]
            
            self.models[col] = {}
            
            # XGBoost model
            if self.use_xgboost:
                try:
                    xgb_model = xgb.XGBRegressor(**self.xgb_params)
                    xgb_model.fit(X_train, y_train, 
                                 eval_set=[(X_val, y_val)],
                                 verbose=False)
                    self.models[col]['xgb'] = xgb_model
                    
                    # Store feature importance
                    if col not in self.feature_importance:
                        self.feature_importance[col] = {}
                    self.feature_importance[col]['xgb'] = xgb_model.feature_importances_
                except Exception as e:
                    print(f"  XGBoost error for {col}: {e}")
            
            # LightGBM model
            if self.use_lightgbm:
                try:
                    lgb_model = lgb.LGBMRegressor(**self.lgb_params)
                    lgb_model.fit(X_train, y_train,
                                 eval_set=[(X_val, y_val)])
                    self.models[col]['lgb'] = lgb_model
                    
                    if col not in self.feature_importance:
                        self.feature_importance[col] = {}
                    self.feature_importance[col]['lgb'] = lgb_model.feature_importances_
                except Exception as e:
                    print(f"  LightGBM error for {col}: {e}")
            
            # Fallback: sklearn GradientBoosting
            if not self.models[col]:
                gb_model = GradientBoostingClassifier(
                    n_estimators=100, max_depth=5, random_state=42
                )
                # Convert to classification buckets
                y_train_cls = (y_train // 10).astype(int)
                gb_model.fit(X_train, y_train_cls)
                self.models[col]['sklearn'] = (gb_model, y_train)
        
        self.is_fitted = True
        print(f"  Trained models for {len(self.models)} positions")
    
    def predict(self, df: pd.DataFrame) -> Dict[str, int]:
        """
        Make predictions for next draw
        """
        if not self.is_fitted:
            raise ValueError("Models not fitted. Call fit() first.")
        
        X, _ = self.prepare_features(df)
        
        # Take last row and handle NaN
        X_last = X[-1:].copy()
        if np.isnan(X_last).any():
            X_last = np.nan_to_num(X_last, nan=0.0)
        
        X_last = self.scaler.transform(X_last)
        
        predictions = {}
        
        for col in config.NUMBER_COLUMNS:
            if col not in self.models:
                continue
            
            model_preds = []
            
            # XGBoost prediction
            if 'xgb' in self.models[col]:
                xgb_pred = self.models[col]['xgb'].predict(X_last)[0]
                model_preds.append(xgb_pred)
            
            # LightGBM prediction
            if 'lgb' in self.models[col]:
                lgb_pred = self.models[col]['lgb'].predict(X_last)[0]
                model_preds.append(lgb_pred)
            
            # Sklearn fallback
            if 'sklearn' in self.models[col]:
                gb_model, y_train = self.models[col]['sklearn']
                bucket = gb_model.predict(X_last)[0]
                # Map bucket back to number range
                min_val, max_val = config.NUMBER_RANGES[col]
                pred = bucket * 10 + (min_val % 10)
                pred = max(min_val, min(max_val, pred))
                model_preds.append(pred)
            
            if model_preds:
                # Average of models
                avg_pred = np.mean(model_preds)
                
                # Clip to valid range
                min_val, max_val = config.NUMBER_RANGES[col]
                predictions[col] = int(np.clip(round(avg_pred), min_val, max_val))
        
        return predictions
    
    def get_number_probabilities(self, df: pd.DataFrame, top_n: int = 20) -> Dict[int, float]:
        """
        Get probability scores for each number 1-80
        Based on feature importance and prediction patterns
        """
        if not self.is_fitted:
            return {}
        
        X, _ = self.prepare_features(df)
        X_last = X[-1:].copy()
        if np.isnan(X_last).any():
            X_last = np.nan_to_num(X_last, nan=0.0)
        X_last = self.scaler.transform(X_last)
        
        # Collect predictions from all positions
        all_predictions = []
        
        for col in config.NUMBER_COLUMNS:
            if col not in self.models:
                continue
            
            for model_type, model in self.models[col].items():
                if model_type == 'sklearn':
                    continue
                try:
                    pred = model.predict(X_last)[0]
                    all_predictions.append(int(round(pred)))
                except:
                    pass
        
        # Count frequencies
        freq = Counter(all_predictions)
        total = sum(freq.values()) or 1
        
        # Convert to probabilities
        probabilities = {num: count / total for num, count in freq.items()}
        
        # Add small probability for numbers not predicted
        for num in range(1, 81):
            if num not in probabilities:
                probabilities[num] = 0.01
        
        # Normalize
        total_prob = sum(probabilities.values())
        probabilities = {k: v / total_prob for k, v in probabilities.items()}
        
        return probabilities
    
    def get_top_numbers(self, df: pd.DataFrame, n: int = 10) -> List[int]:
        """
        Get top N recommended numbers based on gradient boosting predictions
        """
        probabilities = self.get_number_probabilities(df)
        sorted_nums = sorted(probabilities.items(), key=lambda x: -x[1])
        return [num for num, _ in sorted_nums[:n]]
    
    def get_feature_importance_summary(self) -> Dict[str, float]:
        """
        Get aggregated feature importance across all positions
        """
        if not self.feature_importance:
            return {}
        
        # Aggregate importance
        all_importance = []
        for col, models in self.feature_importance.items():
            for model_type, importance in models.items():
                all_importance.append(importance)
        
        if not all_importance:
            return {}
        
        # Average across all
        avg_importance = np.mean(all_importance, axis=0)
        
        return {f"feature_{i}": float(imp) for i, imp in enumerate(avg_importance)}


class EnsembleBoostPredictor:
    """
    Ensemble of multiple gradient boosting approaches
    """
    
    def __init__(self):
        self.gb_predictor = GradientBoostPredictor()
        self.rf_model = None  # Random Forest for comparison
        self.is_fitted = False
    
    def fit(self, df: pd.DataFrame):
        """
        Fit all ensemble models
        """
        print("\n=== Training Ensemble Boost Predictor ===")
        
        # Train gradient boosting
        self.gb_predictor.fit(df)
        
        # Train Random Forest for comparison
        print("Training Random Forest ensemble...")
        X, targets = self.gb_predictor.prepare_features(df)
        valid_mask = ~np.isnan(X).any(axis=1)
        X = X[valid_mask]
        
        self.rf_models = {}
        for col in list(config.NUMBER_COLUMNS)[:5]:  # First 5 positions for speed
            if col in targets:
                y = targets[col][valid_mask]
                rf = RandomForestClassifier(
                    n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
                )
                # Bin into classes
                y_cls = (y // 5).astype(int)
                try:
                    rf.fit(X, y_cls)
                    self.rf_models[col] = rf
                except:
                    pass
        
        self.is_fitted = True
        print("Ensemble training complete")
    
    def predict(self, df: pd.DataFrame) -> Dict:
        """
        Get ensemble predictions
        """
        gb_pred = self.gb_predictor.predict(df)
        gb_top = self.gb_predictor.get_top_numbers(df, n=15)
        
        return {
            'position_predictions': gb_pred,
            'top_numbers': gb_top,
            'probabilities': self.gb_predictor.get_number_probabilities(df)
        }


if __name__ == "__main__":
    from data_processor import DataProcessor
    
    print("=== Gradient Boost Predictor Test ===\n")
    
    processor = DataProcessor()
    processor.load_data()
    
    # Create features
    df = processor.create_temporal_features()
    df = processor.create_statistical_features()
    
    # Train predictor
    predictor = GradientBoostPredictor()
    predictor.fit(df)
    
    # Make prediction
    predictions = predictor.predict(df)
    print("\nPosition predictions:")
    for col, val in list(predictions.items())[:5]:
        print(f"  {col}: {val}")
    
    # Get top numbers
    top_nums = predictor.get_top_numbers(df, n=10)
    print(f"\nTop 10 recommended numbers: {top_nums}")
