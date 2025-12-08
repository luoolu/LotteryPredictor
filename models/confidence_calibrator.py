"""
Confidence Calibration Module for KL8 Lottery Prediction
置信度校准模块

Features:
- Temperature Scaling Calibration (温度缩放校准)
- Dynamic Weight Adjustment (动态权重调整)
- Prediction Reliability Scoring (预测可靠性评分)
- Historical Performance Tracking (历史表现追踪)
"""

import numpy as np
from collections import deque
from typing import Dict, List, Tuple, Optional
from scipy.special import softmax
import config


class ConfidenceCalibrator:
    """
    Calibrates model predictions to produce more reliable probability estimates
    """
    
    def __init__(self, temperature: float = 1.5, lookback_period: int = 30):
        """
        Args:
            temperature: Temperature parameter for softmax scaling (>1 = softer, <1 = sharper)
            lookback_period: Number of recent draws to use for dynamic weight calculation
        """
        self.temperature = temperature
        self.lookback_period = lookback_period
        
        # Historical performance tracking
        self.model_performance = {
            'transformer': deque(maxlen=lookback_period),
            'lstm': deque(maxlen=lookback_period),
            'gru': deque(maxlen=lookback_period),
            'statistical': deque(maxlen=lookback_period),
            'heuristic': deque(maxlen=lookback_period)
        }
        
        # Base weights from config
        self.base_weights = {
            'transformer': 0.30,
            'lstm': 0.25,
            'gru': 0.20,
            'statistical': 0.15,
            'heuristic': 0.10
        }
        
        # Dynamic weights (updated based on performance)
        self.dynamic_weights = self.base_weights.copy()
        
    def calibrate_probabilities(self, logits: np.ndarray, method: str = 'temperature') -> np.ndarray:
        """
        Calibrate raw model logits to probability distribution
        
        Args:
            logits: Raw model output logits
            method: Calibration method ('temperature', 'platt', 'isotonic')
            
        Returns:
            Calibrated probability distribution
        """
        if method == 'temperature':
            return self._temperature_scaling(logits)
        elif method == 'platt':
            return self._platt_scaling(logits)
        else:
            return softmax(logits)
    
    def _temperature_scaling(self, logits: np.ndarray) -> np.ndarray:
        """
        Temperature scaling calibration
        Higher temperature = more uniform distribution (less confident)
        Lower temperature = sharper distribution (more confident)
        """
        scaled_logits = logits / self.temperature
        return softmax(scaled_logits)
    
    def _platt_scaling(self, logits: np.ndarray) -> np.ndarray:
        """
        Platt scaling (sigmoid calibration)
        Simple version without training params
        """
        # For multi-class, use softmax with temperature
        return self._temperature_scaling(logits)
    
    def record_performance(self, model_name: str, predictions: Dict[str, int], 
                          actual: Dict[str, int]) -> float:
        """
        Record model performance for a single prediction
        
        Args:
            model_name: Name of the model
            predictions: Predicted values for each position
            actual: Actual drawn values
            
        Returns:
            Accuracy score for this prediction
        """
        if model_name not in self.model_performance:
            return 0.0
            
        # Calculate accuracy (multiple metrics)
        exact_matches = 0
        within_3 = 0
        total_positions = len(config.NUMBER_COLUMNS)
        
        for col in config.NUMBER_COLUMNS:
            pred_val = predictions.get(col, 0)
            actual_val = actual.get(col, 0)
            
            if isinstance(pred_val, (int, float, np.integer, np.floating)):
                pred_val = int(pred_val)
                
            if pred_val == actual_val:
                exact_matches += 1
            if abs(pred_val - actual_val) <= 3:
                within_3 += 1
        
        # Weighted accuracy score (exact match weighted more)
        score = (exact_matches * 2 + within_3) / (total_positions * 3)
        
        self.model_performance[model_name].append(score)
        
        return score
    
    def calculate_dynamic_weights(self) -> Dict[str, float]:
        """
        Calculate dynamic weights based on recent performance
        Models with better recent performance get higher weights
        """
        performance_scores = {}
        
        for model_name, performance_history in self.model_performance.items():
            if len(performance_history) > 0:
                # Apply exponential decay: recent performance weighted more
                weights = np.array([0.95 ** (len(performance_history) - i - 1) 
                                   for i in range(len(performance_history))])
                weights /= weights.sum()
                
                weighted_score = np.sum(np.array(performance_history) * weights)
                performance_scores[model_name] = weighted_score
            else:
                # No history, use base weight
                performance_scores[model_name] = self.base_weights.get(model_name, 0.1)
        
        # Normalize to get weights
        total_score = sum(performance_scores.values())
        if total_score > 0:
            self.dynamic_weights = {
                name: max(score / total_score, 0.05)  # Minimum 5% weight
                for name, score in performance_scores.items()
            }
            
            # Re-normalize after minimum enforcement
            total = sum(self.dynamic_weights.values())
            self.dynamic_weights = {k: v / total for k, v in self.dynamic_weights.items()}
        
        return self.dynamic_weights
    
    def get_prediction_confidence(self, all_predictions: Dict[str, Dict], 
                                   position: str) -> Tuple[float, str]:
        """
        Calculate confidence level for a specific position based on model consensus
        
        Args:
            all_predictions: Predictions from all models
            position: Position (k01-k20) to analyze
            
        Returns:
            (confidence_score, confidence_level)
        """
        predictions = []
        weights = []
        
        for model_name, model_preds in all_predictions.items():
            if position in model_preds:
                val = model_preds[position]
                if isinstance(val, (int, float, np.integer, np.floating)):
                    predictions.append(int(val))
                    weights.append(self.dynamic_weights.get(model_name, 0.1))
        
        if not predictions:
            return 0.0, 'unknown'
        
        # Calculate weighted variance
        predictions = np.array(predictions)
        weights = np.array(weights)
        weights /= weights.sum()
        
        weighted_mean = np.sum(predictions * weights)
        weighted_variance = np.sum(weights * (predictions - weighted_mean) ** 2)
        
        # Confidence based on consensus
        max_variance = 100  # Maximum expected variance
        consensus_score = 1 - min(weighted_variance / max_variance, 1.0)
        
        # Determine confidence level
        if consensus_score > 0.8:
            level = 'HIGH'
        elif consensus_score > 0.5:
            level = 'MEDIUM'
        elif consensus_score > 0.3:
            level = 'LOW'
        else:
            level = 'VERY_LOW'
        
        return consensus_score, level
    
    def get_overall_confidence(self, all_predictions: Dict[str, Dict]) -> Dict:
        """
        Get overall prediction confidence and breakdown
        """
        position_confidences = {}
        
        for col in config.NUMBER_COLUMNS:
            score, level = self.get_prediction_confidence(all_predictions, col)
            position_confidences[col] = {
                'score': score,
                'level': level
            }
        
        # Calculate overall metrics
        scores = [pc['score'] for pc in position_confidences.values()]
        avg_confidence = np.mean(scores)
        min_confidence = np.min(scores)
        max_confidence = np.max(scores)
        
        # Count confidence levels
        level_counts = {}
        for pc in position_confidences.values():
            level = pc['level']
            level_counts[level] = level_counts.get(level, 0) + 1
        
        return {
            'position_confidences': position_confidences,
            'average_confidence': avg_confidence,
            'min_confidence': min_confidence,
            'max_confidence': max_confidence,
            'level_distribution': level_counts,
            'overall_level': 'HIGH' if avg_confidence > 0.7 else ('MEDIUM' if avg_confidence > 0.4 else 'LOW')
        }


class DynamicWeightManager:
    """
    Manages dynamic weight adjustment for ensemble models
    """
    
    def __init__(self, decay_factor: float = 0.95, min_weight: float = 0.05):
        self.decay_factor = decay_factor
        self.min_weight = min_weight
        self.weight_history = []
        
    def update_weights(self, current_weights: Dict[str, float], 
                       performance_scores: Dict[str, float]) -> Dict[str, float]:
        """
        Update weights based on recent performance
        Uses exponential moving average
        """
        new_weights = {}
        
        for model_name in current_weights:
            old_weight = current_weights[model_name]
            performance = performance_scores.get(model_name, 0.5)
            
            # EMA update
            new_weight = self.decay_factor * old_weight + (1 - self.decay_factor) * performance
            new_weight = max(new_weight, self.min_weight)
            new_weights[model_name] = new_weight
        
        # Normalize
        total = sum(new_weights.values())
        if total > 0:
            new_weights = {k: v / total for k, v in new_weights.items()}
        
        self.weight_history.append(new_weights.copy())
        
        return new_weights
    
    def get_weight_trend(self, model_name: str, window: int = 10) -> str:
        """Get trend of weight changes for a model"""
        if len(self.weight_history) < 2:
            return 'stable'
        
        recent_weights = [h.get(model_name, 0) for h in self.weight_history[-window:]]
        
        if len(recent_weights) < 2:
            return 'stable'
        
        # Simple trend detection
        avg_first_half = np.mean(recent_weights[:len(recent_weights)//2])
        avg_second_half = np.mean(recent_weights[len(recent_weights)//2:])
        
        if avg_second_half > avg_first_half * 1.1:
            return 'increasing'
        elif avg_second_half < avg_first_half * 0.9:
            return 'decreasing'
        else:
            return 'stable'


class ReliabilityScorer:
    """
    Scores overall prediction reliability
    """
    
    def __init__(self):
        self.reliability_factors = {
            'model_consensus': 0.30,
            'historical_accuracy': 0.25,
            'feature_stability': 0.20,
            'trend_alignment': 0.15,
            'confidence_level': 0.10
        }
    
    def calculate_reliability_score(self, 
                                    confidence_data: Dict,
                                    feature_analysis: Dict = None,
                                    historical_accuracy: float = None) -> Dict:
        """
        Calculate comprehensive reliability score
        """
        scores = {}
        
        # Model consensus score (from confidence)
        scores['model_consensus'] = confidence_data.get('average_confidence', 0.5)
        
        # Historical accuracy (if available)
        if historical_accuracy is not None:
            scores['historical_accuracy'] = min(historical_accuracy * 10, 1.0)  # Normalize to 0-1
        else:
            scores['historical_accuracy'] = 0.5  # Default neutral
        
        # Feature stability (from feature analysis)
        if feature_analysis and 'trends' in feature_analysis:
            stable_count = sum(1 for t in feature_analysis['trends'].values() if t == 'stable')
            total_trends = len(feature_analysis['trends']) or 1
            scores['feature_stability'] = stable_count / total_trends
        else:
            scores['feature_stability'] = 0.5
        
        # Trend alignment (placeholder)
        scores['trend_alignment'] = 0.5
        
        # Confidence level
        level_scores = {'HIGH': 1.0, 'MEDIUM': 0.6, 'LOW': 0.3, 'VERY_LOW': 0.1}
        scores['confidence_level'] = level_scores.get(
            confidence_data.get('overall_level', 'MEDIUM'), 0.5
        )
        
        # Calculate weighted total
        total_score = sum(
            scores[factor] * weight 
            for factor, weight in self.reliability_factors.items()
            if factor in scores
        )
        
        # Determine reliability level
        if total_score > 0.7:
            level = 'RELIABLE'
            description = '预测可信度较高，多数模型达成共识'
        elif total_score > 0.5:
            level = 'MODERATE'
            description = '预测可信度中等，建议参考多策略'
        elif total_score > 0.3:
            level = 'LOW'
            description = '预测可信度较低，仅供参考'
        else:
            level = 'UNRELIABLE'
            description = '预测可信度很低，模型分歧较大'
        
        return {
            'total_score': total_score,
            'level': level,
            'description': description,
            'component_scores': scores,
            'factor_weights': self.reliability_factors
        }


if __name__ == "__main__":
    # Test the confidence calibrator
    print("=== Confidence Calibrator Test ===")
    
    calibrator = ConfidenceCalibrator(temperature=1.5, lookback_period=30)
    
    # Test calibration
    logits = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    raw_probs = softmax(logits)
    calibrated_probs = calibrator.calibrate_probabilities(logits)
    
    print(f"\nRaw logits: {logits}")
    print(f"Raw softmax: {raw_probs}")
    print(f"Calibrated (T={calibrator.temperature}): {calibrated_probs}")
    
    # Test performance recording
    mock_predictions = {
        'transformer': {'k01': 5, 'k02': 10, 'k03': 15},
        'lstm': {'k01': 6, 'k02': 11, 'k03': 14},
        'gru': {'k01': 5, 'k02': 12, 'k03': 16}
    }
    mock_actual = {'k01': 5, 'k02': 10, 'k03': 15}
    
    # Record multiple rounds
    for _ in range(10):
        for model_name in mock_predictions:
            calibrator.record_performance(model_name, mock_predictions[model_name], mock_actual)
    
    dynamic_weights = calibrator.calculate_dynamic_weights()
    print(f"\nDynamic weights after training: {dynamic_weights}")
    
    # Test confidence
    confidence = calibrator.get_overall_confidence(mock_predictions)
    print(f"\nOverall confidence: {confidence['overall_level']}")
    print(f"Average confidence: {confidence['average_confidence']:.3f}")
    
    # Test reliability scorer
    scorer = ReliabilityScorer()
    reliability = scorer.calculate_reliability_score(confidence)
    print(f"\nReliability Score: {reliability['total_score']:.3f}")
    print(f"Reliability Level: {reliability['level']}")
    print(f"Description: {reliability['description']}")
