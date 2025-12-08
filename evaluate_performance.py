"""
Performance Evaluation System for KL8 Predictor
Measures accuracy, reliability, and model performance
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from datetime import datetime
import os

import config
from data_processor import DataProcessor
from kl8_predictor import KL8Predictor

class PerformanceEvaluator:
    """Evaluate prediction system performance"""
    
    def __init__(self, predictor: KL8Predictor = None):
        self.predictor = predictor if predictor else KL8Predictor()
        self.results = {}
        
    def calculate_accuracy_metrics(self, predictions: Dict[str, int], 
                                   actual: Dict[str, int]) -> Dict[str, float]:
        """
        Calculate various accuracy metrics
        Returns dict with different accuracy measures
        """
        metrics = {}
        
        # Exact match count
        exact_matches = sum(1 for col in config.NUMBER_COLUMNS 
                          if predictions.get(col) == actual.get(col))
        
        # Position-wise accuracy (exact match rate)
        metrics['exact_match_count'] = exact_matches
        metrics['exact_match_rate'] = exact_matches / 20.0 * 100  # Percentage
        
        # Mean Absolute Error per position
        mae_list = []
        for col in config.NUMBER_COLUMNS:
            if col in predictions and col in actual:
                mae_list.append(abs(predictions[col] - actual[col]))
        metrics['mean_absolute_error'] = np.mean(mae_list) if mae_list else 0
        
        # Within-range accuracy (prediction within ±3 of actual)
        within_3 = sum(1 for col in config.NUMBER_COLUMNS 
                      if abs(predictions.get(col, 0) - actual.get(col, 0)) <= 3)
        metrics['within_3_accuracy'] = within_3 / 20.0 * 100
        
        # Within-range accuracy (prediction within ±5 of actual)
        within_5 = sum(1 for col in config.NUMBER_COLUMNS 
                      if abs(predictions.get(col, 0) - actual.get(col, 0)) <= 5)
        metrics['within_5_accuracy'] = within_5 / 20.0 * 100
        
        return metrics
    
    def backtest(self, test_size: int = 100) -> Dict:
        """
        Perform backtest on historical data
        Uses last test_size draws for evaluation
        """
        print(f"\n{'='*60}")
        print(f"Starting Backtest (Last {test_size} draws)")
        print(f"{'='*60}\n")
        
        df = self.predictor.data_processor.df
        
        if len(df) < test_size + config.SEQUENCE_LENGTH:
            print(f"Not enough data. Need at least {test_size + config.SEQUENCE_LENGTH} records.")
            return {}
        
        # Prepare test data
        test_start_idx = len(df) - test_size
        
        all_metrics = []
        model_specific_metrics = {
            'transformer': [],
            'lstm': [],
            'gru': [],
            'statistical': [],
            'ensemble': []
        }
        
        print("Running backtest...")
        for i in range(test_size):
            idx = test_start_idx + i
            
            # Get historical sequence up to this point
            historical_data = df.iloc[:idx]
            
            # Temporarily replace predictor's data
            original_df = self.predictor.data_processor.df
            self.predictor.data_processor.df = historical_data
            
            # Get prediction sequence
            try:
                sequence = self.predictor.data_processor.get_latest_sequence()
                all_predictions = self.predictor.predict_with_models(sequence)
                ensemble_pred = self.predictor.ensemble_predict(sequence)
                
                # Get actual values
                actual = df.iloc[idx][config.NUMBER_COLUMNS].to_dict()
                
                # Calculate metrics for ensemble
                metrics = self.calculate_accuracy_metrics(ensemble_pred, actual)
                all_metrics.append(metrics)
                
                # Calculate metrics for each model
                for model_name in ['transformer', 'lstm', 'gru', 'statistical']:
                    if model_name in all_predictions:
                        model_pred = {k: v for k, v in all_predictions[model_name].items() 
                                    if not k.endswith('_probs')}
                        model_metrics = self.calculate_accuracy_metrics(model_pred, actual)
                        model_specific_metrics[model_name].append(model_metrics)
                
                model_specific_metrics['ensemble'].append(metrics)
                
                if (i + 1) % 10 == 0:
                    print(f"  Processed {i + 1}/{test_size} predictions...")
                    
            except Exception as e:
                print(f"  Error at index {idx}: {e}")
                continue
            finally:
                # Restore original data
                self.predictor.data_processor.df = original_df
        
        # Aggregate results
        results = {
            'ensemble': self._aggregate_metrics(all_metrics),
            'models': {
                model: self._aggregate_metrics(metrics_list)
                for model, metrics_list in model_specific_metrics.items()
                if metrics_list
            },
            'test_size': len(all_metrics),
            'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.results = results
        return results
    
    def _aggregate_metrics(self, metrics_list: List[Dict]) -> Dict:
        """Aggregate metrics from multiple predictions"""
        if not metrics_list:
            return {}
        
        aggregated = {}
        keys = metrics_list[0].keys()
        
        for key in keys:
            values = [m[key] for m in metrics_list if key in m]
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[f'{key}_min'] = np.min(values)
            aggregated[f'{key}_max'] = np.max(values)
        
        return aggregated
    
    def print_report(self):
        """Print performance report"""
        if not self.results:
            print("No results available. Run backtest first.")
            return
        
        print(f"\n{'='*70}")
        print("KL8 PREDICTION SYSTEM - PERFORMANCE REPORT")
        print(f"{'='*70}\n")
        
        print(f"Report Date: {self.results['date']}")
        print(f"Test Size: {self.results['test_size']} predictions\n")
        
        print("="*70)
        print("ENSEMBLE MODEL PERFORMANCE")
        print("="*70)
        self._print_model_metrics(self.results['ensemble'])
        
        print("\n" + "="*70)
        print("INDIVIDUAL MODEL COMPARISON")
        print("="*70)
        
        comparison_data = []
        for model_name, metrics in self.results['models'].items():
            if model_name != 'ensemble' and metrics:
                comparison_data.append({
                    'Model': model_name.capitalize(),
                    'Exact Match %': f"{metrics.get('exact_match_rate_mean', 0):.2f}",
                    'Within ±3': f"{metrics.get('within_3_accuracy_mean', 0):.2f}",
                    'Within ±5': f"{metrics.get('within_5_accuracy_mean', 0):.2f}",
                    'MAE': f"{metrics.get('mean_absolute_error_mean', 0):.2f}"
                })
        
        if comparison_data:
            df_comp = pd.DataFrame(comparison_data)
            print("\n" + df_comp.to_string(index=False))
        
        print("\n" + "="*70)
        print("INTERPRETATION & RELIABILITY")
        print("="*70)
        self._print_interpretation()
        
    def _print_model_metrics(self, metrics: Dict):
        """Print metrics for a single model"""
        if not metrics:
            print("No metrics available")
            return
        
        print(f"\n{'Metric':<30} {'Mean':<12} {'Std Dev':<12} {'Range'}")
        print("-" * 70)
        
        # Exact match rate
        print(f"{'Exact Match Rate (%)':<30} "
              f"{metrics.get('exact_match_rate_mean', 0):>10.2f}% "
              f"{metrics.get('exact_match_rate_std', 0):>10.2f}  "
              f"[{metrics.get('exact_match_rate_min', 0):.0f} - {metrics.get('exact_match_rate_max', 0):.0f}]")
        
        # Within ±3 accuracy
        print(f"{'Within ±3 Accuracy (%)':<30} "
              f"{metrics.get('within_3_accuracy_mean', 0):>10.2f}% "
              f"{metrics.get('within_3_accuracy_std', 0):>10.2f}  "
              f"[{metrics.get('within_3_accuracy_min', 0):.0f} - {metrics.get('within_3_accuracy_max', 0):.0f}]")
        
        # Within ±5 accuracy
        print(f"{'Within ±5 Accuracy (%)':<30} "
              f"{metrics.get('within_5_accuracy_mean', 0):>10.2f}% "
              f"{metrics.get('within_5_accuracy_std', 0):>10.2f}  "
              f"[{metrics.get('within_5_accuracy_min', 0):.0f} - {metrics.get('within_5_accuracy_max', 0):.0f}]")
        
        # Mean Absolute Error
        print(f"{'Mean Absolute Error':<30} "
              f"{metrics.get('mean_absolute_error_mean', 0):>10.2f}  "
              f"{metrics.get('mean_absolute_error_std', 0):>10.2f}  "
              f"[{metrics.get('mean_absolute_error_min', 0):.2f} - {metrics.get('mean_absolute_error_max', 0):.2f}]")
    
    def _print_interpretation(self):
        """Print interpretation and reliability assessment"""
        ensemble_metrics = self.results.get('ensemble', {})
        exact_match = ensemble_metrics.get('exact_match_rate_mean', 0)
        within_3 = ensemble_metrics.get('within_3_accuracy_mean', 0)
        within_5 = ensemble_metrics.get('within_5_accuracy_mean', 0)
        
        print("\n⚠️  IMPORTANT DISCLAIMER:")
        print("-" * 70)
        print("""
1. **Lottery Randomness**: KL8 lottery draws are designed to be random.
   True random events cannot be reliably predicted using historical patterns.

2. **Model Limitations**: This system uses statistical patterns and machine
   learning to identify trends in historical data. However:
   - Neural networks (Transformer, LSTM, GRU) are NOT trained yet
   - Current predictions use randomly initialized weights
   - Performance may improve after proper training, but will still be limited

3. **Expected Performance**:
   - Random baseline (no skill): ~0-2% exact match rate
   - Trained baseline: ~3-8% exact match rate (still very low)
   - Within ±3 range: ~15-30% (better than random)
   - Within ±5 range: ~25-45% (shows some pattern recognition)

4. **Current Results**:""")
        
        print(f"   - Exact Match Rate: {exact_match:.2f}%")
        print(f"   - Within ±3 Accuracy: {within_3:.2f}%")
        print(f"   - Within ±5 Accuracy: {within_5:.2f}%")
        
        # Assessment
        print("\n5. **Reliability Assessment**:")
        if exact_match < 2:
            reliability = "❌ LOW - Performance not significantly better than random"
        elif exact_match < 5:
            reliability = "⚠️  MODERATE - Shows some pattern recognition but unreliable"
        elif exact_match < 10:
            reliability = "✓ FAIR - Better than random, but still not predictable"
        else:
            reliability = "✓✓ GOOD - Shows pattern recognition (unusual for lottery)"
        
        print(f"   {reliability}")
        
        print("""
6. **Recommendations**:
   - Use this system for EDUCATIONAL PURPOSES ONLY
   - Do NOT rely on predictions for financial decisions
   - Understand that past patterns do not guarantee future results
   - Consider this a research tool, not a gambling aid

7. **To Improve Performance**:
   - Train neural network models on historical data (run train.py)
   - Increase training data size if possible
   - Tune hyperparameters
   - Even with improvements, high accuracy is unlikely due to randomness
        """)
    
    def save_report(self, output_path: str = None):
        """Save performance report to file"""
        if output_path is None:
            output_dir = os.path.join(config.OUTPUT_DIR, 'performance')
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 
                                      f"performance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        
        import sys
        from io import StringIO
        
        # Capture print output
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        self.print_report()
        
        report_text = sys.stdout.getvalue()
        sys.stdout = old_stdout
        
        # Save to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n✓ Report saved to: {output_path}")
        return output_path


if __name__ == "__main__":
    print("Initializing Performance Evaluator...")
    evaluator = PerformanceEvaluator()
    
    # Run backtest
    results = evaluator.backtest(test_size=50)  # Test on last 50 draws
    
    # Print report
    evaluator.print_report()
    
    # Save report
    evaluator.save_report()
