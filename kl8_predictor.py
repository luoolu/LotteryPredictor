"""
Main KL8 Prediction System
Combines multiple models for ensemble prediction
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Tuple, List
import config
from data_processor import DataProcessor
from models.transformer_model import TransformerModel
from models.lstm_ensemble import LSTMEnsemble, GRUEnsemble
from models.statistical_model import StatisticalModel
from models.heuristic_model import HeuristicModel
import os

class KL8Predictor:
    """
    Main prediction system combining multiple models
    """
    
    def __init__(self, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize data processor
        self.data_processor = DataProcessor()
        self.data_processor.load_data()
        
        # Calculate input dimension from data
        # Use get_latest_sequence to ensure all features (including Omission) are included
        latest_seq = self.data_processor.get_latest_sequence()
        self.input_dim = latest_seq.shape[1]
        
        print(f"Input dimension: {self.input_dim}")
        
        # Initialize models
        self.transformer = None
        self.lstm = None
        self.gru = None
        self.statistical = StatisticalModel(self.data_processor)
        self.heuristic = HeuristicModel(self.data_processor)
        
        # Fit statistical model
        self.statistical.fit()
    
    def initialize_models(self):
        """Initialize all neural network models"""
        print("\nInitializing neural network models...")
        
        # Transformer
        self.transformer = TransformerModel(
            input_dim=self.input_dim,
            **config.TRANSFORMER_CONFIG
        ).to(self.device)
        
        # LSTM
        self.lstm = LSTMEnsemble(
            input_dim=self.input_dim,
            **config.LSTM_CONFIG
        ).to(self.device)
        
        # GRU
        self.gru = GRUEnsemble(
            input_dim=self.input_dim,
            **config.LSTM_CONFIG
        ).to(self.device)
        
        print("Models initialized successfully")
    
    def load_checkpoints(self, checkpoint_dir=config.CHECKPOINT_DIR):
        """Load trained model checkpoints"""
        if self.transformer is None:
            self.initialize_models()
        
        # Try to load checkpoints
        models = {
            'transformer': self.transformer,
            'lstm': self.lstm,
            'gru': self.gru
        }
        
        for name, model in models.items():
            checkpoint_path = os.path.join(checkpoint_dir, f'{name}_best.pt')
            if os.path.exists(checkpoint_path):
                print(f"Loading {name} checkpoint...")
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                print(f"  {name} loaded (epoch {checkpoint.get('epoch', 'unknown')})")
            else:
                print(f"  Warning: No checkpoint found for {name}")
    
    def predict_with_models(self, sequence: np.ndarray) -> Dict[str, Dict]:
        """
        Get predictions from all models
        Args:
            sequence: numpy array of shape [seq_len, features]
        Returns:
            dict: predictions from each model
        """
        # Convert to tensor
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)  # [1, seq_len, features]
        
        all_predictions = {}
        
        # Statistical model prediction
        stat_pred = self.statistical.predict()
        all_predictions['statistical'] = stat_pred
        
        # Neural network predictions (if models are loaded)
        if self.transformer is not None:
            transformer_pred = self.transformer.predict(sequence_tensor)
            # Convert to CPU and extract values
            all_predictions['transformer'] = {
                k: v[0].cpu().item() if not k.endswith('_probs') else v[0].cpu().numpy()
                for k, v in transformer_pred.items()
            }
        
        if self.lstm is not None:
            lstm_pred = self.lstm.predict(sequence_tensor)
            all_predictions['lstm'] = {
                k: v[0].cpu().item() if not k.endswith('_probs') else v[0].cpu().numpy()
                for k, v in lstm_pred.items()
            }
        
        if self.gru is not None:
            gru_pred = self.gru.predict(sequence_tensor)
            all_predictions['gru'] = {
                k: v[0].cpu().item() if not k.endswith('_probs') else v[0].cpu().numpy()
                for k, v in gru_pred.items()
            }
        
        return all_predictions
    
    def ensemble_predict(self, sequence: np.ndarray) -> Dict[str, int]:
        """
        Make ensemble prediction combining all models
        Args:
            sequence: numpy array of shape [seq_len, features]
        Returns:
            dict: final ensemble prediction for each k01-k20
        """
        # Get predictions from all models
        all_predictions = self.predict_with_models(sequence)
        
        # Ensemble predictions with weighted voting
        ensemble_pred = {}
        
        for col in config.NUMBER_COLUMNS:
            votes = []
            weights = []
            
            # Collect predictions and weights
            for model_name, predictions in all_predictions.items():
                if col in predictions:
                    pred_value = predictions[col]
                    if isinstance(pred_value, (int, float, np.integer, np.floating)):
                        votes.append(int(pred_value))
                        
                        # Get weight for this model
                        weight = config.ENSEMBLE_WEIGHTS.get(model_name, 0.1)
                        weights.append(weight)
            
            if votes:
                # Weighted voting: create a distribution and sample
                min_val, max_val = config.NUMBER_RANGES[col]
                vote_dist = np.zeros(max_val - min_val + 1)
                
                for vote, weight in zip(votes, weights):
                    if min_val <= vote <= max_val:
                        vote_dist[vote - min_val] += weight
                
                # Normalize
                if vote_dist.sum() > 0:
                    vote_dist /= vote_dist.sum()
                    # Choose most voted
                    ensemble_pred[col] = np.argmax(vote_dist) + min_val
                else:
                    # Fallback to first valid vote
                    ensemble_pred[col] = votes[0]
            else:
                # Fallback: use statistical prediction
                ensemble_pred[col] = all_predictions['statistical'][col]
        
        return ensemble_pred
    
    def recommend_pick10(self, all_predictions: Dict[str, Dict]) -> List[int]:
        """
        Recommend Top 10 numbers for 'Pick 10' strategy based on ensemble confidence.
        Targeting the '10 out of 10' prize.
        """
        # Score board for all 80 numbers
        number_scores = np.zeros(81)  # 1-80
        
        # We value consistency across models.
        # Iterate through all models and all positions
        for model_name, predictions in all_predictions.items():
            weight = config.ENSEMBLE_WEIGHTS.get(model_name, 1.0)
            
            # Extract predicted numbers from this model
            params = []
            for k, val in predictions.items():
                if k.startswith('k'):
                    if isinstance(val, (int, float, np.integer, np.floating)):
                        num = int(val)
                        if 1 <= num <= 80:
                            # Add weighted score
                            number_scores[num] += weight
        
        # Get Top 10 numbers with highest scores
        # Get Top 20 for heuristic refinement
        top_indices = np.argsort(number_scores)[::-1]
        top_20 = [int(idx) for idx in top_indices[:20] if number_scores[idx] > 0]
        
        return top_20
    
    def get_combined_recommendation(self, all_predictions: Dict[str, Dict]) -> Dict:
        """
        Combine ensemble scores with heuristic analysis
        """
        # 1. Get base candidates from Ensemble
        base_candidates = self.recommend_pick10(all_predictions)
        
        # 2. Refine with Heuristics
        heuristic_rec = self.heuristic.get_heuristic_recommendation(base_candidates)
        
        return heuristic_rec
    
    def format_markdown_output(self, predictions: Dict[str, int], 
                                all_predictions: Dict = None) -> str:
        """
        Format predictions in CSV format (saved as .md file)
        Each model's predictions in horizontal wide format
        """
        output = []
        output.append("# KL8 Lottery Prediction")
        output.append(f"# Prediction Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        output.append("")
        
        # CSV Header
        output.append("## Ensemble Prediction (CSV Format)")
        output.append("")
        
        # Header row
        header = "Model," + ",".join([f"k{i:02d}" for i in range(1, 21)])
        output.append(header)
        
        # Ensemble prediction row
        ensemble_values = [str(predictions[f'k{i:02d}']) for i in range(1, 21)]
        output.append("Ensemble," + ",".join(ensemble_values))
        output.append("")
        
        # Individual model predictions if available
        if all_predictions:
            output.append("## Individual Model Predictions (CSV Format)")
            output.append("")
            output.append(header)  # Same header
            
            for model_name in ['transformer', 'lstm', 'gru', 'statistical']:
                if model_name in all_predictions:
                    preds = all_predictions[model_name]
                    
                    pred_values = []
                    for i in range(1, 21):
                        col = f'k{i:02d}'
                        val = preds.get(col, '-')
                        if isinstance(val, (int, float, np.integer, np.floating)):
                            pred_values.append(str(int(val)))
                        else:
                            pred_values.append('-')
                    
                    output.append(f"{model_name.capitalize()}," + ",".join(pred_values))
            output.append("")
        
        # Statistics
        output.append("## Prediction Statistics")
        output.append(f"Total Models Used: {len(all_predictions) if all_predictions else 1}")
        output.append(f"Sequence Length: {config.SEQUENCE_LENGTH} previous draws")
        output.append(f"Historical Data: {len(self.data_processor.df)} records")
        output.append("")
        
        # Range information in CSV format
        output.append("## Number Ranges (CSV Format)")
        output.append("Position,MinValue,MaxValue")
        for col in config.NUMBER_COLUMNS:
            min_val, max_val = config.NUMBER_RANGES[col]
            output.append(f"{col},{min_val},{max_val}")
        output.append("")
        
        # Pick 10 Recommendation
        if 'pick10' in predictions:
            output.append("## 🏆 Top 10 High-Confidence Recommendation")
            output.append("Target: Pick 10 (10/10 Prize)")
            output.append("")
            output.append("**Recommended Set:**")
            output.append(f"`{', '.join(str(n) for n in predictions['pick10'])}`")
            output.append("")
            output.append("> **Strategy**: Consensus intersection across Transformer, LSTM, GRU, and Statistical models.")
            output.append("")

        # Disclaimer
        output.append("---")
        output.append("Note: This prediction is generated using advanced machine learning and statistical models.")
        output.append("Lottery draws are random events, and this should be used for educational purposes only.")
        
        return "\n".join(output)

    def format_enhanced_markdown(self, predictions: Dict[str, int], 
                               all_predictions: Dict = None,
                               heuristic_rec: Dict = None) -> str:
        """
        Format output with heuristic analysis and rotation matrix
        """
        base_md = self.format_markdown_output(predictions, all_predictions)
        
        if not heuristic_rec:
            return base_md
            
        output = [base_md]
        
        # Heuristic Analysis Section
        output.append("")
        output.append("## 🧠 Expert Heuristic Analysis")
        output.append("")
        
        output.append("### 1. Tail Analysis")
        hot_tails = heuristic_rec.get('hot_tails', [])
        output.append(f"- **Trending Tails**: {', '.join(str(t) for t in hot_tails)}")
        output.append("- *Strategy*: Numbers ending with these digits are statistically favored.")
        output.append("")
        
        output.append("### 2. High Value Candidates (Score Breakdown)")
        scores = heuristic_rec.get('scores', {})
        # Sort by score
        sorted_nums = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:10]
        
        output.append("| Number | Score | Analysis |")
        output.append("|--------|-------|----------|")
        
        omission_data = self.heuristic.analyze_omission()
        
        for num in sorted_nums:
            score = scores[num]
            reasons = []
            
            # Re-derive reasons for display simplicity
            if num % 10 in hot_tails:
                reasons.append("Hot Tail")
            if num in omission_data['hot_follow']:
                reasons.append("Hot Follow")
            elif num in omission_data['cold_recovery']:
                reasons.append("Cold Recovery")
            else:
                reasons.append("Ensemble High")
                
            output.append(f"| **{num}** | {score:.1f} | {', '.join(reasons)} |")
            
        output.append("")
        output.append("### 3. 🔄 Rotation Matrix Recommendation (Smart Wheel)")
        output.append("Optimized combinations for multi-ticket strategy:")
        output.append("")
        
        matrices = heuristic_rec.get('rotation_matrix', [])
        for i, combo in enumerate(matrices, 1):
            output.append(f"- **Set {i}**: `{', '.join(str(n) for n in combo)}`")
            
        output.append("")
        # Replace the original Top 10 section with the enhanced one?
        # Actually, let's keep the original ensemble prediction as "Baseline" and this as "Expert".
        
        return "\n".join(output)
    
    def predict_and_save(self, output_path=None):
        """
        Make prediction and save to markdown file
        """
        print("\n" + "="*60)
        print("KL8 LOTTERY PREDICTION SYSTEM")
        print("="*60)
        
        # Get latest sequence
        latest_sequence = self.data_processor.get_latest_sequence()
        print(f"\nUsing latest {config.SEQUENCE_LENGTH} draws for prediction")
        
        # Make ensemble prediction
        print("\nGenerating predictions...")
        all_predictions = self.predict_with_models(latest_sequence)
        ensemble_pred = self.ensemble_predict(latest_sequence)
        
        # Generate Enhanced Recommendation
        heuristic_rec = self.get_combined_recommendation(all_predictions)
        
        # Use top 10 from heuristics as the main recommendation
        ensemble_pred['pick10'] = heuristic_rec['top_10']
        
        # Format output
        markdown_output = self.format_enhanced_markdown(ensemble_pred, all_predictions, heuristic_rec)
        
        # Determine output path
        if output_path is None:
            output_path = config.get_output_path()
        
        # Save to file
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown_output)
        
        print(f"\n✓ Prediction saved to: {output_path}")
        
        # Print predictions
        print("\n" + "="*60)
        print("ENSEMBLE PREDICTION")
        print("="*60)
        for col in config.NUMBER_COLUMNS:
            if col in ensemble_pred and col != 'pick10':
                print(f"{col}: {ensemble_pred[col]}")
        print("-" * 60)
        print(f"🏆 Pick 10 Recommendation: {ensemble_pred.get('pick10', [])}")
        print("="*60)
        
        return ensemble_pred, output_path


if __name__ == "__main__":
    # Example usage
    predictor = KL8Predictor()
    
    # Try to load trained models (will warn if not found)
    predictor.load_checkpoints()
    
    # Make prediction and save
    predictions, output_path = predictor.predict_and_save()
    
    print(f"\nPrediction complete! Check the results at:")
    print(f"  {output_path}")
