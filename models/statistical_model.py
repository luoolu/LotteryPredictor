"""
Statistical Model for KL8 Lottery Prediction
Frequency analysis, pattern mining, and Markov chain modeling
"""

import numpy as np
from collections import defaultdict, Counter
import config
from typing import Dict, List, Tuple

class StatisticalModel:
    """
    Statistical prediction model using:
    - Frequency analysis with time decay
    - Pattern mining
    - Co-occurrence analysis
    - Markov chain modeling
    """
    
    def __init__(self, data_processor):
        self.data_processor = data_processor
        self.frequency_dict = {}
        self.patterns = {}
        self.cooccurrence = None
        self.markov_chains = {}
        self.is_fitted = False
    
    def fit(self, df=None):
        """Fit the statistical model on historical data"""
        if df is None:
            df = self.data_processor.df
        
        print("Fitting statistical model...")
        
        # Calculate frequency features
        self.frequency_dict = self.data_processor.create_frequency_features()
        
        # Calculate co-occurrence matrix
        self.cooccurrence = self.data_processor.create_cooccurrence_matrix()
        
        # Mine patterns
        self._mine_patterns(df)
        
        # Build Markov chains
        self._build_markov_chains(df)
        
        self.is_fitted = True
        print("Statistical model fitted successfully")
    
    def _mine_patterns(self, df):
        """Mine recurring patterns in each position"""
        pattern_length = config.STATISTICAL_CONFIG['pattern_length']
        
        for col in config.NUMBER_COLUMNS:
            values = df[col].values
            patterns = []
            
            # Extract patterns
            for i in range(len(values) - pattern_length + 1):
                pattern = tuple(values[i:i+pattern_length])
                patterns.append(pattern)
            
            # Count pattern frequencies
            pattern_counts = Counter(patterns)
            
            # Filter by minimum frequency
            min_freq = config.STATISTICAL_CONFIG['min_frequency_threshold']
            self.patterns[col] = {
                pattern: count 
                for pattern, count in pattern_counts.items() 
                if count >= min_freq
            }
        
        total_patterns = sum(len(p) for p in self.patterns.values())
        print(f"  Mined {total_patterns} recurring patterns")
    
    def _build_markov_chains(self, df):
        """Build first-order Markov chains for each position"""
        for col in config.NUMBER_COLUMNS:
            values = df[col].values
            
            # Build transition matrix
            transition_counts = defaultdict(lambda: defaultdict(int))
            
            for i in range(len(values) - 1):
                current = values[i]
                next_val = values[i + 1]
                transition_counts[current][next_val] += 1
            
            # Convert to probabilities
            transition_probs = {}
            for current, next_dict in transition_counts.items():
                total = sum(next_dict.values())
                transition_probs[current] = {
                    next_val: count / total 
                    for next_val, count in next_dict.items()
                }
            
            self.markov_chains[col] = transition_probs
        
        print(f"  Built Markov chains for {len(self.markov_chains)} positions")
    
    def predict_frequency_based(self) -> Dict[str, int]:
        """Predict based on weighted frequency analysis"""
        predictions = {}
        
        for col in config.NUMBER_COLUMNS:
            freq_data = self.frequency_dict[col]
            weighted_freq = freq_data['weighted_freq']
            
            # Sample from probability distribution
            probs = weighted_freq / weighted_freq.sum() if weighted_freq.sum() > 0 else weighted_freq
            
            # Get most likely number
            min_val, _ = config.NUMBER_RANGES[col]
            pred_idx = np.argmax(probs)
            predictions[col] = pred_idx + min_val
        
        return predictions
    
    def predict_markov_based(self, latest_numbers: Dict[str, int]) -> Dict[str, int]:
        """Predict using Markov chain transitions"""
        predictions = {}
        
        for col in config.NUMBER_COLUMNS:
            current_val = latest_numbers.get(col)
            
            if current_val and current_val in self.markov_chains[col]:
                # Get transition probabilities
                trans_probs = self.markov_chains[col][current_val]
                
                if trans_probs:
                    # Predict most likely next value
                    predictions[col] = max(trans_probs, key=trans_probs.get)
                else:
                    # Fallback to frequency-based
                    predictions[col] = self.predict_frequency_based()[col]
            else:
                # Fallback to frequency-based
                predictions[col] = self.predict_frequency_based()[col]
        
        return predictions
    
    def predict_hot_cold(self, window=30) -> Dict[str, List[int]]:
        """Identify hot and cold numbers"""
        df = self.data_processor.df
        
        hot_cold = {}
        for col in config.NUMBER_COLUMNS:
            recent_values = df[col].tail(window).values
            value_counts = Counter(recent_values)
            
            # Sort by frequency
            sorted_numbers = sorted(value_counts.items(), key=lambda x: x[1], reverse=True)
            
            hot_numbers = [num for num, _ in sorted_numbers[:3]]  # Top 3
            cold_numbers = [num for num in range(
                config.NUMBER_RANGES[col][0], 
                config.NUMBER_RANGES[col][1] + 1
            ) if num not in value_counts][:3]  # 3 never appeared
            
            hot_cold[col] = {
                'hot': hot_numbers,
                'cold': cold_numbers
            }
        
        return hot_cold
    
    def predict(self, latest_sequence=None) -> Dict[str, int]:
        """
        Make prediction combining all statistical methods
        Returns:
            dict: predicted number for each k01-k20
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Get latest numbers
        df = self.data_processor.df
        latest_numbers = df.iloc[-1][config.NUMBER_COLUMNS].to_dict()
        
        # Get predictions from different methods
        freq_pred = self.predict_frequency_based()
        markov_pred = self.predict_markov_based(latest_numbers)
        
        # Weighted average (prefer Markov for positions with good transitions)
        final_predictions = {}
        for col in config.NUMBER_COLUMNS:
            # Use Markov if different from frequency, otherwise use frequency
            final_predictions[col] = markov_pred[col]
        
        return final_predictions
    
    def get_prediction_confidence(self) -> Dict[str, float]:
        """Calculate confidence scores for predictions"""
        confidence = {}
        
        for col in config.NUMBER_COLUMNS:
            freq_data = self.frequency_dict[col]
            weighted_freq = freq_data['weighted_freq']
            
            # Entropy as inverse confidence (lower entropy = higher confidence)
            probs = weighted_freq / weighted_freq.sum() if weighted_freq.sum() > 0 else weighted_freq
            probs = probs[probs > 0]  # Remove zeros
            
            if len(probs) > 0:
                entropy = -np.sum(probs * np.log(probs + 1e-10))
                max_entropy = np.log(len(probs))
                confidence[col] = 1.0 - (entropy / max_entropy) if max_entropy > 0 else 0.0
            else:
                confidence[col] = 0.0
        
        return confidence


if __name__ == "__main__":
    # Test statistical model
    from data_processor import DataProcessor
    
    processor = DataProcessor()
    processor.load_data()
    
    stat_model = StatisticalModel(processor)
    stat_model.fit()
    
    print("\n=== Statistical Model Test ===")
    
    # Make prediction
    predictions = stat_model.predict()
    print("\nFrequency-based predictions:")
    for col in config.NUMBER_COLUMNS:
        print(f"  {col}: {predictions[col]}")
    
    # Get confidence scores
    confidence = stat_model.get_prediction_confidence()
    print("\nPrediction confidence (avg):", np.mean(list(confidence.values())))
    
    # Hot/cold analysis
    hot_cold = stat_model.predict_hot_cold()
    print("\nHot numbers (k01):", hot_cold['k01']['hot'])
    print("Cold numbers (k01):", hot_cold['k01']['cold'])
