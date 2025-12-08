"""
LSTM Ensemble Model for KL8 Lottery Prediction
Bidirectional LSTM with attention mechanism
"""

import torch
import torch.nn as nn
import config

class AttentionLayer(nn.Module):
    """Attention mechanism for sequence weighting"""
    
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)
    
    def forward(self, lstm_output):
        """
        Args:
            lstm_output: [batch_size, seq_len, hidden_size]
        Returns:
            context: [batch_size, hidden_size]
            attention_weights: [batch_size, seq_len]
        """
        # Compute attention scores
        attention_scores = self.attention(lstm_output).squeeze(2)  # [batch_size, seq_len]
        attention_weights = torch.softmax(attention_scores, dim=1)
        
        # Weighted sum
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_output).squeeze(1)
        
        return context, attention_weights

class LSTMEnsemble(nn.Module):
    """
    LSTM/GRU ensemble for lottery prediction
    Uses bidirectional LSTM with attention
    """
    
    def __init__(self, input_dim, hidden_size=256, num_layers=4,
                 bidirectional=True, dropout=0.3, use_gru=False):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # LSTM or GRU
        RNNCell = nn.GRU if use_gru else nn.LSTM
        self.rnn = RNNCell(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(hidden_size * self.num_directions)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size * self.num_directions)
        
        # Separate prediction heads for each k01-k20
        self.prediction_heads = nn.ModuleDict()
        for col in config.NUMBER_COLUMNS:
            min_val, max_val = config.NUMBER_RANGES[col]
            num_classes = max_val - min_val + 1
            
            self.prediction_heads[col] = nn.Sequential(
                nn.Linear(hidden_size * self.num_directions, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, num_classes)
            )
    
    def forward(self, x):
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, input_dim]
        Returns:
            dict: predictions for each k01-k20
        """
        # RNN forward pass
        rnn_output, _ = self.rnn(x)  # [batch_size, seq_len, hidden_size * num_directions]
        
        # Apply attention
        context, attention_weights = self.attention(rnn_output)
        
        # Layer normalization
        context = self.layer_norm(context)
        
        # Generate predictions for each position
        predictions = {}
        for col in config.NUMBER_COLUMNS:
            predictions[col] = self.prediction_heads[col](context)
        
        return predictions
    
    def predict(self, x):
        """
        Make predictions and convert logits to actual number values
        Args:
            x: Tensor, shape [batch_size, seq_len, input_dim]
        Returns:
            dict: predicted numbers for each k01-k20
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(x)
            
            # Convert logits to predicted values
            predicted_numbers = {}
            for col in config.NUMBER_COLUMNS:
                logits = predictions[col]
                probs = torch.softmax(logits, dim=-1)
                
                # Get predicted class
                pred_class = torch.argmax(probs, dim=-1)
                
                # Convert class to actual number
                min_val, _ = config.NUMBER_RANGES[col]
                predicted_numbers[col] = pred_class + min_val
                
                # Store probabilities
                predicted_numbers[f'{col}_probs'] = probs
            
            return predicted_numbers


class GRUEnsemble(LSTMEnsemble):
    """GRU variant of the ensemble"""
    
    def __init__(self, input_dim, **kwargs):
        super().__init__(input_dim, use_gru=True, **kwargs)


if __name__ == "__main__":
    # Test model
    batch_size = 16
    seq_len = config.SEQUENCE_LENGTH
    input_dim = 100
    
    lstm_model = LSTMEnsemble(
        input_dim=input_dim,
        **config.LSTM_CONFIG
    )
    
    gru_model = GRUEnsemble(
        input_dim=input_dim,
        **config.LSTM_CONFIG
    )
    
    # Test forward pass
    x = torch.randn(batch_size, seq_len, input_dim)
    
    print("=== LSTM Model Test ===")
    lstm_predictions = lstm_model(x)
    print(f"Input shape: {x.shape}")
    print(f"\nLSTM Predictions for each position:")
    for col in config.NUMBER_COLUMNS[:3]:
        print(f"  {col}: {lstm_predictions[col].shape}")
    
    print("\n=== GRU Model Test ===")
    gru_predictions = gru_model(x)
    print(f"GRU Predictions for each position:")
    for col in config.NUMBER_COLUMNS[:3]:
        print(f"  {col}: {gru_predictions[col].shape}")
    
    # Test prediction
    pred_numbers = lstm_model.predict(x)
    print(f"\nPredicted numbers (LSTM, first sample):")
    for col in config.NUMBER_COLUMNS:
        if '_probs' not in col:
            print(f"  {col}: {pred_numbers[col][0].item()}")
    
    # Count parameters
    lstm_params = sum(p.numel() for p in lstm_model.parameters())
    gru_params = sum(p.numel() for p in gru_model.parameters())
    print(f"\nLSTM parameters: {lstm_params:,}")
    print(f"GRU parameters: {gru_params:,}")
