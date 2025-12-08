"""
Transformer Model for KL8 Lottery Prediction
Multi-head self-attention architecture for temporal sequence prediction
"""

import torch
import torch.nn as nn
import math
import config

class PositionalEncoding(nn.Module):
    """Positional encoding for sequence position information"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return x

class TransformerModel(nn.Module):
    """
    Transformer-based model for predicting lottery numbers
    Outputs 20 separate predictions for k01-k20
    """
    
    def __init__(self, input_dim, d_model=256, nhead=8, num_encoder_layers=6,
                 dim_feedforward=1024, dropout=0.1):
        super().__init__()
        
        self.model_type = 'Transformer'
        self.d_model = d_model
        
        # Input embedding
        self.input_embedding = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)
        
        # Separate prediction heads for each k01-k20
        self.prediction_heads = nn.ModuleDict()
        for i, col in enumerate(config.NUMBER_COLUMNS):
            min_val, max_val = config.NUMBER_RANGES[col]
            num_classes = max_val - min_val + 1
            
            self.prediction_heads[col] = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, num_classes)
            )
        
        self.init_weights()
    
    def init_weights(self):
        initrange = 0.1
        self.input_embedding.weight.data.uniform_(-initrange, initrange)
        self.input_embedding.bias.data.zero_()
    
    def forward(self, src):
        """
        Args:
            src: Tensor, shape [batch_size, seq_len, input_dim]
        Returns:
            dict: predictions for each k01-k20
        """
        # Transpose for transformer: [seq_len, batch_size, input_dim]
        src = src.transpose(0, 1)
        
        # Embed and add positional encoding
        src = self.input_embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        
        # Transformer encoding
        output = self.transformer_encoder(src)
        
        # Use last timestep for prediction (or could use mean pooling)
        output = output[-1, :, :]  # [batch_size, d_model]
        
        # Generate predictions for each position
        predictions = {}
        for col in config.NUMBER_COLUMNS:
            predictions[col] = self.prediction_heads[col](output)
        
        return predictions
    
    def predict(self, src):
        """
        Make predictions and convert logits to actual number values
        Args:
            src: Tensor, shape [batch_size, seq_len, input_dim]
        Returns:
            dict: predicted numbers for each k01-k20
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(src)
            
            # Convert logits to predicted values
            predicted_numbers = {}
            for col in config.NUMBER_COLUMNS:
                logits = predictions[col]
                probs = torch.softmax(logits, dim=-1)
                
                # Get predicted class
                pred_class = torch.argmax(probs, dim=-1)
                
                # Convert class to actual number (accounting for range offset)
                min_val, _ = config.NUMBER_RANGES[col]
                predicted_numbers[col] = pred_class + min_val
                
                # Also store probabilities
                predicted_numbers[f'{col}_probs'] = probs
            
            return predicted_numbers


if __name__ == "__main__":
    # Test model
    batch_size = 16
    seq_len = config.SEQUENCE_LENGTH
    input_dim = 100  # This would be actual feature dimension
    
    model = TransformerModel(
        input_dim=input_dim,
        **config.TRANSFORMER_CONFIG
    )
    
    # Test forward pass
    x = torch.randn(batch_size, seq_len, input_dim)
    predictions = model(x)
    
    print("=== Transformer Model Test ===")
    print(f"Input shape: {x.shape}")
    print(f"\nPredictions for each position:")
    for col in config.NUMBER_COLUMNS[:3]:  # Show first 3
        print(f"  {col}: {predictions[col].shape}")
    
    # Test prediction
    pred_numbers = model.predict(x)
    print(f"\nPredicted numbers (first sample):")
    for col in config.NUMBER_COLUMNS:
        if '_probs' not in col:
            print(f"  {col}: {pred_numbers[col][0].item()}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
