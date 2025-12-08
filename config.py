"""
Configuration file for KL8 Lottery Prediction System
Centralized settings for models, training, and prediction
"""

import os
from datetime import datetime

# ==================== Paths ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "GetData/data_kl8_ssq_dlt/kl8")
DATA_PATH = os.path.join(DATA_DIR, "kl8_data.csv")
RANGE_PATH = os.path.join(DATA_DIR, "rangeK01k20.md")
OUTPUT_DIR = os.path.join(BASE_DIR, "ForecastingResult/kl8")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Create necessary directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ==================== Data Configuration ====================
# Number ranges for each position (k01-k20)
# Updated based on historical data analysis
NUMBER_RANGES = {
    'k01': (1, 25),
    'k02': (2, 28),
    'k03': (3, 36),
    'k04': (4, 42),
    'k05': (5, 46),  # Expanded from 6
    'k06': (8, 47),
    'k07': (9, 49),  # Expanded from 10
    'k08': (11, 55),
    'k09': (13, 57),
    'k10': (15, 62), # Expanded from 16
    'k11': (18, 66),
    'k12': (20, 68), # Expanded from 67
    'k13': (25, 70), # Expanded from 28-69
    'k14': (31, 71),
    'k15': (37, 74), # Expanded from 38
    'k16': (39, 75),
    'k17': (44, 77),
    'k18': (49, 78),
    'k19': (53, 79),
    'k20': (59, 80),
}

# Column names for the 20 numbers
NUMBER_COLUMNS = [f'k{i:02d}' for i in range(1, 21)]

# Feature columns
DATE_COLUMN = 'Date'
PERIOD_COLUMN = '开奖期号'

# ==================== Model Configuration ====================
# Sequence length for temporal models
SEQUENCE_LENGTH = 50  # Use last 50 draws to predict next one
VALIDATION_SPLIT = 0.15  # 15% for validation
TEST_SPLIT = 0.1  # 10% for testing

# Transformer Model
TRANSFORMER_CONFIG = {
    'd_model': 256,
    'nhead': 8,
    'num_encoder_layers': 6,
    'dim_feedforward': 1024,
    'dropout': 0.1,
}

# LSTM Model
LSTM_CONFIG = {
    'hidden_size': 256,
    'num_layers': 4,
    'bidirectional': True,
    'dropout': 0.3,
}

# Statistical Model
STATISTICAL_CONFIG = {
    'decay_factor': 0.95,  # Weight decay for older data
    'min_frequency_threshold': 3,
    'pattern_length': 5,  # Look for patterns of length 5
}

# ==================== Training Configuration ====================
TRAINING_CONFIG = {
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'early_stopping_patience': 15,
    'lr_scheduler_patience': 5,
    'lr_scheduler_factor': 0.5,
    'gradient_clip': 1.0,
}

# GPU Configuration
GPU_CONFIG = {
    'num_gpus': 2,  # 2x A6000
    'mixed_precision': True,  # Use FP16 for efficiency
    'num_workers': 8,  # DataLoader workers
    'pin_memory': True,
}

# ==================== Ensemble Configuration ====================
ENSEMBLE_WEIGHTS = {
    'transformer': 0.35,
    'lstm': 0.30,
    'statistical': 0.20,
    'frequency': 0.15,
}

# ==================== Output Configuration ====================
def get_output_path(date=None):
    """Generate output path for prediction results"""
    if date is None:
        date = datetime.now().strftime('%Y%m%d')
    date_dir = os.path.join(OUTPUT_DIR, date)
    os.makedirs(date_dir, exist_ok=True)
    return os.path.join(date_dir, f'kl8_{date}.md')

# ==================== Random Seeds ====================
RANDOM_SEED = 42

# ==================== Logging ====================
LOG_CONFIG = {
    'tensorboard': True,
    'log_interval': 10,  # Log every 10 batches
    'save_checkpoint_every': 5,  # Save checkpoint every 5 epochs
}

# ==================== Advanced Feature Configuration ====================
ADVANCED_FEATURES = {
    'zones': 8,                    # Number of zones (1-10, 11-20, ..., 71-80)
    'trend_window': 15,            # Window for trend analysis
    'heat_window': 10,             # Window for heat calculation
    'consecutive_check': True,     # Enable consecutive number analysis
    'prime_analysis': True,        # Enable prime/composite analysis
    'pair_analysis': True,         # Enable number pair analysis
}

# ==================== Dynamic Weight Configuration ====================
DYNAMIC_WEIGHT_CONFIG = {
    'lookback_period': 30,         # Number of draws for performance tracking
    'decay_factor': 0.95,          # Exponential decay for weight updates
    'min_weight': 0.05,            # Minimum weight for any model
    'update_frequency': 1,         # Update weights every N predictions
}

# ==================== Enhanced Scoring Weights ====================
SCORING_WEIGHTS = {
    'omission': 0.18,              # 遗漏值权重
    'tail': 0.12,                  # 尾数权重
    'zone_balance': 0.15,          # 区间均衡权重
    'consecutive': 0.08,           # 连号权重
    'heat': 0.15,                  # 热度权重
    'model_consensus': 0.20,       # 模型共识权重
    'prime_ratio': 0.05,           # 质合比权重
    'historical_pattern': 0.07,    # 历史规律权重
}

# ==================== Prediction Strategy Configuration ====================
STRATEGY_CONFIG = {
    'diversification': {
        'max_per_zone': 2,         # Maximum numbers per zone
        'max_per_tail': 2,         # Maximum numbers per tail digit
        'odd_range': (4, 6),       # Allowed range for odd numbers in pick-10
        'big_range': (4, 6),       # Allowed range for big numbers (>40)
    },
    'rotation_matrix': {
        'pool_size': 18,           # Size of candidate pool for rotation
        'n_combinations': 5,       # Number of rotation combinations
    }
}
