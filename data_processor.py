"""
Data Processing Module for KL8 Lottery Prediction
Handles data loading, preprocessing, and feature engineering
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Tuple, Dict, List
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import config

class KL8Dataset(Dataset):
    """PyTorch Dataset for KL8 lottery data"""
    
    def __init__(self, sequences, targets, feature_cols):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.LongTensor(targets)
        self.feature_cols = feature_cols
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

class DataProcessor:
    """Main data processing class"""
    
    def __init__(self, data_path: str = config.DATA_PATH):
        self.data_path = data_path
        self.df = None
        self.scaler = StandardScaler()
        
    def load_data(self) -> pd.DataFrame:
        """Load KL8 lottery data from CSV"""
        print(f"Loading data from {self.data_path}...")
        self.df = pd.read_csv(self.data_path)
        
        # Parse date column
        self.df[config.DATE_COLUMN] = pd.to_datetime(self.df[config.DATE_COLUMN])
        
        # Sort by date
        self.df = self.df.sort_values(config.DATE_COLUMN).reset_index(drop=True)
        
        print(f"Loaded {len(self.df)} historical records")
        return self.df
    
    def create_temporal_features(self) -> pd.DataFrame:
        """Create time-based features"""
        df = self.df.copy()
        
        # Extract temporal features
        df['year'] = df[config.DATE_COLUMN].dt.year
        df['month'] = df[config.DATE_COLUMN].dt.month
        df['day'] = df[config.DATE_COLUMN].dt.day
        df['dayofweek'] = df[config.DATE_COLUMN].dt.dayofweek
        df['dayofyear'] = df[config.DATE_COLUMN].dt.dayofyear
        df['weekofyear'] = df[config.DATE_COLUMN].dt.isocalendar().week
        
        # Cyclical encoding for periodic features
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
        
        return df
    
    def create_macro_features(self) -> pd.DataFrame:
        """Create macro features (Sum, Ratios, etc.)"""
        df = self.df.copy()
        
        # Calculate Sum (HeZhi)
        df['sum_val'] = df[config.NUMBER_COLUMNS].sum(axis=1)
        
        # Calculate Odd/Even Ratio
        # Assuming odd numbers are 1, 3, 5...
        # KL8 numbers are 1-80
        all_numbers = df[config.NUMBER_COLUMNS].values
        odd_counts = np.sum(all_numbers % 2 != 0, axis=1)
        df['odd_ratio'] = odd_counts / 20.0
        
        # Calculate Big/Small Ratio (Big > 40)
        big_counts = np.sum(all_numbers > 40, axis=1)
        df['big_ratio'] = big_counts / 20.0
        
        return df

    def create_omission_features(self) -> pd.DataFrame:
        """
        Create omission features (draws since last appearance for each number 1-80)
        This is a critical feature for 'Pick 10' strategy.
        """
        # Initialize omission matrix: [n_draws, 80]
        n_draws = len(self.df)
        omission_matrix = np.zeros((n_draws, 80), dtype=float)
        
        # Initialize current omission counts
        current_omission = np.zeros(80, dtype=float)
        
        all_numbers = self.df[config.NUMBER_COLUMNS].values
        
        for i in range(n_draws):
            drawn_numbers = set(all_numbers[i])
            
            # Update omission for this draw
            for num in range(1, 81):
                idx = num - 1
                if num in drawn_numbers:
                    current_omission[idx] = 0
                else:
                    current_omission[idx] += 1
            
            omission_matrix[i] = current_omission.copy()
            
        # Create DataFrame
        omission_cols = [f'omission_{i}' for i in range(1, 81)]
        df_omission = pd.DataFrame(omission_matrix, columns=omission_cols)
        
        # Concatenate with original df index to merge later if needed
        # But here we just return the omission dataframe to be concatenated
        return df_omission

    def create_statistical_features(self) -> pd.DataFrame:
        """Create statistical features from number draws"""
        df = self.df.copy()
        
        # Add Macro Features
        macro_df = self.create_macro_features()
        df['sum_val'] = macro_df['sum_val']
        df['odd_ratio'] = macro_df['odd_ratio']
        df['big_ratio'] = macro_df['big_ratio']
        
        # For each number column, calculate rolling statistics
        for col in config.NUMBER_COLUMNS:
            # Rolling mean
            df[f'{col}_rolling_mean_10'] = df[col].rolling(window=10, min_periods=1).mean()
            df[f'{col}_rolling_mean_30'] = df[col].rolling(window=30, min_periods=1).mean()
            
            # Rolling std
            df[f'{col}_rolling_std_10'] = df[col].rolling(window=10, min_periods=1).std()
            
            # Lag features
            df[f'{col}_lag_1'] = df[col].shift(1)
            df[f'{col}_lag_3'] = df[col].shift(3)
            df[f'{col}_lag_7'] = df[col].shift(7)
            
        # Fill NaN values from lag features
        df = df.bfill().ffill()
        
        return df
    
    def create_frequency_features(self) -> Dict[str, np.ndarray]:
        """Calculate frequency of each number in each position"""
        frequency_dict = {}
        
        for col in config.NUMBER_COLUMNS:
            values = self.df[col].values
            min_val, max_val = config.NUMBER_RANGES[col]
            
            # Count frequency - ensure array is large enough
            freq = np.zeros(max_val - min_val + 1)
            for val in values:
                # Ensure value is within range
                if min_val <= val <= max_val:
                    idx = int(val) - min_val
                    if 0 <= idx < len(freq):
                        freq[idx] += 1
            
            # Apply decay weight (recent draws matter more)
            weights = np.array([config.STATISTICAL_CONFIG['decay_factor'] ** i 
                               for i in range(len(values)-1, -1, -1)])
            weighted_freq = np.zeros(max_val - min_val + 1)
            for i, val in enumerate(values):
                if min_val <= val <= max_val:
                    idx = int(val) - min_val
                    if 0 <= idx < len(weighted_freq):
                        weighted_freq[idx] += weights[i]
            
            frequency_dict[col] = {
                'freq': freq,
                'weighted_freq': weighted_freq,
                'normalized_freq': freq / freq.sum() if freq.sum() > 0 else freq
            }
        
        return frequency_dict
    
    def create_cooccurrence_matrix(self) -> np.ndarray:
        """Create co-occurrence matrix for number pairs"""
        max_num = 80
        cooccurrence = np.zeros((max_num + 1, max_num + 1))
        
        for _, row in self.df.iterrows():
            numbers = row[config.NUMBER_COLUMNS].values
            for i, num1 in enumerate(numbers):
                for num2 in numbers[i+1:]:
                    cooccurrence[int(num1), int(num2)] += 1
                    cooccurrence[int(num2), int(num1)] += 1
        
        return cooccurrence
    
    def prepare_sequences(self, sequence_length: int = config.SEQUENCE_LENGTH) -> Tuple:
        """
        Prepare sequences for training
        Returns: (train_data, val_data, test_data)
        """
        # Ensure we have all features
        df = self.create_temporal_features()
        df = self.create_statistical_features()
        
        # Add Omission Features
        df_omission = self.create_omission_features()
        df = pd.concat([df, df_omission], axis=1)
        
        # Select feature columns (excluding targets)
        feature_cols = [col for col in df.columns 
                       if col not in config.NUMBER_COLUMNS + [config.DATE_COLUMN, config.PERIOD_COLUMN]]
        
        # Prepare sequences
        X_sequences = []
        y_targets = []
        
        for i in range(len(df) - sequence_length):
            # Features from sequence_length previous draws
            seq = df.iloc[i:i+sequence_length][feature_cols].values
            
            # Also include the actual numbers from previous draws as features
            numbers_seq = df.iloc[i:i+sequence_length][config.NUMBER_COLUMNS].values
            
            # Combine features
            combined_seq = np.concatenate([seq, numbers_seq], axis=1)
            
            # Target: next draw numbers
            target = df.iloc[i+sequence_length][config.NUMBER_COLUMNS].values
            
            X_sequences.append(combined_seq)
            y_targets.append(target)
        
        X_sequences = np.array(X_sequences, dtype=np.float32)
        y_targets = np.array(y_targets, dtype=np.int64)
        
        # Split into train/val/test
        n_samples = len(X_sequences)
        n_test = int(n_samples * config.TEST_SPLIT)
        n_val = int(n_samples * config.VALIDATION_SPLIT)
        n_train = n_samples - n_test - n_val
        
        X_train, y_train = X_sequences[:n_train], y_targets[:n_train]
        X_val, y_val = X_sequences[n_train:n_train+n_val], y_targets[n_train:n_train+n_val]
        X_test, y_test = X_sequences[n_train+n_val:], y_targets[n_train+n_val:]
        
        print(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}, Test samples: {len(X_test)}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols
    
    def get_dataloaders(self, batch_size: int = config.TRAINING_CONFIG['batch_size']) -> Tuple:
        """Create PyTorch DataLoaders"""
        if self.df is None:
            self.load_data()
        
        (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols = self.prepare_sequences()
        
        train_dataset = KL8Dataset(X_train, y_train, feature_cols)
        val_dataset = KL8Dataset(X_val, y_val, feature_cols)
        test_dataset = KL8Dataset(X_test, y_test, feature_cols)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.GPU_CONFIG['num_workers'],
            pin_memory=config.GPU_CONFIG['pin_memory']
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.GPU_CONFIG['num_workers'],
            pin_memory=config.GPU_CONFIG['pin_memory']
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.GPU_CONFIG['num_workers'],
            pin_memory=config.GPU_CONFIG['pin_memory']
        )
        
        return train_loader, val_loader, test_loader
    
    def get_latest_sequence(self) -> np.ndarray:
        """Get the most recent sequence for prediction"""
        if self.df is None:
            self.load_data()
        
        df = self.create_temporal_features()
        df = self.create_statistical_features()
        
        # Add Omission features
        df_omission = self.create_omission_features()
        df = pd.concat([df, df_omission], axis=1)
        
        # Get last sequence_length draws
        feature_cols = [col for col in df.columns 
                       if col not in config.NUMBER_COLUMNS + [config.DATE_COLUMN, config.PERIOD_COLUMN]]
        
        seq = df.iloc[-config.SEQUENCE_LENGTH:][feature_cols].values
        numbers_seq = df.iloc[-config.SEQUENCE_LENGTH:][config.NUMBER_COLUMNS].values
        
        combined_seq = np.concatenate([seq, numbers_seq], axis=1)
        
        return combined_seq

if __name__ == "__main__":
    # Test data processing
    processor = DataProcessor()
    processor.load_data()
    
    print("\n=== Testing Data Processing ===")
    print(f"Data shape: {processor.df.shape}")
    print(f"Date range: {processor.df[config.DATE_COLUMN].min()} to {processor.df[config.DATE_COLUMN].max()}")
    
    # Test frequency features
    freq_dict = processor.create_frequency_features()
    print(f"\nFrequency features created for {len(freq_dict)} positions")
    
    # Test sequences
    train_loader, val_loader, test_loader = processor.get_dataloaders()
    print(f"\nDataLoaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Test batch
    for X, y in train_loader:
        print(f"\nBatch shapes:")
        print(f"  Input: {X.shape}")
        print(f"  Target: {y.shape}")
        break
