"""
Visualization Utilities for KL8 Lottery Prediction
Generates charts for training progress and prediction analysis
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import os
import config

class Visualizer:
    """Visualization tools for model performance and predictions"""
    
    def __init__(self, output_dir=None):
        self.output_dir = output_dir if output_dir else os.path.join(config.OUTPUT_DIR, 'plots')
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set style
        try:
            plt.style.use('seaborn-v0_8')
        except:
            pass  # Use default if style not available
            
    def plot_training_history(self, history, model_name):
        """Plot training and validation loss"""
        plt.figure(figsize=(10, 6))
        plt.plot(history['train_loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.title(f'{model_name} Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        save_path = os.path.join(self.output_dir, f'{model_name}_loss.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved training plot to {save_path}")

    def plot_prediction_heatmap(self, prediction_dict, title="Prediction Heatmap"):
        """
        Create a heatmap of the predicted numbers
        prediction_dict: dictionary mapping 'k01'...'k20' to values
        """
        # Convert to grid (4x5)
        values = []
        labels = []
        for i in range(1, 21):
            key = f'k{i:02d}'
            val = prediction_dict.get(key, 0)
            values.append(val)
            labels.append(f"{key}\n{val}")
            
        grid_values = np.array(values).reshape(4, 5)
        grid_labels = np.array(labels).reshape(4, 5)
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(grid_values, annot=grid_labels, fmt='', cmap='YlOrRd',
                   cbar_kws={'label': 'Number Value'})
        plt.title(title)
        
        save_path = os.path.join(self.output_dir, 'prediction_heatmap.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved prediction heatmap to {save_path}")

    def plot_number_frequency(self, frequency_dict, position='k01', top_n=10):
        """Plot top frequent numbers for a specific position"""
        if position not in frequency_dict:
            return
            
        freq_data = frequency_dict[position]
        weighted_freq = freq_data['weighted_freq']
        
        # Get ranges
        min_val, _ = config.NUMBER_RANGES[position]
        
        # Create dataframe
        nums = np.arange(len(weighted_freq)) + min_val
        df = pd.DataFrame({'Number': nums, 'Frequency': weighted_freq})
        df = df.sort_values('Frequency', ascending=False).head(top_n)
        
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='Number', y='Frequency', palette='viridis')
        plt.title(f'Top {top_n} Frequent Numbers for {position}')
        plt.xlabel('Number')
        plt.ylabel('Weighted Frequency')
        
        save_path = os.path.join(self.output_dir, f'{position}_frequency.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved frequency plot to {save_path}")

if __name__ == "__main__":
    # Test visualization
    viz = Visualizer()
    
    # Mock data
    mock_history = {
        'train_loss': [5.0, 4.5, 4.0, 3.8, 3.5],
        'val_loss': [5.2, 4.8, 4.2, 4.0, 3.9]
    }
    viz.plot_training_history(mock_history, 'test_model')
    
    mock_pred = {f'k{i:02d}': i*2 for i in range(1, 21)}
    viz.plot_prediction_heatmap(mock_pred)
