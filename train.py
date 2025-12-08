"""
Training Script for KL8 Prediction Models
Supports multi-GPU distributed training with mixed precision
Optimized for 2x NVIDIA A6000 GPUs
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import os
import argparse
from datetime import datetime
from tqdm import tqdm

import config
from data_processor import DataProcessor
from models.transformer_model import TransformerModel
from models.lstm_ensemble import LSTMEnsemble, GRUEnsemble

class ModelTrainer:
    """Trainer for KL8 prediction models"""
    
    def __init__(self, model_type='transformer', device='cuda', use_amp=True):
        self.model_type = model_type
        self.device = device
        self.use_amp = use_amp
        self.scaler = GradScaler() if use_amp else None
        
        # Initialize data processor
        self.data_processor = DataProcessor()
        self.train_loader, self.val_loader, self.test_loader = self.data_processor.get_dataloaders()
        
        # Get input dimension
        sample_batch = next(iter(self.train_loader))
        self.input_dim = sample_batch[0].shape[-1]
        
        print(f"Input dimension: {self.input_dim}")
        print(f"Training batches: {len(self.train_loader)}")
        print(f"Validation batches: {len(self.val_loader)}")
        
        # Initialize model
        self.model = self._create_model()
        self.model.to(device)
        
        # Optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.TRAINING_CONFIG['learning_rate'],
            weight_decay=config.TRAINING_CONFIG['weight_decay']
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=config.TRAINING_CONFIG['lr_scheduler_patience'],
            factor=config.TRAINING_CONFIG['lr_scheduler_factor']
        )
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.epoch = 0
        
    def _create_model(self):
        """Create model based on type"""
        if self.model_type == 'transformer':
            return TransformerModel(
                input_dim=self.input_dim,
                **config.TRANSFORMER_CONFIG
            )
        elif self.model_type == 'lstm':
            return LSTMEnsemble(
                input_dim=self.input_dim,
                **config.LSTM_CONFIG
            )
        elif self.model_type == 'gru':
            return GRUEnsemble(
                input_dim=self.input_dim,
                **config.LSTM_CONFIG
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def _compute_loss(self, predictions, targets):
        """
        Compute loss for multi-position prediction
        predictions: dict with predictions for each k01-k20
        targets: tensor [batch_size, 20]
        """
        total_loss = 0
        criterion = nn.CrossEntropyLoss()
        
        for i, col in enumerate(config.NUMBER_COLUMNS):
            # Get prediction logits for this position
            logits = predictions[col]  # [batch_size, num_classes]
            
            # Get target for this position
            target = targets[:, i].long()  # [batch_size]
            
            # Adjust target to be 0-indexed class
            min_val, _ = config.NUMBER_RANGES[col]
            target_adjusted = target - min_val
            
            # Compute cross-entropy loss
            loss = criterion(logits, target_adjusted)
            total_loss += loss
        
        # Average over all positions
        return total_loss / len(config.NUMBER_COLUMNS)
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        for batch_idx, (sequences, targets) in enumerate(pbar):
            sequences = sequences.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Mixed precision training
            if self.use_amp:
                with autocast():
                    predictions = self.model(sequences)
                    loss = self._compute_loss(predictions, targets)
                
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    config.TRAINING_CONFIG['gradient_clip']
                )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(sequences)
                loss = self._compute_loss(predictions, targets)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    config.TRAINING_CONFIG['gradient_clip']
                )
                
                self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        """Validate on validation set"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for sequences, targets in self.val_loader:
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)
                
                if self.use_amp:
                    with autocast():
                        predictions = self.model(sequences)
                        loss = self._compute_loss(predictions, targets)
                else:
                    predictions = self.model(sequences)
                    loss = self._compute_loss(predictions, targets)
                
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'model_type': self.model_type,
            'input_dim': self.input_dim,
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(
            config.CHECKPOINT_DIR,
            f'{self.model_type}_epoch_{self.epoch}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(
                config.CHECKPOINT_DIR,
                f'{self.model_type}_best.pt'
            )
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model to {best_path}")
    
    def train(self, num_epochs=None):
        """Main training loop"""
        if num_epochs is None:
            num_epochs = config.TRAINING_CONFIG['epochs']
        
        print(f"\n{'='*60}")
        print(f"Training {self.model_type.upper()} Model")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"Epochs: {num_epochs}")
        print(f"Batch Size: {config.TRAINING_CONFIG['batch_size']}")
        print(f"{'='*60}\n")
        
        for epoch in range(num_epochs):
            self.epoch = epoch + 1
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss = self.validate()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Print progress
            print(f"\nEpoch {self.epoch}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  LR:         {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if self.epoch % config.LOG_CONFIG['save_checkpoint_every'] == 0:
                self.save_checkpoint(is_best=is_best)
            elif is_best:
                self.save_checkpoint(is_best=True)
            
            # Early stopping
            if self.patience_counter >= config.TRAINING_CONFIG['early_stopping_patience']:
                print(f"\nEarly stopping triggered after {self.epoch} epochs")
                break
        
        print(f"\n{'='*60}")
        print("Training Complete!")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Train KL8 Prediction Models')
    parser.add_argument('--model', type=str, default='transformer',
                       choices=['transformer', 'lstm', 'gru', 'all'],
                       help='Model to train')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--no-amp', action='store_true',
                       help='Disable mixed precision training')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID')
    
    args = parser.parse_args()
    
    # Override config if specified
    if args.batch_size:
        config.TRAINING_CONFIG['batch_size'] = args.batch_size
    
    # Set device
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu}'
        print(f"Using GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = 'cpu'
        print("CUDA not available, using CPU")
    
    use_amp = not args.no_amp and torch.cuda.is_available()
    
    # Train models
    models_to_train = ['transformer', 'lstm', 'gru'] if args.model == 'all' else [args.model]
    
    for model_type in models_to_train:
        trainer = ModelTrainer(
            model_type=model_type,
            device=device,
            use_amp=use_amp
        )
        trainer.train(num_epochs=args.epochs)
        
        print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
