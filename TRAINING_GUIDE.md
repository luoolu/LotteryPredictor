# KL8 Prediction System - Training Guide

## 🚀 Quick Start Training

### Option 1: Train Single Model

Train Transformer model:

```bash
python3 train.py --model transformer --epochs 100
```

Train LSTM model:

```bash
python3 train.py --model lstm --epochs 100
```

Train GRU model:

```bash
python3 train.py --model gru --epochs 100
```

### Option 2: Train All Models (Parallel on 2 GPUs)

```bash
./train_all_models.sh
```

This will:

- Train Transformer on GPU 0
- Train LSTM on GPU 1 (simultaneously)
- Train GRU on GPU 0 (after Transformer completes)

## ⚙️ Training Parameters

### Basic Options

```bash
python3 train.py --model <model_type> [options]
```

**Model Types:**

- `transformer` - Transformer with multi-head attention
- `lstm` - Bidirectional LSTM with attention
- `gru` - Bidirectional GRU with attention
- `all` - Train all three sequentially

**Options:**

- `--epochs N` - Number of training epochs (default: 100)
- `--batch-size N` - Batch size (default: 32)
- `--gpu N` - GPU device ID (default: 0)
- `--no-amp` - Disable mixed precision (FP16) training

### Examples

Train Transformer for 50 epochs with larger batch:

```bash
python3 train.py --model transformer --epochs 50 --batch-size 64
```

Train on GPU 1:

```bash
python3 train.py --model lstm --gpu 1
```

Train without mixed precision:

```bash
python3 train.py --model transformer --no-amp
```

## 📊 Training Process

### What Happens During Training

1. **Data Loading** - Loads 1,795 historical records
2. **Train/Val/Test Split** - 75%/15%/10% split
3. **Feature Processing** - Generates 220-dimensional features
4. **Model Training** - Trains with:
   - AdamW optimizer
   - Learning rate: 0.0001
   - Learning rate scheduling (ReduceLROnPlateau)
   - Gradient clipping (max norm: 1.0)
   - Early stopping (patience: 15 epochs)
   - Mixed precision (FP16) for efficiency

5. **Checkpointing** - Saves:
   - Best model (lowest validation loss)
   - Checkpoints every 5 epochs
   - Location: `checkpoints/`

### Expected Training Time

With 2× A6000 GPUs:

- **Transformer**: ~20-30 minutes for 100 epochs
- **LSTM**: ~15-25 minutes for 100 epochs
- **GRU**: ~15-25 minutes for 100 epochs
- **Total (all models)**: ~40-60 minutes

## 📈 Monitoring Training

### During Training

The training script shows:

```
Epoch 1/100
  Train Loss: 3.2456
  Val Loss:   3.1234
  LR:         0.000100

✓ Saved best model to checkpoints/transformer_best.pt
```

### Progress Bar

```
Epoch 25: 100%|████████| 45/45 [00:12<00:00,  3.75it/s, loss=2.1234]
```

## 💾 Model Checkpoints

### Checkpoint Files

After training, checkpoints are saved to `checkpoints/`:

```
checkpoints/
├── transformer_best.pt      # Best Transformer model
├── lstm_best.pt             # Best LSTM model
├── gru_best.pt              # Best GRU model
├── transformer_epoch_50.pt  # Periodic checkpoint
└── ...
```

### Using Trained Models

Once trained, the predictor will automatically load the best checkpoints:

```bash
python3 kl8_predictor.py
```

The predictor checks for:

1. `checkpoints/transformer_best.pt`
2. `checkpoints/lstm_best.pt`
3. `checkpoints/gru_best.pt`

If found, it loads them automatically.

## 🎯 Expected Performance After Training

### Before Training (Current)

- Exact Match Rate: ~12.60% (statistical model only)
- Within ±3: ~43.60%
- Within ±5: ~61.70%

### After Training (Expected)

- Exact Match Rate: ~15-20% (with neural networks)
- Within ±3: ~50-60%
- Within ±5: ~70-80%

**Note:** Even with training, lottery randomness limits maximum achievable accuracy.

## 🔧 Troubleshooting

### Out of Memory

If you encounter CUDA out of memory:

```bash
python3 train.py --model transformer --batch-size 16
```

### Training Too Slow

Enable only on one GPU and reduce batch size:

```bash
python3 train.py --model transformer --batch-size 16 --gpu 0
```

### Check GPU Status

```bash
nvidia-smi
watch -n 1 nvidia-smi  # Monitor in real-time
```

## 📝 Advanced Configuration

Edit `config.py` to customize:

```python
TRAINING_CONFIG = {
    'batch_size': 32,          # Reduce if OOM
    'epochs': 100,             # More epochs = better training
    'learning_rate': 1e-4,     # Lower = more stable
    'weight_decay': 1e-5,      # Regularization
    'early_stopping_patience': 15,  # Stop if no improvement
    'gradient_clip': 1.0,      # Prevent exploding gradients
}
```

## 🔍 Evaluating Trained Models

After training, re-run performance evaluation:

```bash
python3 evaluate_performance.py
```

This will test the newly trained models and show improved metrics.

## 📊 Training Tips

1. **Monitor GPU Usage**: Use `nvidia-smi` to ensure GPUs are being utilized
2. **Check Loss Curves**: Training loss should decrease steadily
3. **Validation Loss**: Should decrease but may plateau
4. **Early Stopping**: Will automatically stop if no improvement
5. **Learning Rate**: Automatically reduces when validation plateaus

## 🎓 Next Steps After Training

1. **Generate Predictions**: Run `python3 kl8_predictor.py`
2. **Evaluate Performance**: Run `python3 evaluate_performance.py`
3. **Compare Models**: Check which model performs best
4. **Tune Hyperparameters**: Adjust config if needed
5. **Retrain**: Can retrain with different parameters

---

**Hardware Requirements:**

- Minimum: 1× GPU with 8GB VRAM
- Recommended: 2× GPU with 16GB+ VRAM (like your A6000)
- Memory: 16GB+ RAM

**Software Requirements:**

- Python 3.8+
- PyTorch 2.0+ with CUDA support
- NVIDIA GPU drivers

For questions or issues, check the training logs in the terminal output.
