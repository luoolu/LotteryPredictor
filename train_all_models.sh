#!/bin/bash
# Multi-GPU Distributed Training Script
# Optimized for 2x NVIDIA A6000 GPUs

echo "=========================================="
echo "KL8 Prediction System - Multi-GPU Training"
echo "=========================================="
echo ""

# Check GPU availability
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

echo ""
echo "Starting distributed training on 2 GPUs..."
echo ""

# Train Transformer model on GPU 0
echo "Training Transformer model on GPU 0..."
python3 train.py --model transformer --gpu 0 --epochs 50 --no-amp &
PID_TRANSFORMER=$!

# Train LSTM model on GPU 1
echo "Training LSTM model on GPU 1..."
python3 train.py --model lstm --gpu 1 --epochs 50 --no-amp &
PID_LSTM=$!

# Wait for both to complete
echo ""
echo "Training both models in parallel..."
echo "  Transformer PID: $PID_TRANSFORMER"
echo "  LSTM PID: $PID_LSTM"
echo ""

wait $PID_TRANSFORMER
echo "✓ Transformer training complete"

wait $PID_LSTM
echo "✓ LSTM training complete"

echo ""
echo "Training GRU model on GPU 0..."
python3 train.py --model gru --gpu 0 --epochs 50 --no-amp

echo ""
echo "=========================================="
echo "All models trained successfully!"
echo "=========================================="
echo ""
echo "Checkpoints saved to: checkpoints/"
ls -lh checkpoints/*_best.pt
