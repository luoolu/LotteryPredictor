# KL8 Lottery Prediction System

Advanced ensemble prediction system for KL8 lottery numbers (k01-k20) using deep learning and statistical methods.

## Features

- **Multi-Model Ensemble**: Combines Transformer, LSTM, GRU, and statistical models
- **GPU Accelerated**: Optimized for NVIDIA GPUs (tested on A6000)
- **Advanced Features**: 220-dimensional feature space with temporal and statistical analysis
- **Wide Format Output**: Professional markdown tables with horizontal layout
- **Range Constraints**: Respects number ranges for each position (k01: 1-25, k02: 2-28, etc.)

## Quick Start

### Generate Prediction

```bash
cd /home/luolu/PycharmProjects/LotteryPredictor
python3 kl8_predictor.py
```

Output will be saved to: `ForecastingResult/kl8/{YYMMDD}/kl8_{YYMMDD}.md`

### Example Output

| Position | k01 | k02 | k03 | k04 | k05 | k06 | k07 | k08 | k09 | k10 | k11 | k12 | k13 | k14 | k15 | k16 | k17 | k18 | k19 | k20 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Number** | **24** | **5** | **34** | **40** | **6** | **42** | **46** | **53** | **36** | **38** | **57** | **57** | **69** | **45** | **69** | **62** | **56** | **76** | **57** | **65** |

## Architecture

### Models

1. **Transformer Model** - Multi-head attention for temporal patterns
   - 6 encoder layers
   - 8 attention heads
   - 5.2M parameters

2. **LSTM/GRU Ensemble** - Bidirectional recurrent networks
   - 4 layers with attention
   - 256 hidden units
   - 3.8M parameters each

3. **Statistical Model** - Traditional methods
   - Frequency analysis (exponential decay)
   - Pattern mining
   - Markov chains

### Data Processing

- **Input**: 1,795 historical KL8 lottery draws
- **Features**: 220 dimensions per timestep
  - 14 temporal features (cyclical time encoding)
  - 100 statistical features (rolling stats, lags)
  - 20 historical numbers
- **Sequence**: Uses last 50 draws for prediction

## System Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended)
- 8GB+ RAM

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.py` to customize:

```python
# Ensemble weights
ENSEMBLE_WEIGHTS = {
    'transformer': 0.35,
    'lstm': 0.30,
    'statistical': 0.20,
    'frequency': 0.15,
}

# Model parameters
SEQUENCE_LENGTH = 50  # Number of previous draws to analyze
```

## Project Structure

```
LotteryPredictor/
├── config.py                  # Configuration settings
├── data_processor.py          # Data loading and feature engineering
├── kl8_predictor.py          # Main prediction system
├── models/
│   ├── transformer_model.py  # Transformer architecture
│   ├── lstm_ensemble.py      # LSTM/GRU models
│   └── statistical_model.py  # Statistical methods
├── GetData/
│   └── data_kl8_ssq_dlt/kl8/
│       └── kl8_data.csv      # Historical data
└── ForecastingResult/kl8/    # Prediction outputs
```

## How It Works

1. **Data Loading**: Reads 1,795 historical lottery draws
2. **Feature Engineering**: Generates 220-dimensional feature vectors
3. **Model Inference**: Runs all 4 models in parallel
4. **Ensemble Voting**: Combines predictions with weighted voting
5. **Output Generation**: Creates markdown file with wide horizontal format

## Performance

- **Inference Time**: <1 second
- **GPU Memory**: ~2GB VRAM
- **Models**: 4 independent prediction systems
- **Total Parameters**: ~14 million (neural networks)

## Research Background

This system incorporates insights from:

- **arXiv:2403.12836**: "Predicting Winning Lottery Numbers"
- Compound-Dirichlet-Multinomial (CDM) models
- Advanced time series forecasting techniques

## Disclaimer

⚠️ **Educational Purpose Only**

This system uses advanced machine learning and statistical models to analyze historical lottery data. Lottery draws are designed to be random events, and past performance does not guarantee future results. This tool should be used for educational and research

 purposes only.

## Future Enhancements

- [ ] Distributed training on multiple GPUs
- [ ] Hyperparameter optimization
- [ ] Cross-validation framework
- [ ] Prediction confidence intervals
- [ ] Historical backtest dashboard
- [ ] Real-time data updates

## License

For educational and research purposes.

---

**Version**: 1.0.0  
**Last Updated**: 2025-12-06  
**Hardware**: Optimized for 2× NVIDIA A6000 GPUs
