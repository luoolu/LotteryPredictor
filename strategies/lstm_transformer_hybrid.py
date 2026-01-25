#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LSTM-Transformer Hybrid Model - LSTM-Transformer混合模型
=========================================================

结合LSTM的局部依赖捕获能力和Transformer的全局注意力机制

架构:
    输入序列 → LSTM层（局部依赖）→ Transformer层（全局注意力）→ MLP层（概率输出）

参考: MDPI 2025 LSTM-mTrans-MLP混合模型研究

Author: LotteryPredictor Research Team
Date: 2026-01-25
"""

import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LotteryDataset(Dataset):
    """彩票数据集"""

    def __init__(
        self,
        data: pd.DataFrame,
        sequence_length: int = 30,
        total_numbers: int = 80
    ):
        self.sequence_length = sequence_length
        self.total_numbers = total_numbers
        self.number_cols = [f'k{str(i).zfill(2)}' for i in range(1, 21)]

        # 转换为二元矩阵
        self.matrix = self._build_matrix(data)

    def _build_matrix(self, data: pd.DataFrame) -> np.ndarray:
        """构建二元矩阵 [n_periods, 80]"""
        matrix = np.zeros((len(data), self.total_numbers), dtype=np.float32)

        for idx, row in data.iterrows():
            for col in self.number_cols:
                num = int(row[col])
                if 1 <= num <= self.total_numbers:
                    matrix[idx, num - 1] = 1.0

        return matrix

    def __len__(self):
        return len(self.matrix) - self.sequence_length

    def __getitem__(self, idx):
        # 输入序列
        x = self.matrix[idx:idx + self.sequence_length]
        # 目标（下一期）
        y = self.matrix[idx + self.sequence_length]

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class LSTMTransformerHybrid(nn.Module):
    """
    LSTM-Transformer混合模型

    架构:
    1. LSTM层: 捕获局部时序依赖
    2. Transformer层: 建模全局注意力
    3. MLP层: 输出概率分布
    """

    def __init__(
        self,
        input_dim: int = 80,
        hidden_dim: int = 128,
        lstm_layers: int = 2,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        dropout: float = 0.2,
        output_dim: int = 80
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 输入投影
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )

        # LSTM输出投影（双向所以是2倍）
        self.lstm_projection = nn.Linear(hidden_dim * 2, hidden_dim)

        # 位置编码
        self.pos_encoding = PositionalEncoding(hidden_dim)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=transformer_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers
        )

        # 全局池化 + MLP输出层
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: [batch_size, seq_len, input_dim]

        Returns:
            [batch_size, output_dim] 概率分布
        """
        batch_size, seq_len, _ = x.shape

        # 输入投影
        x = self.input_projection(x)  # [B, S, H]

        # LSTM
        lstm_out, _ = self.lstm(x)  # [B, S, H*2]
        lstm_out = self.lstm_projection(lstm_out)  # [B, S, H]

        # 添加位置编码
        lstm_out = self.pos_encoding(lstm_out)

        # Transformer
        trans_out = self.transformer(lstm_out)  # [B, S, H]

        # 全局池化
        trans_out = trans_out.permute(0, 2, 1)  # [B, H, S]
        pooled = self.global_pool(trans_out).squeeze(-1)  # [B, H]

        # MLP输出
        output = self.mlp(pooled)  # [B, output_dim]

        return output


class LSTMTransformerTrainer:
    """
    LSTM-Transformer训练器
    """

    def __init__(
        self,
        model: LSTMTransformerHybrid,
        device: str = 'auto',
        learning_rate: float = 1e-3
    ):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )

        # 使用BCE损失（二元分类）
        self.criterion = nn.BCELoss()

    def train_epoch(self, dataloader: DataLoader) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0

        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            self.optimizer.zero_grad()

            output = self.model(batch_x)
            loss = self.criterion(output, batch_y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def evaluate(self, dataloader: DataLoader) -> Dict:
        """评估模型"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch_x, batch_y in dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                output = self.model(batch_x)
                loss = self.criterion(output, batch_y)

                total_loss += loss.item()
                all_preds.append(output.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())

        preds = np.vstack(all_preds)
        targets = np.vstack(all_targets)

        # 计算命中率（预测概率最高的20个号码）
        hit_rates = []
        for pred, target in zip(preds, targets):
            top_20 = np.argsort(pred)[-20:]
            actual = np.where(target > 0.5)[0]
            hits = len(set(top_20) & set(actual))
            hit_rates.append(hits)

        return {
            'loss': total_loss / len(dataloader),
            'avg_hits': np.mean(hit_rates),
            'max_hits': np.max(hit_rates),
            'min_hits': np.min(hit_rates)
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        early_stopping: int = 10
    ) -> List[Dict]:
        """
        训练模型

        Args:
            train_loader: 训练数据
            val_loader: 验证数据
            epochs: 最大轮数
            early_stopping: 早停轮数
        """
        history = []
        best_val_loss = float('inf')
        patience = 0

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)

            self.scheduler.step(val_metrics['loss'])

            history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_metrics['loss'],
                'avg_hits': val_metrics['avg_hits']
            })

            logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val Loss: {val_metrics['loss']:.4f} - "
                f"Avg Hits: {val_metrics['avg_hits']:.2f}"
            )

            # 早停检查
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience = 0
                # 保存最佳模型
                self.best_state = self.model.state_dict().copy()
            else:
                patience += 1
                if patience >= early_stopping:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        # 恢复最佳模型
        if hasattr(self, 'best_state'):
            self.model.load_state_dict(self.best_state)

        return history

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """预测"""
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            output = self.model(x)
        return output.cpu().numpy()


class LSTMTransformerPredictor:
    """
    LSTM-Transformer预测器

    完整的预测流程封装
    """

    def __init__(
        self,
        data_path: str = "data/kl8/kl8_data.csv",
        sequence_length: int = 30,
        hidden_dim: int = 128,
        device: str = 'auto'
    ):
        self.data_path = data_path
        self.sequence_length = sequence_length
        self.hidden_dim = hidden_dim
        self.device = device

        self.data = None
        self.model = None
        self.trainer = None

    def load_data(self) -> pd.DataFrame:
        """加载数据"""
        logger.info(f"Loading data from {self.data_path}")
        self.data = pd.read_csv(self.data_path, low_memory=False)
        logger.info(f"Loaded {len(self.data)} periods")
        return self.data

    def prepare_datasets(self, val_ratio: float = 0.1) -> Tuple[DataLoader, DataLoader]:
        """准备数据集"""
        if self.data is None:
            self.load_data()

        dataset = LotteryDataset(self.data, self.sequence_length)

        # 划分训练/验证
        val_size = int(len(dataset) * val_ratio)
        train_size = len(dataset) - val_size

        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        return train_loader, val_loader

    def build_model(self) -> LSTMTransformerHybrid:
        """构建模型"""
        self.model = LSTMTransformerHybrid(
            input_dim=80,
            hidden_dim=self.hidden_dim,
            lstm_layers=2,
            transformer_heads=4,
            transformer_layers=2,
            dropout=0.2,
            output_dim=80
        )
        return self.model

    def train(self, epochs: int = 30) -> List[Dict]:
        """训练模型"""
        train_loader, val_loader = self.prepare_datasets()

        if self.model is None:
            self.build_model()

        self.trainer = LSTMTransformerTrainer(self.model, self.device)
        history = self.trainer.fit(train_loader, val_loader, epochs=epochs)

        return history

    def predict_next(self) -> Dict[int, float]:
        """
        预测下一期

        Returns:
            每个号码的预测概率
        """
        if self.model is None or self.trainer is None:
            raise ValueError("Model not trained. Call train() first.")

        # 准备最近的序列
        dataset = LotteryDataset(self.data, self.sequence_length)
        last_sequence = dataset.matrix[-self.sequence_length:]
        x = torch.tensor(last_sequence, dtype=torch.float32).unsqueeze(0)

        # 预测
        probs = self.trainer.predict(x)[0]

        # 转换为字典
        predictions = {i + 1: float(probs[i]) for i in range(80)}

        return predictions

    def generate_selection(
        self,
        predictions: Dict[int, float],
        n_numbers: int = 10,
        strategy: str = 'top'
    ) -> List[int]:
        """生成选号"""
        sorted_nums = sorted(predictions.items(), key=lambda x: x[1], reverse=True)

        if strategy == 'top':
            return sorted([num for num, _ in sorted_nums[:n_numbers]])

        elif strategy == 'balanced':
            # 区间平衡
            zones = {1: [], 2: [], 3: [], 4: []}
            for num, prob in sorted_nums:
                zone = (num - 1) // 20 + 1
                zones[zone].append((num, prob))

            selected = []
            per_zone = n_numbers // 4

            for zone in [1, 2, 3, 4]:
                for num, _ in zones[zone][:per_zone + 1]:
                    if len(selected) < n_numbers:
                        selected.append(num)

            return sorted(selected[:n_numbers])

        return sorted([num for num, _ in sorted_nums[:n_numbers]])

    def run_full_analysis(self, epochs: int = 30) -> Dict:
        """运行完整分析"""
        # 训练
        logger.info("Training LSTM-Transformer model...")
        history = self.train(epochs)

        # 预测
        logger.info("Generating predictions...")
        predictions = self.predict_next()

        # 生成选号
        results = {
            'history': history,
            'predictions': predictions,
            'selections': {
                'top_probability': self.generate_selection(predictions, 10, 'top'),
                'balanced': self.generate_selection(predictions, 10, 'balanced')
            },
            'top_20': sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:20]
        }

        return results

    def generate_report(self, results: Dict) -> str:
        """生成报告"""
        report = f"""# LSTM-Transformer混合模型预测报告

*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*

---

## 模型架构

```
输入序列 [B, {self.sequence_length}, 80]
    ↓
LSTM层 (双向, 2层, hidden={self.hidden_dim})
    ↓
Transformer层 (4头, 2层)
    ↓
全局池化
    ↓
MLP (3层)
    ↓
输出概率 [B, 80]
```

---

## 训练结果

| 轮次 | 训练损失 | 验证损失 | 平均命中 |
|------|----------|----------|----------|
"""

        for h in results['history'][-10:]:
            report += f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_loss']:.4f} | {h['avg_hits']:.2f} |\n"

        report += f"""
---

## 预测结果

### Top 20 高概率号码

| 排名 | 号码 | 预测概率 |
|------|------|----------|
"""

        for i, (num, prob) in enumerate(results['top_20'], 1):
            report += f"| {i} | {num} | {prob:.4f} |\n"

        report += f"""
---

## 推荐选号

### 高概率策略

**选号**: `{results['selections']['top_probability']}`

### 区间平衡策略

**选号**: `{results['selections']['balanced']}`

---

## 技术说明

### LSTM-Transformer混合架构优势

1. **LSTM**: 捕获局部时序依赖和短期模式
2. **Transformer**: 建模全局注意力和长距离依赖
3. **双向处理**: 同时利用历史和未来上下文
4. **概率输出**: 提供每个号码的出现概率

### 局限性

- 彩票本质是随机的，模型无法预测真随机
- 历史模式不保证未来重现
- 仅供研究学习参考

---

**免责声明**: 本报告基于机器学习模型，仅供研究参考。彩票具有随机性，请理性投注。
"""

        return report


def run_lstm_transformer_prediction(
    data_path: str = "data/kl8/kl8_data.csv",
    epochs: int = 30,
    output_dir: str = None
) -> Dict:
    """
    运行LSTM-Transformer预测

    Args:
        data_path: 数据路径
        epochs: 训练轮数
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = f"results/kl8/{datetime.now().strftime('%Y%m%d')}"

    os.makedirs(output_dir, exist_ok=True)

    # 运行分析
    predictor = LSTMTransformerPredictor(data_path)
    results = predictor.run_full_analysis(epochs)

    # 生成报告
    report = predictor.generate_report(results)

    # 保存报告
    report_path = os.path.join(output_dir, "lstm_transformer_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info(f"Report saved to {report_path}")

    # 保存预测数据
    pred_data = {
        'selections': results['selections'],
        'top_20': results['top_20'],
        'generated_at': datetime.now().isoformat()
    }

    pred_path = os.path.join(output_dir, "lstm_transformer_predictions.json")
    with open(pred_path, 'w', encoding='utf-8') as f:
        json.dump(pred_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Predictions saved to {pred_path}")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("LSTM-Transformer Hybrid Model Predictor")
    print("=" * 60)

    # 运行预测
    results = run_lstm_transformer_prediction(
        data_path="data/kl8/kl8_data.csv",
        epochs=20  # 快速测试
    )

    # 打印结果
    print("\n推荐选号方案:")
    for name, nums in results['selections'].items():
        print(f"  {name}: {nums}")

    print("\nTop 10 高概率号码:")
    for num, prob in results['top_20'][:10]:
        print(f"  {num}: {prob:.4f}")
