# Release Notes - v1.7.0

## KL8 彩票预测系统 v1.7.0

发布日期: 2026-01-25

---

## 主要更新

### 1. 最大熵选号策略 (NEW)

基于Southampton大学研究实现的最大熵选号策略：

**核心功能:**
- `PlayerBehaviorModel`: 玩家行为建模，估计选号概率分布
- `CombinationEntropyAnalyzer`: 组合熵值分析器
- `MaximumEntropyStrategy`: 最大熵策略生成器

**策略原理:**
- 选择"不受欢迎"的号码组合
- 不改变中奖概率，但可增加约50%预期收益
- 通过减少与他人分享奖金来提升收益

**输出示例:**
```
最大熵策略: [34, 42, 44, 45, 54, 63, 64, 66, 69, 74]
不受欢迎分数: 0.910
预期收益提升: +45.5%
```

---

### 2. Chronos时间序列基础模型 (NEW)

集成Amazon Chronos预训练模型：

**特点:**
- 基于T5 LLM架构
- 支持零样本预测（无需针对彩票数据训练）
- 输出完整概率分布
- 支持多种模型大小 (tiny/mini/small/base/large)

**使用示例:**
```python
from strategies.chronos_predictor import ChronosKL8Analyzer

analyzer = ChronosKL8Analyzer("data/kl8/kl8_data.csv")
results = analyzer.run_analysis(model_size='small')
```

**预测结果:**
```
Top 10 高概率号码:
  41: 0.460
  14: 0.450
  22: 0.440
  68: 0.440
  60: 0.430
```

---

### 3. LSTM-Transformer混合架构 (NEW)

结合LSTM和Transformer的混合深度学习模型：

**架构:**
```
输入序列 [B, 30, 80]
    ↓
LSTM层 (双向, 2层, hidden=128)
    ↓
Transformer层 (4头, 2层)
    ↓
全局池化
    ↓
MLP (3层)
    ↓
输出概率 [B, 80]
```

**特点:**
- LSTM捕获局部时序依赖
- Transformer建模全局注意力
- 双向处理利用完整上下文
- 早停机制防止过拟合

**训练结果:**
```
平均命中: 5.13/20
验证损失: 0.5626
```

---

### 4. 增强回测评估框架 (NEW)

全面的策略回测和评估系统：

**核心组件:**
- `MonteCarloSimulator`: 蒙特卡洛模拟器
- `SharpeRatioCalculator`: 夏普比率计算器
- `EnhancedBacktester`: 增强回测器
- `BacktestReportGenerator`: 报告生成器

**评估指标:**
| 指标 | 说明 |
|------|------|
| 平均命中 | 每期平均命中号码数 |
| 夏普比率 | 风险调整收益 |
| 索提诺比率 | 下行风险调整收益 |
| 提升比 | 相对随机选号的提升 |
| p值 | 统计显著性检验 |
| Cohen's d | 效应量 |

**回测结果示例:**
```
冷号策略: 平均命中 2.56, 夏普 0.094, 提升比 1.024
均衡策略: 平均命中 2.50, 夏普 -1.289, 提升比 0.997
热号策略: 平均命中 2.44, 夏普 -0.433, 提升比 0.976
```

---

## 新增文件

| 文件 | 说明 |
|------|------|
| `strategies/maximum_entropy_strategy.py` | 最大熵选号策略 |
| `strategies/chronos_predictor.py` | Chronos基础模型预测器 |
| `strategies/lstm_transformer_hybrid.py` | LSTM-Transformer混合模型 |
| `strategies/enhanced_backtest.py` | 增强回测评估框架 |

---

## 今日预测汇总 (2026-01-25)

### 各策略推荐选号

| 策略 | 选号 |
|------|------|
| 最大熵策略 | [34, 42, 44, 45, 54, 63, 64, 66, 69, 74] |
| Chronos高概率 | [14, 15, 16, 17, 22, 41, 60, 62, 68, 73] |
| LSTM-Transformer | [2, 12, 27, 34, 53, 54, 63, 71, 73, 77] |
| 深度优化v6 | [9, 11, 18, 19, 28, 35, 36, 55, 60, 73] |

### 高频推荐号码 (多策略共识)

| 号码 | 出现策略数 |
|------|------------|
| 54 | 3 |
| 63 | 3 |
| 73 | 3 |
| 34 | 2 |

---

## 技术规格

- Python: 3.12.7
- PyTorch: 2.0+
- Chronos: amazon/chronos-t5-small
- AutoGluon: 1.5.0
- CUDA: 支持GPU加速

---

## 下一步计划

1. 集成TimesFM/日晷等更多基础模型
2. 实现多模型投票融合
3. 添加Web界面
4. 支持更多彩票类型 (DLT, SSQ)

---

## 重要提醒

1. **彩票本质随机**: 任何预测方法都无法保证准确性
2. **负期望游戏**: 快乐8返奖率约58%
3. **理性投注**: 建议每月投注不超过可支配收入5%
4. **研究目的**: 本系统仅供研究学习

---

**免责声明**: 本项目仅供研究学习使用。彩票具有完全随机性，任何预测方法都无法保证中奖。请理性投注，量力而行。
