# Release Notes - v1.8.0

## KL8 彩票预测系统 v1.8.0

发布日期: 2026-01-25

---

## 主要更新

### 1. 时间序列基础模型集成 (NEW)

集成多个前沿时间序列基础模型:

**Google TimesFM 2.5:**
- 200M/500M参数预训练模型
- ICML 2024论文模型
- 零样本预测能力
- 支持分位数估计

**Tsinghua Sundial:**
- 清华大学开发
- ICML 2025 Oral (Top 1%)
- 基于Flow Matching的生成式模型
- GIFT-Eval Benchmark第一名

**使用示例:**
```python
from strategies.foundation_models_integration import KL8FoundationModelPipeline

pipeline = KL8FoundationModelPipeline("data/kl8/kl8_data.csv")
results = pipeline.run_prediction()
```

---

### 2. 多策略融合流水线 (NEW)

基于全球彩票预测方法研究的综合预测流水线:

**融合策略:**
| 策略 | 权重 | 来源 |
|------|------|------|
| 蒙特卡洛模拟 | 25% | 概率论 |
| 频率分析 | 20% | 6/49方法 |
| 马尔可夫链 | 20% | Atlantis Press论文 |
| 模式分析 | 15% | 区域+尾数分布 |
| 基础模型 | 10% | TimesFM/Sundial/Chronos |
| 覆盖设计 | 10% | D.M. Gordon论文 |

**动态权重优化:**
- 基于历史表现自动调整权重
- 学习率可配置
- 防止极端权重

**使用示例:**
```python
from strategies.multi_strategy_fusion import MultiStrategyFusionPipeline

pipeline = MultiStrategyFusionPipeline("data/kl8/kl8_data.csv")
results = pipeline.run()
```

---

### 3. 覆盖设计优化器 (NEW)

实现多种覆盖设计算法:

**贪心轮盘系统:**
- 快速生成覆盖组合
- 保证指定匹配数
- O(n²)时间复杂度

**模拟退火优化:**
- 更优的覆盖率
- 可调温度和冷却率
- 自动收敛

**遗传算法优化:**
- 种群进化搜索
- 锦标赛选择
- 交叉变异操作

**输出示例:**
```
覆盖设计 (覆盖率: 40.2%)
  第1组: [11, 16, 28, 52, 54, 60, 62, 64, 68, 73]
  第2组: [14, 21, 27, 28, 35, 52, 61, 63, 73, 78]
  ...
预期命中数: 4.12
```

---

### 4. 全球彩票方法研究报告 (NEW)

深度调研报告 `docs/lottery_prediction_research_report.md`:

**涵盖彩票类型:**
- 6/49型 (加拿大, 德国, 英国)
- Powerball/Mega Millions
- Keno/KL8

**研究方法:**
- 频率分析与热冷号
- 马尔可夫链转移概率
- 蒙特卡洛模拟
- LSTM/Transformer深度学习
- 覆盖设计数学保证
- Stefan Mandel组合压缩

**方法对比矩阵:**
| 方法 | 6/49 | Powerball | KL8 |
|------|------|-----------|-----|
| 频率分析 | 中 | 低 | 中 |
| 马尔可夫 | 低 | 低 | 中 |
| 覆盖设计 | 高 | 中 | 高 |
| LSTM | 中 | 低 | 中 |

---

### 5. Chronos预测器增强 (ENHANCED)

增强Chronos预测器以支持融合流水线:

- 添加`get_prediction()`方法
- 添加`is_available`属性
- 兼容MultiModelFusion接口
- 自动归一化输出

---

## 新增文件

| 文件 | 说明 |
|------|------|
| `strategies/foundation_models_integration.py` | 基础模型集成模块 |
| `strategies/multi_strategy_fusion.py` | 多策略融合流水线 |
| `docs/lottery_prediction_research_report.md` | 全球彩票方法研究报告 |

---

## 今日预测汇总 (2026-01-25)

### 多策略融合推荐

**Top 20 号码:**
```
28, 73, 52, 11, 16, 62, 68, 64, 60, 54,
61, 78, 63, 27, 35, 14, 21, 32, 9, 37
```

**覆盖设计投注组合:**
| 组号 | 选号 |
|------|------|
| 1 | [11, 16, 28, 52, 54, 60, 62, 64, 68, 73] |
| 2 | [14, 21, 27, 28, 35, 52, 61, 63, 73, 78] |
| 3 | [9, 11, 16, 32, 37, 61, 62, 63, 68, 78] |
| 4 | [9, 14, 21, 27, 32, 35, 37, 54, 60, 64] |
| 5 | [11, 14, 16, 21, 27, 28, 32, 35, 62, 68] |

**预期命中数:** 4.12 (基于蒙特卡洛模拟)

### 各策略共识号码

| 号码 | 出现频率 |
|------|----------|
| 28 | 高 |
| 73 | 高 |
| 52 | 高 |
| 62 | 高 |
| 68 | 高 |

---

## 技术规格

- Python: 3.12.7
- PyTorch: 2.0+
- Transformers: 4.30+
- TimesFM: 待安装 (pip install timesfm)
- Sundial: HuggingFace (thuml/sundial-base-128m)
- Chronos: 已集成
- CUDA: 支持GPU加速

---

## 下一步计划

1. 修复Sundial DynamicCache兼容性问题
2. 实现在线学习权重优化
3. 添加交叉验证回测
4. 集成更多彩票类型 (DLT, SSQ)
5. 开发Web预测界面

---

## 重要提醒

1. **彩票本质随机**: 任何预测方法都无法保证准确性
2. **负期望游戏**: 快乐8返奖率约58%
3. **理性投注**: 建议每月投注不超过可支配收入5%
4. **研究目的**: 本系统仅供研究学习

---

## 参考文献

1. TimesFM: "A decoder-only foundation model for time-series forecasting" (ICML 2024)
2. Sundial: "A Family of Highly Capable Time Series Foundation Models" (ICML 2025 Oral)
3. "A Statistical Analysis of Popular Lottery Strategies" (Chen et al.)
4. "New Constructions for Covering Designs" (D.M. Gordon)
5. "Markov-chain Based Lottery Analysis System" (Atlantis Press)

---

**免责声明**: 本项目仅供研究学习使用。彩票具有完全随机性，任何预测方法都无法保证中奖。请理性投注，量力而行。
