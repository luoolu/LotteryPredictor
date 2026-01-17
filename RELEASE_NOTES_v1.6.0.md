# Release Notes - v1.6.0

## KL8 彩票预测系统 v1.6.0

发布日期: 2026-01-17

---

## 主要更新

### 1. AutoGluon深度挖掘 v4.0

#### 1.1 全预设配置支持
- **fast_training**: 快速训练模式，适合快速原型验证
- **medium_quality**: 中等质量，平衡效率与效果
- **high_quality**: 高质量模式，包含深度学习模型
- **best_quality**: 最佳质量，全模型深度训练

#### 1.2 多种Ensemble方法
- **Greedy**: 贪心集成 (默认)
- **SimpleAverage**: 简单平均集成
- **PerQuantileTabular**: 分位数级别GBM
- **LinearStacker**: 线性堆叠

#### 1.3 超参数调优 (HPO)
- 实现 `train_with_hyperparameter_tuning()` 方法
- 支持搜索空间定义 (space.Int, space.Categorical)
- 随机搜索策略

#### 1.4 多层堆叠
- 实现 `train_with_multi_layer_stacking()` 方法
- 支持多层不同Ensemble类型

#### 1.5 refit_full模式
- 实现 `train_with_refit_full()` 方法
- 在全部数据上重新训练最终模型

---

## 技术改进

### 模型性能对比

| 预设 | WQL分数 | 回测均值 | 稳定性(std) |
|------|---------|----------|-------------|
| medium_quality | -0.7119 | -0.7095 | 0.0040 |
| best_quality | -0.7123 | -0.7095 | 0.0040 |
| high_quality | -0.7124 | -0.7097 | 0.0040 |
| fast_training | -0.7126 | -0.7099 | 0.0037 |

### Ensemble方法对比

| 方法 | WQL分数 |
|------|---------|
| SimpleAverage | -0.7121 |
| PerQuantileTabular | -0.7121 |
| LinearStacker | -0.7121 |
| Greedy | -0.7123 |

### 结论
- 所有预设表现接近，medium_quality 最佳性价比
- SimpleAverage ensemble 简单有效
- 10窗口回测显示极高稳定性 (std ~0.004)

---

## 文件更新

### 新增/更新文件
- `strategies/advanced_autogluon_predictor.py` - v4.0 高级预测器
- `results/kl8/20260117/advanced_betting_report.md` - 综合投注报告
- `results/kl8/20260117/advanced_predictions.json` - 预测数据
- `results/kl8/20260117/advanced_report.txt` - 文本报告
- `results/kl8/20260117/model_analysis.json` - 模型分析数据

---

## 2026-01-17 预测推荐

```
【核心推荐】五中五: [27, 40, 57, 64, 80]
【主推方案】十中十: [4, 12, 15, 27, 34, 40, 57, 60, 64, 80]
【AutoGluon】[12, 27, 40, 48, 54, 57, 60, 64, 71, 80]
```

---

## 技术规格

- AutoGluon版本: 1.5.0
- Python版本: 3.12.7
- 分位数级别: 11个 [0.05-0.95]
- 回测窗口: 10个
- 最佳模型: DirectTabular

---

## 下一步计划

1. 更多数据源集成 (DLT, SSQ)
2. 实时预测API
3. Web界面开发
4. 更多策略研究

---

**免责声明**: 本项目仅供研究学习使用。彩票具有完全随机性，任何预测方法都无法保证中奖。请理性投注，量力而行。
