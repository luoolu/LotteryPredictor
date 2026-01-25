# Release Notes - v1.9.0

## KL8 彩票预测系统 v1.9.0

发布日期: 2026-01-25

---

## 主要更新

### 1. AutoGluon分位优化器 (NEW)

基于用户发现的20分位高命中现象，深度研究分位选择优化:

**核心功能:**
- `QuantileAnalyzer`: 分位性能分析器
- `QuantileCombinationOptimizer`: 多分位组合优化
- `NumberRelationshipGraph`: 号码关系图分析
- `AutoGluonQuantileOptimizer`: 综合优化器

**分析发现:**
- 20分位(0.2)选号经常命中9-11个号码
- 多分位组合(Q20-Q50)可进一步提升性能
- PageRank识别"重要"号码

**使用示例:**
```python
from strategies.quantile_optimization import run_quantile_optimization

results = run_quantile_optimization(
    data_path="data/kl8/kl8_data.csv",
    test_periods=100,
    time_limit=300
)
```

---

### 2. 投资收益优化器 (NEW)

专注于ROI优化的投资策略系统:

**核心组件:**
- `ShortTermPredictor`: 短期预测器(动量+连续)
- `OverduePredictor`: 超期预测器(遗漏追踪)
- `KellyBettingManager`: Kelly准则资金管理
- `MultiTierBettingStrategy`: 多档位投注策略
- `ROIOptimizer`: ROI综合优化器

**策略对比:**
| 策略 | ROI | 胜率 | 最佳命中 | 夏普比率 |
|------|-----|------|----------|----------|
| 保守策略 | -71% | 3% | 6 | -12.48 |
| 融合策略 | **1039%** | 10% | 8 | **1.99** |
| 激进策略 | -43% | 8% | 6 | -4.11 |

**Kelly准则:**
- 基于胜率和赔率计算最优投注比例
- 使用半Kelly更保守
- 限制最大投注比例25%

**使用示例:**
```python
from strategies.roi_optimization import run_roi_optimization

results = run_roi_optimization(
    data_path="data/kl8/kl8_data.csv",
    test_periods=100
)
```

---

### 3. 高级可视化分析 (NEW)

全面的可视化分析系统:

**可视化类型:**
| 图表 | 说明 |
|------|------|
| `frequency_heatmap.png` | 号码频率热力图(8x10矩阵) |
| `gap_distribution.png` | 分区遗漏分布图 |
| `number_network.png` | 号码关系网络图 |
| `hit_trend.png` | 命中趋势+累计收益曲线 |
| `strategy_comparison.png` | 策略对比雷达图 |
| `quantile_comparison.png` | 分位性能对比图 |

**使用示例:**
```python
from strategies.visualization_analysis import run_visualization_analysis

paths = run_visualization_analysis()
```

---

### 4. 图方法分析 (NEW)

基于图论的号码关系分析:

**功能:**
- 号码共现矩阵构建
- Pearson相关性矩阵
- K-Means聚类分群
- PageRank重要性排名
- 强关联号码发现

**输出示例:**
```
Top PageRank Numbers: [28, 73, 52, 11, 16, ...]
Clusters: {
  0: [1, 5, 9, 13, ...],
  1: [2, 6, 10, 14, ...],
  ...
}
```

---

## 新增文件

| 文件 | 说明 |
|------|------|
| `strategies/quantile_optimization.py` | AutoGluon分位优化器 |
| `strategies/roi_optimization.py` | 投资收益优化器 |
| `strategies/visualization_analysis.py` | 高级可视化分析 |

---

## 今日预测汇总 (2026-01-25)

### 融合策略推荐 (最佳ROI)

**选号:**
```
[1, 3, 5, 9, 10, 13, 43, 67, 72, 73]
```

**短期动量号码:**
```
[57, 67, 73, 28, 43, 9, 10, 13, 3, 5]
```

**超期追踪号码:**
```
[26, 1, 72, 44, 46, 80, 38, 12, 41, 29]
```

### 多策略共识

| 来源 | 推荐号码 |
|------|----------|
| 多策略融合 | [11, 16, 28, 52, 54, 60, 62, 64, 68, 73] |
| ROI优化 | [1, 3, 5, 9, 10, 13, 43, 67, 72, 73] |
| PageRank | [28, 73, 52, 11, 16, 62, 68, 64, 60, 54] |

**高频共识号码:** 73, 28, 11, 52

---

## 技术规格

- Python: 3.12.7
- AutoGluon TimeSeries: 1.5.0
- NetworkX: 图分析
- Matplotlib: 可视化
- Scikit-learn: 聚类分析

---

## 下一步计划

1. 实现AutoGluon在线学习
2. 添加实时预测API
3. 集成更多图分析算法
4. 开发预测性能仪表板
5. 支持自定义分位组合

---

## 重要提醒

1. **彩票本质随机**: 历史回测不保证未来收益
2. **ROI回测偏差**: 实际投注可能不如回测
3. **Kelly准则风险**: 需要准确估计胜率
4. **理性投注**: 建议严格控制投注金额
5. **研究目的**: 本系统仅供研究学习

---

## 参考文献

1. Kelly, J.L. (1956). "A New Interpretation of Information Rate"
2. AutoGluon TimeSeries Documentation
3. "The Mathematics of Lottery" - Catalin Barboianu
4. NetworkX Graph Analysis Documentation

---

**免责声明**: 本项目仅供研究学习使用。彩票具有完全随机性，任何预测方法都无法保证中奖。ROI回测结果仅供参考，实际投注风险自负。请理性投注，量力而行。
