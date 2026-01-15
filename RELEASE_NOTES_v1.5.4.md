# Release Notes v1.5.4

**发布日期**: 2026-01-15

## 🔬 研究调研驱动的重大更新

本版本基于全网调研和回测验证，集成了多种经过验证的有效策略。

---

## 🎯 新增功能

### 1. 信息熵策略 (Entropy Strategy)
- **EntropyAnalyzer**: 基于Shannon信息熵评估号码组合
- **InformationGainSelector**: 基于条件熵和信息增益选择号码
- 计算区间熵、尾数熵、间隔熵、奇偶熵
- 选择熵值接近历史均值的"合理"组合

### 2. 贝叶斯动态策略 (Bayesian Strategy)
- **BayesianNumberModel**: Beta-Binomial模型实时更新后验概率
- **ThompsonSamplingSelector**: Thompson采样平衡探索与利用
- **BayesianZoneModel**: 狄利克雷模型预测区间分布
- **BayesianEnsemble**: 综合多个贝叶斯模型的预测

### 3. 高级投注策略 (Advanced Betting Strategy)
- **KL8OddsTable**: 完整的快乐8赔率表和期望值计算
- **BankrollManager**: 资金管理器 (Kelly准则/固定单位/百分比法)
- **ExpectedValueOptimizer**: 期望值最大化优化器
- **SessionManager**: 投注会话管理 (止损/止盈)
- **AdvancedBettingAdvisor**: 综合投注顾问

### 4. 策略回测框架 (Backtest Framework)
- **SimpleBacktester**: 独立的回测验证工具
- 支持频率策略、遗漏策略、区间平衡策略、冷热比例策略
- 自动计算基线对比和提升百分比

### 5. 研究调研报告
- 完整的方法技巧研究分析报告
- 涵盖全球Keno/快乐8预测方法
- 投注策略和资金管理方法评估

---

## 📊 回测验证结果

| 策略 | 平均命中 (Pick-10) | 相对基线提升 |
|------|-------------------|-------------|
| **区间平衡策略** | 2.72 | **+8.80%** ⭐ |
| 频率策略 | 2.61 | +4.40% |
| 冷热比例策略 | 2.55 | +2.00% |
| 随机基线 | 2.50 | - |
| 遗漏策略 | 2.34 | -6.40% |

**关键发现**:
- 区间平衡策略表现最佳，提升8.8%
- 纯遗漏追踪策略反而表现不佳
- 综合多策略融合效果优于单一策略

---

## 🔧 JackpotAnalyzer 新增方法

```python
# 信息熵分析
analyzer.get_entropy_analysis()

# 贝叶斯推荐
analyzer.get_bayesian_recommendation(pick_count=10)

# 投注建议
analyzer.get_betting_advice(bankroll=1000, confidence=0.5)

# 研究验证的综合推荐
analyzer.get_research_based_recommendation(pick_count=10)
```

---

## 📁 新增文件

| 文件 | 描述 |
|------|------|
| `strategies/entropy_strategy.py` | 信息熵策略模块 |
| `strategies/bayesian_strategy.py` | 贝叶斯动态策略模块 |
| `strategies/advanced_betting_strategy.py` | 高级投注策略模块 |
| `strategies/backtest_framework.py` | 策略回测框架 |
| `docs/research_analysis_report.md` | 研究调研分析报告 |

---

## 💡 投注建议 (基于研究)

### 推荐玩法
| 玩法 | 期望值 | 中奖率 | 推荐度 |
|------|--------|--------|--------|
| 选四 | ¥1.16 | 25.9% | ⭐⭐⭐⭐⭐ 最佳性价比 |
| 选六 | ¥1.16 | 16.2% | ⭐⭐⭐⭐ 平衡型 |
| 选十 | ¥1.26 | 4.9% | ⭐⭐⭐ 追求大奖 |

### 资金管理建议
- 使用固定单位投注法 (每次投注资金的1-2%)
- 设定止损线 (单日亏损不超过资金的10-20%)
- 分散投注到多期，避免单期重注

---

## ⬆️ 升级建议

```bash
git pull origin main
pip install scipy  # 如果尚未安装
```

---

## 🔗 相关链接

- [GitHub Repository](https://github.com/luoolu/LotteryPredictor)
- [研究分析报告](docs/research_analysis_report.md)
- [Previous Release v1.5.3](RELEASE_NOTES_v1.5.3.md)

---

**Full Changelog**: v1.5.3...v1.5.4
